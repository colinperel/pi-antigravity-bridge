import { createHash } from "node:crypto";
import type { DriverActivity, TurnHandle, TurnOutcome } from "./driver-types.js";
import type { SessionStore } from "./sessions.js";
import type { Message } from "@earendil-works/pi-ai";
import { blocksToText, isBacklogUserShape, lastMessageParts } from "./prompt-digest.js";

// Deliberately free of Pi retry and account-failover markers, including
// any untrusted transport error. No reply does not prove no execution.
// Keep the "Antigravity stopped:" prefix stable: the managed compaction
// hook recognizes it inside Pi's wrapped error to cancel default fallback.
export const UNCERTAIN_PROMPT_STOP =
	"Antigravity stopped: could not confirm whether the prompt ran. Check the work before sending a new instruction.";

/** Only these outcomes let the next dispatch reclaim undelivered tool results. */
export function promptNotAccepted(outcome: TurnOutcome): boolean {
	return outcome.promptAttempted === false || outcome.promptRejected === true;
}

export interface SteeredUserMessage {
	/** Transcript index of the message; the watermark hold on a failed
	 *  delivery claims up to this index. */
	index: number;
	text: string;
	images: Array<{ data: string; mimeType: string }>;
}

/** User messages pi delivered into the context after the steering floor: pi's
 *  steering poll runs right after tool results, so a message typed while agy
 *  was parked joins the transcript but the continuation pass re-attaches to
 *  the parked turn and sends no new user event (Baluard 2026-11-25: the
 *  message sat in the transcript, agy never saw it, and pi's drained queue
 *  never re-triggered - the turn just ended). The floor is the session's
 *  steering cursor (dispatch length + delivered-through); without one (pi
 *  restart mid-turn) it falls back to the first still-pending toolResult's
 *  index, whose everything-before belongs to the parked turn's dispatched
 *  prompt. Backlog shapes (compaction/branch/bash runs) never count as
 *  steering. Pure; exported for tests. */
export function collectSteeredUserMessages(messages: Message[], pendingIds: readonly string[], floor?: number): SteeredUserMessage[] {
	if (pendingIds.length === 0) return [];
	let start: number;
	if (floor !== undefined) {
		start = floor;
	} else {
		const pending = new Set(pendingIds);
		let anchor = -1;
		for (let i = 0; i < messages.length; i++) {
			const m = messages[i];
			if (m.role !== "toolResult") continue;
			const id = (m as { toolCallId?: string }).toolCallId;
			if (id && pending.has(id)) {
				anchor = i;
				break;
			}
		}
		if (anchor < 0) return [];
		start = anchor + 1;
	}
	return userSteers(messages, start);
}

function userSteers(messages: readonly Message[], start: number): SteeredUserMessage[] {
	const out: SteeredUserMessage[] = [];
	for (let i = start; i < messages.length; i++) {
		const m = messages[i];
		if (m.role !== "user" || isBacklogUserShape(blocksToText(m.content))) continue;
		const { text, images } = lastMessageParts(m);
		if (text || images.length) out.push({ index: i, text: text ?? "", images });
	}
	return out;
}

interface PendingDetachedSteerState {
	steers: Array<{ index: number; fingerprint: string }>;
	snapshotLen: number;
	tailFingerprint: string;
}

/** agy ACP tools that read a file's content; the only native calls whose
 *  path belongs in the compaction read list (#32). */
export const ACP_READ_TOOLS = new Set(["read_file", "view_file"]);

/** A native agy file read (ACP_READ_TOOLS with no MCP server): the one tool
 *  activity a retry can repeat without side effects, so it does not turn a
 *  settled quota or backend notice into an explicit failure. MCP namesakes,
 *  bridge calls, and every other or unknown tool count as effectful. Both
 *  engines: stream-json routes MCP through `call_mcp_tool`, never a bare
 *  native name. */
export function isNativeReadActivity(activity: DriverActivity): boolean {
	return (activity.type === "tool_start" || activity.type === "tool_done" || activity.type === "tool_error")
		&& !activity.mcpServer && ACP_READ_TOOLS.has(activity.name);
}

// Don't retain a second copy of the prompt (possibly including images).
// Pi preserves message timestamps on retry. The digest distinguishes
// different messages that arrived in the same millisecond.
function messageKey(message: Message | undefined): string {
	if (!message) return "";
	return createHash("sha256").update(JSON.stringify([message.role, message.timestamp, message.content])).digest("hex");
}

type DispatchId = Promise<TurnOutcome>;

/** One dispatch can span several Pi passes. A park confirms receipt of the
 * input actually carried, not success. A replacement dispatch starts with
 * fresh activity evidence but cannot clear an earlier effectful failure. */
export class Dispatch {
	sawActivity = false;
	sawEffectfulTool = false;
	tailText = "";
	sawText = false;

	observe(activity: DriverActivity): void {
		if (activity.type === "text") {
			this.tailText += activity.delta;
			if (activity.delta) this.sawText = true;
		} else if (activity.type !== "usage") {
			this.sawActivity = true;
			this.tailText = "";
			if (activity.type !== "thought" && !isNativeReadActivity(activity)) this.sawEffectfulTool = true;
		}
	}
}

interface Park {
	floor?: number;
	sawActivity: boolean;
	sawEffectfulTool: boolean;
	failure?: string;
}

/** The outcome promise is stable across driver reentry and settled replay.
 * Only the activity flags survive a park: text after the park starts a
 * new notice tail. Never retain the transcript or prompt in a receipt. */
export class TurnDelivery {
	static #stores = new WeakMap<SessionStore, Map<string, TurnDelivery>>();
	static session(store: SessionStore, key: string): TurnDelivery {
		let sessions = this.#stores.get(store);
		if (!sessions) {
			sessions = new Map();
			this.#stores.set(store, sessions);
		}
		let session = sessions.get(key);
		if (!session) {
			session = new TurnDelivery();
			sessions.set(key, session);
		}
		return session;
	}

	// A stop is not a delivery receipt. In particular it must not advance
	// history or make an attempted steer eligible for another submission.
	#stopped?: { length: number; timestamp: number; tail: string };
	#pending?: PendingDetachedSteerState;

	hold(messages: readonly Message[], items: readonly SteeredUserMessage[]): void {
		this.#pending = {
			steers: items.map(({ index }) => ({ index, fingerprint: messageKey(messages[index]) })),
			snapshotLen: messages.length,
			tailFingerprint: messageKey(messages.at(-1)),
		};
	}

	recover(messages: readonly Message[]): SteeredUserMessage[] {
		const saved = this.#pending;
		if (!saved) return [];
		// Only the original occurrences can be recovered. A replacement
		// image can have the same MIME type, count, text and timestamp.
		const changed = messageKey(messages[saved.snapshotLen - 1]) !== saved.tailFingerprint ||
			saved.steers.some(({ index, fingerprint }) => messageKey(messages[index]) !== fingerprint);
		// A completed answer or tool result means the steer is history.
		const answered = messages.slice(saved.snapshotLen).some(m =>
			m.role === "toolResult" || (m.role === "assistant" && m.stopReason !== "error" && m.stopReason !== "aborted"));
		if (changed || answered) {
			this.#pending = undefined;
			return [];
		}
		return [
			...saved.steers.map(({ index }) => {
				const { text, images } = lastMessageParts(messages[index]);
				return { index, text: text ?? "", images };
			}),
			...userSteers(messages, saved.snapshotLen),
		];
	}

	interrupt(outcome: TurnOutcome, messages: readonly Message[], through?: number): boolean {
		if (outcome.promptAttempted === false || (outcome.status === "OK" && !outcome.aborted)) return false;
		const uncertain = outcome.promptAttempted === true && (outcome.aborted || outcome.promptTerminal !== true);
		if (!uncertain) return false;
		const last = messages.at(-1);
		this.#stopped = { length: messages.length, timestamp: last?.timestamp ?? 0, tail: messageKey(last) };
		if (through !== undefined && this.#pending?.steers.every(s => s.index < through)) this.#pending = undefined;
		return true;
	}

	/** Pi may omit the failed assistant message. Don't join the old trailing
	 * user run to the next deliberate instruction, or resume a tool tail. */
	restartFrom(messages: readonly Message[], deliberate: boolean): number | undefined {
		const stop = this.#stopped;
		if (!stop) return 0;
		if (!deliberate) return undefined;
		const last = messages.at(-1);
		if (!last) return undefined;
		const boundary = messages[stop.length - 1];
		if (messages.length > stop.length && boundary?.timestamp === stop.timestamp && messageKey(boundary) === stop.tail) {
			return stop.length;
		}
		// A rebuilt transcript has no trustworthy prefix. Take only a new
		// occurrence, even if its text is identical to an earlier instruction.
		if (last.timestamp < stop.timestamp || (last.timestamp === stop.timestamp && messageKey(last) === stop.tail)) return undefined;
		return messages.length - 1;
	}

	#floor?: number;
	#parks = new WeakMap<DispatchId, Park>();
	#origins = new Map<string, TurnHandle>();

	origin(id: string): TurnHandle | undefined {
		return this.#origins.get(id);
	}

	retire(id: string): void {
		this.#origins.delete(id);
	}

	floor(handle?: TurnHandle | null): number | undefined {
		return handle && this.#parks.has(handle.outcome) ? this.#parks.get(handle.outcome)?.floor : this.#floor;
	}

	resume(handle: TurnHandle): Dispatch {
		const dispatch = new Dispatch();
		const park = this.#parks.get(handle.outcome);
		if (park) {
			dispatch.sawActivity = park.sawActivity;
			dispatch.sawEffectfulTool = park.sawEffectfulTool;
		}
		return dispatch;
	}

	failure(handle: TurnHandle): string | undefined {
		return this.#parks.get(handle.outcome)?.failure;
	}

	confirm(through: number | undefined): void {
		if (through === undefined) return;
		this.#stopped = undefined;
		this.#floor = through;
		if (this.#pending?.steers.every(input => input.index < through)) this.#pending = undefined;
	}

	remember(handle: TurnHandle, dispatch: Dispatch, failure: string | undefined, floor = this.floor(handle)): void {
		this.#parks.set(handle.outcome, {
			floor, failure, sawActivity: dispatch.sawActivity, sawEffectfulTool: dispatch.sawEffectfulTool,
		});
	}

	park(handle: TurnHandle, content: readonly { type: string; id?: string }[], dispatch: Dispatch,
		through: number | undefined, failure: string | undefined): void {
		this.confirm(through);
		this.remember(handle, dispatch, failure, through);
		for (const block of content) {
			if (block.type !== "toolCall" || typeof block.id !== "string") continue;
			this.#origins.delete(block.id);
			this.#origins.set(block.id, handle);
		}
		// A result may never arrive after cancellation or a provider switch.
		while (this.#origins.size > 1024) {
			const oldest = this.#origins.keys().next().value;
			if (oldest === undefined) break;
			this.#origins.delete(oldest);
		}
	}
}
