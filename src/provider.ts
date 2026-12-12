// The pi provider: streamSimple(model, context, options) -> AssistantMessageEventStream.
//
// For each turn pi calls streamSimple. We:
//   1. extract the latest user message (agy keeps its own history, so we send
//      only the new prompt, not pi's full transcript)
//   2. resolve the pi model id to the exact agy model string
//   3. look up the stored agy conversation id + last streamed step for this
//      pi session (resume) or start fresh
//   4. spawn agy via runAgyTurn, mapping decoded AgyEvents to pi stream events
//   5. persist the conversation id + final step idx for the next turn
//
// Event mapping (close-on-switch: at most one content block open at a time,
// matching pi-claude-bridge's lifecycle):
//   agy text     -> pi text block  (text_start / text_delta / text_end)
//   agy thinking -> pi thinking block
//   agy tool     -> pi thinking block, labelled "[agy tool: <name>]"
// We do NOT emit toolCall blocks: agy runs its OWN closed tool loop, so there
// is no toolUse stopReason and no tool-result delivery path back to pi.

import {
	createAssistantMessageEventStream,
	getCurrentSystemPrompt,
	getCurrentTools,
	type AssistantMessage,
	type AssistantMessageEventStream,
	type JsonValue,
	type Message,
	type Model,
	type SimpleStreamOptions,

	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";

import fs from "node:fs";
import type { Api } from "@earendil-works/pi-ai";
import type { DriverActivity, DriverTurnRequest, TurnDriver, TurnHandle, TurnOutcome } from "./driver-types.js";
import { collectSteeredUserMessages, type SteeredUserMessage, Dispatch, TurnDelivery, promptNotAccepted, UNCERTAIN_PROMPT_STOP, ACP_READ_TOOLS } from "./turn-delivery.js";
export { collectSteeredUserMessages, type SteeredUserMessage, isNativeReadActivity } from "./turn-delivery.js";
import { looksBackgroundNativeCall } from "./background-watch.js";
import { SubagentRoster } from "./subagent-roster.js";
import { clampOverflowUsage, toPiUsage } from "./stream-events.js";

import { ACP_MUTATING_TOOLS } from "./native-fileops.js";
import { toAgyEffort, type AgyModelEntry } from "./models.js";
import { AcpHistorySync } from "./acp/history-sync.js";
import { checkPromptFrame, OutboundFrameBudgetError } from "./acp/prompt-frame.js";
import { checkpointMessageEnd, type SessionSyncState } from "./history-sync.js";
import { SessionStore, type AgySession, type SessionFence, type SessionWriteOptions } from "./sessions.js";
import { authFailureMessage } from "./auth-state.js";
import { classifySettledNotice, type SettledNotice } from "./turn-notice.js";
import { planHandoff } from "./handoff.js";
import {

	isBacklogUserShape,
	extractTrailingUserRun,
	FRESH_DIGEST_PREAMBLE,
	digestPreamble,
	type SysPromptPlan,
	planSystemPrompt,
	buildFullPrompt,
	blocksToText,
	ACP_DIGEST_MAX_CHARS,
	boundaryFingerprint,
	findLastCompactionIdx,
	compactionFingerprint,
	type DigestResult,
	buildContextDigestResult,
} from "./prompt-digest.js";

// Keep existing imports working for consumers of the provider module.
export {
	RESUME_PROMPT,
	COMPACTION_RESUME_PROMPT,
	HANDOFF_RESUME_PROMPT,
	BOUND_HANDOFF_RESUME_PROMPT,
	DIGEST_PREAMBLE,
	FRESH_DIGEST_PREAMBLE,
	digestPreamble,
	SYSTEM_PROMPT_PREAMBLE,
	SYSTEM_PROMPT_UPDATE_PREAMBLE,
	SYS_PROMPT_UPDATE_CAP,
	type SysPromptPlanInput,
	type SysPromptPlan,
	hashSysPrompt,
	planSystemPrompt,
	SYSTEM_PROMPT_END,
	TOOL_PRIORITY_NOTE,
	CODEMODE_NOTE,
	CODEMODE_MIXED_NOTE,
	ACP_TOOL_NOTE,
	buildFullPrompt,
	type DigestOptions,
	boundaryFingerprint,
	findLastCompactionIdx,
	compactionFingerprint,
	type DigestResult,
	buildContextDigestResult,
	buildContextDigest,
} from "./prompt-digest.js";
import { LEGACY_ENGINE_MESSAGE, loadConfig } from "./config.js";
import { GATE_MARKER, mapNativeToShadow, stripMarkerFields } from "./approval-gate.js";
import type { ApprovalDecision, ApprovalPayload, ApprovalParkApi } from "./mcp-server.js";
import path from "node:path";
import { TurnDiffContext, createExecGitOps, formatInlineDiff } from "./diff-render.js";


/** Set of caller-scoped tool names declared by pi-observational-memory background workers.
 *  Antigravity models run a closed tool loop on the backend CLI/ACP process and do not
 *  support caller-scoped local tools. */
export const OM_WORKER_TOOL_NAMES = new Set([
	"record_observations",
	"record_reflections",
	"drop_observations",
]);

/** Detect if a turn belongs to a pi-observational-memory background worker. */
export function isObservationalMemoryContext(context: TranscriptContext): boolean {
	const currentTools = getCurrentTools(context.messages);
	return currentTools.some((t) => OM_WORKER_TOOL_NAMES.has(t.name));
}

/** Track whether we have warned about observational-memory tool mismatch in this process. */
let warnedObservationalMemoryMismatch = false;

/** Reset latch for unit testing. */
export function _resetObservationalMemoryWarnedForTesting(): void {
	warnedObservationalMemoryMismatch = false;
}


// Update-cap churn warns once per session key (a warn toasts in the pi UI).
// Never cleared: a compaction rotation keeps the same key, so a second churn
// episode in the rotated conversation stays silent (the first warn already
// told the user the prompt is churning).
const sysCapWarned = new Set<string>();


/** Monotonic id per TurnOutcome promise so `#resolvedOrigins` can correlate
 *  in-flight outcomes without retaining resolved TurnOutcome response bodies. */
const turnOutcomeIds = new WeakMap<Promise<TurnOutcome>, number>();
let nextTurnOutcomeId = 1;
function outcomeIdOf(outcome: Promise<TurnOutcome>): number {
	let id = turnOutcomeIds.get(outcome);
	if (id === undefined) {
		id = nextTurnOutcomeId++;
		turnOutcomeIds.set(outcome, id);
	}
	return id;
}

interface ResolvedParkOrigin {
	conversationId?: string;
	redeliveryConversation?: string;
	fence?: SessionFence;
	ownerOutcomeId?: number;
	expectedStoreConv?: string | null;
}

/** Store-target-scoped provenance mirror so in-process extension reloads (which
 *  construct a fresh ToolRoundTrips over the same sessions.json) retain exact
 *  park ownership without cross-test collisions. */
const resolvedOriginsByTarget = new Map<string, ResolvedParkOrigin>();

function mirrorResolvedOrigin(toolCallId: string, origin: ResolvedParkOrigin): void {
	const target = origin.fence?.target;
	if (!target) return;
	resolvedOriginsByTarget.set(`${target}\0${toolCallId}`, {
		...(origin.conversationId !== undefined ? { conversationId: origin.conversationId } : {}),
		...(origin.redeliveryConversation !== undefined ? { redeliveryConversation: origin.redeliveryConversation } : {}),
		...(origin.fence ? { fence: { ...origin.fence } } : {}),
		...(origin.ownerOutcomeId !== undefined ? { ownerOutcomeId: origin.ownerOutcomeId } : {}),
		...(origin.expectedStoreConv !== undefined ? { expectedStoreConv: origin.expectedStoreConv } : {}),
	});
}

/** Zero-usage helper. agy doesn't expose token counts; pi's cost math gets
 *  zeros (we're not billing through this provider). */
function zeroUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}


/** Build a fresh AssistantMessage shell for this turn. Mutated as blocks
 *  stream; passed as `partial` with every event. */
function newAssistant(model: Model<Api>): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: zeroUsage(),
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

/** Session key: prefer pi's sessionId (stable per conversation), fall back to
 *  cwd so a single pi process still resumes correctly when sessionId is absent. */
export function sessionKey(
	options: SimpleStreamOptions | undefined,
	cwd: string,
	engine: "stream-json" | "acp",
): string {
	const sid = (options as { sessionId?: string } | undefined)?.sessionId;
	const base = sid && sid.length > 0 ? `sid:${sid}` : `cwd:${cwd}`;
	// Engine-scoped keys (plan 9.4): one ACP turn must never touch the stream
	// binding and vice versa. Un-suffixed keys = stream-json, byte-compatible with
	// every store that predates the ACP engine.
	return base + (engine === "acp" ? "@acp" : "");
}

interface TurnDispatchMeta {
	fence: SessionFence;
	conversationId?: string;
	redeliveryConversation?: string;
	expectedStoreConv?: string | null;
}

const turnDispatchMeta = new WeakMap<Promise<TurnOutcome>, TurnDispatchMeta>();

/** Review R4: tool results a later completed assistant turn already took:
 *  another provider's turn (pi can switch models between a tool and its
 *  continuation, and keeps the result in every later projection), or a
 *  bridge turn that ended. They are history: no continuation, steer anchor,
 *  or late delivery may hand them to agy again. Only a stop, length, or
 *  foreign toolUse turn completes: a result whose own turn failed or was
 *  aborted stays deliverable, and a bridge toolUse turn is the same agy
 *  turn still working through its chain. Only an id's latest result
 *  counts: a newer result for a reused id is never retired by its older,
 *  answered namesake. */
function historicalToolResultIds(
	messages: readonly Message[],
	isBridgeAssistant: (m: Message) => boolean,
): Set<string> {
	const out = new Set<string>();
	const decided = new Set<string>();
	let completedAfter = false;
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i];
		if (m.role === "assistant") {
			const stop = (m as { stopReason?: string }).stopReason;
			if (stop === "stop" || stop === "length" || (stop === "toolUse" && !isBridgeAssistant(m))) completedAfter = true;
		} else if (m.role === "toolResult") {
			const id = m.toolCallId;
			if (typeof id !== "string" || decided.has(id)) continue;
			decided.add(id);
			if (completedAfter) out.add(id);
		}
	}
	return out;
}


/** Bounds the close of a superseded or unconfirmed live turn (reviews R4,
 *  R6), like the #33 compaction preempt: a hung teardown must not stall
 *  the pass. */
const OWNER_CLOSE_TIMEOUT_MS = 5_000;
/** Close the driver's live turn when it is the given owner (bounded). The
 *  one way a pass stops an agy turn it will not drain any more: the turn's
 *  settle (onTurnEnd) then tombstones its other parks. */
async function closeOwnerTurn(driver: TurnDriver, owner: Promise<TurnOutcome>, cause: string): Promise<void> {
	if (driver.activeHandle?.outcome !== owner) return;
	let timer: ReturnType<typeof setTimeout> | undefined;
	await Promise.race([
		driver.close("recycle", cause).catch(() => {}),
		new Promise<void>((r) => {
			timer = setTimeout(r, OWNER_CLOSE_TIMEOUT_MS);
		}),
	]);
	if (timer) clearTimeout(timer);
}
/** The pass result when tool ownership is unclear (reviews R5, R6): a
 *  bridge call with no pending request for its dispatch, or a tool result
 *  whose owning turn did not confirm a clean completion. Constant text: no
 *  tool name or agy text is interpolated, so nothing model-controlled can
 *  add a pi-ai retry marker or an account-failover trigger. Tool names go
 *  to the log only. */
export const UNCONFIRMED_TOOL_STOP_MESSAGE =
	"Antigravity stopped: a pi tool request had no confirmed owner, so the bridge did not continue on its own. Any tool output is kept and goes to agy with your next message.";
/** A settled turn that completed cleanly: the only owner whose cut-off
 *  results the bridge redelivers without new user input. Unsettled,
 *  failed, aborted, unterminated, or dropped turns do not qualify. */
function confirmedCleanCompletion(o: TurnOutcome): boolean {
	return (
		o.status === "OK" &&
		!o.aborted &&

		o.promptTerminal !== false
	);
}

const NOT_SETTLED = Symbol("not-settled");
/** The outcome if it already settled, without waiting for a live turn. */
const settledOutcome = (outcome: Promise<TurnOutcome>): Promise<TurnOutcome | typeof NOT_SETTLED> =>
	Promise.race([outcome, Promise.resolve(NOT_SETTLED)]).catch(() => NOT_SETTLED);
const STREAM_OPEN = Symbol("stream-open");
/** What a settled handle still buffers after its park (review R4): both
 *  drivers close the stream at settle, so next() yields the buffer then
 *  null within microtasks. A stream still open after a macrotask is not
 *  classifiable (undefined). */
async function drainSettledHandle(h: TurnHandle): Promise<DriverActivity[] | undefined> {
	const out: DriverActivity[] = [];
	for (;;) {
		const a = await Promise.race([
			h.next(),
			new Promise<typeof STREAM_OPEN>((r) => setImmediate(() => r(STREAM_OPEN))),
		]);
		if (a === STREAM_OPEN) return undefined;
		if (a === null) return out;
		out.push(a);
	}
}
/** The activities after the last activity boundary (Dispatch.observe):
 *  the trailing text a settled notice is read from. Never a tool step. */
function noticeTail(rest: readonly DriverActivity[]): DriverActivity[] {
	let i = rest.length;
	while (i > 0 && (rest[i - 1].type === "text" || rest[i - 1].type === "usage")) i--;
	return rest.slice(i);
}
/** A settled handle that replays the given activities (noticeTail). */
const replaySettledHandle = (h: TurnHandle, rest: DriverActivity[]): TurnHandle => ({
	id: h.id,
	outcome: h.outcome,
	next: async () => rest.shift() ?? null,
	pushExternal: () => {},
});
const handoffGenerations = new WeakMap<Set<string>, Map<string, number>>();
const handoffRotatedFrom = new WeakMap<Set<string>, Map<string, { conversationId: string; gen: number }>>();
let handoffGenSeq = 0;

function recordTurnDispatchMeta(handle: TurnHandle, meta: TurnDispatchMeta): void {
	turnDispatchMeta.set(handle.outcome, {
		fence: { ...meta.fence },
		...(meta.conversationId !== undefined ? { conversationId: meta.conversationId } : {}),
		...(meta.redeliveryConversation !== undefined ? { redeliveryConversation: meta.redeliveryConversation } : {}),
		...(meta.expectedStoreConv !== undefined ? { expectedStoreConv: meta.expectedStoreConv } : {}),
	});
}

function getTurnDispatchMeta(handle: TurnHandle | undefined): TurnDispatchMeta | undefined {
	return handle ? turnDispatchMeta.get(handle.outcome) : undefined;
}

function fencesCompatible(a: SessionFence | undefined, b: SessionFence | undefined): boolean {
	if (!a || !b) return true;
	if (a.target !== null && b.target !== null && a.target !== b.target) return false;
	if (a.clearEpoch !== b.clearEpoch || a.clearId !== b.clearId) return false;
	return true;
}

/** Combine a turn's current fence with an originating fence (from a parked turn
 *  or stranded escalation). Preserves the originating turn's target, clearEpoch,
 *  and clearId so a continuation or redelivery never reinterprets a fence across
 *  a repointed store or a deleted-and-recreated snapshot at the same epoch. */
function mergeTurnFence(current: SessionFence, incoming: SessionFence | undefined): SessionFence {
	if (!incoming) return current;
	if (incoming.target !== null) {
		if (current.target === null || current.target !== incoming.target) {
			return { ...incoming };
		}
		if (incoming.clearEpoch !== current.clearEpoch || incoming.clearId !== current.clearId) {
			return { ...incoming };
		}
		return { ...current };
	}
	if (incoming.clearEpoch !== current.clearEpoch) {
		return { clearEpoch: incoming.clearEpoch, clearId: incoming.clearId, target: current.target };
	}
	if (incoming.clearId !== null && incoming.clearId !== current.clearId) {
		return { clearEpoch: incoming.clearEpoch, clearId: incoming.clearId, target: current.target };
	}
	return current;
}

function bumpHandoffGeneration(handoff: Set<string>, key: string): number {
	let map = handoffGenerations.get(handoff);
	if (!map) {
		map = new Map();
		handoffGenerations.set(handoff, map);
	}
	const next = ++handoffGenSeq;
	map.set(key, next);
	return next;
}

function getHandoffGeneration(handoff: Set<string>, key: string): number {
	return handoffGenerations.get(handoff)?.get(key) ?? 0;
}

function setHandoffRotatedFrom(handoff: Set<string>, key: string, conversationId: string, gen: number): void {
	let map = handoffRotatedFrom.get(handoff);
	if (!map) {
		map = new Map();
		handoffRotatedFrom.set(handoff, map);
	}
	map.set(key, { conversationId, gen });
}

function getHandoffRotatedFrom(handoff: Set<string>, key: string, expectedGen: number): string | undefined {
	const entry = handoffRotatedFrom.get(handoff)?.get(key);
	return entry && entry.gen === expectedGen ? entry.conversationId : undefined;
}

function consumeHandoffGeneration(
	handoff: Set<string> | undefined,
	key: string,
	expectedGen: number | undefined,
): void {
	if (!handoff || expectedGen === undefined || !handoff.has(key)) return;
	if (getHandoffGeneration(handoff, key) !== expectedGen) return;
	handoff.delete(key);
	handoffRotatedFrom.get(handoff)?.delete(key);
}

/** Rotate the bound agy conversation after pi compacts the session.
 *  Deleting the binding forces the next turn onto a fresh agy conversation so
 *  server-side context is freed alongside pi's transcript; recording the key
 *  in `pendingCompactionHandoff` guarantees a one-shot compaction handoff even
 *  when `config.digest` is disabled. Returns the rotated conversation id, or
 *  null when the session had no binding. */
export function rotateSessionOnCompaction(
	store: SessionStore,
	key: string,
	pendingCompactionHandoff?: Set<string>,
): string | null {
	const existing = store.get(key);
	if (!existing) return null;
	// Unpinned delete: compaction rotates whatever binding currently exists
	// (including a post-clearNow() queued set), while still fencing against
	// an unseen peer clear on persist().
	store.delete(key);
	if (pendingCompactionHandoff) {
		pendingCompactionHandoff.add(key);
		const gen = bumpHandoffGeneration(pendingCompactionHandoff, key);
		setHandoffRotatedFrom(pendingCompactionHandoff, key, existing.conversationId, gen);
	}
	return existing.conversationId;
}

/** Track which content block is currently open so we close-on-switch.
 *  At most one of textIdx / thinkingIdx is non-null at a time. */
export interface BlockState {
	partial: AssistantMessage;
	textIdx: number | null;
	thinkingIdx: number | null;
	started: boolean;
}

export interface NativeDisplayEvent {
	name: string;
	mcpServer?: string;
	status: "started" | "completed" | "failed";
	/** Bridge callId from the tool args (poll calls carry one); lets the
	 *  extension resolve the polled pi tool via the escalation registry. */
	callId?: string;
	path?: string;
	/** Search target of a search-class native call (grep pattern, web
	 *  query); read and command calls leave it undefined. */
	query?: string;
	command?: string;
	output?: string;
	diff?: string;
}

export interface HistoryDelivery {
	mode: "sync" | "digest";
	trimmed: boolean;
	takeover: boolean;
}

export interface StreamSimpleDeps {
	onHistoryDelivered?: (delivery: HistoryDelivery, key: string) => void;
	entries: AgyModelEntry[];
	store: SessionStore;
	driver: TurnDriver;
	roundTrips: ToolRoundTrips;
	/** Working directory of the owning pi session (extension `ctx.cwd`).
	 *  pi does not pass a cwd in stream options, and a resumed session's
	 *  runtime cwd can differ from `process.cwd()`; omitted in tests, which
	 *  fall back to the process cwd. */
	cwd?: () => string | undefined;
	/** Output-only ACP tool events; persisted as TUI entries, never sent to
	 *  Antigravity or dispatched through Pi's executable tools. */
	onNativeEvent?: (event: NativeDisplayEvent) => void;
	/** agy backgrounded native work this turn (see DriverDeps). */
	onNativeBackground?: (info: { conversationId: string; turnStartMs: number }) => void;
	/** Subagent roster; folded from every activity. */
	roster?: SubagentRoster;
	/** Why the approval gate this session requires is not staged, or
	 *  undefined when it is staged or not required. A set reason refuses
	 *  provider turns: an unstaged gate would let agy's native tools run
	 *  without the pi-side approval the config asked for. */
	gateUnavailable?: () => string | undefined;
	/** Session keys rotated on `session_compact` awaiting a one-shot
	 *  compaction handoff into a fresh agy conversation. */
	pendingCompactionHandoff?: Set<string>;
	/** Live pi-side tool visibility (extension wiring). Lets prompt text
	 *  adapt to the catalog the engine actually got; omitted in tests,
	 *  which reads as "the configured mode is authoritative". */
	hasActiveTool?: (name: string) => boolean;
	/** Live bridged-catalog membership: the same filter chain the engine
	 *  sees (mode, active set, session hides). Omitted in tests, which
	 *  fall back to hasActiveTool or "the configured mode is
	 *  authoritative". */
	catalogHasTool?: (name: string) => boolean;
	/** Per-provider handoff runtime: the mode each session key's last
	 *  dispatched turn used (continuations must settle under the same
	 *  contract as the parked turn) and consecutive warm-session rebuild
	 *  counts for the churn gate. Created by createStreamSimple. */
	handoffRuntime?: {
		mode: Map<string, "digest" | "sync">;
		rebuildStreak: Map<string, number>;
		dispatchFence?: Map<string, SessionFence>;
		redeliveryConversation?: Map<string, string>;
		expectedStoreConv?: Map<string, string | null>;
	};
	/** Daily file log sink (src/daily-log.ts). Records pre-dispatch turn
	 *  errors that never create a driver turn (and so never reach onTurnEnd). */
	log?: (event: string, data?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
}

// --- G9: no-patch pi-tool round-trips -----------------------------------------
//
// The MCP bridge's onToolCall parks the call here instead of executing it:
// the pending call is injected into the live driver turn as a bridge_call
// activity, the provider ends the pi assistant message with stopReason
// "toolUse" for the REAL pi tool, and pi's own loop executes it (native
// cards, permissions, hooks). The toolResult arrives in the NEXT stream
// call's context; resolve() then completes the parked MCP HTTP response and
// agy continues its still-running turn. No pi patch, no privileged API.

const BRIDGE_TIMEOUT_MS = 480_000;
/** Bounded memory of failed bridge parks (late-delivery tombstones). */
const MAX_PARK_TOMBSTONES = 64;

/** Tool results can carry text and native base64 image content. */
export interface BridgeContentBlock {
	type: string;
	text?: string;
	data?: string;
	mimeType?: string;
}

export interface BridgeCallResultShape {
	content: BridgeContentBlock[];
	isError: boolean;
}

/** Early-ack sentinel: onToolCall settles with this when the pi tool is still
 *  running after escalateAfterMs (~20s). agy's MCP client abandons a
 *  tools/call HTTP request at ~180s (observed; see ACP-PROTOCOL-REFERENCE), so
 *  slow calls must not hold the request. The bridge answers with
 *  formatEscalatedAck and the real result arrives via bridge_poll_result (or,
 *  if agy never polls, the late-delivery path). */
export interface BridgeEscalation {
	escalated: true;
	callId: string;
	name: string;
}

export const POLL_TOOL_NAME = "bridge_poll_result";

/** Default quiet period before a park escalates to a poll handle. Well under
 *  agy's ~180s request deadline; fast tools never see it. */
export const ESCALATE_AFTER_MS = 20_000;

/** Synchronous window for delegation-shaped tools. pi subagents commonly run
 *  30-120s (issue #6) and orchestrators expect a plain tool result; past this
 *  they escalate to the poll path. The ceiling stays under agy's ~180s
 *  tools/call abandonment, which would kill the request with no result and no
 *  poll handle. */
export const DELEGATION_ESCALATE_MS = 120_000;

/** Names that get the long synchronous window: pi's agent_spawn/agent_wait
 *  family, subagent_run-style tools, *delegate*, and the Claude Code-style
 *  exact name "Agent" (start-anchored stem so incidental agent_ substrings
 *  elsewhere in a name keep the fast ack). Human-gated tools
 *  (ask_user_question) deliberately stay on the fast ack: their poll path is
 *  load-bearing for permission flows. */
const DELEGATION_NAME_RE = /subagent|delegate|^agent(_|$)/i;

/** Per-call escalation threshold. Config can add extra long-running names
 *  (escalateLongTools). */
export function defaultEscalateAfterMs(name: string, extraLongNames: readonly string[] = []): number {
	return DELEGATION_NAME_RE.test(name) || extraLongNames.includes(name) ? DELEGATION_ESCALATE_MS : ESCALATE_AFTER_MS;
}
/** Escalated parks carry a longer TTL: human-gated tools (commit previews,
 *  permission dialogs) legitimately block for many minutes. */
export const ESCALATED_TIMEOUT_MS = 1_800_000;
/** Human-decision budget for one parked approval (docs/TODO.md 2.5). Same
 *  envelope as the G9 park; the staged hook timeout exceeds it with margin
 *  (approval-hook.stagedTimeoutSeconds). Exported: the extension needs the
 *  same number for hooks.json staging and the hook script deadline. */
export const APPROVAL_PARK_MS = BRIDGE_TIMEOUT_MS;

export interface PollView {
	state: "running" | "done" | "failed";
	name: string;
	text?: string;
	isError?: boolean;
	reason?: string;
	images?: Array<{ data: string; mimeType: string }>;
	/** A terminal result the model already received via a poll. Set only by
	 *  markDelivered (the real poll path); poll() stays pure so internal
	 *  peeks (escalatedNames) never mark. */
	delivered?: boolean;
	/** Still-running poll answers served to the model (the poll path only).
	 *  The handoff in formatPollAnswer arms at POLL_HANDOFF_AFTER. */
	pollAnswers?: number;
	/** The agy conversation this call belongs to. Stamped at turn end so an
	 *  unpolled result can be re-delivered to the right conversation
	 *  (first-turn parks never reach the provider's store.set). */
	conversationId?: string;
	/** The SessionStore fence (clear epoch + canonical target) at which the
	 *  originating backend turn was dispatched, so redelivery after a clear or
	 *  store repoint stays fenced to the originating turn. */
	fence?: SessionFence;
	/** True when `fence` came from the authoritative turn dispatch rather than
	 *  a fallback park-time snapshot. */
	fenceAuthoritative?: boolean;
	/** Stable identity of the backend turn that spawned this escalation, so
	 *  turn-end stamping and same-turn sweeps can bind it even after it settles. */
	ownerOutcome?: Promise<TurnOutcome>;
	/** Per-key conversation expectation of the originating turn (`null` when the
	 *  turn started unbound; string when bound), so a redelivery into an ended
	 *  conversation after a peer unbinds the key cannot rebind it. */
	expectedStoreConv?: string | null;
}

/** Escalated bridge calls. Bounded: past the cap, oldest settled entries
 *  evict first (a running call is never evicted while a newer one is). */
export class EscalationRegistry {
	#calls = new Map<string, PollView>();
	#waiters = new Map<string, Set<() => void>>();
	#trim(): void {
		// Soft cap: only settled entries evict. Evicting a RUNNING call would
		// strand its result (settle becomes a no-op, poll reports unknown), so
		// saturating the cap with in-flight calls grows the map instead.
		// Delivered entries evict first: an undelivered result still has a
		// recovery path (redelivery), a delivered one only serves late polls.
		while (this.#calls.size > MAX_PARK_TOMBSTONES) {
			const settled = [...this.#calls.entries()].filter(([, e]) => e.state !== "running");
			const victim = (settled.find(([, e]) => e.delivered) ?? settled[0])?.[0];
			if (victim === undefined) break;
			this.#calls.delete(victim);
		}
	}
	escalate(
		callId: string,
		name: string,
		fence?: SessionFence,
		authoritative = false,
		conversationId?: string,
		ownerOutcome?: Promise<TurnOutcome>,
		expectedStoreConv?: string | null,
	): void {
		this.#calls.set(callId, {
			name,
			state: "running",
			...(fence !== undefined ? { fence: { ...fence }, fenceAuthoritative: authoritative } : {}),
			...(conversationId !== undefined ? { conversationId } : {}),
			...(ownerOutcome !== undefined ? { ownerOutcome } : {}),
			...(expectedStoreConv !== undefined ? { expectedStoreConv } : {}),
		});
		this.#trim();
	}
	settleDone(callId: string, text: string, isError: boolean, images: Array<{ data: string; mimeType: string }> = []): void {
		const e = this.#calls.get(callId);
		if (!e) return;
		e.state = "done";
		e.text = text;
		e.isError = isError;
		e.delivered = false;
		if (images.length > 0) e.images = images;
		this.#trim();
		this.#fireWaiters(callId);
	}
	settleFailed(callId: string, reason: string): void {
		const e = this.#calls.get(callId);
		if (!e) return;
		e.state = "failed";
		e.reason = reason;
		this.#trim();
		this.#fireWaiters(callId);
	}

	#fireWaiters(callId: string): void {
		const waiters = this.#waiters.get(callId);
		if (!waiters) return;
		this.#waiters.delete(callId);
		for (const wake of waiters) wake();
	}

	/** Resolve when the call settles, the window elapses, or signal aborts.
	 *  Turn end and shutdown do not settle escalated entries (failAll spares
	 *  them), so the abort listener and the window are the wake-up paths for
	 *  abandoned polls. The caller re-reads through poll(), which stays the
	 *  single pure read path. */
	waitForSettle(callId: string, timeoutMs: number, signal?: AbortSignal): Promise<void> {
		const entry = this.#calls.get(callId);
		if (!entry || entry.state !== "running" || signal?.aborted) return Promise.resolve();
		return new Promise<void>((resolve) => {
			let done = false;
			const waiters = this.#waiters.get(callId) ?? new Set<() => void>();
			this.#waiters.set(callId, waiters);
			const finish = () => {
				if (done) return;
				done = true;
				clearTimeout(timer);
				waiters.delete(finish);
				if (waiters.size === 0 && this.#waiters.get(callId) === waiters) this.#waiters.delete(callId);
				if (signal) signal.removeEventListener("abort", finish);
				resolve();
			};
			waiters.add(finish);
			const timer = setTimeout(finish, timeoutMs);
			timer.unref?.();
			if (signal) signal.addEventListener("abort", finish, { once: true });
		});
	}
	poll(callId: string): PollView | undefined {
		const e = this.#calls.get(callId);
		if (!e) return undefined;
		const liveExpected = e.ownerOutcome ? turnDispatchMeta.get(e.ownerOutcome)?.expectedStoreConv : undefined;
		return {
			...e,
			...(liveExpected !== undefined ? { expectedStoreConv: liveExpected } : {}),
		};
	}

	/** Record that the model received this terminal result (the real poll
	 *  path calls this when the view is not running). Running entries and
	 *  unknown ids are a no-op. */
	markDelivered(callId: string): boolean {
		const e = this.#calls.get(callId);
		if (!e || e.state === "running") return false;
		e.delivered = true;
		return true;
	}

	/** Count a STILL RUNNING answer served to the model (the poll path only).
	 *  formatPollAnswer turns the count into a turn-end handoff at
	 *  POLL_HANDOFF_AFTER; the settled result then reaches the model through
	 *  the strand sweep instead of further polls. */
	noteStillRunningPoll(callId: string): void {
		const e = this.#calls.get(callId);
		if (!e || e.state !== "running") return;
		e.pollAnswers = (e.pollAnswers ?? 0) + 1;
	}

	/** Single-use claim of a done-but-undelivered result: returns the view
	 *  and marks it delivered in one step, so a later pass can never deliver
	 *  it twice. The entry stays pollable for a late model poll. Failed
	 *  escalations are excluded: their pending entry is gone, so the
	 *  tombstone path is their single delivery channel. */
	claimUndelivered(callId: string): (PollView & { callId: string }) | undefined {
		const e = this.#calls.get(callId);
		if (!e || e.state !== "done" || e.delivered) return undefined;
		e.delivered = true;
		return { ...e, callId };
	}

	/** Registry-wide sweep: claim every done-but-undelivered result. A
	 *  toolResult is consumed by its own pass (resolve deletes the pending
	 *  entry), so a strand that survives its first pass can only be found
	 *  here, not in a later pass's results. Failed escalations stay with the
	 *  tombstone path. Validate the whole batch before marking any entry. */
	claimAllUndelivered(
		predicate?: (view: PollView & { callId: string }) => boolean,
		validate?: (batch: readonly (PollView & { callId: string })[]) => boolean,
	): Array<PollView & { callId: string }> {
		const out: Array<PollView & { callId: string }> = [];
		for (const [callId, e] of this.#calls) {
			if (e.state !== "done" || e.delivered) continue;
			const liveExpected = e.ownerOutcome ? turnDispatchMeta.get(e.ownerOutcome)?.expectedStoreConv : undefined;
			const candidate = {
				...e,
				...(liveExpected !== undefined ? { expectedStoreConv: liveExpected } : {}),
				callId,
			};
			if (predicate && !predicate(candidate)) continue;
			out.push(candidate);
		}
		if (validate && !validate(out)) return [];
		for (const entry of out) this.markDelivered(entry.callId);
		return out;
	}

	/** Release a claim whose delivery failed to start (driver.run threw): the
	 *  result returns to the undelivered pool for the next recovery pass. */
	unclaim(callId: string): void {
		const e = this.#calls.get(callId);
		if (e && e.state === "done") e.delivered = false;
	}

	/** Stamp every running escalation with the ended turn's conversation id
	 *  (extensions fire this from onTurnEnd). First stamp wins: the ended
	 *  turn is the conversation the call was made in; a later turn-end (the
	 *  call can outlive several turns while a human answers) must not
	 *  re-route the delivery. Entries that escalate later stay unstamped. */
	stampConversation(conversationId: string, fence?: SessionFence): void {
		for (const e of this.#calls.values()) {
			if (e.state === "running") {
				e.conversationId ??= conversationId;
				if (fence !== undefined && !e.fenceAuthoritative) {
					e.fence ??= { ...fence };
				}
			}
		}
	}
	/** Stamp every escalation owned by a specific backend turn outcome — even if
	 *  the escalation already settled `"done"` before the turn ended — with the
	 *  confirmed backend conversation so a provisional or requested id never
	 *  sticks after session creation or load fallback. */
	stampTurnConversation(outcome: Promise<TurnOutcome>, conversationId: string, fence?: SessionFence): void {
		for (const e of this.#calls.values()) {
			if (e.ownerOutcome === outcome) {
				e.conversationId = conversationId;
				if (fence !== undefined && !e.fenceAuthoritative) {
					e.fence ??= { ...fence };
				}
			}
		}
	}
	stampEntryMeta(
		callId: string,
		meta: { fence?: SessionFence; conversationId?: string; expectedStoreConv?: string | null },
	): void {
		const e = this.#calls.get(callId);
		if (!e) return;
		if (meta.fence !== undefined && !e.fenceAuthoritative) {
			e.fence = { ...meta.fence };
			e.fenceAuthoritative = true;
		}
		if (meta.conversationId !== undefined) {
			e.conversationId = meta.conversationId;
		}
		if (meta.expectedStoreConv !== undefined) {
			e.expectedStoreConv = meta.expectedStoreConv;
		}
	}
}

export function formatEscalatedAck(e: BridgeEscalation): BridgeCallResultShape {
	return {
		content: [
			{
				type: "text",
				text: [
					`STILL RUNNING: the pi tool "${e.name}" has not finished yet.`,
					`Call ${POLL_TOOL_NAME} with callId "${e.callId}" to get the result. Call it again immediately after each answer: each poll now blocks up to 110 seconds and returns the moment the call settles. Do other work between polls only when that work is genuinely useful.`,
					"Keep polling until the call reports done or failed. If a poll answer tells you to stop polling and end your turn, obey it: the bridge delivers the result as your next message in this conversation. Ending the turn on your own initiative, without that instruction, strands the result.",
				].join("\n"),
			},
		],
		isError: false,
	};
}

/** Long-waiting bridge_poll_result (issue #29): a running call holds the
 *  request up to POLL_WAIT_MS for an instant settle, because every early
 *  STILL RUNNING costs agy a full LLM turn (quota + context). Settle wakes
 *  the waiter immediately, so the window only bounds still-running holds;
 *  110s stays under agy's ~180s request deadline with the 120s delegation
 *  hold as production precedent, and a poll killed by that deadline is
 *  harmless (abort skips the delivered mark). Turn end and shutdown do not
 *  settle escalated entries (failAll spares them), so the abort and the
 *  window are the wake-up paths for abandoned polls. An abort skips
 *  markDelivered: marking a result the client never received would strand
 *  it away from the redelivery paths. Accepted gap (unchanged): the mark
 *  fires when the poll ANSWERS, not when the HTTP response lands. */
export const POLL_WAIT_MS = 110_000;

/** Still-running poll answers served before the poll answer switches to the
 *  turn-end handoff. Every poll answer costs agy a full inference, so a
 *  30-minute human-gated park costs roughly this constant plus the ack
 *  instead of one call per minute; the settled result then reaches the
 *  model through the dead-turn strand sweep (claimAllUndelivered is
 *  registry-wide, so sibling parks ride the same handoff). */
export const POLL_HANDOFF_AFTER = 3;

export async function answerPoll(
	roundTrips: Pick<ToolRoundTrips, "poll" | "markDelivered" | "waitForSettle" | "noteStillRunningPoll">,
	callId: string,
	signal: AbortSignal,
	log?: (event: string, data?: unknown) => void,
): Promise<BridgeCallResultShape> {
	if (roundTrips.poll(callId)?.state === "running") {
		await roundTrips.waitForSettle(callId, POLL_WAIT_MS, signal);
	}
	const view = roundTrips.poll(callId);
	if (view && view.state === "running" && !signal.aborted) {
		if ((view.pollAnswers ?? 0) >= POLL_HANDOFF_AFTER) log?.("poll-handoff", { callId, name: view.name });
		roundTrips.noteStillRunningPoll(callId);
	}
	if (view && view.state !== "running" && !signal.aborted) roundTrips.markDelivered(callId);
	return formatPollAnswer(callId, view);
}

export function formatPollAnswer(callId: string, view: PollView | undefined): BridgeCallResultShape {
	if (!view) {
		return {
			content: [
				{
					type: "text",
					text: `Error: no escalated bridge call "${callId}". It either finished within the first seconds (its result is in your original tool result) or the callId is wrong.`,
				},
			],
			isError: true,
		};
	}
	if (view.state === "running") {
		const handoff = (view.pollAnswers ?? 0) >= POLL_HANDOFF_AFTER;
		return {
			content: [
				{
					type: "text",
					text: handoff
						? `STILL RUNNING: "${view.name}" (callId ${callId}) is taking long. Stop polling: end your turn now, and the bridge will deliver the result as your next message in this conversation. Do not call ${POLL_TOOL_NAME} again for this callId.`
						: `STILL RUNNING: "${view.name}" (callId ${callId}) has not finished. Call ${POLL_TOOL_NAME} again now: it blocks up to 110 seconds and returns the moment the call settles.`,
				},
			],
			isError: false,
		};
	}
	if (view.state === "failed") {
		return {
			content: [{ type: "text", text: `Error: bridge call "${view.name}" (callId ${callId}) failed: ${view.reason}` }],
			isError: true,
		};
	}
	return {
		content: [
			...(view.images ?? []).map((i) => ({ type: "image", data: i.data, mimeType: i.mimeType })),
			{ type: "text", text: view.text || "(no output)" },
		],
		isError: view.isError ?? false,
	};
}

interface PendingRoundTrip {
	/** "bridge": parked MCP HTTP call; resolve() completes it.
	 *  "approval": parked approval gate decision; resolve() maps the shadow
	 *  tool result to allow/deny and completes the /approval ticket. */
	kind: "bridge" | "approval";
	name: string;
	/** Approval entries only: the agy native tool this decision is for. */
	nativeName?: string;
	/** Approval entries only: park start, for the latency audit field. */
	started?: number;
	resolve?: (r: BridgeCallResultShape | BridgeEscalation) => void;
	reject?: (e: Error) => void;
	timer?: NodeJS.Timeout;
	/** Set when the early-ack fired: the HTTP request was answered with a poll
	 *  handle, so the settling value must go to the registry, not the socket. */
	escalated?: boolean;
	escalateTimer?: NodeJS.Timeout;
	onAbort?: () => void;
	signal?: AbortSignal;
	handle?: TurnHandle;
	/** Stable turn identity shared across wrapper TurnHandles returned by
	 *  driver.run(), activeHandle, and reentry(). */
	outcome?: Promise<TurnOutcome>;
	/** Authoritative dispatch fence recorded for the turn that owns this park. */
	fence?: SessionFence;
	/** Fallback fence captured at park time only for standalone callers that do
	 *  not dispatch through provider.ts. Never overrides an authoritative fence. */
	fallbackFence?: SessionFence;
	/** Conversation ID known for the turn that owns this park, if any. */
	conversationId?: string;
	/** Known pre-compaction / foreign redelivery destination carried across parks. */
	redeliveryConversation?: string;
	/** Per-key conversation expectation captured by the originating turn. */
	expectedStoreConv?: string | null;
}

interface DeadParkEntry {
	name: string;
	reason: string;
	fence?: SessionFence;
	conversationId?: string;
	redeliveryConversation?: string;
	ownerOutcome?: Promise<TurnOutcome>;
}

interface StoredDeadParkEntry extends DeadParkEntry {
	claimed?: boolean;
}


export class ToolRoundTrips {
	#pending = new Map<string, PendingRoundTrip>();
	/** Failed bridge parks: the pi tool keeps running and its toolResult will
	 *  arrive with the park already gone. Bounded; consumed by the
	 *  late-delivery path (see buildLateResultPrompt). */
	#dead = new Map<string, StoredDeadParkEntry>();
	/** Resolved bridge/approval parks: keeps originating conversation & fence so
	 *  earlier non-escalated tool results from conversation A can still be
	 *  excluded from outbound digests/sync if a peer unbinds or rebinds A. */
	#resolvedOrigins = new Map<string, ResolvedParkOrigin>();
	#escalations = new EscalationRegistry();
	#watchedOutcomes = new WeakSet<Promise<TurnOutcome>>();
	#escalateAfterMs: number | ((name: string) => number);
	#driver: TurnDriver;
	#getFence?: () => SessionFence;
	#log: (s: string, d?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
	/** Approval park controls (mcp-server handle). Assigned by the extension
	 *  only after at least one shadow tool is registered, so an approval
	 *  toolUse can never dispatch to the REAL builtin and execute locally. */
	#approvalPark?: ApprovalParkApi;

	constructor(
		driver: TurnDriver,
		log?: (s: string, d?: unknown, level?: "debug" | "info" | "warn" | "error") => void,
		opts: {
			escalateAfterMs?: number | ((name: string) => number);
			getFence?: () => SessionFence;
			getClearEpoch?: () => number;
		} = {},
	) {
		this.#driver = driver;
		this.#log = log ?? (() => {});
		this.#escalateAfterMs = opts.escalateAfterMs ?? defaultEscalateAfterMs;
		this.#getFence =
			opts.getFence ??
			(opts.getClearEpoch ? () => ({ clearEpoch: opts.getClearEpoch!(), clearId: null, target: null }) : undefined);
	}

	get pendingIds(): string[] {
		return [...this.#pending.keys()];
	}

	/** The owning turn of a pending bridge or approval park (review R6). */
	pendingOwner(callId: string): { name: string; owner?: Promise<TurnOutcome> } | undefined {
		const e = this.#pending.get(callId);
		if (!e) return undefined;
		return { name: e.name, ...(e.outcome ? { owner: e.outcome } : {}) };
	}

	// Identity is the outcome promise, never a reusable MCP call id. Record
	// proof at settle so selection, validation and claim need no await.
	#deliverable = new WeakSet<Promise<TurnOutcome>>();
	/** A compaction preempt intentionally closes the turn to deliver later. */
	noteBridgeClose(outcome: Promise<TurnOutcome>): void {
		this.#deliverable.add(outcome);
	}
	canDeliverAutomatically(outcome: Promise<TurnOutcome> | undefined): boolean {
		return outcome !== undefined && this.#deliverable.has(outcome);
	}

	/** True when a bridge or approval request is still pending for callId
	 *  and belongs to the dispatch whose outcome is given (review R6): the
	 *  precondition for handing pi an executable call. */
	pendingFor(callId: string, outcome: Promise<TurnOutcome> | undefined): boolean {
		const e = this.#pending.get(callId);
		if (!e) return false;
		return outcome === undefined || e.outcome === undefined || e.outcome === outcome;
	}

	/** Return the originating backend turn fence recorded for a pending
	 *  round-trip, if known. */
	pendingFence(toolCallId: string): SessionFence | undefined {
		const entry = this.#pending.get(toolCallId);
		if (!entry) return undefined;
		if (entry.fence) return entry.fence;
		const live = entry.outcome ? turnDispatchMeta.get(entry.outcome)?.fence : getTurnDispatchMeta(entry.handle)?.fence;
		return live ?? entry.fallbackFence;
	}

	/** Return the originating conversation & fence recorded when a parked tool
	 *  call resolved or failed (including fast and approval
	 *  parks). Falls back to the store-target-scoped mirror across extension
	 *  reloads on the same sessions.json. */
	resolvedOrigin(toolCallId: string, storeTarget?: string | null): ResolvedParkOrigin | undefined {
		const origin =
			this.#resolvedOrigins.get(toolCallId) ??
			(storeTarget ? resolvedOriginsByTarget.get(`${storeTarget}\0${toolCallId}`) : undefined);
		if (!origin) return undefined;
		return {
			...(origin.conversationId !== undefined ? { conversationId: origin.conversationId } : {}),
			...(origin.redeliveryConversation !== undefined ? { redeliveryConversation: origin.redeliveryConversation } : {}),
			...(origin.fence ? { fence: { ...origin.fence } } : {}),
			...(origin.ownerOutcomeId !== undefined ? { ownerOutcomeId: origin.ownerOutcomeId } : {}),
			...(origin.expectedStoreConv !== undefined ? { expectedStoreConv: origin.expectedStoreConv } : {}),
		};
	}

	/** Return the originating backend turn conversation recorded for a pending
	 *  round-trip, if known. */
	pendingConversationId(toolCallId: string): string | undefined {
		const entry = this.#pending.get(toolCallId);
		if (!entry) return undefined;
		const live = entry.outcome
			? turnDispatchMeta.get(entry.outcome)?.conversationId
			: getTurnDispatchMeta(entry.handle)?.conversationId;
		return live ?? entry.conversationId;
	}

	/** Return the redelivery destination carried by a parked redelivery turn, if any. */
	pendingRedeliveryConversation(toolCallId: string): string | undefined {
		const entry = this.#pending.get(toolCallId);
		if (!entry) return undefined;
		if (entry.redeliveryConversation !== undefined) return entry.redeliveryConversation;
		return entry.outcome
			? turnDispatchMeta.get(entry.outcome)?.redeliveryConversation
			: getTurnDispatchMeta(entry.handle)?.redeliveryConversation;
	}

	/** Return the originating turn's per-key expected conversation id, if tracked. */
	pendingExpectedStoreConv(toolCallId: string): string | null | undefined {
		const entry = this.#pending.get(toolCallId);
		if (!entry) return undefined;
		const live = entry.outcome
			? turnDispatchMeta.get(entry.outcome)?.expectedStoreConv
			: getTurnDispatchMeta(entry.handle)?.expectedStoreConv;
		if (live !== undefined) return live;
		return entry.expectedStoreConv;
	}

	#watchTurnOutcome(outcome: Promise<TurnOutcome> | undefined): void {
		if (!outcome || this.#watchedOutcomes.has(outcome)) return;
		this.#watchedOutcomes.add(outcome);
		void outcome.then(
			(out) => {
				if (out && confirmedCleanCompletion(out)) this.#deliverable.add(outcome);
				if (out?.conversationId) {
					const meta = turnDispatchMeta.get(outcome);
					if (meta) meta.conversationId = out.conversationId;
					this.stampTurnConversation(outcome, out.conversationId, meta?.fence);
				}
			},
			() => {},
		);
	}

	/** Stamp pending, escalated (running or already settled), and tombstoned
	 *  entries owned by a specific backend turn outcome with the confirmed
	 *  backend conversation id. */
	stampTurnConversation(outcome: Promise<TurnOutcome>, conversationId: string, fence?: SessionFence): void {
		this.#escalations.stampTurnConversation(outcome, conversationId, fence);
		for (const entry of this.#pending.values()) {
			if (entry.outcome === outcome) {
				entry.conversationId = conversationId;
				if (fence !== undefined && !entry.fence) entry.fence = { ...fence };
			}
		}
		for (const dead of this.#dead.values()) {
			if (dead.ownerOutcome === outcome) {
				dead.conversationId = conversationId;
				if (fence !== undefined && !dead.fence) dead.fence = { ...fence };
			}
		}
		const targetOutcomeId = outcomeIdOf(outcome);
		for (const [callId, origin] of this.#resolvedOrigins) {
			if (origin.ownerOutcomeId === targetOutcomeId) {
				origin.conversationId = conversationId;
				if (fence !== undefined && !origin.fence) origin.fence = { ...fence };
				mirrorResolvedOrigin(callId, origin);
			}
		}
	}

	/** Backfill the originating dispatch fence and destination metadata for any
	 *  pending, escalated, or tombstoned calls that parked on the same underlying
	 *  turn before `run()` settled its TurnHandle. Matches by stable turn outcome
	 *  identity, not wrapper ref. */
	stampPendingTurn(handle: TurnHandle, meta: TurnDispatchMeta): void {
		this.#watchTurnOutcome(handle.outcome);
		for (const [callId, entry] of this.#pending) {
			if (entry.outcome !== handle.outcome) continue;
			if (!entry.fence) entry.fence = { ...meta.fence };
			if (meta.conversationId !== undefined) entry.conversationId = meta.conversationId;
			if (meta.redeliveryConversation !== undefined) {
				entry.redeliveryConversation ??= meta.redeliveryConversation;
			}
			if (meta.expectedStoreConv !== undefined) {
				entry.expectedStoreConv = meta.expectedStoreConv;
			}
			if (entry.escalated) {
				this.#escalations.stampEntryMeta(callId, {
					fence: meta.fence,
					conversationId: meta.conversationId,
					expectedStoreConv: meta.expectedStoreConv,
				});
			}
		}
		for (const dead of this.#dead.values()) {
			if (dead.ownerOutcome !== handle.outcome) continue;
			if (!dead.fence) dead.fence = { ...meta.fence };
			if (meta.conversationId !== undefined) dead.conversationId = meta.conversationId;
			if (meta.redeliveryConversation !== undefined) {
				dead.redeliveryConversation ??= meta.redeliveryConversation;
			}
		}
		const handleOutcomeId = outcomeIdOf(handle.outcome);
		for (const [callId, origin] of this.#resolvedOrigins) {
			if (origin.ownerOutcomeId !== handleOutcomeId) continue;
			if (!origin.fence) origin.fence = { ...meta.fence };
			if (meta.conversationId !== undefined) origin.conversationId = meta.conversationId;
			if (meta.redeliveryConversation !== undefined) {
				origin.redeliveryConversation ??= meta.redeliveryConversation;
			}
			if (meta.expectedStoreConv !== undefined && origin.expectedStoreConv === undefined) {
				origin.expectedStoreConv = meta.expectedStoreConv;
			}
			mirrorResolvedOrigin(callId, origin);
		}
	}

	/** Call ids whose park already failed and are unclaimed (tombstones). */
	get deadIds(): string[] {
		const ids: string[] = [];
		for (const [id, dead] of this.#dead) {
			if (!dead.claimed) ids.push(id);
		}
		return ids;
	}

	/** Take and clear an unclaimed tombstone for a failed park, if any. */
	consumeDead(toolCallId: string): { name: string; reason: string } | undefined {
		const dead = this.#dead.get(toolCallId);
		if (!dead || dead.claimed) return undefined;
		this.#dead.delete(toolCallId);
		return { name: dead.name, reason: dead.reason };
	}

	/** Inspect an unclaimed failed-park tombstone without claiming it. */
	peekDeadEntry(toolCallId: string): DeadParkEntry | undefined {
		const dead = this.#dead.get(toolCallId);
		if (!dead || dead.claimed) return undefined;
		const { claimed: _claimed, ...snapshot } = dead;
		return { ...snapshot, ...(snapshot.fence ? { fence: { ...snapshot.fence } } : {}) };
	}

	/** Claim a failed-park tombstone in place while delivery is in flight.
	 *  The entry stays in `#dead` so late `stampTurnConversation()` and
	 *  `stampPendingTurn()` updates keep its destination metadata current if
	 *  delivery fails before reaching the backend prompt and unclaims it. */
	claimDeadEntry(
		toolCallId: string,
		predicate?: (entry: DeadParkEntry) => boolean,
	): DeadParkEntry | undefined {
		const dead = this.#dead.get(toolCallId);
		if (!dead || dead.claimed) return undefined;
		if (predicate && !predicate(dead)) return undefined;
		dead.claimed = true;
		const { claimed: _claimed, ...snapshot } = dead;
		return { ...snapshot, ...(snapshot.fence ? { fence: { ...snapshot.fence } } : {}) };
	}

	/** Release a claimed tombstone whose prompt was never accepted.
	 *  Preserves any ownership/conversation stamps recorded while claimed. */
	unclaimDeadEntry(toolCallId: string): void {
		const dead = this.#dead.get(toolCallId);
		if (dead) dead.claimed = false;
	}

	/** Finalize consumption of a claimed tombstone once delivery reached the
	 *  backend prompt. */
	commitDeadEntry(toolCallId: string): void {
		const dead = this.#dead.get(toolCallId);
		if (dead?.claimed) this.#dead.delete(toolCallId);
	}

	/** Poll view for an escalated call (undefined when the id never escalated:
	 *  fast calls settle synchronously and need no handle). */
	poll(callId: string): PollView | undefined {
		return this.#escalations.poll(callId);
	}

	/** Mark a terminal escalated result as received by the model. Only the
	 *  real poll path (extensions) calls this; poll() stays pure. */
	markDelivered(callId: string): boolean {
		return this.#escalations.markDelivered(callId);
	}

	waitForSettle(callId: string, timeoutMs: number, signal?: AbortSignal): Promise<void> {
		return this.#escalations.waitForSettle(callId, timeoutMs, signal);
	}

	/** Single-use claim of a settled-but-undelivered escalated result (the
	 *  model ended its turn instead of polling). */
	claimUndelivered(callId: string): (PollView & { callId: string }) | undefined {
		return this.#escalations.claimUndelivered(callId);
	}

	/** Count a STILL RUNNING answer served to the model (the poll path only);
	 *  formatPollAnswer turns the count into a turn-end handoff at
	 *  POLL_HANDOFF_AFTER. */
	noteStillRunningPoll(callId: string): void {
		return this.#escalations.noteStillRunningPoll(callId);
	}

	/** Registry-wide sweep for done-but-undelivered results: a toolResult is
	 *  consumed by its own pass, so multi-pass strands are only findable
	 *  here. */
	claimAllUndelivered(
		predicate?: (view: PollView & { callId: string }) => boolean,
		validate?: (batch: readonly (PollView & { callId: string })[]) => boolean,
	): Array<PollView & { callId: string }> {
		return this.#escalations.claimAllUndelivered(predicate, validate);
	}

	/** Release a claim whose delivery failed to start. */
	unclaim(callId: string): void {
		this.#escalations.unclaim(callId);
	}

	/** Stamp running escalations with the ended turn's conversation id so an
	 *  unpolled result can be re-delivered to the right conversation. */
	stampConversation(conversationId: string, fence?: SessionFence): void {
		this.#escalations.stampConversation(conversationId, fence);
	}

	/** Wire the approval park (mcp-server handle.approvals). The extension
	 *  assigns this AFTER the shadow tools are registered; see onApproval. */
	set approvalPark(api: ApprovalParkApi | undefined) {
		this.#approvalPark = api;
	}

	/** Approval gate (docs/TODO.md 2.5): a PreToolUse hook parked a native agy
	 *  tool call. Interrupt the pi-side view of the still-running agy turn
	 *  with a toolUse for the SHADOW tool (same bridge_call mechanism as G9,
	 *  so the driver pauses its turn timers); pi's permission extensions
	 *  gate it, the shadow execute() consults the fallback policy, and the
	 *  arriving toolResult maps to the terminal decision (resolve()).
	 *  Every failure path denies fail-closed: an approval must never be
	 *  granted by accident. */
	onApproval(ticket: string, payload: ApprovalPayload): void {
		const deny = (reason: string): void => {
			this.#log("approval-denied-pre-park", { ticket, reason });
			this.#approvalPark?.resolve(ticket, { allow: false, reason });
		};
		if (!this.#approvalPark) return deny("shadow tools are not registered");
		const native = payload?.toolCall?.name;
		if (typeof native !== "string" || native.length === 0) return deny("approval payload has no tool name");
		const handle = this.#driver.activeHandle;
		if (!handle) return deny("no active antigravity turn");
		if (handle.noToolParks) return deny("helper turns cannot request Pi approval");
		const args = (payload.toolCall.args && typeof payload.toolCall.args === "object"
			? payload.toolCall.args
			: {}) as Record<string, unknown>;
		const mapped = mapNativeToShadow(native, args);
		if (!mapped) return deny(`tool ${native} did not map to a shadow call (ungated or unresolved target path)`);
		const dispatchMeta = getTurnDispatchMeta(handle);
		this.#watchTurnOutcome(handle.outcome);
		const entry: PendingRoundTrip = {
			kind: "approval",
			name: mapped.shadow,
			nativeName: native,
			started: Date.now(),
			handle,
			outcome: handle.outcome,
			fence: dispatchMeta ? { ...dispatchMeta.fence } : undefined,
			fallbackFence: dispatchMeta ? undefined : this.#getFence?.(),
			conversationId: dispatchMeta?.conversationId ?? this.#driver.snapshot?.().conversationId ?? undefined,
			redeliveryConversation: dispatchMeta?.redeliveryConversation,
			timer: setTimeout(() => {
				this.#failApproval(
					ticket,
					`approval gate timed out after ${Math.round(APPROVAL_PARK_MS / 1000)}s`,
					"timeout",
				);
			}, APPROVAL_PARK_MS),
		};
		this.#pending.set(ticket, entry);
		handle.pushExternal({
			type: "bridge_call",
			callId: ticket,
			name: mapped.shadow,
			args: {
				...mapped.input,
				[GATE_MARKER]: true,
				__agyTicket: ticket,
				__agyTool: native,
			},
		});
		this.#log("approval-parked", { ticket, native, shadow: mapped.shadow });
	}

	#recordOrigin(toolCallId: string, entry: PendingRoundTrip): void {
		const liveMeta = entry.outcome ? turnDispatchMeta.get(entry.outcome) : getTurnDispatchMeta(entry.handle);
		const resolvedConv = liveMeta?.conversationId ?? this.#liveSnapshotConversation(entry) ?? entry.conversationId;
		const resolvedRedelivery = entry.redeliveryConversation ?? liveMeta?.redeliveryConversation;
		const resolvedFence = entry.fence ?? liveMeta?.fence ?? entry.fallbackFence;
		const resolvedExpected = entry.expectedStoreConv ?? liveMeta?.expectedStoreConv;
		const origin: ResolvedParkOrigin = {
			...(resolvedConv !== undefined ? { conversationId: resolvedConv } : {}),
			...(resolvedRedelivery !== undefined ? { redeliveryConversation: resolvedRedelivery } : {}),
			...(resolvedFence ? { fence: { ...resolvedFence } } : {}),
			...(entry.outcome ? { ownerOutcomeId: outcomeIdOf(entry.outcome) } : {}),
			...(resolvedExpected !== undefined ? { expectedStoreConv: resolvedExpected } : {}),
		};
		this.#resolvedOrigins.set(toolCallId, origin);
		mirrorResolvedOrigin(toolCallId, origin);
	}

	/** Settle a parked approval with a deny. Used by the park timeout and
	 *  failAll; the ticket is answered (fail closed) and the pending entry
	 *  dropped, so the late shadow tool result logs as approval-late. */
	#failApproval(ticket: string, reason: string, cause: "timeout" | "shutdown"): void {
		const entry = this.#pending.get(ticket);
		if (entry) this.#recordOrigin(ticket, entry);
		this.#pending.delete(ticket);
		if (entry?.timer) clearTimeout(entry.timer);
		const resolved = this.#approvalPark?.resolve(ticket, { allow: false, reason }) ?? false;
		this.#log(
			resolved ? `approval-${cause}` : "approval-late",
			{ ticket, native: entry?.nativeName, shadow: entry?.name, reason },
			resolved && cause === "timeout" ? "warn" : "debug",
		);
		this.#driver.kickIdle();
	}

	/** Fail all pending calls (driver recycle/shutdown path). Escalated bridge
	 *  calls are skipped: their HTTP request was already answered with a poll
	 *  handle, and the agy turn ending does NOT make the still-running pi tool
	 *  a failure. They settle through resolve(), their own 30m timer, or an
	 *  abort signal on the pi tool call. */
	failAll(reason: string): void {
		for (const id of [...this.#pending.keys()]) {
			const entry = this.#pending.get(id);
			if (entry?.kind === "approval") {
				this.#failApproval(id, reason, "shutdown");
				continue;
			}
			if (entry?.kind === "bridge" && entry.escalated) continue;
			this.#fail(id, reason);
		}
	}

	/** Read the active driver's confirmed snapshot conversation only when the
	 *  driver is still executing this same underlying turn (matched by stable
	 *  outcome promise identity because activeHandle getters return fresh
	 *  wrappers on every read). */
	#liveSnapshotConversation(entry: Pick<PendingRoundTrip, "handle" | "outcome">): string | undefined {
		const active = this.#driver.activeHandle;
		if (!active) return undefined;
		const sameTurn =
			active === entry.handle ||
			(entry.outcome !== undefined && active.outcome === entry.outcome);
		return sameTurn ? (this.#driver.snapshot?.().conversationId ?? undefined) : undefined;
	}

	#fail(callId: string, reason: string): void {
		const entry = this.#pending.get(callId);
		if (!entry) return;
		this.#recordOrigin(callId, entry);

		this.#pending.delete(callId);
		clearTimeout(entry.timer);
		if (entry.escalateTimer) clearTimeout(entry.escalateTimer);
		if (entry.onAbort && entry.signal) entry.signal.removeEventListener("abort", entry.onAbort);
		const meta = entry.outcome ? turnDispatchMeta.get(entry.outcome) : getTurnDispatchMeta(entry.handle);
		const deadFence = entry.fence ?? meta?.fence ?? entry.fallbackFence;
		const liveSnapshotConv = this.#liveSnapshotConversation(entry);
		const deadConv = meta?.conversationId ?? liveSnapshotConv ?? entry.conversationId ?? undefined;
		const deadRedelivery = entry.redeliveryConversation ?? meta?.redeliveryConversation;
		this.#dead.set(callId, {
			name: entry.name,
			reason,
			...(deadFence !== undefined ? { fence: { ...deadFence } } : {}),
			...(deadConv !== undefined ? { conversationId: deadConv } : {}),
			...(deadRedelivery !== undefined ? { redeliveryConversation: deadRedelivery } : {}),
			...(entry.outcome !== undefined ? { ownerOutcome: entry.outcome } : {}),
		});
		while (this.#dead.size > MAX_PARK_TOMBSTONES) {
			let evicted = false;
			for (const [k, v] of this.#dead) {
				if (v.claimed) continue;
				this.#dead.delete(k);
				evicted = true;
				break;
			}
			if (!evicted) break;
		}
		if (entry.escalated) this.#escalations.settleFailed(callId, reason);
		entry.reject!(new Error(reason));
		this.#driver.kickIdle();
		this.#log("round-trip-fail", { callId, name: entry.name, reason });
	}

	/** Park the MCP call: inject into the live agy turn. Fast calls settle
	 *  with the real BridgeCallResultShape. Calls still running after
	 *  escalateAfterMs settle with a BridgeEscalation sentinel instead: the
	 *  bridge answers the HTTP request with a poll handle while pi keeps
	 *  executing, so agy's ~180s request deadline is never hit. The real
	 *  result reaches agy via bridge_poll_result, or via the late-delivery
	 *  path if agy never polls. Fail-closed: timeout/abort still reject. */
	onToolCall = (
		callId: string,
		name: string,
		args: Record<string, unknown>,
		signal: AbortSignal,
	): Promise<BridgeCallResultShape | BridgeEscalation> => {
		if (signal.aborted) return Promise.reject(new Error("tool request aborted before registration"));
		const handle = this.#driver.activeHandle;
		if (!handle) {
			return Promise.reject(
				new Error(
					"no active antigravity turn; the pi tool bridge only works while an antigravity model is streaming",
				),
			);
		}
		if (handle.noToolParks) return Promise.reject(new Error("helper turns cannot call Pi tools"));
		return new Promise<BridgeCallResultShape | BridgeEscalation>((resolve, reject) => {
			const timer = setTimeout(() => {
				this.#fail(callId, `pi tool round-trip timed out after ${BRIDGE_TIMEOUT_MS / 1000}s`);
			}, BRIDGE_TIMEOUT_MS);
			const onAbort = () => this.#fail(callId, "agy disconnected before the tool result arrived");
			signal.addEventListener("abort", onAbort, { once: true });
			const dispatchMeta = getTurnDispatchMeta(handle);
			this.#watchTurnOutcome(handle.outcome);
			const entry: PendingRoundTrip = {
				kind: "bridge",
				name,
				resolve,
				reject,
				timer,
				onAbort,
				signal,
				handle,
				outcome: handle.outcome,
				fence: dispatchMeta ? { ...dispatchMeta.fence } : undefined,
				fallbackFence: dispatchMeta ? undefined : this.#getFence?.(),
				conversationId: dispatchMeta?.conversationId ?? this.#driver.snapshot?.().conversationId ?? undefined,
				redeliveryConversation: dispatchMeta?.redeliveryConversation,
				...(dispatchMeta?.expectedStoreConv !== undefined ? { expectedStoreConv: dispatchMeta.expectedStoreConv } : {}),
			};
			const escalateAfterMs = typeof this.#escalateAfterMs === "function" ? this.#escalateAfterMs(name) : this.#escalateAfterMs;
			if (escalateAfterMs > 0) {
				entry.escalateTimer = setTimeout(() => {
					const e = this.#pending.get(callId);
					// Resolved (or failed) between arm and fire: nothing to escalate.
					if (!e || e.kind !== "bridge") return;
					e.escalated = true;
					// Human-gated calls (commit previews, permission dialogs) can
					// block far longer than the standard park TTL; re-arm generously.
					if (e.timer) {
						clearTimeout(e.timer);
						e.timer = setTimeout(() => {
							this.#fail(callId, `escalated bridge call timed out after ${ESCALATED_TIMEOUT_MS / 60_000} minutes`);
						}, ESCALATED_TIMEOUT_MS);
					}
					const liveMeta = e.outcome ? turnDispatchMeta.get(e.outcome) : getTurnDispatchMeta(e.handle);
					const authoritativeFence = e.fence ?? liveMeta?.fence;
					const liveSnapshotConv = this.#liveSnapshotConversation(e);
					const conv = liveMeta?.conversationId ?? liveSnapshotConv ?? e.conversationId ?? undefined;
					const expectedStoreConv = liveMeta?.expectedStoreConv !== undefined ? liveMeta.expectedStoreConv : e.expectedStoreConv;
					this.#escalations.escalate(
						callId,
						e.name,
						authoritativeFence ?? e.fallbackFence,
						Boolean(authoritativeFence),
						conv,
						e.outcome,
						expectedStoreConv,
					);
					resolve({ escalated: true, callId, name: e.name });
				}, escalateAfterMs);
			}
			this.#pending.set(callId, entry);
			// Strip the internal marker fields from model-supplied args (peer
			// review 2026-09-07): a real bridge call must never arrive at the
			// shadow's gate branch with a forged __agyGate/__agyTicket.
			handle.pushExternal({ type: "bridge_call", callId, name, args: stripMarkerFields(args) });
		});
	};

	/** Complete a bridge or approval park. Late images ride native ACP blocks. */
	resolve(
		toolCallId: string,
		text: string,
		isError: boolean,
		images: Array<{ data: string; mimeType: string }> = [],
	): boolean {
		const entry = this.#pending.get(toolCallId);
		if (!entry) return false;
		this.#recordOrigin(toolCallId, entry);
		this.#pending.delete(toolCallId);
		clearTimeout(entry.timer);
		if (entry.escalateTimer) clearTimeout(entry.escalateTimer);
		if (entry.onAbort && entry.signal) entry.signal.removeEventListener("abort", entry.onAbort);

		if (entry.kind === "approval") {
			clearTimeout(entry.timer);
			this.#pending.delete(toolCallId);
			// Decision mapping (docs/TODO.md 2.5): block/error -> deny with the
			// text (pi turns a tool_call block into an error tool result, so both
			// paths land here); synthetic success -> allow.
			const decision: ApprovalDecision = isError
				? { allow: false, reason: text || `blocked by approval gate (${entry.nativeName})` }
				: { allow: true };
			const delivered = this.#approvalPark?.resolve(toolCallId, decision) ?? false;
			// Audit trail (docs/TODO.md 2.7): decision, source, latency.
			this.#log(
				delivered ? "approval-decision" : "approval-late",
				{
					ticket: toolCallId,
					native: entry.nativeName,
					shadow: entry.name,
					decision: decision.allow ? "allow" : "deny",
					source: isError ? "extension-block" : "policy",
					reason: decision.allow ? undefined : decision.reason,
					latencyMs: Date.now() - (entry.started ?? 0),
				},
				delivered ? "info" : "debug",
			);
			this.#driver.kickIdle();
			return true;
		}
		// Escalated call: the HTTP response already carried the poll handle, so
		// the result lands in the registry for the next bridge_poll_result. The
		// original promise settled with the sentinel; re-resolving is a silent
		// no-op, so gate it to keep that explicit.
		if (entry.escalated) {
			this.#escalations.settleDone(toolCallId, text, isError, images);
		} else {
			entry.resolve!({
				content: [
					...images.map((i) => ({ type: "image", data: i.data, mimeType: i.mimeType })),
					{ type: "text", text },
				],
				isError,
			});
		}
		this.#driver.kickIdle();
		this.#log("round-trip-resolved", { callId: toolCallId, name: entry.name, isError });
		return true;
	}

	/** Review R4: forget a park (pending entry or unclaimed tombstone) whose
	 *  tool result a later completed assistant turn already took. The
	 *  transcript keeps that result as history, so no path may hand it to agy
	 *  again: an escalated entry settles done and delivered (a late agy poll
	 *  can still read it, the strand sweep never re-sends it), an approval
	 *  denies fail-closed, a still-open bridge request is answered with an
	 *  error, and no tombstone is left. An escalation a failed continuation
	 *  already resolved (review R5: its pending entry is gone, the result
	 *  waits undelivered in the registry) is marked delivered too, so the
	 *  strand sweep never sends it. Returns whether anything was retired. */
	retire(toolCallId: string, text: string, isError: boolean): boolean {
		const dead = this.#dead.get(toolCallId);
		const droppedDead = dead !== undefined && !dead.claimed && this.#dead.delete(toolCallId);
		const entry = this.#pending.get(toolCallId);
		if (!entry) {
			const strand = this.#escalations.poll(toolCallId);
			const droppedStrand = strand?.state === "done" && !strand.delivered && this.#escalations.markDelivered(toolCallId);
			return droppedDead || droppedStrand;
		}
		if (entry.kind === "approval") {
			this.#failApproval(toolCallId, "the approval was answered in a later turn", "shutdown");
			return true;
		}
		this.#recordOrigin(toolCallId, entry);
		this.#pending.delete(toolCallId);
		clearTimeout(entry.timer);
		if (entry.escalateTimer) clearTimeout(entry.escalateTimer);
		if (entry.onAbort && entry.signal) entry.signal.removeEventListener("abort", entry.onAbort);
		if (entry.kind === "bridge") {
			if (entry.escalated) {
				this.#escalations.settleDone(toolCallId, text, isError);
				this.#escalations.markDelivered(toolCallId);
			} else {
				entry.reject!(new Error("the tool result was taken by a later turn"));
			}
		}
		this.#driver.kickIdle();
		this.#log("round-trip-retired", { callId: toolCallId, name: entry.name });
		return true;
	}
}

/** Image blocks of a tool result (pi's read on an image file, screenshots).
 *  Size relies on pi’s inline-image resize cap. */
function extractResultImages(content: unknown): Array<{ data: string; mimeType: string }> {
	if (!Array.isArray(content)) return [];
	return content
		.filter(
			(b): b is { type: "image"; data: string; mimeType: string } =>
				typeof b === "object" && b !== null && (b as { type?: string }).type === "image",
		)
		.map((b) => ({ data: b.data, mimeType: b.mimeType }))
		.filter((i) => typeof i.mimeType === "string" && typeof i.data === "string" && i.data.length > 0);
}

/** Extract toolResult messages whose toolCallId is still parked, as text plus
 *  any image blocks (forwarded as MCP image content). */
export function collectToolResults(
	messages: Message[],
	pendingIds: readonly string[],
): Array<{ toolCallId: string; text: string; isError: boolean; images: Array<{ data: string; mimeType: string }> }> {
	if (pendingIds.length === 0) return [];
	const pending = new Set(pendingIds);
	const out: Array<{ toolCallId: string; text: string; isError: boolean; images: Array<{ data: string; mimeType: string }> }> = [];
	for (const m of messages) {
		if (m.role !== "toolResult") continue;
		const id = (m as { toolCallId?: string }).toolCallId;
		if (!id || !pending.has(id)) continue;
		out.push({
			toolCallId: id,
			text: blocksToText(m.content).trim(),
			isError: m.isError === true,
			images: extractResultImages(m.content),
		});
	}
	return out;
}

export interface LateToolResult {
	/** Escalated results only: the registry callId, so a failed delivery can
	 *  unclaim it. Tombstone-borne results have none (already consumed). */
	callId?: string;
	name: string;
	reason: string;
	text: string;
	isError: boolean;
	/** Image blocks of the stranded result (read on an image file). The
	 *  redelivery prompt is text-only, so they ride driver.run images. */
	images?: Array<{ data: string; mimeType: string }>;
}


/** errorMessage for a driver.run() that threw. Auth failures become the
 *  fixed fail-fast login hint (upstream 1.20.0), and an explicit ACP
 *  AcpAuthError keeps its `ACP authentication required` opening
 *  (authFailureMessage); any other cause keeps its raw text. */
function startFailureMessage(error: unknown): string {
	if (error instanceof OutboundFrameBudgetError) return error.message;
	const msg = error instanceof Error ? error.message : String(error);
	return authFailureMessage(msg) ?? `agy failed to start: ${msg}`;
}

/** Frame late tool results so agy treats them as the results its bridge calls
 *  never received: a park whose round-trip died while the pi tool ran, or an
 *  escalated result the model never polled. The reason carries the framing. */
export function buildLateResultPrompt(late: LateToolResult[], userPrompt?: string): string {
	const blocks = late.map((r) =>
		[
			`pi tool "${r.name}": ${r.reason}.`,
			r.isError ? "The tool reported an error:" : "Result:",
			r.text.trim() || "(no output)",
		].join("\n"),
	);
	const header = "Late tool delivery: treat the following as the results of your earlier tool calls.";
	const body = [header, ...blocks].join("\n\n");
	return userPrompt ? `${body}\n\n${userPrompt}` : body;
}

// --- ACP provider turns ---

export interface DriverDeps {
	onHistoryDelivered?: StreamSimpleDeps["onHistoryDelivered"];
	driver: TurnDriver;
	roundTrips: ToolRoundTrips;
	onNativeEvent?: (event: NativeDisplayEvent) => void;
	/** agy backgrounded native work this turn (WaitMsBeforeAsync arg seen).
	 *  Fired once at the settled OK end of the turn so the extension can arm
	 *  its task watcher (src/background-watch.ts); never on abort or error. */
	onNativeBackground?: (info: { conversationId: string; turnStartMs: number }) => void;
	/** Subagent roster fold target (best-effort telemetry). */
	roster?: SubagentRoster;
	/** Session keys rotated on `session_compact` awaiting a one-shot
	 *  compaction handoff into a fresh agy conversation. */
	pendingCompactionHandoff?: Set<string>;

	/** Owning pi session's working directory (see StreamSimpleDeps). */
	cwd?: string;
	/** Live pi-side tool visibility (see StreamSimpleDeps). */
	hasActiveTool?: (name: string) => boolean;
	/** Live bridged-catalog membership (see StreamSimpleDeps). Prompt notes
	 *  must match the catalog the engine actually got. */
	catalogHasTool?: (name: string) => boolean;
	/** Per-provider handoff runtime (see StreamSimpleDeps). */
	handoffRuntime?: {
		mode: Map<string, "digest" | "sync">;
		rebuildStreak: Map<string, number>;
		dispatchFence?: Map<string, SessionFence>;
		redeliveryConversation?: Map<string, string>;
		expectedStoreConv?: Map<string, string | null>;
	};
	/** Daily file log sink for pre-dispatch errors (see StreamSimpleDeps). */
	log?: (event: string, data?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
}

/** Map one DriverActivity onto the open pi stream. Returns "parked" when the
 *  activity ended the pi call with a toolUse round-trip. */
export interface ActivityFeatures {
	roundTrips?: ToolRoundTrips;
	turnHandle?: TurnHandle;
	onNativeEvent?: (event: NativeDisplayEvent) => void;
	/** Set by runTurnDriver: latches the background arg shape for the arm
	 *  decision at turn end. */
	onBackgroundArg?: (args: Record<string, unknown>) => void;
	roster?: SubagentRoster;
	log?: (event: string, data?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
}


/** Emit a complete toolCall block and end the pi call with toolUse.
 *  pi 0.86 restricts ToolCall.arguments to JSON-compatible values. */
function emitToolUse(
	stream: AssistantMessageEventStream,
	blocks: BlockState,
	id: string,
	name: string,
	args: Record<string, JsonValue>,
): void {
	const partial = blocks.partial;
	closeThinking(stream, blocks);
	closeText(stream, blocks);
	const toolCall = { type: "toolCall" as const, id, name, arguments: args };
	partial.content.push(toolCall);
	const contentIndex = partial.content.length - 1;
	stream.push({ type: "toolcall_start", contentIndex, partial });
	stream.push({ type: "toolcall_end", contentIndex, toolCall, partial });
	partial.stopReason = "toolUse";
	stream.push({ type: "done", reason: "toolUse", message: partial });
	stream.end();
}

/** ACP tool names that carry a file-path arg and land the file on disk.
 *  Shared with the compaction fileOps classification (native-fileops.ts),
 *  so the diff gate and the <modified-files> list agree on what an edit is. */
const ACP_EDIT_TOOLS = ACP_MUTATING_TOOLS;


export function consumeActivity(
	stream: AssistantMessageEventStream,
	blocks: BlockState,
	activity: DriverActivity,
	diffCtx: TurnDiffContext,
	cwd: string,
	feats: ActivityFeatures,
): "parked" | "continue" | "unowned" {
	const partial = blocks.partial;
	// Subagent roster folds BEFORE any rendering branch: pure in-memory
	// telemetry over the same activities the driver emits, and it must see
	// spawn/message/manage steps regardless of how they render.
	feats.roster?.fold(activity);
	switch (activity.type) {
		case "text":
			appendText(stream, blocks, activity.delta);
			return "continue";
		case "thought":

			if (typeof activity.delta === "string" && activity.delta.length > 0) {
				appendThinking(stream, blocks, activity.delta);
			}
			return "continue";
		case "usage":
			toPiUsage(activity.usage, partial.usage);
			return "continue";
		case "tool_start":
			// Transient status while Antigravity executes; no Pi tool call or
			// model-facing result is produced. Persist a card only on completion.
			if (feats.onNativeEvent) {
				try {
					feats.onNativeEvent({ name: activity.name, mcpServer: activity.mcpServer, status: "started", callId: callIdArg(activity.args) });
				} catch { /* UI failure must not fail the generation. */ }
			}
			if (looksBackgroundNativeCall(activity.args)) feats.onBackgroundArg?.(activity.args);
			return "continue";
/** Bridge callId arg of an MCP tool call (bridge_poll_result requires it). */
function callIdArg(args: Record<string, unknown>): string | undefined {
	const v = args.callId;
	return typeof v === "string" && v.length > 0 ? v : undefined;
}

/** File-path argument of an ACP tool call (observed: `file_path` on edits,
 *  `AbsolutePath` on view_file). Returns undefined when no path-like arg
 *  exists. */
function acpFileArg(args: Record<string, unknown>): string | undefined {
	for (const [k, v] of Object.entries(args)) {
		if (typeof v === "string" && v.trim() && /file|path/i.test(k)) return v;
	}
	return undefined;
}

/** Search-target argument of an ACP search call (observed: grep_search's
 *  `pattern`, search-family `query`). Returns undefined for other calls. */
function acpQueryArg(args: Record<string, unknown>): string | undefined {
	for (const [k, v] of Object.entries(args)) {
		if (typeof v === "string" && v.trim() && /query|pattern/i.test(k)) return v;
	}
	return undefined;
}

		case "tool_done": {
			const d = activity.diff;
			const editFile = ACP_EDIT_TOOLS.has(activity.name) ? acpFileArg(activity.args) : undefined;
			const file = d?.path ?? (editFile ? (path.isAbsolute(editFile) ? editFile : path.resolve(cwd, editFile)) : undefined);
			let diffText = d ? formatInlineDiff(d.oldText ?? "", d.newText) : undefined;
			if (!d && file) {
				let disk = "";
				try {
					disk = fs.readFileSync(file, "utf8");
				} catch {
					/* deleted or unreadable: diffEdit degrades to a summary */
				}
				diffText = diffCtx.diffEdit(file, disk).text;
			}
			const command = ["CommandLine", "command_line", "command"].map((k) => activity.args[k]).find((v): v is string => typeof v === "string" && v.length > 0);
			// Read/search calls carry no diff; capture their target so the
			// entry keeps the path/query and the compaction fileOps (#32)
			// can list what agy read. Allowlist beats arg shape: a rename
			// degrades to no capture, while shape-matching would list
			// directories and command working dirs as read files.
			const query = !d && !editFile && !command ? acpQueryArg(activity.args) : undefined;
			const readArg = !d && !editFile && !command && !query && ACP_READ_TOOLS.has(activity.name) ? acpFileArg(activity.args) : undefined;
			const readPath = readArg ? (path.isAbsolute(readArg) ? readArg : path.resolve(cwd, readArg)) : undefined;
			let displayed = false;
			try {
				if (feats.onNativeEvent) {
					feats.onNativeEvent({ name: activity.name, mcpServer: activity.mcpServer, status: "completed", path: file ?? readPath, query, command, output: activity.output, diff: diffText, callId: callIdArg(activity.args) });
					displayed = true;
				}
			} catch { /* A stale renderer must never fail the model turn. */ }
			if (displayed) return "continue";
			if (file) {
				appendThinking(stream, blocks, `[agy edit: ${path.basename(file)}]\n`);
				if (diffText) appendThinking(stream, blocks, `${diffText}\n`);
			} else {
				appendThinking(stream, blocks, `[agy tool: ${activity.name}]\n`);
			}
			return "continue";
		}
		case "tool_error":
			if (feats.onNativeEvent) {
				try {
					feats.onNativeEvent({ name: activity.name, mcpServer: activity.mcpServer, status: "failed", output: activity.message });
					return "continue";
				} catch { /* Fall back to a thinking label. */ }
			}
			appendThinking(stream, blocks, `[agy tool: ${activity.name} failed: ${activity.message}]\n`);
			return "continue";
		case "bridge_call": {
			// Park the pi call: real tool name + args, toolUse stopReason. pi
			// executes; the toolResult returns on the next stream call.
			// Driver args are JSON-decoded off the agy wire, so the JsonValue
			// cast is sound. Only a request still pending for this dispatch is
			// emitted (review R6): pi runs every emitted call, and a request
			// agy disconnected or timed out before pi drained it has no owner.
			if (feats.roundTrips && !feats.roundTrips.pendingFor(activity.callId, feats.turnHandle?.outcome)) {
				feats.log?.("bridge-call-unowned", { callId: activity.callId, tool: activity.name }, "error");
				return "unowned";
			}
			emitToolUse(stream, blocks, activity.callId, activity.name, activity.args as Record<string, JsonValue>);
			return "parked";
		}
	}
}


async function runTurnDriver(
	stream: AssistantMessageEventStream,
	model: Model<Api>,
	context: TranscriptContext,
	options: SimpleStreamOptions | undefined,
	entries: AgyModelEntry[],
	store: SessionStore,
	deps: DriverDeps,
): Promise<void> {
	// Sync checks its assembled input (including load-failure rebuilds) in
	// inputFor. Digest dispatches must also fit their fresh-session variant:
	// the driver can select it after a failed session/load.
	const dispatch = (request: DriverTurnRequest) => {
		checkPromptFrame(request);
		if (request.fallback) checkPromptFrame({ ...request.fallback, images: request.images });
		return deps.driver.run(request);
	};
	const partial = newAssistant(model);
	const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };
	// Failure precedence (review R2): a pass can run up to three dispatches
	// (the original turn, a late run into its conversation, a detached steer
	// run to a rebound destination). A failure after a possibly effectful
	// tool (SettledNotice.afterEffectfulTool) in any of them is the pass's
	// result unless the user aborted: a later reply or retryable failure must
	// not hide it, or pi's retry or a failover would repeat the work. A pass
	// that ends parked carries it on the parked handle to the continuation
	// (TurnDelivery). Every terminal event of the pass goes through end().
	let passFailure: string | undefined;
	// Set once the pass's steers are collected (see holdUnhandledSteers).
	let holdUnhandled: (() => void) | undefined;
	const end = (reason: "stop" | "error" | "aborted", message?: string): void => {
		if (reason !== "aborted") holdUnhandled?.();
		if (passFailure !== undefined && reason !== "aborted") {
			if (reason !== "error" || message !== passFailure) {
				deps.log?.("turn-result-superseded", { reason, message: message ?? null }, "warn");
			}
			finalize(stream, blocks, "error", passFailure);
			return;
		}
		finalize(stream, blocks, reason, message);
	};

	const cwd = (options as { cwd?: string } | undefined)?.cwd ?? deps.cwd ?? process.cwd();
	const key = sessionKey(options, cwd, "acp");
	// Summary routing and explicit replay callers disable continuation.
	// Cache retention alone says nothing about conversation ownership.
	const ephemeral = options?.disableContinuation === true;
	const owner = ephemeral ? new TurnDelivery() : TurnDelivery.session(store, key);
	let existing: AgySession | null = null;
	let turnFence: SessionFence = { clearEpoch: 0, clearId: null, target: null };
	if (!ephemeral) {
		const lookup = store.getChecked(key);
		if (!lookup.ok) {
			const msg = lookup.error.message || String(lookup.error);
			deps.log?.("turn-error", { reason: "session-store-read-failed", error: msg }, "error");
			end("error", `session store unavailable: ${msg}`);
			return;
		}
		existing = lookup.session;
		turnFence = lookup.fence;
	}
	const observedFence: SessionFence = { ...turnFence };
	let expectedStoreConv: string | null = existing?.conversationId ?? null;
	const recordExpectedStoreConv = (conv: string | null, activeHandle?: TurnHandle): void => {
		expectedStoreConv = conv;
		if (activeHandle) {
			const meta = turnDispatchMeta.get(activeHandle.outcome);
			if (meta) meta.expectedStoreConv = conv;
		}
		deps.handoffRuntime?.expectedStoreConv?.set(key, conv);
	};
	const existingMatchesTurnFence = (): boolean =>
		turnFence.target === observedFence.target &&
		turnFence.clearEpoch === observedFence.clearEpoch &&
		turnFence.clearId === observedFence.clearId;
	const turnWriteOpts = (onSettled?: (committed: boolean) => void): SessionWriteOptions => ({
		clearEpoch: turnFence.clearEpoch,
		clearId: turnFence.clearId,
		target: turnFence.target,
		expectedConversationId: expectedStoreConv,
		...(onSettled ? { onSettled } : {}),
	});
	const handoffArmedAtStart = !ephemeral && Boolean(deps.pendingCompactionHandoff?.has(key));
	const compactionHandoff = handoffArmedAtStart && !existing?.conversationId;
	const rotationGenAtStart = deps.pendingCompactionHandoff
		? getHandoffGeneration(deps.pendingCompactionHandoff, key)
		: 0;
	const handoffGenAtStart = handoffArmedAtStart ? rotationGenAtStart : undefined;
	const rotatedFromConv =
		compactionHandoff && deps.pendingCompactionHandoff && handoffGenAtStart !== undefined
			? getHandoffRotatedFrom(deps.pendingCompactionHandoff, key, handoffGenAtStart)
			: undefined;
	const messageCount = context.messages.length;
	const tail = context.messages.at(-1);
	const restartFrom = owner.restartFrom(
		context.messages,
		tail?.role === "user" && !isBacklogUserShape(blocksToText(tail.content)),
	);
	if (restartFrom === undefined) {
		end("error", UNCERTAIN_PROMPT_STOP);
		return;
	}
	const config = loadConfig();
	// Settle bookkeeping shared by both store.set paths: the boundary
	// fingerprint validates next turn's delta window, and the compaction
	// index suppresses summary re-injection once this turn delivered it.
	const settleBoundary = boundaryFingerprint(context.messages[messageCount - 1]);
	// Summary id carried forward from the record; the gate below overwrites it
	// only when a digest actually ships, so skipped turns never lose it.
	let settleSummaryId = existing?.digestSummaryId;
	// Settle writes (both store.set paths) use these: they default to normal
	// advance semantics and the digest build overrides them when a wanted
	// digest failed to ship (see the delivery invariant at the build site).
	let nextCount = messageCount;
	let nextBoundary: string | undefined = settleBoundary;

	// Continuation: resolve parked round-trips from pi's toolResult messages,
	// then re-attach to the still-running agy turn. No new user event is sent:
	// agy receives the result via the bridge's MCP HTTP response.
	// Ephemeral passes (summaries, cache warming) and handoff passes with no
	// live turn to reattach to never continue (#33): a stale pending
	// toolResult would let a throwaway caller consume the live turn, or let
	// the digest dispatch settle quietly over a stale escalated ack instead
	// of shipping the handoff.
	// Review R4: a tool result a later completed assistant turn already took
	// (another provider after a model switch, or a pass that could not
	// continue) is history. Retire its park so neither this pass nor a later
	// one reads it as a continuation, anchors steers on it, or late-delivers
	// it; a live agy turn still parked on it is superseded and closed, since
	// nothing will ever drain it and the next dispatch would queue behind it.
	const historical = ephemeral
		? new Set<string>()
		: historicalToolResultIds(
				context.messages,
				(m) =>
					m.role === "assistant" &&
					((Boolean(model.provider) && m.provider === model.provider) || (Boolean(model.api) && m.api === model.api)),
		  );
	if (historical.size > 0) {
		const live = deps.driver.activeHandle;
		const supersedesLive =
			live !== null &&
			[...historical].some((id) => owner.origin(id)?.outcome === live.outcome);
		if (supersedesLive) {
			deps.log?.("turn-superseded", { reason: "parked result taken by a later turn" }, "info");
			await closeOwnerTurn(deps.driver, live.outcome, "superseded");
		}
		const resultText = new Map<string, { text: string; isError: boolean }>();
		for (const r of collectToolResults(context.messages, [...historical])) resultText.set(r.toolCallId, r);
		for (const id of historical) {
			owner.retire(id);
			const r = resultText.get(id);
			if (deps.roundTrips.retire(id, r?.text ?? "", r?.isError ?? false)) {
				deps.log?.("tool-result-retired", { callId: id }, "info");
			}
		}
	}
	const continuationBlocked = ephemeral || (compactionHandoff && !deps.driver.activeHandle);
	const collectibleIds = continuationBlocked ? [] : deps.roundTrips.pendingIds;
	// Review R3-R5: tool results whose dispatch settled while pi ran the tool.
	// The settled handle still buffers what agy did after the park; the
	// dispatch is classified from those activities (the same evidence fold
	// as a live drain, from the park's boundary). A dispatch that settled on
	// a notice is re-attached and settled like a live continuation that hit
	// the notice, instead of being resumed or late-delivered into the failed
	// conversation; a tombstoned park in it stays for the next deliberate
	// prompt. Only the notice text after the last activity boundary is
	// replayed: the buffered tool steps count as evidence (carried) but are
	// never re-emitted, since a toolUse built from a settled turn's buffer
	// would make pi run a call agy already abandoned (a disconnected park).
	// A dispatch that settled cleanly keeps the existing routing (late delivery of stranded answers, fresh
	// dispatch of a queued prompt); a failure it carried from earlier in its
	// pass (passFailure) still decides the result. A handoff pass never
	// re-attaches to the rotated-away conversation. Every matched entry is
	// consumed.
	let settledOrigin: { handle: TurnHandle; ids: string[] } | undefined;
	if (!ephemeral) {
		const liveOutcome = deps.driver.activeHandle?.outcome;
		const origins = new Map<Promise<TurnOutcome>, { handle: TurnHandle; ids: string[] }>();
		for (const m of context.messages) {
			if (m.role !== "toolResult") continue;
			const origin = owner.origin(m.toolCallId);
			if (!origin) continue;
			owner.retire(m.toolCallId);
			if (origin.outcome === liveOutcome) continue;
			const group = origins.get(origin.outcome) ?? { handle: origin, ids: [] };
			group.ids.push(m.toolCallId);
			origins.set(origin.outcome, group);
		}
		for (const group of origins.values()) {
			const settled = await settledOutcome(group.handle.outcome);
			if (settled === NOT_SETTLED) continue;
			passFailure ??= owner.failure(group.handle);
			if (settled.status !== "OK" || settled.aborted) continue;
			const rest = await drainSettledHandle(group.handle);
			if (!rest) continue;
			const evidence = owner.resume(group.handle);
			for (const a of rest) evidence.observe(a);
			const notice = classifySettledNotice({ response: settled.response, ...evidence });
			if (!notice) continue;
			if (settledOrigin === undefined && !continuationBlocked) {
				owner.remember(group.handle, evidence, passFailure);
				settledOrigin = { handle: replaySettledHandle(group.handle, noticeTail(rest)), ids: group.ids };
			} else if (notice.afterEffectfulTool) {
				passFailure ??= notice.errorMessage;
			}
		}
	}
	const continuationIds = settledOrigin
		? [...new Set([...collectibleIds, ...settledOrigin.ids])]
		: collectibleIds;
	const results = collectToolResults(context.messages, continuationIds);
	const isContinuation = results.length > 0;
	const recoveredSteers = ephemeral ? [] : owner.recover(context.messages);
	// Scan before resolving calls, using the parked dispatch's receipt.
	const rawSteered = ephemeral
		? []
		: collectSteeredUserMessages(
				context.messages,
				settledOrigin ? continuationIds : deps.roundTrips.pendingIds,
				owner.floor(settledOrigin?.handle ?? deps.driver.activeHandle),
		  );
	const steered: SteeredUserMessage[] = (() => {
		if (recoveredSteers.length === 0) return rawSteered;
		if (rawSteered.length === 0) return isContinuation ? recoveredSteers : [];
		const byIdx = new Map<number, SteeredUserMessage>();
		for (const s of recoveredSteers) byIdx.set(s.index, s);
		for (const s of rawSteered) byIdx.set(s.index, s);
		return [...byIdx.values()].sort((a, b) => a.index - b.index);
	})();
	let mainSteeredActive: SteeredUserMessage[] = [];
	// Delivery coverage (review R2): the pass's collected steers ride at most
	// one dispatch (the main dispatch's lead, the late run into the old turn's
	// conversation, or the detached run to the current destination), or none
	// when the old turn failed before a late run could take them. Each steer
	// ends the pass served by the dispatch that carried it (agy settled that
	// dispatch OK, including an OK-settled notice after effectful tools, so it
	// is never requeued) or held here, the one place that keeps unsent input
	// recoverable exactly once: the steers queue for the
	// next dispatch (owner.recover), and the settle's delivery claim
	// stops before the first one (heldFrom: the digest watermark, or a sync
	// checkpoint on the prefix before it). A late run that never started also
	// strands its tool results, which sit before the steers, so that case
	// invalidates the sync contract instead (windowUndelivered).
	let windowUndelivered = false;
	let heldFrom: number | undefined;
	// The collected steers were handled: a dispatch accepted them (served or
	// held by its own outcome) or holdSteers held them. Any terminal path that
	// ends the pass with them unhandled holds them (end(), the settle below):
	// an early return must not drop input no dispatch carried.
	let steersHandled = false;
	const holdSteers = (items: readonly SteeredUserMessage[]): void => {
		if (items.length === 0) return;
		steersHandled = true;
		if (!ephemeral) owner.hold(context.messages, items);
		const first = items[0].index;
		heldFrom = Math.min(heldFrom ?? first, first);
		if (first < nextCount) {
			nextCount = first;
			nextBoundary = boundaryFingerprint(context.messages[first - 1]);
		}
	};
	const restoreMainSteerOnFailure = (): void => {
		holdSteers(mainSteeredActive);
	};
	// A pass that leads with its steers (steerLedFresh) hands them to the main
	// dispatch, whose failure paths hold them (restoreMainSteerOnFailure).
	const holdUnhandledSteers = (): void => {
		if (steersHandled || ephemeral || !isContinuation || steerLedFresh || steered.length === 0) return;
		if (options?.signal?.aborted) return;
		holdSteers(steered);
	};
	holdUnhandled = holdUnhandledSteers;
	// Set when a steer leads the dead-turn fallback into a fresh dispatch: the
	// steer shipped as that dispatch's own prompt, so the post-outcome sweep
	// must stay off (and its stranded-claim re-sweep with it).
	let steerLedFresh = false;
	// Escalated calls answer through bridge_poll_result, not through an agy
	// turn waiting on the park, so note them before resolving.
	const escalatedNames = results
		.map((r) => deps.roundTrips.poll(r.toolCallId)?.name)
		.filter((n): n is string => Boolean(n));
	const resolvedParkFences = results
		.map((r) => deps.roundTrips.pendingFence(r.toolCallId))
		.filter((fence): fence is SessionFence => fence !== undefined);
	const resolvedParkOrigins = new Map<string, { conversationId?: string; fence?: SessionFence }>();
	for (const r of results) {
		resolvedParkOrigins.set(r.toolCallId, {
			conversationId: deps.roundTrips.pendingConversationId(r.toolCallId),
			fence: deps.roundTrips.pendingFence(r.toolCallId),
		});
	}
	const resolvedParkRedeliveries = results
		.map((r) => deps.roundTrips.pendingRedeliveryConversation(r.toolCallId))
		.filter((conv): conv is string => conv !== undefined);
	const resolvedParkExpectedStoreConvs = results
		.map((r) => deps.roundTrips.pendingExpectedStoreConv(r.toolCallId))
		.filter((conv): conv is string | null => conv !== undefined);
	// Late images ride native prompt blocks, not text framing.
	const resolvedParkOwners = new Map<string, { name: string; owner?: Promise<TurnOutcome> }>();
	for (const r of results) {
		const owner = deps.roundTrips.pendingOwner(r.toolCallId);
		if (owner) resolvedParkOwners.set(r.toolCallId, owner);
	}
	for (const r of results)
		deps.roundTrips.resolve(r.toolCallId, r.text, r.isError, r.images);

	// Late delivery: a toolResult whose park already failed (the abort/timeout
	// path failed the park while the pi tool kept running). The work is done,
	// so re-route the result to agy as a new prompt in the same conversation
	// instead of dropping it. Both drivers serialize run(), so delivery queues
	// behind agy's own salvaged turn when one is still active.
	// A pass that anchors a still-pending park (isContinuation) has nowhere to
	// put a late result: it can neither ride the pending call's HTTP response
	// nor start a new prompt. Leave the tombstone for the next fresh pass
	// instead of consuming it blind.
	let redeliveryConversation: string | undefined;
	let deadGroupConv: string | undefined;
	let deadGroupFence: SessionFence | undefined;
	let deadGroupOutcome: Promise<TurnOutcome> | undefined;
	const rejectedDeadIds = new Set<string>();
	const claimedDeadIds: string[] = [];
	const unclaimClaimedDead = (): void => {
		for (const toolCallId of claimedDeadIds) {
			deps.roundTrips.unclaimDeadEntry(toolCallId);
		}
		claimedDeadIds.length = 0;
	};
	const commitClaimedDead = (): void => {
		for (const toolCallId of claimedDeadIds) {
			deps.roundTrips.commitDeadEntry(toolCallId);
		}
		claimedDeadIds.length = 0;
	};
	const late: LateToolResult[] = [];
	// A parked call preempted by session_before_compact (#33) was stamped with
	// the pre-compaction conversation id before session_compact rotated it away
	// (including a same-conversation strand redelivery that parked and was
	// preempted). Allow that same-fence tombstone into the fresh compaction
	// handoff (without routing back into the rotated-away conversation) while
	// keeping cross-clear, cross-repoint, and foreign-conversation tombstones
	// fail-closed.
	const isPreemptedCompactionTombstone = (entry: DeadParkEntry): boolean => {
		if (!compactionHandoff || rotatedFromConv === undefined) return false;
		if (!fencesCompatible(observedFence, entry.fence)) return false;
		if (entry.redeliveryConversation !== undefined && entry.redeliveryConversation !== rotatedFromConv) {
			return false;
		}
		const entryConv = entry.conversationId ?? entry.redeliveryConversation;
		return entryConv === rotatedFromConv;
	};
	const deadMatchesCurrentDestination = (entry: DeadParkEntry): boolean => {
		if (isPreemptedCompactionTombstone(entry)) return true;
		const entryConv = entry.conversationId ?? entry.redeliveryConversation;
		if (!fencesCompatible(observedFence, entry.fence)) return false;
		if (handoffArmedAtStart && entryConv !== undefined) return false;
		if (existing?.conversationId === undefined && entryConv !== undefined) return false;
		if (existing?.conversationId !== undefined && entryConv !== existing.conversationId) {
			return false;
		}
		return true;
	};
	// Reviews R5-R7, one ownership rule for every automatic redelivery (no
	// new user input): each owed result's owning turn must have confirmed a
	// clean completion. A cut-off park or queued answer whose turn is still
	// running, failed, or is unknown stops the pass with the constant
	// UNCONFIRMED_TOOL_STOP_MESSAGE whichever of agy and pi finished first;
	// nothing is claimed, the results stay (tombstones, registry) for the
	// next deliberate prompt, and a still-running owner is closed so nothing
	// keeps acting unseen. The bridge's own compaction preempt (#33) is the
	// exception: it closed that turn itself (noteBridgeClose) and late
	// delivery is its design. Checked here for the parks and tombstones,
	// and on the exact set before each strand sweep claims.
	type OwedResult = { callId: string; name: string; owner?: Promise<TurnOutcome> };
	const unconfirmedOwed = (owed: Iterable<OwedResult>): OwedResult[] =>
		Array.from(owed).filter(o => !deps.roundTrips.canDeliverAutomatically(o.owner));
	const logUnconfirmed = (held: readonly OwedResult[], where: string): void => {
		deps.log?.(
			"turn-error",
			{ reason: "tool-owner-unconfirmed", where, tools: held.map((o) => o.name), callIds: held.map((o) => o.callId) },
			"error",
		);
	};
	const stopUnconfirmed = async (held: readonly OwedResult[], where: string): Promise<void> => {
		logUnconfirmed(held, where);
		const live = deps.driver.activeHandle?.outcome;
		if (live && held.some((o) => o.owner === live)) await closeOwnerTurn(deps.driver, live, "unconfirmed-tool-owner");
		end("error", UNCONFIRMED_TOOL_STOP_MESSAGE);
	};
	const asOwed = (view: PollView & { callId: string }): OwedResult => ({
		callId: view.callId,
		name: view.name,
		...(view.ownerOutcome ? { owner: view.ownerOutcome } : {}),
	});
	// Capture live reentry synchronously. When there is none, already queued
	// outcome observers must stamp their completion proof before validation.
	const active = isContinuation ? (deps.driver.reentry() ?? settledOrigin?.handle ?? null) : null;
	if (!ephemeral && !active && context.messages[context.messages.length - 1]?.role === "toolResult") {
		await Promise.resolve();
		// The parks this pass just resolved and the tombstones for its
		// destination; queued answers are checked by the strand sweep below.
		const owed = new Map<string, OwedResult>();
		for (const [callId, o] of resolvedParkOwners) owed.set(callId, { callId, ...o });
		for (const r of collectToolResults(context.messages, deps.roundTrips.deadIds)) {
			const entry = deps.roundTrips.peekDeadEntry(r.toolCallId);
			if (!entry || !deadMatchesCurrentDestination(entry)) continue;
			owed.set(r.toolCallId, { callId: r.toolCallId, name: entry.name, ...(entry.ownerOutcome ? { owner: entry.ownerOutcome } : {}) });
		}
		const held = unconfirmedOwed(owed.values());
		if (held.length > 0) {
			await stopUnconfirmed(held, "cut-off-park");
			return;
		}
	}
	if (!ephemeral && !isContinuation) {
		for (const r of collectToolResults(context.messages, deps.roundTrips.deadIds)) {
			const dead = deps.roundTrips.claimDeadEntry(r.toolCallId, (entry) => {
				// Never deliver a failed-park tombstone across a store repoint, clear,
				// or mismatched bound conversation.
				if (!deadMatchesCurrentDestination(entry)) return false;
				if (!fencesCompatible(deadGroupFence, entry.fence)) return false;
				const entryConv = isPreemptedCompactionTombstone(entry)
					? undefined
					: (entry.conversationId ?? entry.redeliveryConversation);
				if (deadGroupConv !== undefined || (late.length > 0 && entryConv !== undefined)) {
					if (entryConv !== deadGroupConv) return false;
				} else if (
					late.length > 0 &&
					deadGroupOutcome !== undefined &&
					entry.ownerOutcome !== undefined &&
					entry.ownerOutcome !== deadGroupOutcome
				) {
					return false;
				}
				return true;
			});
			if (dead) {
				const preemptedCompaction = isPreemptedCompactionTombstone(dead);
				claimedDeadIds.push(r.toolCallId);
				if (dead.fence) {
					turnFence = mergeTurnFence(turnFence, dead.fence);
					deadGroupFence = deadGroupFence ? mergeTurnFence(deadGroupFence, dead.fence) : { ...dead.fence };
				}
				const confirmedDeadConv = preemptedCompaction
					? undefined
					: (dead.conversationId ?? dead.redeliveryConversation);
				if (confirmedDeadConv !== undefined) deadGroupConv ??= confirmedDeadConv;
				if (!preemptedCompaction && dead.redeliveryConversation !== undefined) {
					redeliveryConversation ??= dead.redeliveryConversation;
				}
				if (dead.ownerOutcome !== undefined) deadGroupOutcome ??= dead.ownerOutcome;
				late.push({
					name: dead.name,
					reason: dead.reason,
					text: r.text,
					isError: r.isError,
					images: r.images.length > 0 ? r.images : undefined,
				});
			} else {
				rejectedDeadIds.add(r.toolCallId);
			}
		}
		if (late.length > 0) {
			deps.log?.("late-result", { tools: late.map((l) => l.name), freshConversation: !(deadGroupConv ?? existing?.conversationId) }, "info");
		}
		if (rejectedDeadIds.size > 0) {
			deps.log?.("late-result-deferred", { count: rejectedDeadIds.size, reason: "destination-mismatch" }, "info");
		}
	} else if (!ephemeral && deps.roundTrips.deadIds.length > 0) {
		for (const r of collectToolResults(context.messages, deps.roundTrips.deadIds)) {
			const entry = deps.roundTrips.peekDeadEntry(r.toolCallId);
			if (entry && !deadMatchesCurrentDestination(entry)) {
				rejectedDeadIds.add(r.toolCallId);
			}
		}
		deps.log?.("late-result-deferred", { count: deps.roundTrips.deadIds.length }, "info");
	}
	// Collect toolCall ids emitted by this bridge provider in the transcript so
	// a fresh extension instance / process restart (where in-memory provenance is
	// absent) fails closed instead of leaking historical bridge results into a
	// rebound or fresh conversation.
	const bridgeToolCallIds = new Set<string>();
	for (const m of context.messages) {
		if (m.role !== "assistant") continue;
		const isBridgeAssistant =
			(Boolean(model.provider) && m.provider === model.provider) || (Boolean(model.api) && m.api === model.api);
		if (!isBridgeAssistant) continue;
		if (!Array.isArray(m.content)) continue;
		for (const b of m.content) {
			if (b && typeof b === "object" && (b as { type?: string }).type === "toolCall") {
				const id = (b as { id?: unknown }).id;
				if (typeof id === "string" && id.length > 0) bridgeToolCallIds.add(id);
			}
		}
	}
	// Exclude destination-mismatched tombstone, escalation, resolved-park, and
	// unverified historical bridge results from outbound history (both digest and
	// ACP history-sync) so a rejected or stale result for A never leaks into B.
	const excludedHistoryToolCallIds = new Set<string>(rejectedDeadIds);
	const confirmedForeignToolCallIds = new Set<string>(rejectedDeadIds);
	if (!ephemeral) {
		for (const [toolCallId, origin] of resolvedParkOrigins) {
			const fenceMismatch = !fencesCompatible(observedFence, origin.fence);
			const convMismatch = origin.conversationId !== undefined && origin.conversationId !== existing?.conversationId;
			const foreignPark = fenceMismatch || (handoffArmedAtStart && origin.conversationId !== undefined) || convMismatch;
			if (foreignPark) {
				excludedHistoryToolCallIds.add(toolCallId);
				if (fenceMismatch || (!compactionHandoff && convMismatch)) {
					confirmedForeignToolCallIds.add(toolCallId);
				}
			}
		}
		for (const m of context.messages) {
			if (m.role !== "toolResult") continue;
			const resolvedOrigin = deps.roundTrips.resolvedOrigin(m.toolCallId, observedFence.target);
			if (resolvedOrigin) {
				const resolvedConv = resolvedOrigin.conversationId ?? resolvedOrigin.redeliveryConversation;
				const fenceMismatch = !fencesCompatible(observedFence, resolvedOrigin.fence);
				const convMismatch =
					(resolvedConv !== undefined && resolvedConv !== existing?.conversationId) ||
					(resolvedConv === undefined &&
						resolvedOrigin.expectedStoreConv !== undefined &&
						resolvedOrigin.expectedStoreConv !== (existing?.conversationId ?? null));
				const foreignResolved =
					fenceMismatch ||
					(handoffArmedAtStart && (resolvedConv !== undefined || resolvedOrigin.expectedStoreConv !== undefined)) ||
					convMismatch;
				if (foreignResolved) {
					excludedHistoryToolCallIds.add(m.toolCallId);
					if (fenceMismatch || (!compactionHandoff && convMismatch)) {
						confirmedForeignToolCallIds.add(m.toolCallId);
					}
				}
			}
			const esc = deps.roundTrips.poll(m.toolCallId);
			if (esc) {
				const fenceMismatch = !fencesCompatible(observedFence, esc.fence);
				const convMismatch =
					existing?.conversationId !== undefined
						? esc.conversationId !== existing.conversationId
						: esc.conversationId !== undefined;
				const foreignEscalation = fenceMismatch || (handoffArmedAtStart && esc.conversationId !== undefined) || convMismatch;
				if (foreignEscalation) {
					excludedHistoryToolCallIds.add(m.toolCallId);
					if (fenceMismatch || (!compactionHandoff && convMismatch)) {
						confirmedForeignToolCallIds.add(m.toolCallId);
					}
				}
			}
			if (
				!resolvedOrigin &&
				!esc &&
				!deps.roundTrips.peekDeadEntry(m.toolCallId) &&
				!resolvedParkOrigins.has(m.toolCallId) &&
				bridgeToolCallIds.has(m.toolCallId)
			) {
				excludedHistoryToolCallIds.add(m.toolCallId);
				if (!compactionHandoff) {
					confirmedForeignToolCallIds.add(m.toolCallId);
				}
			}
		}
	}
	// Suppress synthetic resume and compaction-resume whenever the *current tail*
	// is a confirmed foreign tool result (whether still in #dead, escalated, or
	// retained in #resolvedOrigins after tombstone consumption).
	let tailHasRejectedDead = false;
	if (confirmedForeignToolCallIds.size > 0) {
		for (let i = context.messages.length - 1; i >= 0; i--) {
			const m = context.messages[i];
			if (m.role !== "toolResult") break;
			if (confirmedForeignToolCallIds.has(m.toolCallId)) {
				tailHasRejectedDead = true;
				break;
			}
		}
	}
	const syncMessages =
		excludedHistoryToolCallIds.size > 0
			? context.messages.filter((m) => !(m.role === "toolResult" && excludedHistoryToolCallIds.has(m.toolCallId)))
			: context.messages;
	const syncExcluded =
		excludedHistoryToolCallIds.size > 0
			? new Set(context.messages.filter((m) => m.role === "toolResult" && excludedHistoryToolCallIds.has(m.toolCallId)))
			: undefined;
	// A sync record the churn gate latched to digest hands continuity to the
	// digest flow: its watermark must resume at the boundary sync confirmed
	// (the checkpoint), not at the zeroed contract's 0, or the next digest turn
	// re-sends what sync delivered and a bound takeover reads no window.
	const syncRecordForStore = <R extends Omit<AgySession, "conversationId"> & { conversationId: string }>(rec: R): R => {
		if (!rec.sync?.digestFallback) return rec;
		const end = checkpointMessageEnd(context.messages, rec.sync, syncExcluded) ?? 0;
		if (end === 0) return rec;
		const summaryIdx = findLastCompactionIdx(context.messages);
		return {
			...rec,
			lastMessageCount: end,
			digestBoundary: boundaryFingerprint(context.messages[end - 1]),
			...(summaryIdx >= 0 && summaryIdx < end ? { digestSummaryId: compactionFingerprint(context.messages[summaryIdx]) } : {}),
		};
	};

	// Stranded escalated results: done but never delivered — the model ended
	// its turn instead of polling bridge_poll_result (observed live 2026-10:
	// the model stopped after the STILL RUNNING ack on an ask_user_question
	// and the user's answer stranded in the registry). The sweep is
	// registry-wide: a toolResult is consumed by its own pass, so a strand
	// that survives its first pass is only findable here. Claims are
	// single-use; entries stay pollable for a late model poll.
	type StrandAnchor = { conversationId?: string; fence?: SessionFence; outcome?: Promise<TurnOutcome> };
	type StrandScope = { allowForeignRedelivery: boolean; hasCurrentUserInput: boolean };
	// Select one destination group. The registry validates and reserves that exact batch.
	const strandSelector = (anchor?: StrandAnchor, unanchoredOpts?: StrandScope) => {
		let groupConv = anchor?.conversationId;
		let groupFence = anchor?.fence ? { ...anchor.fence } : undefined;
		let groupOutcome = anchor?.outcome;
		let groupExpectedStoreConv: string | null | undefined;
		let hasGroup = anchor !== undefined;
		const allowForeign = unanchoredOpts?.allowForeignRedelivery ?? false;
		const hasUserInput = unanchoredOpts?.hasCurrentUserInput ?? false;
		const accept = (view: PollView & { callId: string }): boolean => {
			if (anchor !== undefined) {
				// Keep an unbound compaction handoff targeting a fresh conversation:
				// defer any sibling escalation from the pre-compaction backend turn
				// so it cannot redirect the handoff back into the rotated-away id.
				if (handoffArmedAtStart && groupConv === undefined) return false;
				if (!fencesCompatible(groupFence, view.fence)) return false;
				if (groupConv !== undefined) {
					if (view.conversationId !== undefined) {
						if (view.conversationId !== groupConv) return false;
					} else if (!(anchor.outcome !== undefined && view.ownerOutcome === anchor.outcome)) {
						// A shared store fence does not establish a shared conversation:
						// never mix an unstamped result into a stamped conversation unless
						// we know it belongs to the anchored live turn itself.
						return false;
					}
				} else if (anchor.outcome !== undefined) {
					if (view.ownerOutcome !== anchor.outcome) {
						return false;
					}
				} else {
					// Unstamped dead tombstone with no live turn outcome: only pair
					// with an unstamped result on an unbound session (never route an
					// unknown-owner result into a bound conversation).
					if (existing?.conversationId !== undefined || view.conversationId !== undefined || view.ownerOutcome !== undefined) {
						return false;
					}
				}
			} else if (!allowForeign) {
				// Current-session sweep (user prompt/images or assistant-tail retry):
				// never cross a store clear/repoint, never route an unknown-owner
				// unstamped escalation into a bound conversation, and never redirect
				// current input to a conversation that does not match the current binding.
				if (!fencesCompatible(observedFence, view.fence)) return false;
				if (handoffArmedAtStart) return false;
				if (existing?.conversationId !== undefined) {
					if (view.conversationId !== existing.conversationId) return false;
				} else {
					if (view.conversationId !== undefined) return false;
					if (view.fence !== undefined || !hasUserInput) return false;
					if (
						hasGroup &&
						groupOutcome !== undefined &&
						view.ownerOutcome !== undefined &&
						view.ownerOutcome !== groupOutcome
					) {
						return false;
					}
				}
			} else {
				// Unanchored foreign redelivery pass (dead-turn continuation or
				// toolResult tail without current user input): only claim entries with
				// an established destination conversation, one destination per pass.
				if (view.conversationId === undefined) return false;
				if (hasGroup) {
					if (!fencesCompatible(groupFence, view.fence)) return false;
					if (view.conversationId !== groupConv) return false;
				}
			}
			hasGroup = true;
			if (groupConv === undefined && view.conversationId !== undefined) groupConv = view.conversationId;
			if (groupOutcome === undefined && view.ownerOutcome !== undefined) groupOutcome = view.ownerOutcome;
			if (
				view.expectedStoreConv !== undefined &&
				(groupExpectedStoreConv === undefined || (groupExpectedStoreConv === null && view.expectedStoreConv !== null))
			) {
				groupExpectedStoreConv = view.expectedStoreConv;
			}
			if (view.fence) {
				groupFence = groupFence ? mergeTurnFence(groupFence, view.fence) : { ...view.fence };
			}
			return true;
		};
		return { accept, group: () => ({ groupConv, groupFence, groupExpectedStoreConv }) };
	};
	const collectStranded = (anchor: StrandAnchor | undefined, scope?: StrandScope): {
		results: LateToolResult[];
		held: OwedResult[];
	} => {
		const sel = strandSelector(anchor, scope);
		let held: OwedResult[] = [];
		const claimed = deps.roundTrips.claimAllUndelivered(sel.accept, batch => {
			if (!scope?.hasCurrentUserInput && steered.length === 0) held = unconfirmedOwed(batch.map(asOwed));
			return held.length === 0;
		});
		if (claimed.length === 0) return { results: [], held };
		const { groupConv, groupFence, groupExpectedStoreConv } = sel.group();
		if (groupConv !== undefined) redeliveryConversation ??= groupConv;
		if (groupFence) turnFence = mergeTurnFence(turnFence, groupFence);
		if (groupExpectedStoreConv !== undefined && (expectedStoreConv === null || groupExpectedStoreConv !== null)) {
			expectedStoreConv = groupExpectedStoreConv;
		}
		const results = claimed.map((view) => {
			deps.log?.("escalated-redelivery", { tool: view.name, callId: view.callId }, "info");
			return {
				callId: view.callId,
				name: view.name,
				reason: "the call settled after your turn ended; the result is delivered here so the work is not lost",
				text: view.text ?? "(no output)",
				isError: view.isError ?? false,
				images: view.images,
			};
		});
		return { results, held };
	};
	// A rotation that lands mid-turn must win over any bind of a PRE-ROTATION
	// conversation: continuations, strand redeliveries, and ordinary in-flight
	// turns all target the pre-rotation state, so binding their outcomes would
	// restore the rotated-away binding and break the pending handoff. Evaluated
	// at bind time because the latch may arm or advance after turn start.
	const rotationGuardArmed = (): boolean => {
		const preRotationPass = (isContinuation && !(steerLedFresh && !existing?.conversationId)) || redeliveryConversation !== undefined;
		if (preRotationPass && handoffArmedAtStart) return true;
		if (!deps.pendingCompactionHandoff?.has(key)) return false;
		if (preRotationPass) return true;
		if (!handoffArmedAtStart) return true;
		return getHandoffGeneration(deps.pendingCompactionHandoff, key) !== rotationGenAtStart;
	};
	// A redelivery intentionally targeting a known old conversation must never
	// delete or overwrite a newer bound conversation (e.g. after a compaction
	// handoff has already bound `fresh` and cleared `pendingCompactionHandoff`).
	const isForeignRedelivery = (): boolean => {
		if (redeliveryConversation === undefined) return false;
		if (handoffArmedAtStart) return true;
		if (existing?.conversationId !== undefined && existing.conversationId !== redeliveryConversation) return true;
		if (expectedStoreConv !== null && existing?.conversationId !== expectedStoreConv) return true;
		const live = store.getChecked(key);
		if (live.ok) {
			if (live.session?.conversationId !== undefined && live.session.conversationId !== redeliveryConversation) {
				return true;
			}
			if (expectedStoreConv !== null && live.session?.conversationId !== expectedStoreConv) return true;
		}
		return false;
	};

	const entry = entries.find((e) => e.id === model.id) ?? null;
	const agyModel = entry?.full ?? model.id;
	const effort = entry?.efforts?.length ? toAgyEffort(options?.reasoning, entry.efforts) : undefined;

	let handle: TurnHandle | undefined;
	let mainThrough: number | undefined;
	// True when THIS pass dispatched a fresh driver.run on the digest flow
	// (the sync dispatch and live re-attaches leave it false): it keys the
	// settle contract below so a digest redelivery over a sync-latched
	// session settles digest-shaped.
	let digestDispatched = false;
	// A codemode note ships only when the engine's catalog actually has the
	// tool: pi registers codemode inactive by default, and the note would
	// otherwise point at scripts the engine cannot call. The probe reads the
	// LIVE bridged catalog (active AND not session-hidden); hasActiveTool
	// alone misses /agy tools hide codemode. No probe dep (tests) reads as
	// "the configured mode is authoritative".
	let codemodeBridged = true;
	if (deps.catalogHasTool || deps.hasActiveTool) {
		// A stale pi handle throws on getActiveTools after /reload or a
		// session replacement; fall back to the configured value rather
		// than killing the turn from the prompt-builder path.
		try {
			codemodeBridged = deps.catalogHasTool?.("codemode") ?? deps.hasActiveTool?.("codemode") ?? true;
		} catch {
			codemodeBridged = true;
		}
	}
	const codemodeNote = config.bridgeTools === "codemode" && codemodeBridged;
	// Issue #55: bridgeTools "all" ships the short mixed variant, never
	// CODEMODE_NOTE (its "no direct tools" premise is false there). The two
	// notes are mutually exclusive by config: bridgeTools is one value. The
	// mixed note requires a probe dep: without one the catalog is unknown,
	// and a note for a tool the engine cannot call is worse than none.
	const codemodeMixedNote =
		config.bridgeTools === "all" && Boolean(deps.catalogHasTool || deps.hasActiveTool) && codemodeBridged;
	// The ACP note ships only when the engine's catalog actually declares
	// pi's builtins: bridgeTools "all" on ACP AND bash in pi's active set
	// (pi can start with a narrowed toolset; a hidden bash is a deliberate
	// session-local override and keeps the note). Without the probe the note
	// would point at tools agy cannot call and forbid its only working ones.
	// Same staleness window as codemodeNote: a /agy bridge flip re-reads on
	// the next conversation, the held one keeps its note until then.
	let acpBashActive = true;
	try {
		acpBashActive = deps.hasActiveTool?.("bash") ?? true;
	} catch {
		acpBashActive = true;
	}
	const acpToolsDirect = config.bridgeTools === "all" && acpBashActive;
	// The sync orchestrator for THIS pass when the sync gate dispatched; the
	// settle (and the park persist) sit outside the fresh-pass block, so the
	// binding is function-level (the round-1 settle scope trap).
	let syncTurn: AcpHistorySync | undefined;
	// The mid-session system-prompt decision for THIS dispatching pass (issue
	// #45). Set by the sync gate or the digest gate below; read by the settle
	// and park writes, which claim hash+count only on delivery proof.
	let sysPlan: SysPromptPlan | undefined;
	// Record fields for the settle/park writes: plan claims on delivery proof,
	// otherwise preserve whatever the record holds (store.set replaces the
	// whole record - dropping the fields would silently reset the baseline
	// and the update count on turns that never read them, e.g. continuations).
	const sysRecordFields = (delivered: boolean): Pick<AgySession, "systemPromptHash" | "systemPromptUpdates"> => {
		const hash = delivered && sysPlan?.claimHash !== undefined ? sysPlan.claimHash : existing?.systemPromptHash;
		const updates = delivered && sysPlan?.claimUpdates !== undefined ? sysPlan.claimUpdates : existing?.systemPromptUpdates;
		return {
			...(hash !== undefined ? { systemPromptHash: hash } : {}),
			...(updates !== undefined ? { systemPromptUpdates: updates } : {}),
		};
	};


	// Replacement conversation an ACP session/load failure created for a
	// bound foreign resume, which received the fallback's full fresh history.
	// The settle (and a park) adopt it instead of dropping the binding: the
	// takeover's forced digest would otherwise be lost to the next turn.
	let adoptedFallbackConv: string | undefined;
	// A park and a successful unparked response are mutually exclusive proof
	// of delivery. Continuations must not announce a second time.
	let delivery: HistoryDelivery | undefined;
	const reportDelivery = () => {
		if (!delivery || ephemeral) return;
		try {
			deps.onHistoryDelivered?.(delivery, key);
		} catch {
			// A stale UI must never interrupt the tool round trip.
		}
	};
	// Digest-mode latch the record carries: the churn gate's (kept across
	// digest turns) or a new one from an over-budget sync takeover, persisted
	// at the first park and at settle so the next turn stays on the digest
	// flow instead of rebuilding over the takeover's history.
	let latchSync: SessionSyncState | undefined = existing?.sync?.digestFallback ? existing.sync : undefined;
	if (active) {
		handle = active;
		const dispatchMeta = getTurnDispatchMeta(active);
		if (dispatchMeta) {
			turnFence = mergeTurnFence(turnFence, dispatchMeta.fence);
			if (dispatchMeta.redeliveryConversation !== undefined) {
				redeliveryConversation ??= dispatchMeta.redeliveryConversation;
			}
			if (dispatchMeta.expectedStoreConv !== undefined) {
				expectedStoreConv = dispatchMeta.expectedStoreConv;
			}
		} else if (
			resolvedParkFences.length > 0 ||
			resolvedParkRedeliveries.length > 0 ||
			resolvedParkExpectedStoreConvs.length > 0
		) {
			for (const parkFence of resolvedParkFences) {
				turnFence = mergeTurnFence(turnFence, parkFence);
			}
			if (resolvedParkRedeliveries.length > 0) {
				redeliveryConversation ??= resolvedParkRedeliveries[0];
			}
			if (resolvedParkExpectedStoreConvs.length > 0) {
				expectedStoreConv = resolvedParkExpectedStoreConvs[0]!;
			}
		} else {
			turnFence = mergeTurnFence(turnFence, deps.handoffRuntime?.dispatchFence?.get(key));
			const parkedRedelivery = deps.handoffRuntime?.redeliveryConversation?.get(key);
			if (parkedRedelivery !== undefined) {
				redeliveryConversation ??= parkedRedelivery;
			}
			if (deps.handoffRuntime?.expectedStoreConv?.has(key)) {
				expectedStoreConv = deps.handoffRuntime.expectedStoreConv.get(key) ?? null;
			}
		}
	} else {
		// Watermark & trailing user run first: knowing whether this pass carries
		// current user prompt/images gates stranded-result sweeping so a foreign
		// escalation can never hijack the user's message into an old conversation.
		const rawWatermark = existing?.lastMessageCount ?? 0;
		// Boundary fingerprint check (see boundaryFingerprint): a transcript
		// mutated under the stored count (/tree, /fork, context-hook rewrites)
		// resets the delta to the full digest instead of a silently wrong one.
		// Records written before the fingerprint existed (digestBoundary unset)
		// trust the count: the old code advanced it the same way, so reseting
		// would dump a one-time full delta of history agy already holds.
		const storedBoundary = existing?.digestBoundary;
		const boundaryTrusted =
			rawWatermark === 0 ||
			storedBoundary === undefined ||
			storedBoundary === boundaryFingerprint(context.messages[rawWatermark - 1]);
		const watermark = rawWatermark > 0 && boundaryTrusted ? rawWatermark : 0;
		const run = extractTrailingUserRun(context.messages, Math.max(watermark, restartFrom), boundaryTrusted);
		const userPrompt = run.prompt;
		const images = run.images;
		const lastRole = context.messages[context.messages.length - 1]?.role;
		const hasCurrentUserInput = Boolean(userPrompt) || images.length > 0;
		const hasRecoveredSteers = !isContinuation && recoveredSteers.length > 0;
		const hasEffectiveCurrentUserInput = hasCurrentUserInput || hasRecoveredSteers;
		const allowForeignRedelivery = !hasEffectiveCurrentUserInput && (isContinuation || lastRole === "toolResult");
		// Dead turn: claim NOW (single-use). A live turn claims after outcome
		// instead — claiming here would eat the post-outcome recovery.
		if (!ephemeral) {
			const strandAnchor: StrandAnchor | undefined =
				late.length > 0
					? {
							conversationId:
								deadGroupConv ??
								redeliveryConversation ??
								(existingMatchesTurnFence() ? existing?.conversationId : undefined),
							fence: turnFence,
							outcome: deadGroupOutcome,
						}
					: undefined;
			const strandScope: StrandScope = { allowForeignRedelivery, hasCurrentUserInput: hasEffectiveCurrentUserInput };
			const batch = collectStranded(strandAnchor, strandScope);
			if (batch.held.length > 0) {
				unclaimClaimedDead();
				await stopUnconfirmed(batch.held, "strand-sweep");
				return;
			}
			late.push(...batch.results);
		}
		// Any undelivered steer (including one preceding a second park's
		// toolResult), or a trailing user prompt arriving alongside an escalated
		// tool result after a peer unbinds the old conversation, leads the fresh
		// dispatch instead of stopping quietly so the user message is answered
		// rather than dropped. The sweep below must not re-deliver what that
		// dispatch just shipped.
		const steerCanLead = steered.length > 0 || (escalatedNames.length > 0 && hasCurrentUserInput);
		if (isContinuation && late.length === 0 && steerCanLead) steerLedFresh = true;
		// Ported from upstream 1.19.0 (2433171, steering duplicate fix): a steer
		// joined with stranded results into one late prompt already ships with
		// that dispatch, so the post-outcome sweep must stay off or it repeats
		// the steer. The dispatch carries every collected steer in order
		// (activeSteers), including one typed before a later park's result,
		// which the trailing run alone would miss and the sweep would ship
		// after the newer steer. Only when the late prompt goes to the bound
		// conversation, since a foreign redelivery omits the current input
		// (omitCurrentInputForForeignRedelivery below).
		const lateDestination =
			deadGroupConv ?? redeliveryConversation ?? (existingMatchesTurnFence() ? existing?.conversationId : undefined);
		if (
			isContinuation &&
			late.length > 0 &&
			steered.length > 0 &&
			hasCurrentUserInput &&
			!handoffArmedAtStart &&
			existing?.conversationId !== undefined &&
			lateDestination === existing.conversationId
		)
			steerLedFresh = true;
		const activeSteers = steerLedFresh && steered.length > 0 ? steered : hasRecoveredSteers ? recoveredSteers : [];
		const useSteeredInput = activeSteers.length > 0;
		const steeredTexts = useSteeredInput ? activeSteers.map((s) => s.text).filter(Boolean) : [];
		const effectiveUserPrompt = useSteeredInput ? steeredTexts.join("\n\n") || userPrompt : userPrompt;
		const effectiveImages = useSteeredInput ? activeSteers.flatMap((s) => s.images) : images;

		const effectiveRunStart = useSteeredInput ? activeSteers[0].index : run.runStart;
		if (useSteeredInput) mainSteeredActive = activeSteers;
		if (isContinuation && late.length === 0 && !steerCanLead) {
			if (escalatedNames.length === 0) {
				deps.log?.("turn-error", { reason: "tool-result-no-active-turn" }, "warn");
				end("error", "tool result arrived but no antigravity turn is running");
				return;
			}
			// Escalated results, all already delivered through polls: the model
			// has them in context. Settle quietly instead of erroring.
			appendText(stream, blocks, `[bridge] ${escalatedNames.join(", ")} finished; the result is available via ${POLL_TOOL_NAME}.`);
			end("stop");
			return;
		}
		const fallbackExistingConv = existingMatchesTurnFence() ? existing?.conversationId : undefined;
		if (isContinuation && late.length > 0 && deadGroupConv === undefined && redeliveryConversation === undefined && !fallbackExistingConv) {
			// The owning turn ended before binding a conversation (no stamp, no
			// store record): a context-free late prompt would hit a brand-new
			// agy conversation that never asked the question. Release the
			// claims and settle quietly; the result stays pollable and a later
			// pass with a bound conversation can still sweep it.
			for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
			appendText(stream, blocks, `[bridge] ${escalatedNames.join(", ")} finished, but no conversation is bound to re-deliver into; the result stays available via ${POLL_TOOL_NAME}.`);
			end("stop");
			return;
		}
		const handoff = planHandoff({
			messages: context.messages,
			hasUserInput: Boolean(effectiveUserPrompt) || effectiveImages.length > 0,
			hasLateResults: late.length > 0,
			tailIsForeignResult: tailHasRejectedDead,
			bound: Boolean(existing?.conversationId),
			ephemeral,
			compactionHandoff,
			watermark,
			sync: !ephemeral && config.handoff === "sync" && !existing?.sync?.digestFallback
				? { state: existing?.sync, excluded: syncExcluded }
				: undefined,
		});
		const { resume, foreignResume, digestWatermark } = handoff;
		const syncTakeover = handoff.syncPrompts !== undefined;
		const prompt = handoff.prompt ?? effectiveUserPrompt;
		if (resume) deps.log?.("resume-turn", { conversation: existing?.conversationId, foreign: foreignResume }, "error");
		// Synthetic resumes that carry the history the prompt refers to: the
		// trailing messages join the digest window (includeLast).
		const digestIncludesTail = handoff.carriesHistory;
		if (handoff.kind === "compaction-takeover") deps.log?.("compaction-resume-turn", { key, handoff: compactionHandoff }, "info");
		else if (handoff.kind === "fresh-takeover") deps.log?.("handoff-resume-turn", { key, tail: lastRole }, "info");
		// An image-only message (no text) is valid on the ACP engine; only fail
		// when there is nothing at all to send (no text, no images, no late
		// tool results to deliver).
		if (!prompt && effectiveImages.length === 0 && late.length === 0) {
			deps.log?.("turn-error", { reason: tailHasRejectedDead ? "late-result-destination-mismatch" : "no-user-message" }, "error");
			end("error",
				tailHasRejectedDead
					? "Late tool result belongs to a different session store or conversation and cannot be delivered here."
					: "No user message to send to agy.",
			);
			return;
		}
		// Late and resume turns re-open the conversation with a synthetic
		// prompt; the digest would re-send context agy already holds (against a
		// stale watermark: a failed pass never advances it), so skip it.

		const deliveredPrompt = prompt ?? "";
		// --- sync handoff mode (opt-in via AGY_HANDOFF=sync, ACP-only) ---
		// The checkpoint/plan owns continuity instead of the digest: history
		// ships as a framed resource block, the record persists the zeroed
		// contract, and the settle bypasses the digest store writes. Late/strand
		// redelivery and the churn latch stay on the digest flow. Takeovers
		// (retry-dropped resumes, fresh/compaction seeding) ride sync so they
		// leave a checkpoint; one whose input exceeds the frame budget takes
		// the digest path and latches digestFallback instead.

		const handoffRuntime = deps.handoffRuntime;
		const syncTurnRequested = config.handoff === "sync";
		const plannedSync =
			syncTurnRequested &&
			!ephemeral &&
			!isContinuation &&
			!useSteeredInput &&
			late.length === 0 &&
			(handoff.kind === "prompt" || syncTakeover) &&
			!redeliveryConversation &&
			!existing?.sync?.digestFallback
				? new AcpHistorySync(syncMessages, existing, { isBacklogShape: isBacklogUserShape })
				: undefined;
		const syncImages = [...images, ...late.flatMap((l) => l.images ?? [])];
		const syncPrompt = (fresh: boolean): string =>
			!handoff.syncPrompts ? (userPrompt ?? "") : fresh ? handoff.syncPrompts.fresh : handoff.syncPrompts.bound;
		// Mid-session system prompt decision for a sync dispatch (issue #45):
		// a fresh destination ships the full block; a bound one ships an update
		// block only on a plain user turn (takeover resume prompts defer it).
		const syncSys = config.systemPrompt ? getCurrentSystemPrompt(context.messages) || undefined : undefined;
		const planSyncSys = (fresh: boolean): SysPromptPlan =>
			planSystemPrompt({
				enabled: Boolean(config.systemPrompt),
				current: syncSys,
				bound: !fresh,
				storedHash: fresh ? undefined : existing?.systemPromptHash,
				storedUpdates: fresh ? undefined : existing?.systemPromptUpdates,
				plain: !syncTakeover,
			});
		const syncRequest = (fresh: boolean, plan: SysPromptPlan = planSyncSys(fresh)) => ({
			prompt:
				buildFullPrompt(plan.ship ? syncSys : undefined, "", syncPrompt(fresh), {
					codemodeOnly: codemodeNote,
					codemodeMixed: codemodeMixedNote,
					acpToolsDirect,
					sysPromptUpdate: plan.ship === "update",
				}),
			images: syncImages,
		});
		// An agy-only window continued in the bound conversation: agy already
		// holds every entry past the checkpoint (its own turns and the results
		// its parks delivered), so the plain resume ships no history block and
		// the settle's checkpoint claims the window truthfully.
		const syncAgyHeld = Boolean(plannedSync && syncTakeover && resume && !foreignResume && !plannedSync.freshConversation);
		let syncDigestLatch = false;
		// Only text-only history may fall back to the existing bounded digest.
		// A digest cannot carry an image that was owed by the sync projection.
		if (plannedSync && syncTakeover && !syncAgyHeld && !syncImages.length && !plannedSync.plan.historyImages.length) {
			try {
				plannedSync.inputFor(syncRequest(plannedSync.freshConversation));
			} catch (err) {
				if (err instanceof OutboundFrameBudgetError) syncDigestLatch = true;
			}
			if (syncDigestLatch) {
				deps.log?.(
					"sync-takeover-digest-latch",
					{ key, kind: plannedSync.plan.kind, reason: plannedSync.plan.reason, history: plannedSync.plan.history.length },
					"warn",
				);
			}
		}

		if (syncDigestLatch) latchSync = { version: 1, epoch: (existing?.sync?.epoch ?? 0) + 1, digestFallback: true };
		// A history takeover covers this projection. A plain resume does not.
		if (late.length === 0 && (!resume || foreignResume || (plannedSync && !syncDigestLatch && plannedSync.freshConversation))) {
			mainThrough = messageCount;
		}
		if (plannedSync && !syncDigestLatch) {
			const turn = plannedSync;
			syncTurn = turn;
			deps.log?.(
				"sync-plan",
				{ key, kind: turn.plan.kind, reason: turn.plan.reason, fresh: turn.freshConversation, history: turn.plan.history.length },
				"info",
			);
			if (existing && turn.plan.kind === "rebuild" && turn.plan.reason === "changed-prefix") {
				// Count ONLY transcript churn (the checkpoint exists but the
				// prefix moved: per-turn context-hook rewrites). Failure-induced
				// rebuilds (invalidReason, unsettled submissions, first-enable
				// missing checkpoints) are transient and must never pin the
				// session to digest.
				const streak = (handoffRuntime?.rebuildStreak.get(key) ?? 0) + 1;
				handoffRuntime?.rebuildStreak.set(key, streak);
				if (streak >= 3 && !existing.sync?.digestFallback) {
					turn.markDigestFallback();
					deps.log?.("sync-churn-fallback", { key, streak }, "warn");
				}
			} else if (turn.plan.kind !== "rebuild") {
				handoffRuntime?.rebuildStreak.delete(key);
			}
			sysPlan = planSyncSys(turn.freshConversation);
			if (sysPlan.capped && !sysCapWarned.has(key)) {
				sysCapWarned.add(key);
				deps.log?.("sysprompt-update-capped", { key, updates: existing?.systemPromptUpdates }, "warn");
			}
			const turnSysPlan = sysPlan;
			try {
				// inputFor hard-fails past the outbound frame budget and the
				// coordinator calls throw on invariants: both must fail the turn
				// visibly, not surface as an unhandled rejection.
				const input: { prompt: string; images?: Array<{ data: string; mimeType: string }>; contextBlock?: { uri: string; text: string } } =
					syncAgyHeld ? syncRequest(false, turnSysPlan) : turn.inputFor(syncRequest(turn.freshConversation, turnSysPlan));
				if (syncAgyHeld) checkPromptFrame(input);
				if (input.contextBlock) delivery = { mode: "sync", trimmed: false, takeover: syncTakeover };
				turn.bound(key);
				turn.dispatching();
				let confirmedSyncConv: string | undefined;
				handle = await deps.driver.run({
					cwd,
					model: agyModel,
					effort,
					mode: config.mode,
					skipPermissions: config.skipPermissions,
					timeoutMin: config.turnTimeoutMin,
					inactivityMin: config.inactivityTimeoutMin,
					conversationId: turn.boundConversationId,
					prompt: input.prompt,
					images: input.images,

					contextBlock: input.contextBlock,
					onSessionBound: ({ sessionId }) => {
						confirmedSyncConv = sessionId;
						if (handle) {
							const meta = turnDispatchMeta.get(handle.outcome);
							if (meta) meta.conversationId = sessionId;
							deps.roundTrips.stampTurnConversation(handle.outcome, sessionId, turnFence);
						}
						turn.adoptBinding(sessionId);
						if (!rotationGuardArmed()) {
							const rec = turn.record();
							if (rec.conversationId && store.set(key, syncRecordForStore({ ...rec, conversationId: rec.conversationId, ...sysRecordFields(false) }), turnWriteOpts())) {
								recordExpectedStoreConv(rec.conversationId, handle);
							}
						}
					},
					onSessionLoadFailed: () => {
						// session/load died: re-plan as a rebuild and ship the whole
						// history to a fresh conversation; the gate re-opens there.
						// The swap prompt is a fresh block into a NEW conversation:
						// re-plan so the settle claims that decision. Keeping the
						// bound plan would land the dead binding's update claim on
						// the new conversation (inflated update count, or a capped
						// plan pinning the new conversation to the old hash).
						sysPlan = planSyncSys(true);
						const fresh = turn.loadFailed(syncRequest(true, sysPlan));
						if (fresh.contextBlock) delivery = { mode: "sync", trimmed: false, takeover: syncTakeover };
						// The swap ships the whole transcript as history (any
						// shape, the agy-only continue included): every user
						// message up to here is delivered, so the steering window
						// opens at this dispatch like other history handoffs.
						mainThrough = messageCount;
						// Re-arm the settle: loadFailed invalidated and re-planned
						// (phase syncing), and the swap prompt below is the turn's
						// real dispatch — without this the settle finds a
						// non-settleable coordinator and forces a second rebuild.
						turn.bound(key);
						turn.dispatching();
						return { prompt: fresh.prompt, contextBlock: fresh.contextBlock, images: fresh.images };
					},
					signal: options?.signal,
				});
				handoffRuntime?.mode.set(key, "sync");
				const syncMeta: TurnDispatchMeta = {
					fence: turnFence,
					...(confirmedSyncConv ? { conversationId: confirmedSyncConv } : {}),
					expectedStoreConv,
				};
				recordTurnDispatchMeta(handle, syncMeta);
				handoffRuntime?.dispatchFence?.set(key, { ...turnFence });
				handoffRuntime?.redeliveryConversation?.delete(key);
				handoffRuntime?.expectedStoreConv?.set(key, expectedStoreConv);
				deps.roundTrips.stampPendingTurn(handle, syncMeta);
			} catch (err) {
				const msg = err instanceof Error ? err.message : String(err);
				deps.log?.("turn-error", { reason: "dispatch-failed", error: msg }, "error");
				end("error", startFailureMessage(err));
				return;
			}
		}
		const wantDigest = config.digest || handoff.forcesDigest;
		const maxChars = ACP_DIGEST_MAX_CHARS;
		// Destination conversation for this dispatch: prefer the confirmed
		// dead-park owner (deadGroupConv) over the originally requested
		// redeliveryConversation so an ACP load-fallback park in B never routes
		// B's result back to A.
		const requestConversation =
			deadGroupConv ??
			redeliveryConversation ??
			(existingMatchesTurnFence() ? existing?.conversationId : undefined) ??
			null;
		// A late delivery into a conversation agy already holds stays digest-less
		// (the digest would re-send context agy has); into a fresh conversation
		// (post-preempt rotation, #33) the late prompt is the FIRST thing agy
		// sees, so the digest must ship with it.
		const digestSkipsLate = late.length > 0 && requestConversation !== null;
		const buildDigest = (cap: number): DigestResult =>
			buildContextDigestResult(context.messages, digestWatermark, {
				bound: Boolean(existing?.conversationId),
				seenSummaryId: existing?.digestSummaryId,
				maxChars: cap,
				end: effectiveRunStart,
				includeLast: digestIncludesTail,
				pinLastUser: digestIncludesTail,
				excludeToolCallIds: excludedHistoryToolCallIds.size > 0 ? excludedHistoryToolCallIds : undefined,
			});
		const digestBuildable =
			!syncTurn && wantDigest && !digestSkipsLate && (!resume || foreignResume);
		const digestRes = digestBuildable ? buildDigest(maxChars) : undefined;
		const digestFinal = digestRes?.text;
		if (!syncTurn)
			deps.log?.(
				"digest",
				{
					engine: "acp",
					bound: Boolean(existing?.conversationId),
					maxChars,
					bytes: digestFinal ? Buffer.byteLength(digestFinal, "utf8") : 0,
					windowStart: digestRes?.windowStart,
					windowEnd: digestRes?.windowEnd,
					deliveredFrom: digestRes?.deliveredFrom,
					shipped: Boolean(digestFinal),
				},
				"info",
			);
		// The delivered summary id persists only when a digest actually shipped:
		// late/resume/budget-skipped turns carry the previous id forward so the
		// summary is not lost to a turn that never delivered it.
		if (digestFinal) {
			const deliveredIdx = findLastCompactionIdx(context.messages);
			settleSummaryId = deliveredIdx >= 0 ? compactionFingerprint(context.messages[deliveredIdx]) : undefined;
		}
		const rawSysPrompt = config.systemPrompt ? getCurrentSystemPrompt(context.messages) || undefined : undefined;
		if (!syncTurn) {
			sysPlan = planSystemPrompt({
				enabled: Boolean(config.systemPrompt),
				current: rawSysPrompt,
				bound: Boolean(existing?.conversationId),
				storedHash: existing?.systemPromptHash,
				storedUpdates: existing?.systemPromptUpdates,
				// Late strands and resume/takeover seeds are synthetic prompts,
				// and a redelivery or fence-mismatched destination is not the
				// bound conversation: the update waits for the next plain user
				// turn into the bound conversation itself.
				plain: !resume && late.length === 0 && requestConversation !== null && requestConversation === existing?.conversationId,
			});
			if (sysPlan.capped && !sysCapWarned.has(key)) {
				sysCapWarned.add(key);
				deps.log?.("sysprompt-update-capped", { key, updates: existing?.systemPromptUpdates }, "warn");
			}
		}
		const shipSys = sysPlan !== undefined && (sysPlan.ship === "fresh" || sysPlan.ship === "update");
		const sysPrompt = shipSys ? rawSysPrompt : undefined;
		const omitCurrentInputForForeignRedelivery =
			late.length > 0 &&
			requestConversation !== null &&
			(handoffArmedAtStart || existing?.conversationId !== requestConversation);
		// Use the same inclusion decision for the prompt, images and receipt.
		// A late result by itself does not acknowledge any new user input.
		if (!omitCurrentInputForForeignRedelivery && hasEffectiveCurrentUserInput) mainThrough = messageCount;
		const runImages = [
			...(omitCurrentInputForForeignRedelivery ? [] : effectiveImages),
			...late.flatMap((l) => l.images ?? []),
		];
		if (digestFinal) delivery = { mode: "digest", trimmed: !!digestRes?.trimmed, takeover: digestIncludesTail };
		let fallbackDelivery: HistoryDelivery | undefined;
		const acpFallback =
			!syncTurn && requestConversation && (!resume || foreignResume) && late.length === 0
				? (() => {
						const fbSys = config.systemPrompt
							? getCurrentSystemPrompt(context.messages) || undefined
							: undefined;
						const freshDigest = wantDigest
							? buildContextDigestResult(context.messages, 0, {
									bound: false,
									maxChars: ACP_DIGEST_MAX_CHARS,
									end: effectiveRunStart,
									includeLast: digestIncludesTail,
									pinLastUser: digestIncludesTail,
									excludeToolCallIds: excludedHistoryToolCallIds.size > 0 ? excludedHistoryToolCallIds : undefined,
								})
							: null;
						if (freshDigest?.text) fallbackDelivery = { mode: "digest", trimmed: freshDigest.trimmed, takeover: digestIncludesTail };
						// Both features off: the variant would equal the plain prompt.
						if (!fbSys && !freshDigest?.text) return undefined;
						return {
							// A failed load lands in a conversation holding nothing:
							// the takeover prompt must not claim agy's own history.
							prompt:
								buildFullPrompt(fbSys, "", handoff.loadFailurePrompt ?? deliveredPrompt, { codemodeOnly: codemodeNote, codemodeMixed: codemodeMixedNote, acpToolsDirect }),
							contextBlock: freshDigest?.text
								? {
										uri: `urn:pi-bridge:context-digest/fresh/${messageCount}`,
										text: `${FRESH_DIGEST_PREAMBLE}\n\n${freshDigest.text}`,
									}
								: undefined,
						};
					})()
				: undefined;
		// Late delivery keeps the context-free framing only when agy already
		// holds the conversation; a fresh conversation gets the full composition
		// (system prompt + digest) with the late results appended (#33).
		const freshLate = late.length > 0 && requestConversation === null;
		const fullPrompt =
			(late.length > 0 && !freshLate
				? buildLateResultPrompt(late, omitCurrentInputForForeignRedelivery ? undefined : deliveredPrompt || undefined)
				: buildFullPrompt(sysPrompt, "", deliveredPrompt, {
						codemodeOnly: codemodeNote,
						codemodeMixed: codemodeMixedNote,
						acpToolsDirect,
						freshDigest: !existing?.conversationId,
						// Inert unless sysPrompt is set (update ship): the preamble
						// swap only applies inside a shipped block.
						sysPromptUpdate: sysPlan?.ship === "update",
					}) + (freshLate ? `\n\n${buildLateResultPrompt(late)}` : ""));
		if (!syncTurn) {
			try {
				let confirmedDigestConv: string | undefined;
				handle = await dispatch({
					noToolParks: ephemeral,
					cwd,
					model: agyModel,
					effort,
					mode: config.mode,
					skipPermissions: config.skipPermissions,
					timeoutMin: config.turnTimeoutMin,
					inactivityMin: config.inactivityTimeoutMin,
					conversationId: requestConversation,
					prompt: fullPrompt,
					images: runImages.length > 0 ? runImages : undefined,

					fallback: acpFallback,
					onSessionBound: ({ sessionId, fresh }) => {
						confirmedDigestConv = sessionId;
						if (acpFallback && fresh && sessionId !== requestConversation) delivery = fallbackDelivery;
						if (foreignResume && acpFallback && fresh && sessionId !== requestConversation) {
							adoptedFallbackConv = sessionId;
							// The adopted replacement received the as-if-fresh variant
							// (full system prompt block): claim that for the new
							// conversation, not the dead binding's stored values.
							sysPlan = planSystemPrompt({
								enabled: Boolean(config.systemPrompt),

								current: rawSysPrompt,
								bound: false,
								storedHash: undefined,
								storedUpdates: undefined,
								plain: false,
							});
							// The fallback digest ignores the delivered summary id, so
							// any compaction summary shipped with it.
							const summaryIdx = acpFallback.contextBlock ? findLastCompactionIdx(context.messages) : -1;
							if (summaryIdx >= 0) settleSummaryId = compactionFingerprint(context.messages[summaryIdx]);
						}
						if (handle) {
							const meta = turnDispatchMeta.get(handle.outcome);
							if (meta) meta.conversationId = sessionId;
							deps.roundTrips.stampTurnConversation(handle.outcome, sessionId, turnFence);
						}
					},
					contextBlock: digestFinal
						? {
								uri: `urn:pi-bridge:context-digest/${messageCount}`,
								text: `${digestPreamble(Boolean(existing?.conversationId))}\n\n${digestFinal}`,
							}
						: undefined,
					signal: options?.signal,
				});
				if (!ephemeral) {
					handoffRuntime?.mode.set(key, "digest");
					const digestMeta: TurnDispatchMeta = {
						fence: turnFence,
						...(confirmedDigestConv ? { conversationId: confirmedDigestConv } : {}),
						...(redeliveryConversation !== undefined ? { redeliveryConversation } : {}),
						expectedStoreConv,
					};
					recordTurnDispatchMeta(handle, digestMeta);
					handoffRuntime?.dispatchFence?.set(key, { ...turnFence });
					handoffRuntime?.expectedStoreConv?.set(key, expectedStoreConv);
					if (redeliveryConversation !== undefined) {
						handoffRuntime?.redeliveryConversation?.set(key, redeliveryConversation);
					} else {
						handoffRuntime?.redeliveryConversation?.delete(key);
					}
					deps.roundTrips.stampPendingTurn(handle, digestMeta);
				}
				digestDispatched = true;
			} catch (err) {
				const msg = err instanceof Error ? err.message : String(err);
				restoreMainSteerOnFailure();
				// Release stranded claims and unclaim dead tombstones: the delivery
				// never reached the driver, so a retry must re-check fences and
				// ownership metadata and still find them undelivered.
				for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
				unclaimClaimedDead();
				deps.log?.("turn-error", { reason: "driver-start-failed", error: msg }, "error");
				end("error", startFailureMessage(err));
				return;
			}
		}
	}

	if (!handle) {
		// Unreachable in practice: every non-finalized path above dispatched a
		// turn. Fail visibly instead of arguing with the type checker.
		for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
		unclaimClaimedDead();
		end("error", "agy turn was not dispatched");
		return;
	}

	ensureStarted(stream, blocks);
	const diffCtx = new TurnDiffContext(createExecGitOps());
	// Background latch: one WaitMsBeforeAsync-shaped native call this turn is
	// enough; the watcher arms at the settled end, filtered by turnStartMs so
	// the cumulative task dir never re-reports older turns' logs.
	const turnStartMs = Date.now();
	let nativeBackgroundSeen = false;
	let dispatchEvidence!: Dispatch;
	const feats: ActivityFeatures = {
		roundTrips: deps.roundTrips,
		onNativeEvent: deps.onNativeEvent,
		onBackgroundArg: () => {
			nativeBackgroundSeen = true;
		},
		roster: deps.roster,
		log: deps.log,
	};

	const drainTurn = async (h: TurnHandle, through: number | undefined): Promise<"parked" | undefined> => {
		const turnFeats: ActivityFeatures = { ...feats, turnHandle: h };
		dispatchEvidence = owner.resume(h);
		passFailure ??= owner.failure(h);
		for (;;) {
			const activity = await h.next();
			if (!activity) break;
			dispatchEvidence.observe(activity);
			const consumed = consumeActivity(stream, blocks, activity, diffCtx, cwd, turnFeats);
			if (consumed === "unowned") {
				// Review R6: agy's request lost its pending entry before pi saw it
				// (disconnect, timeout). Stop: close the turn (its settle runs the
				// normal failure bookkeeping) and fail the pass explicitly; nothing
				// after this point is emitted.
				passFailure ??= UNCONFIRMED_TOOL_STOP_MESSAGE;
				await closeOwnerTurn(deps.driver, h.outcome, "unowned-tool-call");
				return;
			}
			if (consumed === "parked") {
				owner.park(h, blocks.partial.content, dispatchEvidence, through, passFailure);
				return "parked";
			}
		}
	};
	if ((await drainTurn(handle, mainThrough)) === "parked") {
		reportDelivery();
		commitClaimedDead();
		// A park proves agy got the prompt and is working in this conversation.
		// Persist a first-turn binding now: otherwise a first-ever turn that
		// parks and then dies (failed continuation, process restart) leaves no
		// record, and the retry-dropped tail (issue #8) has nothing to resume
		// into. Only when no record exists: an unbound run() cannot have
		// recreated a conversation, so the snapshot id is the real one.
		if (
			!ephemeral &&
			!rotationGuardArmed() &&
			!isForeignRedelivery() &&
			(syncTurn || !existing || adoptedFallbackConv || (latchSync && latchSync !== existing?.sync))
		) {
			// An adopted load-failure replacement (bound foreign resume) binds
			// here too: the old id names a conversation agy could not load.
			const parkedConv = adoptedFallbackConv ?? deps.driver.snapshot().conversationId;
			if (parkedConv) {
				if (syncTurn) {
					// Sync persists the zeroed contract with the adopted binding;
					// a rebuild that parked already carried the compaction summary
					// as history, so the latch has no second consumer.
					syncTurn.adoptBinding(parkedConv);
					const rec = syncTurn.record();
					if (rec.conversationId) {
						const persisted = store.set(
							key,
							syncRecordForStore({ ...rec, conversationId: rec.conversationId, ...sysRecordFields(true) }),
							turnWriteOpts(
								syncTurn.freshConversation
									? (committed) => {
											if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, handoffGenAtStart);
										}
									: undefined,
							),
						);
						if (persisted) recordExpectedStoreConv(rec.conversationId, handle);
					}
				} else {
					const persisted = store.set(
						key,
						{
							conversationId: parkedConv,
							lastStepIdx: -1,
							lastMessageCount: nextCount,
							digestBoundary: nextBoundary,
							digestSummaryId: settleSummaryId,
							...sysRecordFields(true),
							...(latchSync ? { sync: latchSync } : {}),
						},
						turnWriteOpts(
							compactionHandoff
								? (committed) => {
										if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, handoffGenAtStart);
									}
								: undefined,
						),
					);
					if (persisted) recordExpectedStoreConv(parkedConv, handle);
				}
			}
		} else if (!ephemeral && !rotationGuardArmed() && !isForeignRedelivery() && sysPlan?.ship === "update" && existing?.conversationId) {
			// A bound digest turn that shipped an update block parked: the park
			// proves the prompt reached the conversation, so claim the update
			// now and the continuation settle never re-ships it (issue #45).
			// Spread the live record, not the turn-start snapshot.
			const parkedConv = deps.driver.snapshot().conversationId;
			const current = store.get(key);
			if (parkedConv === existing.conversationId && current?.conversationId === parkedConv) {
				store.set(key, { ...current, ...sysRecordFields(true) }, turnWriteOpts());
			}
		}
		return;
	}

	let outcome = await handle.outcome;
	const interrupted = owner.interrupt(outcome, context.messages, mainThrough);
	if (interrupted && !outcome.aborted) passFailure ??= UNCERTAIN_PROMPT_STOP;
	if (promptNotAccepted(outcome)) {
		// Setup failed or ACP rejected the prompt before work. Re-check
		// fences and live ownership on retry instead of losing the result.
		for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
		unclaimClaimedDead();
	} else {
		commitClaimedDead();
	}
	if (outcome.conversationId) {
		deps.roundTrips.stampTurnConversation(handle.outcome, outcome.conversationId, turnFence);
	}

	// turn that demonstrably worked (it parked, so a model step arrived) on
	// the plain retryable error path: "conversation is dead" would be wrong
	// for a first turn, and deleting a park-time binding (issue #8) would
	// strip the retry of its conversation.
	// Claiming stranded results can supply the conversation and tighten
	// the fence. Resolve both again after the sweep, not just at settle.
	const deliveryConversation = () =>
		outcome.conversationId ??
		deadGroupConv ??
		redeliveryConversation ??
		(existingMatchesTurnFence() ? existing?.conversationId : undefined) ??
		null;
	const steersMatchConv = (conv: string | null): boolean => {
		if (!conv || !steered.length || rotationGuardArmed() || isForeignRedelivery() || !existingMatchesTurnFence()) return false;
		const live = store.getChecked(key);
		return live.ok && fencesCompatible(store.currentFence(), turnFence) &&
			(live.session === null ? expectedStoreConv === null : live.session.conversationId === conv);
	};
	// A user cancellation must stop delivery, but an error/drop in the old
	// conversation A must not discard queued input meant for A's replacement.
	const hasDetachedSteers =
		!interrupted && !ephemeral &&
		isContinuation &&
		!steerLedFresh &&
		steered.length > 0 &&
		!steersMatchConv(deliveryConversation()) &&
		!outcome.aborted &&
		!options?.signal?.aborted;

	// Issue #16: agy streams the account quota notice as agent text and ends
	// the turn OK; settle it as a retryable error so provider failover fires.
	// A logged-out account can settle the same way and fails fast instead
	// (upstream 1.20.0). Since upstream 1.20.2 turns with thought/tool
	// activity are checked too, under stricter gates (classifySettledNotice).
	// The binding is untouched below: the conversation itself is healthy,
	// unlike the silentDrop signature above.
	// A notice after a possibly effectful tool (afterEffectfulTool) is a
	// delivered turn that failed: agy acted on the prompt, so it settles like
	// an OK turn (watermark, sync checkpoint, steer cursor) and the failure
	// becomes the pass's result (passFailure). Holding the watermark or
	// requeueing the steer would replay the executed work into the next
	// deliberate prompt; input the dispatch never carried is held instead
	// (holdSteers).
	let oldTurnNotice = false;
	let oldTurnExecuted = false;
	const settleAsExecutedNotice = (notice: SettledNotice): void => {
		passFailure ??= notice.errorMessage;
	};
	if (outcome.status === "OK" && !outcome.aborted) {
		const notice = classifySettledNotice({ response: outcome.response, ...dispatchEvidence });
		if (notice) {
			oldTurnNotice = true;
			deps.log?.("turn-error", { reason: notice.reason, ...notice.log }, "error");
			if (notice.afterEffectfulTool) {
				// Also with detached steers: they still route to the current
				// destination below, and this failure stays the result.
				oldTurnExecuted = true;
				settleAsExecutedNotice(notice);
			} else if (!hasDetachedSteers) {
				restoreMainSteerOnFailure();
				end("error", notice.errorMessage);
				return;
			}
		}
	}
	if (
		outcome.status === "OK" &&
		!outcome.aborted &&
		outcome.promptAttempted !== false &&

		(!oldTurnNotice || oldTurnExecuted)
	) {
		owner.confirm(mainThrough);
		reportDelivery();
	}
	// Gap closer: the result landed while the turn was still live (reentry
	// above), the turn ended, and the model never polled. Same strand, same
	// fix: sweep and deliver as a late run in the same conversation. Single
	// shot: claims are single-use, so a re-delivered strand cannot reappear
	// here; a late run that parks hands recovery to the next pi pass.
	// A late-start failure must invalidate the sync contract below: its
	// checkpoint would claim the steer agy never received (windowUndelivered).
	let detachedSteerSettled = false;
	const oldTurnHealthy = outcome.status === "OK" && !oldTurnNotice;
	if (!ephemeral && isContinuation && !outcome.aborted && !options?.signal?.aborted && (oldTurnHealthy || hasDetachedSteers)) {
		const strandAnchor: StrandAnchor = {
			conversationId: deliveryConversation() ?? undefined,
			fence: turnFence,
			outcome: handle.outcome,
		};
		const { results: more, held } = steerLedFresh || !oldTurnHealthy
			? { results: [], held: [] }
			: collectStranded(strandAnchor);
		if (held.length > 0) {
			logUnconfirmed(held, "post-turn-strand-sweep");
			passFailure ??= UNCONFIRMED_TOOL_STOP_MESSAGE;
		}
		// Steered messages join the same late run: pi delivered them into the
		// context while the turn was parked and the reentry pass sent nothing
		// to agy, so this sweep is the only delivery window left.
		if (!steerLedFresh && (more.length > 0 || steered.length > 0)) {
			const conv = deliveryConversation();
			// Never deliver steered user input (text or images) to a stale or
			// foreign conversation after a clear, compaction rotation, or peer
			// rebind/unbind: route it independently to the current destination
			// instead, because holding a watermark alone cannot trigger another turn.
			const canDeliverSteersToConv = oldTurnHealthy && steersMatchConv(conv);
			const attachedSteers = canDeliverSteersToConv ? steered : [];
			const detachedSteers = steered.length > 0 && !canDeliverSteersToConv ? steered : [];
			if (more.length > 0 || attachedSteers.length > 0) {
				const steerText = attachedSteers.map((s) => s.text).filter(Boolean).join("\n\n");
				const latePrompt = more.length > 0 ? buildLateResultPrompt(more, steerText || undefined) : steerText;

				const moreImages = [...more.flatMap((s) => s.images ?? []), ...attachedSteers.flatMap((s) => s.images)];
				deps.log?.(
					"steered-redelivery-turn",
					{ tools: more.map((s) => s.name), steered: attachedSteers.length, conversation: conv },
					"info",
				);
				if (!conv) {
					// Unbindable: a brand-new conversation would answer the steer with
					// zero context. Release the claims and hold the steer for the next
					// dispatch.
					for (const l of more) if (l.callId) deps.roundTrips.unclaim(l.callId);
					windowUndelivered = true;
					holdSteers(attachedSteers);
					deps.log?.("turn-warning", { reason: "steer-redelivery-unbound", steered: attachedSteers.length }, "warn");
				} else {

					const attachedPrecedesNonUserTail =
						attachedSteers.length > 0 && attachedSteers[attachedSteers.length - 1].index < context.messages.length - 1;
					try {
						let confirmedLateConv: string | undefined;
						let lateHandle: TurnHandle | undefined;
						lateHandle = await dispatch({
							cwd,
							model: agyModel,
							effort,
							mode: config.mode,
							skipPermissions: config.skipPermissions,
							timeoutMin: config.turnTimeoutMin,
							inactivityMin: config.inactivityTimeoutMin,
							conversationId: conv,
							prompt: latePrompt,
							images: moreImages.length > 0 ? moreImages : undefined,
							onSessionBound: ({ sessionId }) => {
								confirmedLateConv = sessionId;
								if (lateHandle) {
									const meta = turnDispatchMeta.get(lateHandle.outcome);
									if (meta) meta.conversationId = sessionId;
									deps.roundTrips.stampTurnConversation(lateHandle.outcome, sessionId, turnFence);
								}
							},
							signal: options?.signal,
						});
						const lateMeta: TurnDispatchMeta = {
							fence: turnFence,
							...(confirmedLateConv ? { conversationId: confirmedLateConv } : {}),
							...(redeliveryConversation !== undefined ? { redeliveryConversation } : {}),
							expectedStoreConv,
						};
						recordTurnDispatchMeta(lateHandle, lateMeta);
						deps.handoffRuntime?.dispatchFence?.set(key, { ...turnFence });
						deps.handoffRuntime?.expectedStoreConv?.set(key, expectedStoreConv);
						if (redeliveryConversation !== undefined) {
							deps.handoffRuntime?.redeliveryConversation?.set(key, redeliveryConversation);
						}
						deps.roundTrips.stampPendingTurn(lateHandle, lateMeta);
						if (attachedSteers.length > 0) steersHandled = true;
						const attachedThrough = attachedSteers.at(-1)?.index;
						const through = attachedThrough === undefined ? undefined : attachedThrough + 1;
						if ((await drainTurn(lateHandle, through)) === "parked") {
							return;
						}
						outcome = await lateHandle.outcome;
						if (owner.interrupt(outcome, context.messages, through)) {
							if (outcome.aborted) end("aborted", "Operation aborted");
							else end("error", UNCERTAIN_PROMPT_STOP);
							return;
						}
						if (promptNotAccepted(outcome)) {
							for (const l of more) if (l.callId) deps.roundTrips.unclaim(l.callId);
						}
						if (outcome.conversationId) {
							deps.roundTrips.stampTurnConversation(lateHandle.outcome, outcome.conversationId, turnFence);
						}
						// Every late outcome classifies, steered or not: a stranded-result
						// run can hit quota, auth, or a backend notice like any turn.
						const lateNotice =
							outcome.status === "OK" && !outcome.aborted
								? classifySettledNotice({ response: outcome.response, ...dispatchEvidence })
								: undefined;
						if (attachedSteers.length > 0) {
							const steerUnserved =
								outcome.status !== "OK" ||
								outcome.aborted ||
								(lateNotice !== undefined && !lateNotice.afterEffectfulTool);
							if (steerUnserved) {
								holdSteers(attachedSteers);
							} else {
								owner.confirm(through);
							}
						}
						if (lateNotice) {
							deps.log?.("turn-error", { reason: lateNotice.reason, ...lateNotice.log }, "error");
							if (lateNotice.afterEffectfulTool) {
								settleAsExecutedNotice(lateNotice);
							} else {
								end("error", lateNotice.errorMessage);
								return;
							}
						}
					} catch (err) {
						const msg = err instanceof Error ? err.message : String(err);
						// Release the claims so the next pass can retry the delivery.
						for (const l of more) if (l.callId) deps.roundTrips.unclaim(l.callId);
						// A steer has no registry to re-arm, only the digest window: hold
						// the watermark AND the boundary fingerprint at the first
						// undelivered message, or the next turn reads the mismatched
						// boundary as a mutated transcript and resets to full history.
						windowUndelivered = true;
						holdSteers(attachedSteers);
						deps.log?.(
							"turn-error",
							{ reason: "redelivery-start-failed", error: msg },
							"error",
						);
						if (err instanceof OutboundFrameBudgetError || attachedPrecedesNonUserTail) {
							end("error", startFailureMessage(err));
							return;
						}
					}
				}
			}
			// Route undelivered steers to the current session destination independently
			// of A's result so a peer unbind/rebind, store clear, or compaction rotation
			// never drops the user's queued message.
			if (detachedSteers.length > 0 && !options?.signal?.aborted && !outcome.aborted) {
				const curLookup = store.getChecked(key);
				if (!curLookup.ok) {
					holdSteers(detachedSteers);
					deps.log?.("steer-redelivery-deferred", { reason: "corrupt-store", steered: detachedSteers.length }, "warn");
					end("error",
						"Session store is unreadable; queued user message was preserved and can be retried after repairing sessions.json.",
					);
					return;
				} else {
					const curExisting = curLookup.session;
					const curFence = curLookup.fence;
					const curTargetConv = curExisting?.conversationId ?? null;
					let curExpectedStoreConv: string | null = curTargetConv;
					const curHandoffArmed = Boolean(deps.pendingCompactionHandoff?.has(key));
					const curHandoffGen = deps.pendingCompactionHandoff
						? getHandoffGeneration(deps.pendingCompactionHandoff, key)
						: 0;
					const curCompactionHandoff = curHandoffArmed && !curTargetConv;
					const curRotationGuardArmed = (): boolean => {
						if (!deps.pendingCompactionHandoff?.has(key)) return false;
						if (!curHandoffArmed) return true;
						return getHandoffGeneration(deps.pendingCompactionHandoff, key) !== curHandoffGen;
					};
					const curWriteOpts = (onSettled?: (committed: boolean) => void): SessionWriteOptions => ({
						clearEpoch: curFence.clearEpoch,
						clearId: curFence.clearId,
						target: curFence.target,
						expectedConversationId: curExpectedStoreConv,
						...(onSettled ? { onSettled } : {}),
					});
					const curExcludedIds = new Set<string>(excludedHistoryToolCallIds);
					for (const r of results) {
						const origin = resolvedParkOrigins.get(r.toolCallId);
						const originConv = origin?.conversationId ?? conv ?? undefined;
						if (
							!fencesCompatible(curFence, origin?.fence) ||
							(curHandoffArmed && originConv !== undefined) ||
							(originConv !== undefined && originConv !== curTargetConv)
						) {
							curExcludedIds.add(r.toolCallId);
						}
					}
					const oldHandleOutcomeId = outcomeIdOf(handle.outcome);
					for (const m of context.messages) {
						if (m.role !== "toolResult") continue;
						const resolvedOrigin = deps.roundTrips.resolvedOrigin(m.toolCallId, curFence.target);
						if (resolvedOrigin) {
							const resolvedConv = resolvedOrigin.conversationId ?? resolvedOrigin.redeliveryConversation;
							if (
								resolvedOrigin.ownerOutcomeId === oldHandleOutcomeId ||
								!fencesCompatible(curFence, resolvedOrigin.fence) ||
								(curHandoffArmed && (resolvedConv !== undefined || resolvedOrigin.expectedStoreConv !== undefined)) ||
								(resolvedConv !== undefined && resolvedConv !== curTargetConv) ||
								(resolvedConv === undefined &&
									resolvedOrigin.expectedStoreConv !== undefined &&
									resolvedOrigin.expectedStoreConv !== (curTargetConv ?? null))
							) {
								curExcludedIds.add(m.toolCallId);
							}
						}
						const deadEntry = deps.roundTrips.peekDeadEntry(m.toolCallId);
						if (deadEntry) {
							const deadConv = deadEntry.conversationId ?? deadEntry.redeliveryConversation;
							if (
								!fencesCompatible(curFence, deadEntry.fence) ||
								(curHandoffArmed && deadConv !== undefined) ||
								deadConv !== curTargetConv
							) {
								curExcludedIds.add(m.toolCallId);
							}
						}
						const esc = deps.roundTrips.poll(m.toolCallId);
						if (esc) {
							if (
								!fencesCompatible(curFence, esc.fence) ||
								(curHandoffArmed && esc.conversationId !== undefined) ||
								esc.conversationId !== curTargetConv
							) {
								curExcludedIds.add(m.toolCallId);
							}
						}
						if (
							!resolvedOrigin &&
							!deadEntry &&
							!esc &&
							!resolvedParkOrigins.has(m.toolCallId) &&
							bridgeToolCallIds.has(m.toolCallId)
						) {
							curExcludedIds.add(m.toolCallId);
						}
					}
					const deliveredSteerPrompt = detachedSteers.map((s) => s.text).filter(Boolean).join("\n\n");
					const steerImages = detachedSteers.flatMap((s) => s.images);
					const curRawWatermark = curExisting?.lastMessageCount ?? 0;
					const curStoredBoundary = curExisting?.digestBoundary;
					const curBoundaryTrusted =
						curRawWatermark === 0 ||
						curStoredBoundary === undefined ||
						curStoredBoundary === boundaryFingerprint(context.messages[curRawWatermark - 1]);
					const curWatermark = curRawWatermark > 0 && curBoundaryTrusted ? curRawWatermark : 0;
					const curWantDigest = config.digest || curCompactionHandoff;
					const curDigestRes = curWantDigest
							? buildContextDigestResult(context.messages, curWatermark, {
									bound: Boolean(curTargetConv),
									seenSummaryId: curExisting?.digestSummaryId,
									maxChars: ACP_DIGEST_MAX_CHARS,
									end: detachedSteers[0].index,
									excludeToolCallIds: curExcludedIds.size > 0 ? curExcludedIds : undefined,
								})
							: undefined;
					const curDigest = curDigestRes?.text;
					const curSettleSummaryId = curDigest
						? (() => {
								const idx = findLastCompactionIdx(context.messages);
								return idx >= 0 ? compactionFingerprint(context.messages[idx]) : undefined;
							})()
						: curExisting?.digestSummaryId;
					const curGateOpen = config.systemPrompt && !curTargetConv;
					const curRawSysPrompt = curGateOpen ? getCurrentSystemPrompt(context.messages) || undefined : undefined;
					// The detached steer keeps the fresh-only gate (a bound update
					// waits for the next plain user turn); its writes carry the
					// system-prompt claim so they never reset the baseline (#45).
					const curSysPlan = planSystemPrompt({
						enabled: Boolean(config.systemPrompt),
						current: config.systemPrompt ? getCurrentSystemPrompt(context.messages) || undefined : undefined,
						bound: Boolean(curTargetConv),
						storedHash: curExisting?.systemPromptHash,
						storedUpdates: curExisting?.systemPromptUpdates,
						plain: false,
					});
					const curSysFields: Pick<AgySession, "systemPromptHash" | "systemPromptUpdates"> = {
						...(curSysPlan.claimHash !== undefined ? { systemPromptHash: curSysPlan.claimHash } : {}),
						...(curSysPlan.claimUpdates !== undefined ? { systemPromptUpdates: curSysPlan.claimUpdates } : {}),
					};
					const curAcpFallback =
						curTargetConv
							? (() => {
									const fbSys = config.systemPrompt
										? getCurrentSystemPrompt(context.messages) || undefined
										: undefined;
									const freshDigest = curWantDigest
										? buildContextDigestResult(context.messages, 0, {
												bound: false,
												maxChars: ACP_DIGEST_MAX_CHARS,
												end: detachedSteers[0].index,
												excludeToolCallIds: curExcludedIds.size > 0 ? curExcludedIds : undefined,
											})
										: null;
									if (!fbSys && !freshDigest?.text) return undefined;
									return {
										prompt:
											buildFullPrompt(fbSys, "", deliveredSteerPrompt, {
												codemodeOnly: codemodeNote,
												codemodeMixed: codemodeMixedNote,
												acpToolsDirect,
											}),
										contextBlock: freshDigest?.text
											? {
													uri: `urn:pi-bridge:context-digest/fresh/${messageCount}`,
													text: `${FRESH_DIGEST_PREAMBLE}\n\n${freshDigest.text}`,
												}
											: undefined,
									};
								})()
							: undefined;
					const curFullPrompt =
						buildFullPrompt(curRawSysPrompt, "", deliveredSteerPrompt, {
							codemodeOnly: codemodeNote,
							codemodeMixed: codemodeMixedNote,
							acpToolsDirect,
							freshDigest: !curTargetConv,
						});
					deps.log?.(
						"steer-routed-current-destination",
						{ steered: detachedSteers.length, conversation: curTargetConv, fromConversation: conv },
						"info",
					);
					const holdDetached = (): void => holdSteers(detachedSteers);
					try {
						let confirmedSteerConv: string | undefined;
						let steerHandle: TurnHandle | undefined;
						steerHandle = await dispatch({
							cwd,
							model: agyModel,
							effort,
							mode: config.mode,
							skipPermissions: config.skipPermissions,
							timeoutMin: config.turnTimeoutMin,
							inactivityMin: config.inactivityTimeoutMin,
							conversationId: curTargetConv,
							prompt: curFullPrompt,
							images: steerImages.length > 0 ? steerImages : undefined,

							fallback: curAcpFallback,
							onSessionBound: ({ sessionId }) => {
								confirmedSteerConv = sessionId;
								if (steerHandle) {
									const meta = turnDispatchMeta.get(steerHandle.outcome);
									if (meta) meta.conversationId = sessionId;
									deps.roundTrips.stampTurnConversation(steerHandle.outcome, sessionId, curFence);
								}
							},
							contextBlock: curDigest
								? {
										uri: `urn:pi-bridge:context-digest/${messageCount}`,
										text: `${digestPreamble(Boolean(curTargetConv))}\n\n${curDigest}`,
									}
								: undefined,
							signal: options?.signal,
						});
						const steerMeta: TurnDispatchMeta = {
							fence: curFence,
							...(confirmedSteerConv ? { conversationId: confirmedSteerConv } : {}),
							expectedStoreConv: curExpectedStoreConv,
						};
						recordTurnDispatchMeta(steerHandle, steerMeta);
						deps.handoffRuntime?.mode.set(key, "digest");
						deps.handoffRuntime?.dispatchFence?.set(key, { ...curFence });
						deps.handoffRuntime?.expectedStoreConv?.set(key, curExpectedStoreConv);
						deps.handoffRuntime?.redeliveryConversation?.delete(key);
						deps.roundTrips.stampPendingTurn(steerHandle, steerMeta);
						steersHandled = true;
						if ((await drainTurn(steerHandle, messageCount)) === "parked") {
							if (!curRotationGuardArmed() && !curExisting) {
								const parkedConv = confirmedSteerConv ?? deps.driver.snapshot().conversationId;
								if (parkedConv) {
									const persisted = store.set(
										key,
										{
											conversationId: parkedConv,
											lastStepIdx: -1,
											lastMessageCount: messageCount,
											digestBoundary: settleBoundary,
											digestSummaryId: curSettleSummaryId,
											...curSysFields,
										},
										curWriteOpts(
											curCompactionHandoff
												? (committed) => {
														if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, curHandoffGen);
													}
												: undefined,
										),
									);
									if (persisted) {
										curExpectedStoreConv = parkedConv;
										const meta = turnDispatchMeta.get(steerHandle.outcome);
										if (meta) meta.expectedStoreConv = parkedConv;
										deps.handoffRuntime?.expectedStoreConv?.set(key, parkedConv);

									}
								}
							}
							return;
						}
						const steerOutcome = await steerHandle.outcome;
						if (owner.interrupt(steerOutcome, context.messages, messageCount)) {
							if (steerOutcome.aborted) end("aborted", "Operation aborted");
							else end("error", UNCERTAIN_PROMPT_STOP);
							return;
						}
						if (steerOutcome.conversationId) {
							deps.roundTrips.stampTurnConversation(steerHandle.outcome, steerOutcome.conversationId, curFence);
						}

						if (steerOutcome.status === "OK" && !steerOutcome.aborted) {
							const steerNotice = classifySettledNotice({ response: steerOutcome.response, ...dispatchEvidence });
							if (steerNotice) {
								deps.log?.("turn-error", { reason: steerNotice.reason, ...steerNotice.log }, "error");
								if (steerNotice.afterEffectfulTool) {
									// agy acted on the steer: settle it as delivered below.
									settleAsExecutedNotice(steerNotice);
								} else {
									holdDetached();
									end("error", steerNotice.errorMessage);
									return;
								}
							}
						}
						if (steerOutcome.status !== "OK" || steerOutcome.aborted) {
							holdDetached();
						} else {
							owner.confirm(messageCount);
						}
						if (steerOutcome.conversationId) {
							if (curExisting?.conversationId && steerOutcome.conversationId !== curExisting.conversationId) {
								if (!curRotationGuardArmed()) {
									store.delete(key, curWriteOpts());
								}
							} else if (steerOutcome.status === "OK" && !steerOutcome.aborted && !curRotationGuardArmed()) {
								const persisted = store.set(
									key,
									{
										conversationId: steerOutcome.conversationId,
										lastStepIdx: -1,
										lastMessageCount: messageCount,
										digestBoundary: settleBoundary,
										digestSummaryId: curSettleSummaryId,
										...curSysFields,
										...(curExisting?.sync?.digestFallback ? { sync: curExisting.sync } : {}),
									},
									curWriteOpts(
										curCompactionHandoff
											? (committed) => {
													if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, curHandoffGen);
												}
											: undefined,
									),
								);
								if (persisted) {
									curExpectedStoreConv = steerOutcome.conversationId;
									const meta = turnDispatchMeta.get(steerHandle.outcome);
									if (meta) meta.expectedStoreConv = steerOutcome.conversationId;
									deps.handoffRuntime?.expectedStoreConv?.set(key, steerOutcome.conversationId);

								}
							}
						}
						outcome = steerOutcome;
						detachedSteerSettled = true;
					} catch (err) {
						holdDetached();
						const msg = err instanceof Error ? err.message : String(err);
						deps.log?.("turn-error", { reason: "steer-redelivery-start-failed", error: msg }, "error");
						end("error", startFailureMessage(err));
						return;
					}
				}
			}
		}
	}
	// A settle that claims delivery must not claim steers no dispatch carried
	// (the old turn failed after effectful tools, so no late run took them).
	if (!outcome.aborted) holdUnhandledSteers();
	// The sync checkpoint hashes this message: match the error pi persists.
	if (passFailure !== undefined) {
		blocks.partial.stopReason = "error";
		blocks.partial.errorMessage = passFailure;
	}
	// Sync settle: the orchestrator owns the record write (zeroed contract),
	// so the digest settle below is bypassed entirely. A continuation of a
	// parked sync turn reconstructs the coordinator from the record (the
	// live re-attach fires no hooks) and marks it dispatched so the two-step
	// settle can terminal. A digest redelivery over a sync-latched session
	// (dead handle, deadIds) settles digest-shaped instead.
	const syncContract =
		syncTurn !== undefined ||
		(isContinuation && !digestDispatched && !ephemeral && deps.handoffRuntime?.mode.get(key) === "sync");
	if (detachedSteerSettled) {
		// Current-destination steer dispatch already settled the store record.
	} else if (syncContract && !ephemeral) {
		try {
			const recon = syncTurn
				? undefined
				: new AcpHistorySync(syncMessages, existing, {
						continuation: isContinuation,
						isBacklogShape: isBacklogUserShape,
					});
			// Only a moved prefix (context-hook rewrite mid-park) means the old
			// conversation can no longer match the transcript. A steered
			// continuation (new-user-during-turn) is NOT divergence: the mid-park
			// steer late-delivers into this conversation, and a failed late start
			// already invalidates through finish() below.
			const divergedContinuation = recon !== undefined && recon.plan.reason === "changed-inflight-prefix";
			let settleSync: AcpHistorySync;
			let result: { settled: "terminal" } | { settled: "invalidated"; reason: string };
			if (divergedContinuation) {
				// The transcript diverged while the turn was parked (for example,
				// a context-paging extension trimmed older turns before the
				// continuation). This continuation still ran on the old ACP
				// conversation, so stamping a terminal checkpoint for the trimmed
				// transcript would pin subsequent turns to that stale conversation.
				// Invalidate instead so the next user turn rebuilds fresh.
				recon.invalidate(recon.plan.reason);
				const convId = outcome.conversationId ?? existing?.conversationId ?? null;
				if (convId) recon.adoptBinding(convId);
				settleSync = recon;
				result = { settled: "invalidated", reason: recon.plan.reason };
			} else {
				if (recon) {
					recon.bound(key);
					recon.dispatching();
					settleSync = recon;
				} else {
					settleSync = syncTurn!;
				}
				result = settleSync.finish(
					{
						// A late-start failure leaves its strands and steers undelivered:
						// a terminal checkpoint would claim them. Invalidate so the next
						// turn re-plans and the rebuild re-ships them.
						ok: outcome.status === "OK" && !windowUndelivered,
						conversationId: outcome.conversationId ?? null,
						aborted: outcome.aborted,
						promptAttempted: outcome.promptAttempted,
						promptTerminal: outcome.promptTerminal,
					},
					blocks.partial,
					// Held steers stay outside the checkpoint (holdSteers).
					heldFrom === undefined
						? syncMessages
						: context.messages.slice(0, heldFrom).filter((m) => !syncExcluded?.has(m)),
					existing?.conversationId,
				);
			}
			deps.log?.(
				"sync-settle",
				{
					key,
					settled: result.settled,
					...("reason" in result ? { reason: result.reason } : {}),
					conversation: outcome.conversationId,
				},
				"info",
			);
			const record = settleSync.record();
			if (record.conversationId && !rotationGuardArmed() && !isForeignRedelivery()) {
				const persisted = store.set(
					key,
					syncRecordForStore({
						...record,
						conversationId: record.conversationId,
						...sysRecordFields(outcome.status === "OK" && !outcome.aborted),
					}),
					turnWriteOpts(
						settleSync.freshConversation
							? (committed) => {
									if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, handoffGenAtStart);
								}
							: undefined,
					),
				);
				if (persisted) recordExpectedStoreConv(record.conversationId, handle);
			}
		} catch (err) {
			// A settle invariant failure must not surface as an unhandled
			// rejection (the caller is void): dropping the record forces a
			// named rebuild next turn, the safe direction.
			deps.log?.("sync-settle-failed", { key, error: err instanceof Error ? err.message : String(err) }, "error");
			if (!rotationGuardArmed() && !isForeignRedelivery()) store.delete(key, turnWriteOpts());
		}
	} else if (!ephemeral && outcome.conversationId) {
		// A different id than the stored one means the driver recreated the
		// conversation during ACP session load. The recreated conversation has seen
		// NOTHING, so the record's watermark would starve the digest forever and
		// its bound id would keep the sysPrompt gate closed. Drop the record:
		// the next turn resumes from watermark 0 with the gate re-armed (issue
		// #1). The recreation turn itself is past the gate, so it is the
		// documented residual; recovery starts on the next turn. Exception: an
		// adopted foreign-resume fallback received the full fresh history, so
		// an OK outcome persists it below with the delivered boundary.
		// Never treat an intentional redelivery into a known old conversation as
		// driver recreation of a newer bound conversation.
		if (isForeignRedelivery()) {
			deps.log?.("rotation-binding-deferred", { conversation: outcome.conversationId, key }, "info");
		} else if (
			existing?.conversationId &&
			outcome.conversationId !== existing.conversationId &&
			!(outcome.conversationId === adoptedFallbackConv && outcome.status === "OK" && !outcome.aborted)
		) {
			if (!rotationGuardArmed()) {
				store.delete(key, turnWriteOpts());
			}
		} else if (outcome.status === "OK" && !outcome.aborted) {
			if (rotationGuardArmed()) {
				deps.log?.("rotation-binding-deferred", { conversation: outcome.conversationId, key }, "info");
			} else {
				const persisted = store.set(
					key,
					{
						conversationId: outcome.conversationId,
						lastStepIdx: -1,
						lastMessageCount: nextCount,
						digestBoundary: nextBoundary,
						digestSummaryId: settleSummaryId,
						...sysRecordFields(true),
						// The digest latch must survive digest turns (store.set
						// replaces the record), or the gate re-opens next turn and
						// the session alternates rebuild/digest forever.
						...(latchSync ? { sync: latchSync } : {}),
					},
					turnWriteOpts(
						compactionHandoff
							? (committed) => {
									if (committed) consumeHandoffGeneration(deps.pendingCompactionHandoff, key, handoffGenAtStart);
								}
							: undefined,
					),
				);
				if (persisted) recordExpectedStoreConv(outcome.conversationId, handle);
			}
		}
		// A failed or aborted turn on the SAME conversation keeps the pre-turn
		// record: whether the prompt actually landed in agy's DB is not
		// observable from here. Keeping the watermark re-delivers the missed
		// turn in the next digest (bounded by the digest cap); advancing it
		// would starve the conversation of context it may never have received.
	}
	if (outcome.aborted) {
		if (!interrupted && !detachedSteerSettled) restoreMainSteerOnFailure();
		end("aborted", "Operation aborted");
		return;
	}
	if (outcome.status === "ERROR") {
		if (!interrupted && !detachedSteerSettled) restoreMainSteerOnFailure();
		end("error", (outcome.error && authFailureMessage(outcome.error)) || (outcome.error ?? "agy turn failed"));
		return;
	}
	if (!ephemeral && nativeBackgroundSeen && outcome.conversationId) {
		deps.onNativeBackground?.({ conversationId: outcome.conversationId, turnStartMs });
		deps.log?.("native-background-arm", { conversation: outcome.conversationId, turnStartMs }, "info");
	}
	if (passFailure !== undefined) {
		end("error", passFailure);
		return;
	}
	if (!dispatchEvidence.sawText && outcome.response) {
		const needsSep = blocks.textIdx !== null && textAt(blocks.partial, blocks.textIdx).text.length > 0;
		appendText(stream, blocks, needsSep ? `\n\n${outcome.response}` : outcome.response);
	}
	if (blocks.textIdx === null && blocks.thinkingIdx === null) {
		ensureTextOpen(stream, blocks);
	}
	// Multi-inference billing sums in usage.input + usage.cacheRead can exceed
	// model.contextWindow even when live occupancy (totalTokens) is well under
	// the window. Clamp before emitting stop so pi-ai's isContextOverflow()
	// Case 2 does not trigger a phantom overflow compaction on a healthy turn.
	clampOverflowUsage(blocks.partial.usage, model.contextWindow);
	end("stop");
}

/** Build the session's ACP streamSimple closure. */
export function createStreamSimple(
	deps: StreamSimpleDeps,
): (model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) => AssistantMessageEventStream {
	const { entries, store, roundTrips } = deps;
	// Per-provider handoff runtime: the park-time mode latch (continuations
	// must settle under the same contract as the parked turn) and the churn
	// gate's consecutive-rebuild counter, both keyed by session key.
	const handoffRuntime = {
		mode: new Map<string, "digest" | "sync">(),
		rebuildStreak: new Map<string, number>(),
		dispatchFence: new Map<string, SessionFence>(),
		redeliveryConversation: new Map<string, string>(),
		expectedStoreConv: new Map<string, string | null>(),
	};

	return function streamSimple(model, context, options) {
		const stream = createAssistantMessageEventStream();

		// Short-circuit pi-observational-memory background workers.
		// Observational memory workers declare caller-scoped tools (record_observations,
		// record_reflections, drop_observations). Antigravity models run in a closed backend
		// process with their own tool execution loop and do not support caller-scoped tools.
		// If dispatched to agy, the model sees tool instructions without tools and enters
		// an autonomous loop searching the disk for their implementation.
		// Returning a clean stop with empty content triggers OM's empty-observer backoff,
		// preventing high-frequency retries on subsequent turns.
		if (isObservationalMemoryContext(context)) {
			if (!warnedObservationalMemoryMismatch) {
				warnedObservationalMemoryMismatch = true;
				deps.log?.(
					"turn-warning",
					{
						reason: "observational-memory-unsupported",
						message:
							"Observational memory background workers cannot run against Antigravity models (caller-scoped tools unsupported). Configure a dedicated model under 'observational-memory.model' in settings.json.",
					},
					"warn",
				);
			}
			const partial = newAssistant(model);
			const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };
			finalize(stream, blocks, "stop");
			return stream;
		}

		// The extension supplies only ACP. Older explicit selections must not
		// silently run a different agent or resume a CLI binding.
		const config = loadConfig();
		if (config.engine === "stream-json") {
			const partial = newAssistant(model);
			finalize(stream, { partial, textIdx: null, thinkingIdx: null, started: false }, "error", LEGACY_ENGINE_MESSAGE);
			return stream;
		}
		// A plan label does not enforce read-only execution.
		if (config.readOnly || config.mode === "plan") {
			const partial = newAssistant(model);
			const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };
			if (config.readOnly) {
				deps.log?.("turn-error", { reason: "readonly-refused" }, "warn");
				finalize(
					stream,
					blocks,
					"error",
					"readOnly cannot be enforced on provider turns: the agy CLI has no review-only enforcement on any path. Plan mode stages a plan and executes the write in the same turn (probed 2026-10-07, google-antigravity/antigravity-cli#1181). Enforce read-only in the host (pi tool restrictions or the approval gate), then /agy readonly off.",
				);
				return stream;
			}
			deps.log?.("turn-error", { reason: "plan-refused" }, "warn");
			finalize(
				stream,
				blocks,
				"error",
				"Plan mode cannot be enforced on provider turns: the agy CLI stages a plan and executes writes in the same turn (probed 2026-10-07, google-antigravity/antigravity-cli#1181), and provider plan turns are disabled on ACP too. /agy mode accept-edits, and enforce review-only in the host.",
			);
			return stream;
		}
		const gateMissing = deps.gateUnavailable?.();
		if (gateMissing) {
			const partial = newAssistant(model);
			const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };
			deps.log?.("turn-error", { reason: "approval-gate-unavailable" }, "warn");
			finalize(
				stream,
				blocks,
				"error",
				`The approval gate is required but not active (${gateMissing}), so agy's native tools would run without pi-side approval. Restart pi; /agy doctor shows the bridge state.`,
			);
			return stream;
		}
		void runTurnDriver(stream, model, context, options, entries, store, {
			driver: deps.driver,
			roundTrips,
			onNativeEvent: deps.onNativeEvent,
			onHistoryDelivered: deps.onHistoryDelivered,
			onNativeBackground: deps.onNativeBackground,
			roster: deps.roster,
			pendingCompactionHandoff: deps.pendingCompactionHandoff,
			handoffRuntime,
			hasActiveTool: deps.hasActiveTool,
			catalogHasTool: deps.catalogHasTool,
			cwd: deps.cwd?.(),
			log: deps.log,
		});
		return stream;
	};
}

/** Signal the start of the assistant turn exactly once. `start` is
 *  turn-level (analogous to Anthropic's message_start), not per-block  -  the
 *  per-block signals are text_start / thinking_start. */
function ensureStarted(stream: AssistantMessageEventStream, b: BlockState): void {
	if (b.started) return;
	b.started = true;
	stream.push({ type: "start", partial: b.partial });
}

/** Append a text delta, opening the block on first use. */
function appendText(stream: AssistantMessageEventStream, b: BlockState, delta: string): void {
	ensureTextOpen(stream, b);
	textAt(b.partial, b.textIdx!).text += delta;
	stream.push({ type: "text_delta", contentIndex: b.textIdx!, delta, partial: b.partial });
}

/** Append a thinking delta (opens the block on first use). */
function appendThinking(stream: AssistantMessageEventStream, b: BlockState, delta: string): void {
	ensureThinkingOpen(stream, b);
	thinkingAt(b.partial, b.thinkingIdx!).thinking += delta;
	stream.push({ type: "thinking_delta", contentIndex: b.thinkingIdx!, delta, partial: b.partial });
}

/** Open the text block, closing the thinking block first if it's open. */
function ensureTextOpen(stream: AssistantMessageEventStream, b: BlockState): void {
	if (b.textIdx !== null) return;
	closeThinking(stream, b);
	ensureStarted(stream, b);
	b.partial.content.push({ type: "text", text: "" });
	b.textIdx = b.partial.content.length - 1;
	stream.push({ type: "text_start", contentIndex: b.textIdx, partial: b.partial });
}

/** Open the thinking block, closing the text block first if it's open. */
function ensureThinkingOpen(stream: AssistantMessageEventStream, b: BlockState): void {
	if (b.thinkingIdx !== null) return;
	closeText(stream, b);
	ensureStarted(stream, b);
	b.partial.content.push({ type: "thinking", thinking: "" });
	b.thinkingIdx = b.partial.content.length - 1;
	stream.push({ type: "thinking_start", contentIndex: b.thinkingIdx, partial: b.partial });
}

function closeText(stream: AssistantMessageEventStream, b: BlockState): void {
	if (b.textIdx === null) return;
	const idx = b.textIdx;
	b.textIdx = null;
	stream.push({ type: "text_end", contentIndex: idx, content: textAt(b.partial, idx).text, partial: b.partial });
}

function closeThinking(stream: AssistantMessageEventStream, b: BlockState): void {
	if (b.thinkingIdx === null) return;
	const idx = b.thinkingIdx;
	b.thinkingIdx = null;
	stream.push({ type: "thinking_end", contentIndex: idx, content: thinkingAt(b.partial, idx).thinking, partial: b.partial });
}

// Typed accessors: AssistantMessage.content is a discriminated union, but we
// always know which slot holds which block (we just pushed it). The cast is
// sound and keeps every mutation site free of scattered `as` expressions.
function textAt(p: AssistantMessage, idx: number): { type: "text"; text: string } {
	return p.content[idx] as { type: "text"; text: string };
}

function thinkingAt(p: AssistantMessage, idx: number): { type: "thinking"; thinking: string } {
	return p.content[idx] as { type: "thinking"; thinking: string };
}

/** Close any open block and push the terminal event. */
function finalize(
	stream: AssistantMessageEventStream,
	b: BlockState,
	reason: "stop" | "error" | "aborted",
	message?: string,
): void {
	closeText(stream, b);
	closeThinking(stream, b);
	if (reason === "stop") {
		b.partial.stopReason = "stop";
		stream.push({ type: "done", reason: "stop", message: b.partial });
	} else {
		b.partial.stopReason = reason;
		if (message) b.partial.errorMessage = message;
		stream.push({ type: "error", reason, error: b.partial });
	}
	stream.end();
}
