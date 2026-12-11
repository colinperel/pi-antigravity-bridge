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
	type ThinkingLevel,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import type { Api } from "@earendil-works/pi-ai";
import type { DriverActivity, TurnDriver, TurnHandle, TurnOutcome } from "./driver-types.js";
import { looksBackgroundNativeCall } from "./background-watch.js";
import { SubagentRoster } from "./subagent-roster.js";
import { clampOverflowUsage, toPiUsage } from "./stream-events.js";
import { mapAgyToolToNative } from "./native-tools.js";
import { ACP_MUTATING_TOOLS } from "./native-fileops.js";
import { toAgyEffort, type AgyModelEntry } from "./models.js";
import { AcpHistorySync, OutboundFrameBudgetError } from "./acp/history-sync.js";
import { checkpointMessageEnd, type SessionSyncState } from "./history-sync.js";
import { SessionStore, type AgySession, type SessionFence, type SessionWriteOptions } from "./sessions.js";
import { detectQuotaNotice, quotaErrorMessage } from "./quota-notice.js";
import { redactText } from "./redact.js";
import { loadConfig } from "./config.js";
import { GATE_MARKER, mapNativeToShadow, stripMarkerFields } from "./approval-gate.js";
import type { ApprovalDecision, ApprovalPayload, ApprovalParkApi } from "./mcp-server.js";
import path from "node:path";
import { TurnDiffContext, createExecGitOps, formatInlineDiff, parseEditToolInput } from "./diff-render.js";
import { carrierScrubInfo, stageSyspromptAgent } from "./sysprompt-agent.js";
import { buildImageNote, stagePromptImages } from "./prompt-images.js";

const DEFAULT_TIMEOUT_MIN = 10;

/** Warned once per process: config.agent set while the system prompt needs
 *  the staged carrier agent (issue #2 inline-block fallback). */
let warnedUserAgentConflict = false;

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

/** conversationId -> staged carrier agent name. Gate-closed turns look the
 *  name up here so a conversation's agent field never flips: a change would
 *  recycle the agy process mid-conversation (profile drift), and a respawn
 *  must reload THAT conversation's own staged instructions. Content-addressed
 *  staging (one dir per body) keeps sibling conversations from overwriting
 *  each other's files. */
const stagedAgentByConversation = new Map<string, string>();

/** Per-session mid-park steering cursor: the context length the current turn
 *  was dispatched with, and the transcript index past the last steer actually
 *  delivered to agy. The moving first-pending-toolResult anchor alone misses
 *  a steer that landed during an EARLIER park of a park chain: the anchor
 *  moves to the newer park's toolResult, which sits after the steer, and the
 *  settle claims it undelivered. Absent (pi restart mid-turn) the provider
 *  falls back to the anchor rule. */
const steerCursors = new Map<string, { dispatchedAt: number; deliveredThrough: number }>();

interface PendingSteerRef {
	index: number;
	fingerprint: string;
	text: string;
	imageCount: number;
}

interface PendingDetachedSteerState {
	steers: PendingSteerRef[];
	snapshotLen: number;
	tailFingerprint: string;
}

/** Per-session undelivered detached/steered user messages that failed to ship
 *  (e.g. silent-drop, error, quota, corrupt store). Keyed by session key and
 *  validated against the transcript on retry so a steer preceding a resolved
 *  toolResult remains retryable even after `pendingIds` is empty, while
 *  clearing automatically once a fallback/later assistant turn answers it. */
const pendingDetachedSteers = new Map<string, PendingDetachedSteerState>();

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

/** Flatten one message's text + image blocks (pi-ai ImageContent: base64
 *  data + mimeType). The pre-#24 extraction shape, kept for the untrusted-
 *  boundary fallback and the single-message resume paths. */
function lastMessageParts(m: Message | undefined): { text: string | null; images: Array<{ data: string; mimeType: string }> } {
	if (!m || m.role !== "user") return { text: null, images: [] };
	if (typeof m.content === "string") return { text: m.content.trim() || null, images: [] };
	const images: Array<{ data: string; mimeType: string }> = [];
	const texts: string[] = [];
	for (const b of m.content) {
		if (b.type === "text") texts.push(b.text);
		else if (b.type === "image") images.push({ data: b.data, mimeType: b.mimeType });
	}
	return { text: texts.join("\n").trim() || null, images };
}

/** pi-side history shapes that can sit inside a trailing user run; a run
 *  member matching one truncates the run to the messages after it. */
function isBacklogUserShape(text: string): boolean {
	return text.includes(COMPACTION_MARKER) || text.startsWith(BRANCH_SUMMARY_PREFIX) || text.startsWith(BASH_RUN_PREFIX);
}

/** The trailing run of role:"user" messages is the active turn: pi stacks
 *  the prompt, queued nextTurn messages, and before_agent_start notes as
 *  consecutive user messages, so reading only the LAST one dropped every
 *  earlier prompt text and image (issue #24). The run is left-bounded by
 *  the validated watermark: messages at or before it belong to turns agy
 *  already saw (a failed pass never advances the watermark, so joining them
 *  could re-execute a half-run task; they stay digest/continuity context).
 *  A mismatched boundary fingerprint makes the count untrustworthy, so the
 *  run collapses to the last message - the pre-#24 behavior - instead of
 *  guessing. `texts` feeds the stream-json per-member truncation guard. */
function extractTrailingUserRun(
	messages: Message[],
	watermark: number,
	boundaryTrusted: boolean,
): { prompt: string | null; images: Array<{ data: string; mimeType: string }>; runStart: number; texts: string[] } {
	const last = messages.length - 1;
	const empty = { prompt: null, images: [], runStart: messages.length, texts: [] };
	if (last < 0 || messages[last].role !== "user") return empty;
	if (!boundaryTrusted) {
		const only = lastMessageParts(messages[last]);
		return { prompt: only.text, images: only.images, runStart: last, texts: only.text ? [only.text] : [] };
	}
	let start = last;
	while (start > 0 && messages[start - 1].role === "user") start--;
	for (let i = start; i < messages.length; i++) {
		if (isBacklogUserShape(blocksToText(messages[i].content))) start = i + 1;
	}
	if (watermark > start) start = watermark;
	if (start > last) {
		// The stored count reaches past the run (a transcript that shrank
		// under a matching or stale boundary - pi's retry re-emits look
		// exactly like this): the pre-#24 read is the only safe one.
		const only = lastMessageParts(messages[last]);
		return { prompt: only.text, images: only.images, runStart: last, texts: only.text ? [only.text] : [] };
	}
	const texts: string[] = [];
	const images: Array<{ data: string; mimeType: string }> = [];
	for (let i = start; i <= last; i++) {
		const m = messages[i];
		if (typeof m.content === "string") {
			if (m.content.trim()) texts.push(m.content);
			continue;
		}
		for (const b of m.content) {
			if (b.type === "text") {
				if (b.text.trim()) texts.push(b.text);
			} else if (b.type === "image") {
				images.push({ data: b.data, mimeType: b.mimeType });
			}
		}
	}
	const prompt = texts.join("\n\n").trim() || null;
	return { prompt, images, runStart: start, texts };
}

// --- G1: pi-side context digest --------------------------------------------------
//
// agy keeps its OWN conversation history (resumed via --conversation), so it
// already holds every turn it produced. What it lacks is pi-side context it was
// never spawned for: pi's compaction summaries and turns handled by OTHER
// providers (or pi's own tools). pi materializes all of that into
// context.messages every turn (verified: session-manager.js -> convertToLlm),
// so we build a DELTA digest from those messages and prepend it to the prompt.
// No pi patch, no new MCP tool. See docs/PI-BRIDGE-GAPS.md (G1).

const COMPACTION_MARKER = "compacted into the following summary";

/** pi's convertToLlm maps branch summaries and bash runs to role:"user", so
 *  a watermark-0 transcript can hold them as backlog inside a trailing user
 *  run. Neither contains COMPACTION_MARKER, so the run scan (issue #24)
 *  needs their shapes too (core/messages.js BRANCH_SUMMARY_PREFIX /
 *  bashExecutionToText). */
const BRANCH_SUMMARY_PREFIX = "The following is a summary of a branch";
const BASH_RUN_PREFIX = "Ran `";

/** Synthetic prompt for a resume turn (issue #8): pi's retry dropped the
 *  failed attempt from the projected context (_omitRecoveryAttempt), leaving
 *  a toolResult or assistant tail with no live agy turn. The bound
 *  conversation already holds the task history, so re-open it with this
 *  instead of the unretryable "no user message" hard error (which stalled
 *  an unattended session for ~6 hours). The wording must stress not
 *  repeating actions: the discarded attempt may have half-run with side
 *  effects agy saw but pi never recorded. */
export const RESUME_PROMPT =
	"[The previous attempt of this turn failed and was discarded. Check your conversation history for the last step you completed, then continue the task from there. Do not repeat completed actions.]";

/** Synthetic prompt for resuming into a fresh agy conversation right after pi
 *  compacts mid-tool-loop (transcript ends in a toolResult or assistant
 *  message after the bound conversation was rotated on session_compact). */
export const COMPACTION_RESUME_PROMPT =
	"[The conversation was compacted into a summary and moved to a fresh Antigravity session. Continue the task from the compaction summary and any recent context above without repeating completed actions.]";

/** Synthetic prompt for seeding a fresh agy conversation mid-task when the
 *  session has no bound conversation and no compaction summary: typically a
 *  failover from another provider after its tool calls (pi's retry dropped
 *  the failed attempt, leaving a toolResult or assistant tail). The task
 *  history ships in the fresh-mode digest; the wording must stress not
 *  repeating actions, since the other provider's steps already ran. */
export const HANDOFF_RESUME_PROMPT =
	"[You are taking over this task mid-way: earlier steps were handled by another model or provider in this pi session, and the session history above is all you have of them. Continue the task from the last completed step without repeating completed actions.]";

/** Synthetic prompt for a resume into a BOUND conversation whose window
 *  since the watermark holds turns agy did not produce (windowHasForeignTurns):
 *  e.g. another provider served turns after agy's last one, then failed over
 *  back mid-task. Those turns ship in the bound digest with this prompt; a
 *  pure same-provider retry keeps RESUME_PROMPT. */
export const BOUND_HANDOFF_RESUME_PROMPT =
	"[You are taking over this task mid-way: after your last turn in this conversation, another model or provider in this pi session handled further steps, shown in the session context above, and the last attempt failed and was discarded. Continue the task from the last completed step without repeating completed actions.]";

export const DIGEST_PREAMBLE =
	"[The following is context from the broader pi session that this Antigravity turn was not directly spawned for: compaction summaries and turns handled by other providers or pi's own tools. Your own prior turns are already in your conversation history. Use this for continuity only.]";

/** Preamble for a digest built for a FRESH conversation (bound: false): agy
 *  holds nothing yet, so the digest carries the whole session history,
 *  including turns earlier Antigravity conversations handled, and the bound
 *  preamble's "your own prior turns are already in your conversation
 *  history" would be false. */
export const FRESH_DIGEST_PREAMBLE =
	"[The following is the earlier history of the pi session that this new Antigravity conversation has not seen: compaction summaries, user messages, and turns handled by other providers, earlier Antigravity conversations, or pi's own tools. None of it is in your conversation history. Use this for continuity only.]";

/** Digest preamble matching the binding state the digest was built for. */
export function digestPreamble(bound: boolean): string {
	return bound ? DIGEST_PREAMBLE : FRESH_DIGEST_PREAMBLE;
}

// --- pi system prompt (G10) ----------------------------------------------------
//
// pi normalizes the system prompt into the transcript every turn (read via
// getCurrentSystemPrompt): its own operating instructions
// plus every AGENTS.md/CLAUDE.md it loaded (global agent dir first, then
// ancestors). The provider used to drop it, so agy models never saw the user's
// machine-level or project-level instructions. agy has no system-prompt flag
// (verified against `agy --help`), so the only delivery path is the prompt
// text. We prepend it as a delimited block on the FIRST prompt of a fresh
// conversation only: agy keeps its own history, the block stays byte-identical
// afterwards, and agy's server-side prompt cache keeps hitting.

export const SYSTEM_PROMPT_PREAMBLE =
	"[The following is the system prompt of the pi session that spawned this conversation: operating instructions plus project context (AGENTS.md files). Apply it for this whole conversation.]";

export const SYSTEM_PROMPT_END = "[END SYSTEM PROMPT]";

/** Brief tool-priority note appended inside every system prompt block: agy
 *  runs embedded in pi, so its native interactive tools never reach the
 *  user. Equivalent Pi Bridge tools must win. Concrete clashes observed
 *  live: agy picked its native ask_question over the bridge's
 *  ask_user_question and the question never displayed; on ACP its native
 *  view_file rejects real filesystem paths (artifact sandbox), so reads of
 *  the user's machine must go through the bridge. Rides the systemPrompt
 *  gate: the note ships only when the system prompt ships. */
export const TOOL_PRIORITY_NOTE =
	"[Tool priority: this conversation runs inside pi, not as a standalone agy session; the user only sees what surfaces in pi. Native interactive tools, for example ask_question, never reach the user. When a Pi Bridge tool covers the same purpose, always use the Pi Bridge tool; for user questions use ask_user_question. Your native file tools such as view_file only read brain artifacts and reject real filesystem paths; for any path on the user's machine use the Pi Bridge tools (read, ls, grep, find, edit, write, bash). Image files are visible to you: the Pi Bridge read tool returns image files as visible images (png, jpg, webp, gif, bmp), so never claim you cannot view images. Extension Pi tools not declared directly are listed in bridge_tool_info; call bridge_tool_info to inspect their description and schema, then call bridge_call_tool to run them. When a bridge call answers STILL RUNNING, poll bridge_poll_result before doing other work: until you poll, the result (including any image) stays undelivered to you. If a poll answer tells you to stop polling and end your turn, obey it: the result is delivered as your next message. Delegate subagent work the same way: when pi's tool list includes a delegation tool (for example subagent, Agent, agent_spawn, agent_wait, or subagent_run), always delegate through it and never through the native invoke_subagent, run_subagent, or manage_subagents; use native ones only if no pi delegation tool is listed, because native subagents run inside agy and are invisible to pi and anything watching it. Long-running bridge calls do not fail: after ~20 seconds the bridge answers STILL RUNNING with a callId; fetch the result with bridge_poll_result and poll until it lands. Your turn ends when your reply ends, and pi never waits for agy's own wake-ups: never let a native run_command go to the background (keep WaitMsBeforeAsync at 0 for foreground runs and native commands under two minutes, since longer foreground waits hit pi's idle cap and kill the turn; wrap long commands in timeout and run anything longer through the Pi Bridge bash tool, which keeps it inside your turn, and poll bridge_poll_result if it answers STILL RUNNING) and never use the native schedule tool or timers. A task left running when you reply outlives your turn: its wake-up cannot call Pi Bridge tools, and a delegated subagent session is already gone when it fires.]";

/** Assemble the full agy prompt: system prompt block, pi-side digest, user
 *  prompt. Empty parts are dropped. Pure; exported for unit testing.
 *  Pass systemPrompt only on a fresh conversation (see runTurnDriver). */
/** Appended after the tool-priority note when the bridge runs in codemode
 *  configuration: the engine's catalog has no direct file tools, so the
 *  note's "use the Pi Bridge tools" instruction must be redirected into
 *  scripts. */
export const CODEMODE_NOTE =
	"This conversation runs in codemode configuration: the direct Pi file tools (read, ls, grep, find, edit, write, bash) are not in your tool list; call them from inside codemode scripts as tools.read, tools.ls, tools.grep, tools.find, tools.edit, tools.write, tools.bash. Long or multi-step file work belongs in one script, not many tool calls.";

/** Appended after the tool-priority note when the engine's catalog actually
 *  declares pi's builtins directly (bridgeTools "all" on ACP). On ACP the
 *  native tools run agy-side and a silent native command past the bridge's
 *  5-minute stall guard is killed, so the note must move long commands onto
 *  the bridge bash surface where polls keep the call alive. */
export const ACP_TOOL_NOTE =
	"[ACP note: the Pi Bridge tools (read, ls, grep, find, edit, write, bash) are in your tool list; call them directly. For anything that may run longer than a minute use the Pi Bridge bash tool, never native run_command or execute: a silent native command running longer than five minutes is killed and its result is lost. Bridge bash calls are safe over long waits: the bridge answers STILL RUNNING with a callId and polling delivers the result even after many minutes. Keep native commands for short tasks only.]";

export function buildFullPrompt(
	systemPrompt: string | undefined,
	digest: string,
	prompt: string,
	options?: { codemodeOnly?: boolean; acpToolsDirect?: boolean; freshDigest?: boolean },
): string {
	const parts: string[] = [];
	if (systemPrompt) {
		parts.push(`${SYSTEM_PROMPT_PREAMBLE}\n\n${systemPrompt}\n\n${toolNotes(options)}\n\n${SYSTEM_PROMPT_END}`);
	}
	if (digest) {
		parts.push(`${digestPreamble(!options?.freshDigest)}\n\n${digest}`);
	}
	if (prompt) {
		parts.push(prompt);
	}
	return parts.join("\n\n---\n\n");
}

/** Shared note composition for the system prompt block and the stream-json
 *  staged agent file (which concatenates the notes without buildFullPrompt). */
function toolNotes(options?: { codemodeOnly?: boolean; acpToolsDirect?: boolean }): string {
	const parts = [TOOL_PRIORITY_NOTE];
	if (options?.acpToolsDirect) parts.push(ACP_TOOL_NOTE);
	if (options?.codemodeOnly) parts.push(CODEMODE_NOTE);
	return parts.join("\n\n");
}

/** Flatten any message content shape (string or content-block array) to text.
 *  Drops images, thinking, and tool-call blocks. */
function blocksToText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter(
			(b): b is { type: "text"; text: string } =>
				typeof b === "object" && b !== null && (b as { type?: string }).type === "text",
		)
		.map((b) => b.text)
		.join("\n");
}

/** A compaction summary arrives wrapped in pi's boilerplate prefix/suffix.
 *  Return just the summary body. */
function stripCompactionWrapping(t: string): string {
	const open = t.indexOf("<summary>");
	const close = t.lastIndexOf("</summary>");
	if (open >= 0 && close > open) return t.slice(open + "<summary>".length, close).trim();
	return t.trim();
}

/** Per-part body caps so one oversized entry cannot starve the delta budget
 *  (issue #25: a single >8KB tool result used to erase every earlier turn).
 *  Head+tail keeps the result's opening and its final summary/error lines. */
const TOOL_RESULT_HEAD = 800;
const TOOL_RESULT_TAIL = 300;

function capToolResultBody(t: string, onTrim: () => void): string {
	if (!t) return "(no text output)";
	const overflow = t.length - TOOL_RESULT_HEAD - TOOL_RESULT_TAIL;
	if (overflow <= 0) return t;
	onTrim();
	return `${t.slice(0, TOOL_RESULT_HEAD)}\n[${overflow} chars elided]\n${t.slice(-TOOL_RESULT_TAIL)}`;
}

const TOOL_CALL_ARGS_CAP = 200;

function renderToolCalls(content: unknown, onTrim: () => void): string {
	if (!Array.isArray(content)) return "";
	const lines: string[] = [];
	for (const b of content) {
		if (typeof b !== "object" || b === null || (b as { type?: string }).type !== "toolCall") continue;
		const { name, arguments: args } = b as { name?: string; arguments?: unknown };
		let argsText: string;
		try {
			argsText = JSON.stringify(args ?? {});
		} catch {
			argsText = "(unserializable args)";
		}
		if (argsText.length > TOOL_CALL_ARGS_CAP) {
			onTrim();
			argsText = `${argsText.slice(0, TOOL_CALL_ARGS_CAP)}…`;
		}
		lines.push(`[tool call: ${name ?? "?"}(${redactText(argsText)})]`);
	}
	return lines.join("\n");
}

export interface DigestOptions {
	/** Provider id whose assistant turns are already in agy's own DB and so
	 *  must be skipped to avoid double-counting. Default "antigravity". */
	ownProvider?: string;
	/** Soft cap on the digest body (0 = unbounded). Default 8000. */
	maxChars?: number;
	/** Conversation binding state. bound=true (default): own-provider turns
	 *  are already in agy's resumed DB and are skipped. bound=false: the agy
	 *  conversation holds NOTHING (fresh conversation from a mid-session
	 *  model switch, an engine switch, or recreation recovery), so
	 *  own-provider turns and their tool results ship too. */
	bound?: boolean;
	/** Compaction summary identity already delivered in a previous digest
	 *  (compactionFingerprint of the stripped summary text). Index identity
	 *  is wrong: pi rebuilds post-compaction transcripts with the summary at
	 *  the front, so every compaction lands at the same index; content
	 *  identity ships a NEW summary exactly once. */
	seenSummaryId?: string;
	/** Include the trailing message in the delta window instead of reserving
	 *  it as the current user prompt. Used when resuming into a fresh
	 *  post-compaction conversation whose transcript ends in a toolResult or
	 *  assistant message. Default false. Ignored when `end` is set. */
	includeLast?: boolean;
	/** When the delta overflows the budget, keep the latest user message (the
	 *  request an interrupted task serves) ahead of the newest-first fill, and
	 *  reserve the delta up to half the budget before clamping an undelivered
	 *  compaction summary. Used by handoff digests, whose takeover prompt points at the history.
	 *  Default false. */
	pinLastUser?: boolean;
	/** Exclusive window end. The trailing user run (issue #24) joins the
	 *  prompt, so its members must not reappear as digest continuity
	 *  context; the provider passes the run's start index here. Default:
	 *  length-1 (reserve the last message as the prompt), or length when
	 *  includeLast is set. */
	end?: number;
	/** Tool call ids whose toolResult messages must be omitted from the digest
	 *  (e.g. failed-park tombstones belonging to a different store or conversation). */
	excludeToolCallIds?: ReadonlySet<string>;
}

/** Soft cap on the digest body when no tighter budget applies. */
const DIGEST_MAX_CHARS = 8000;

/** ACP digest cap: the embeddedContext transport carried a 120k-char probe
 *  block with exact needle recall at both block extremities
 *  (scripts/probe-acp-context.mjs, 2026-11-24), so 24k is transport-safe
 *  and shrinks the newest-first partial-render hole. stream-json keeps
 *  DIGEST_MAX_CHARS: its digest rides inline under the prompt byte cap. */
const ACP_DIGEST_MAX_CHARS = 24_000;

/** stream-json single-prompt silent-drop cap (issue #2, probed 2026-09-30):
 *  the CLI drops any prompt past ~25KB with SUCCESS and an empty response,
 *  and the dropped turn leaves the conversation permanently unresponsive. */
export const STREAM_JSON_PROMPT_CAP = 25_000;
/** Headroom under the cap for the staged-image note and prompt framing. */
export const STREAM_JSON_PROMPT_MARGIN = 4_096;

/** Per-engine digest cap. ACP ships the digest as an embeddedContext
	resource block: no prompt cap applies, so the probe-raised cap stands.
	On stream-json the digest rides inline in the prompt, so it must fit under
	the silent-drop budget alongside the user's own prompt bytes. Returns
	null when the budget is already exhausted (ship nothing rather than a
	digest that would push the turn over the drop cap). */
export function digestMaxCharsForEngine(engine: string, promptLength: number): number | null {
	if (engine === "acp") return ACP_DIGEST_MAX_CHARS;
	const budget = STREAM_JSON_PROMPT_CAP - promptLength - STREAM_JSON_PROMPT_MARGIN;
	return budget > 0 ? Math.min(DIGEST_MAX_CHARS, budget) : null;
}

/** Build a digest whose UTF-8 size fits `byteBudget` (stream-json handoff
 *  digests). The char cap over-reserves for ASCII but not for multibyte
 *  text, so an over-budget build is rebuilt with the cap scaled by its
 *  observed bytes per char, then with the UTF-8 worst case (3 bytes per
 *  UTF-16 unit; the builder may exceed its cap by two hole markers). Returns
 *  the last build when even that cannot fit, so the caller's byte check
 *  drops it and holds the watermark. */
export function fitDigestToBytes(
	build: (maxChars: number) => DigestResult,
	maxChars: number,
	byteBudget: number,
): DigestResult {
	let res = build(maxChars);
	const bytes = Buffer.byteLength(res.text, "utf8");
	if (bytes <= byteBudget) return res;
	for (const cap of [Math.floor((maxChars * byteBudget) / bytes), Math.floor((byteBudget - 64) / 3) - 26]) {
		if (cap <= 0 || cap >= maxChars) continue;
		res = build(cap);
		if (Buffer.byteLength(res.text, "utf8") <= byteBudget) return res;
	}
	return res;
}

/** role:timestamp fingerprint of the message a watermark points at (the
	 digest boundary). A transcript mutated under the stored count (/tree,
	/fork, per-call context-hook rewrites) changes the boundary message, so a
	stored fingerprint that no longer match	es invalidates the delta window
	and the digest falls back to the full delta (the Codex WebSocket
	continuation baseline-check pattern: verify before you trust a counter). */
export function boundaryFingerprint(m: Message | undefined): string | undefined {
	return m ? `${m.role}:${m.timestamp}` : undefined;
}

/** Index of the most recent compaction summary in the transcript, -1 if none. */
export function findLastCompactionIdx(messages: Message[]): number {
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i];
		if (m.role !== "user") continue;
		if (blocksToText(m.content).includes(COMPACTION_MARKER)) return i;
	}
	return -1;
}

/** Content identity of a compaction summary message (length + FNV-1a of the
	 stripped text). pi puts every post-compaction summary at the transcript
	 front, so index identity would swallow the second compaction; this id
	 ships a new summary exactly once. */
export function compactionFingerprint(m: Message): string {
	const text = stripCompactionWrapping(blocksToText(m.content));
	let hash = 0x811c9dc5;
	for (let i = 0; i < text.length; i++) {
		hash ^= text.charCodeAt(i);
		hash = Math.imul(hash, 0x01000193);
	}
	return `${text.length}:${(hash >>> 0).toString(16)}`;
}

/** Build a delta digest of pi-side context agy was not spawned for: the most
 *  recent undelivered compaction summary plus turns since the watermark that
 *  were not produced by this provider (in bound mode). Pure: no I/O.
 *  Exported for unit testing.
 *
 *  Delta, not replay: in bound mode skip our own assistant turns
 *  (provider === ownProvider) - they are already in agy's resumed DB. In
 *  fresh mode (bound: false) the conversation holds nothing, so own turns
 *  ship too.
 *
 *  Compaction-aware reset: a compaction can shrink the transcript below the
 *  stored watermark, which would empty the delta window and silently drop
 *  every post-compaction turn. The window instead restarts after the
 *  compaction, and the summary itself ships exactly once (tracked by
 *  seenSummaryId, content-keyed) to keep steady-state prompts byte-stable.
 *
 *  Fidelity note: other-provider assistant turns contribute only their text
 *  blocks; tool-call and thinking blocks are dropped. The intent (which tool)
 *  is lost, but their results still surface separately as toolResult messages. */
export interface DigestResult {
	/** A summary, history window, tool argument or result was shortened to fit its limit. */
	trimmed: boolean;
	/** Digest body, "" when nothing rendered. */
	text: string;
	/** First index of the delta window (after clamp adjustments). */
	windowStart: number;
	/** Exclusive window end (run extraction boundary). */
	windowEnd: number;
	/** Oldest message index whose content is actually in the digest.
	 *  == windowStart when the whole window rendered; == windowEnd when
	 *  nothing fit; in between when the budget cut old turns (the pi-lens
	 *  watermark invariant: the record may only claim delivery of what
	 *  rendered). */
	deliveredFrom: number;
}

/** Provider id of this bridge: assistant turns it produced are in agy's own
 *  conversation history. */
const OWN_PROVIDER = "antigravity";

/** First index of the digest's delta window. Two stale-watermark shapes both
 *  clamp to after the latest compaction: a watermark below it (pre-compaction
 *  history is dropped or summarized) and a watermark above the transcript
 *  (the compaction shrank the list under the stored count; without the clamp
 *  the window would be empty and every post-compaction turn silently
 *  dropped). Without a compaction, a watermark above the transcript
 *  (branch/prune without a marker) falls back to the full delta. */
function digestWindowStart(messages: Message[], watermark: number, compactionIdx: number): number {
	const start = Math.max(0, Math.floor(watermark));
	if (compactionIdx >= 0) {
		return start < compactionIdx + 1 || watermark > messages.length ? compactionIdx + 1 : start;
	}
	return watermark > messages.length ? 0 : start;
}

/** Whether the digest window since `watermark` (through the tail) holds
 *  turns agy did not produce: another provider's assistant turn, or a user
 *  message agy never answered (the next assistant message after it is not
 *  agy's). Tool results need no rule of their own: a result answers an
 *  assistant tool call in the same window, and pi's retry drops only the
 *  failed attempt, whose calls never ran. Pure. */
function windowHasForeignTurns(messages: Message[], watermark: number): boolean {
	const start = digestWindowStart(messages, watermark, findLastCompactionIdx(messages));
	for (let i = start; i < messages.length; i++) {
		const m = messages[i];
		if (m.role === "assistant" && m.provider !== OWN_PROVIDER) return true;
		if (m.role === "user") {
			const answer = messages.slice(i + 1).find((n) => n.role === "assistant");
			if (answer?.role !== "assistant" || answer.provider !== OWN_PROVIDER) return true;
		}
	}
	return false;
}

/** Index (into the delta parts) of the latest part rendered from a user
 *  message, -1 if none. */
function lastUserPart(messages: Message[], partIdx: readonly number[]): number {
	for (let k = partIdx.length - 1; k >= 0; k--) if (messages[partIdx[k]].role === "user") return k;
	return -1;
}

export function buildContextDigestResult(
	messages: Message[],
	watermark: number,
	opts: DigestOptions = {},
): DigestResult {
	const own = opts.ownProvider ?? OWN_PROVIDER;
	const maxChars = opts.maxChars ?? DIGEST_MAX_CHARS;
	if (messages.length === 0) {
		return { text: "", trimmed: false, windowStart: 0, windowEnd: 0, deliveredFrom: 0 };
	}

	let trimmed = false;
	const markTrimmed = () => { trimmed = true; };
	const deltaParts: string[] = [];
	// Message index each delta part was rendered from: the budget cut has to
	// report which messages actually shipped, not just how many parts.
	const partIdx: number[] = [];

	// 1. Compaction summary (never in agy's DB, so always high-value), but
	//    only when THIS summary has not shipped in a previous digest.
	const compactionIdx = findLastCompactionIdx(messages);
	let summaryPart: string | null = null;
	if (compactionIdx >= 0) {
		const summaryMessage = messages[compactionIdx];
		if (compactionFingerprint(summaryMessage) !== opts.seenSummaryId) {
			summaryPart = `[pi compaction summary]\n${stripCompactionWrapping(blocksToText(summaryMessage.content))}`;
		}
	}

	// 2. Delta window (stale-watermark clamps: see digestWindowStart).
	const start = digestWindowStart(messages, watermark, compactionIdx);
	const end =
		opts.end !== undefined
			? opts.end
			: opts.includeLast
				? messages.length
				: Math.max(0, messages.length - 1);
	for (let i = start; i < end; i++) {
		const m = messages[i];
		if (m.role === "assistant") {
			if (opts.bound !== false && m.provider === own) continue; // our own turn: already in agy's DB
			const t = [blocksToText(m.content).trim(), renderToolCalls(m.content, markTrimmed)].filter(Boolean).join("\n");
			if (!t) continue;
			deltaParts.push(`[assistant turn from ${m.provider}]\n${t}`);
			partIdx.push(i);
		} else if (m.role === "user") {
			const t = blocksToText(m.content);
			if (t.includes(COMPACTION_MARKER)) continue; // delivered as the summary part
			if (!t.trim()) continue;
			deltaParts.push(`[earlier user message]\n${t}`);
			partIdx.push(i);
		} else if (m.role === "toolResult") {
			if (opts.excludeToolCallIds?.has(m.toolCallId)) continue;
			const t = blocksToText(m.content).trim();
			deltaParts.push(
				`[tool result: ${m.toolName}${m.isError ? " (error)" : ""}]\n${capToolResultBody(t, markTrimmed)}`,
			);
			partIdx.push(i);
		}
	}

	// Assemble. The compaction summary is clamped to the budget (head kept:
	// a summary reads top-down, and an oversized one must not push a
	// stream-json turn over the silent-drop cap). The DELTA is truncated from
	// the newest end backward when over budget: recent context matters more
	// for continuity than older detail, so drop the oldest delta first. If
	// even the newest single item exceeds the budget, keep its tail slice.
	const SEP = "\n\n";
	const MARKER = "[truncated]";
	let delta = deltaParts.join(SEP);
	// History-carrying handoffs (pinLastUser) serve the newest request: the
	// summary may not starve it, so the delta keeps up to half the budget
	// (all of it when smaller) and the summary is clamped to the rest.
	const summaryCap =
		opts.pinLastUser && deltaParts.length > 0
			? maxChars - Math.min(delta.length + SEP.length, Math.floor(maxChars / 2))
			: maxChars;
	if (summaryPart && maxChars > 0 && summaryPart.length > summaryCap) {
		trimmed = true;
		const room = Math.max(0, summaryCap - MARKER.length - 1);
		summaryPart = `${summaryPart.slice(0, room)}\n${MARKER}`;
	}
	let oldestKept = partIdx.length > 0 ? partIdx[0] : end;
	if (maxChars > 0) {
		const budget = Math.max(0, maxChars - (summaryPart ? summaryPart.length + SEP.length : 0));
		if (delta.length > budget) trimmed = true;
		const pin = opts.pinLastUser && delta.length > budget ? lastUserPart(messages, partIdx) : -1;
		if (pin >= 0) {
			// The latest user message is the request the interrupted task
			// serves: keep it (head, at most half the budget), then fill the
			// rest newest-first; every hole is marked.
			const pinCap = Math.floor(budget / 2);
			const pinText = deltaParts[pin];
			const pinned = pinText.length <= pinCap ? pinText : `${pinText.slice(0, Math.max(0, pinCap - MARKER.length - 1))}\n${MARKER}`;
			const room = Math.max(0, budget - pinned.length - SEP.length - 2 * (MARKER.length + 1));
			const kept = new Map<number, string>([[pin, pinned]]);
			const sliced = new Set<number>();
			let used = 0;
			let newestOther = -1;
			for (let i = deltaParts.length - 1; i >= 0; i--) {
				if (i === pin) continue;
				if (newestOther < 0) newestOther = i;
				const cost = deltaParts[i].length + SEP.length;
				if (used + cost > room) break;
				kept.set(i, deltaParts[i]);
				used += cost;
			}
			if (kept.size === 1 && newestOther >= 0 && room > 0) {
				kept.set(newestOther, deltaParts[newestOther].slice(-room));
				sliced.add(newestOther);
			}
			const order = [...kept.keys()].sort((a, b) => a - b);
			let prev = -1;
			delta = order
				.map((i) => {
					const t = kept.get(i)!;
					const hole = i !== prev + 1 || sliced.has(i);
					prev = i;
					return hole ? `${MARKER}\n${t}` : t;
				})
				.join(SEP);
			oldestKept = partIdx[order[0]];
		} else if (delta.length > budget) {
			const kept: string[] = [];
			let used = 0;
			oldestKept = end;
			for (let i = deltaParts.length - 1; i >= 0; i--) {
				const cost = deltaParts[i].length + (kept.length > 0 ? SEP.length : 0);
				if (used + cost > budget) break;
				kept.unshift(deltaParts[i]);
				oldestKept = partIdx[i];
				used += cost;
			}
			if (kept.length > 0) {
				delta = `${MARKER}\n${kept.join(SEP)}`;
			} else {
				const room = Math.max(0, budget - MARKER.length - 1);
				delta = room > 0 ? `${MARKER}\n${deltaParts[deltaParts.length - 1].slice(-room)}` : "";
			}
		}
	}

	const text = [summaryPart, delta]
		.filter((s): s is string => typeof s === "string" && s.length > 0)
		.join(SEP);
	return { text, trimmed, windowStart: start, windowEnd: end, deliveredFrom: text ? oldestKept : end };
}

export function buildContextDigest(
	messages: Message[],
	watermark: number,
	opts: DigestOptions = {},
): string {
	return buildContextDigestResult(messages, watermark, opts).text;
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
	stagedAgentByConversation.delete(existing.conversationId);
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
	/** Stream-json driver (the tested default engine). Turns run on the
	 *  driver and bridge calls park as toolUse round-trips. Required with
	 *  roundTrips. */
	driver?: TurnDriver;
	/** Official-server ACP engine (the default engine). Selected via
	 *  config.engine = "acp"; when absent the config switch falls back to
	 *  the stream driver. */
	acpDriver?: TurnDriver;
	roundTrips?: ToolRoundTrips;
	/** Replay store for the display-only antigravity wrapper tool. Required
	 *  for native re-exec and wrapper cards; without it tool steps render as
	 *  thinking labels only. */
	replay?: WrapperReplay;
	/** Whether a pi tool is active in the session; native re-exec toolCalls
	 *  are only emitted for active builtins (else the wrapper). */
	nativeActive?: (name: string) => boolean;
	/** Engine latched at extension load. When omitted, the per-call config
	 *  read decides (tests); production wiring always passes it so a
	 *  mid-session config flip cannot move one side of a parked turn. */
	engine?: "stream-json" | "acp";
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
	/** Subagent roster (both engines); folded from every activity. */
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

/** One MCP tool-result content block: text always; image blocks carry base64
 *  pixels and ride to the model on BOTH engines (ACP probe 2026-09-05;
 *  stream-json probe 2026-09-07: the CLI's MCP client delivers tool-result
 *  image content to the model). */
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
	 *  tombstone path. */
	claimAllUndelivered(
		predicate?: (view: PollView & { callId: string }) => boolean,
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
			e.delivered = true;
			out.push(candidate);
		}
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
	 *  "rt": native re-exec / wrapper round-trip; pi already executed, the
	 *  toolResult only confirms continuation, nothing remote to settle.
	 *  "approval": parked approval gate decision; resolve() maps the shadow
	 *  tool result to allow/deny and completes the /approval ticket. */
	kind: "bridge" | "rt" | "approval";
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

/** Replay store for the display-only `antigravity` wrapper tool. The
 *  provider records each mutating agy step's output before emitting the
 *  toolUse; the wrapper tool's execute() returns it, so pi renders a real
 *  toolCall/toolResult pair without re-running anything. */
export class WrapperReplay {
	#map = new Map<string, string>();
	set(key: string, output: string): void {
		this.#map.set(key, output);
	}
	get(key: string): string | undefined {
		return this.#map.get(key);
	}
	/** Single-use consume: wrapper execute() takes the entry so stale outputs
	 *  cannot be enumerated by later callers and the map cannot grow unbounded. */
	take(key: string): string | undefined {
		const v = this.#map.get(key);
		this.#map.delete(key);
		return v;
	}
	get size(): number {
		return this.#map.size;
	}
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
	#getDriver: () => TurnDriver;
	#getFence?: () => SessionFence;
	#log: (s: string, d?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
	/** Approval park controls (mcp-server handle). Assigned by the extension
	 *  only after at least one shadow tool is registered, so an approval
	 *  toolUse can never dispatch to the REAL builtin and execute locally. */
	#approvalPark?: ApprovalParkApi;

	/** Accepts a driver or a getter: with two engines wired, the ACTIVE driver
	 *  is resolved at call time from config (plan §9.5). */
	constructor(
		driver: TurnDriver | (() => TurnDriver),
		log?: (s: string, d?: unknown, level?: "debug" | "info" | "warn" | "error") => void,
		opts: {
			escalateAfterMs?: number | ((name: string) => number);
			getFence?: () => SessionFence;
			getClearEpoch?: () => number;
		} = {},
	) {
		this.#getDriver = typeof driver === "function" ? driver : () => driver;
		this.#log = log ?? (() => {});
		this.#escalateAfterMs = opts.escalateAfterMs ?? defaultEscalateAfterMs;
		this.#getFence =
			opts.getFence ??
			(opts.getClearEpoch ? () => ({ clearEpoch: opts.getClearEpoch!(), clearId: null, target: null }) : undefined);
	}

	get pendingIds(): string[] {
		return [...this.#pending.keys()];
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
	 *  call resolved or failed (including fast, approval, and native/wrapper rt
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

	/** Release a claimed tombstone whose delivery never reached the backend
	 *  prompt (`driver.run()` threw or ACP settled with `promptAttempted: false`).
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
	): Array<PollView & { callId: string }> {
		return this.#escalations.claimAllUndelivered(predicate);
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
	 *  so both drivers pause their turn timers); pi's permission extensions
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
		const handle = this.#getDriver().activeHandle;
		if (!handle) return deny("no active antigravity turn");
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
			conversationId: dispatchMeta?.conversationId ?? this.#getDriver().snapshot?.().conversationId ?? undefined,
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
		this.#getDriver().kickIdle();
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
		const active = this.#getDriver().activeHandle;
		if (!active) return undefined;
		const sameTurn =
			active === entry.handle ||
			(entry.outcome !== undefined && active.outcome === entry.outcome);
		return sameTurn ? (this.#getDriver().snapshot?.().conversationId ?? undefined) : undefined;
	}

	#fail(callId: string, reason: string): void {
		const entry = this.#pending.get(callId);
		if (!entry) return;
		this.#recordOrigin(callId, entry);
		if (entry.kind === "rt") {
			// Nothing to reject, but the entry must not leak past turn death.
			this.#pending.delete(callId);
			return;
		}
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
		this.#getDriver().kickIdle();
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
		const handle = this.#getDriver().activeHandle;
		if (!handle) {
			return Promise.reject(
				new Error(
					"no active antigravity turn; the pi tool bridge only works while an antigravity model is streaming",
				),
			);
		}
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
				conversationId: dispatchMeta?.conversationId ?? this.#getDriver().snapshot?.().conversationId ?? undefined,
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

	/** Track a native re-exec or wrapper round-trip: pi executes the tool in
	 *  its own loop; the arriving toolResult only confirms continuation. Capture
	 *  the active turn's ownership metadata so its tool result cannot leak across
	 *  conversation rebinds or clears. */
	track(id: string, name: string, activeHandle?: TurnHandle): void {
		const handle = activeHandle ?? this.#getDriver().activeHandle;
		const dispatchMeta = handle ? getTurnDispatchMeta(handle) : undefined;
		if (handle) this.#watchTurnOutcome(handle.outcome);
		this.#pending.set(id, {
			kind: "rt",
			name,
			...(handle ? { handle, outcome: handle.outcome } : {}),
			fence: dispatchMeta ? { ...dispatchMeta.fence } : undefined,
			fallbackFence: dispatchMeta ? undefined : this.#getFence?.(),
			conversationId:
				dispatchMeta?.conversationId ?? (handle ? (this.#getDriver().snapshot?.().conversationId ?? undefined) : undefined),
			redeliveryConversation: dispatchMeta?.redeliveryConversation,
			...(dispatchMeta?.expectedStoreConv !== undefined ? { expectedStoreConv: dispatchMeta.expectedStoreConv } : {}),
		});
	}

	/** Complete a parked call from a pi toolResult message. Returns false when
	 *  the id matches nothing pending. Image blocks ride the result on both
	 *  engines (probe-verified on each); the late-delivery prompt stays
	 *  text-only and its images re-attach through driver.run (native blocks on
	 *  ACP, staged files on stream-json). */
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
		if (entry.kind === "rt") {
			this.#log("round-trip-rt-done", { callId: toolCallId, name: entry.name, isError });
			return true;
		}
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
			this.#getDriver().kickIdle();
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
		this.#getDriver().kickIdle();
		this.#log("round-trip-resolved", { callId: toolCallId, name: entry.name, isError });
		return true;
	}
}

/** Image blocks of a tool result (pi's read on an image file, screenshots).
 *  Forwarded to agy as MCP image content (see BridgeContentBlock) on both
 *  engines. Size relies on pi's own inline-image resize cap upstream; no
 *  second cap here. */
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
 *  any image blocks (forwarded as MCP image content on both engines). */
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
	const out: SteeredUserMessage[] = [];
	for (let i = start; i < messages.length; i++) {
		const m = messages[i];
		if (m.role !== "user") continue;
		if (isBacklogUserShape(blocksToText(m.content))) continue;
		const parts = lastMessageParts(m);
		if (!parts.text && parts.images.length === 0) continue;
		out.push({ index: i, text: parts.text ?? "", images: parts.images });
	}
	return out;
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

// --- stream-json engine -------------------------------------------------------

export interface DriverDeps {
	onHistoryDelivered?: StreamSimpleDeps["onHistoryDelivered"];
	driver: TurnDriver;
	roundTrips: ToolRoundTrips;
	replay?: WrapperReplay;
	nativeActive?: (name: string) => boolean;
	onNativeEvent?: (event: NativeDisplayEvent) => void;
	/** agy backgrounded native work this turn (WaitMsBeforeAsync arg seen).
	 *  Fired once at the settled OK end of the turn so the extension can arm
	 *  its task watcher (src/background-watch.ts); never on abort or error. */
	onNativeBackground?: (info: { conversationId: string; turnStartMs: number }) => void;
	/** Subagent roster fold target (both engines; best-effort telemetry). */
	roster?: SubagentRoster;
	/** Session keys rotated on `session_compact` awaiting a one-shot
	 *  compaction handoff into a fresh agy conversation. */
	pendingCompactionHandoff?: Set<string>;
	/** Active engine (config), for engine-scoped session keys. */
	engine: "stream-json" | "acp";
	/** Owning pi session's working directory (see StreamSimpleDeps). */
	cwd?: string;
	/** Live pi-side tool visibility (see StreamSimpleDeps). */
	hasActiveTool?: (name: string) => boolean;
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
	replay?: WrapperReplay;
	nativeActive?: (name: string) => boolean;
	roundTrips?: ToolRoundTrips;
	turnHandle?: TurnHandle;
	engine?: "stream-json" | "acp";
	onNativeEvent?: (event: NativeDisplayEvent) => void;
	/** Set by runTurnDriver: latches the background arg shape for the arm
	 *  decision at turn end. */
	onBackgroundArg?: (args: Record<string, unknown>) => void;
	roster?: SubagentRoster;
	log?: (event: string, data?: unknown, level?: "debug" | "info" | "warn" | "error") => void;
}

/** Per-process run token + counter: round-trip ids must never collide across
 *  turns OR across process restarts (so a new process's nat-/wrap- call cannot
 *  inherit ownership of an older conversation's historical nat-1/wrap-1 result). */
const RT_RUN_ID = randomBytes(6).toString("hex");
let RT_SEQ = 0;
function nextRtId(kind: "nat" | "wrap"): string {
	return `${kind}-${RT_RUN_ID}-${++RT_SEQ}`;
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

/** agy ACP tools that read a file's content; the only native calls whose
 *  path belongs in the compaction read list (#32). */
const ACP_READ_TOOLS = new Set(["read_file", "view_file"]);

export function consumeActivity(
	stream: AssistantMessageEventStream,
	blocks: BlockState,
	activity: DriverActivity,
	diffCtx: TurnDiffContext,
	cwd: string,
	feats: ActivityFeatures,
): "parked" | "continue" {
	const partial = blocks.partial;
	// Subagent roster folds BEFORE any rendering branch: pure in-memory
	// telemetry over the same activities both engines emit, and it must see
	// spawn/message/manage steps regardless of how they render.
	feats.roster?.fold(activity);
	switch (activity.type) {
		case "text":
			appendText(stream, blocks, activity.delta);
			return "continue";
		case "thought":
			// Stream-json: token count only (no body). ACP: thought TEXT deltas —
			// rendered through the same thinking block pipeline (9.2).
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
			if (feats.engine === "acp" && feats.onNativeEvent) {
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
			// Gate C (ACP): the server already executed the tool; nothing parks.
			// Edit display has TWO paths on ACP:
			//   a) native diff in tool_call content[] (future builds / the
			//      permission-request flow carries it; phase-2 probe shape);
			//   b) auto-approved edits can send NO content: the file simply
			//      lands on disk. Read it and diff against git HEAD - the same
			//      output the stream-json engine produces, one readFileSync.
			if (feats.engine === "acp") {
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
			// G8 (stream-json): agy file edits surface a git-sourced diff in a
			// thinking block. The server sends no diff here, so OLD comes from git.
			let inputJson: string | undefined;
			try {
				inputJson = JSON.stringify(activity.args);
			} catch {
				inputJson = undefined;
			}
			const edit = inputJson ? parseEditToolInput(inputJson) : null;
			if (edit) {
				const absFile = path.isAbsolute(edit.file) ? edit.file : path.resolve(cwd, edit.file);
				const outcome = diffCtx.diffEdit(absFile, edit.content);
				const label = edit.description ?? path.basename(absFile);
				appendThinking(stream, blocks, `[agy edit: ${label}]\n`);
				if (outcome.text) appendThinking(stream, blocks, `${outcome.text}\n`);
			} else {
				appendThinking(stream, blocks, `[agy tool: ${activity.name}]\n`);
			}
			// Native re-exec: read-only agy tools re-run as REAL pi builtins so
			// their cards render natively. Everything else replays through the
			// display-only wrapper tool. Both end the pi call with toolUse and
			// resume on the toolResult continuation. Without a replay store
			// (feature off) keep the label-only behavior.
			if (!feats.replay || !feats.roundTrips) return "continue";
			if (activity.name === "call_mcp_tool") return "continue";
			const mapped = mapAgyToolToNative(activity.name, activity.args);
			if (mapped && (!feats.nativeActive || feats.nativeActive(mapped.tool))) {
				const id = nextRtId("nat");
				feats.roundTrips.track(id, mapped.tool, feats.turnHandle);
				// pi requires a reasoning argument on read/edit-class builtin calls
				// (validated against the wrapped schema); harmless where absent.
				emitToolUse(stream, blocks, id, mapped.tool, {
					reasoning: `re-exec of agy ${activity.name} for display`,
					...mapped.args,
				} as Record<string, JsonValue>);
				return "parked";
			}
			if (feats.nativeActive && !feats.nativeActive("antigravity")) {
				// Subagent sessions whitelist tools and drop the display wrapper;
				// emitting here would fail every card with "not found".
				feats.log?.("wrap-skip", { tool: activity.name }, "debug");
				return "continue";
			}
			{
				const id = nextRtId("wrap");
				feats.replay.set(id, activity.output ?? "(agy recorded no output)");
				feats.roundTrips.track(id, activity.name, feats.turnHandle);
				emitToolUse(stream, blocks, id, "antigravity", { tool: activity.name, key: id });
				return "parked";
			}
		}
		case "tool_error":
			if (feats.engine === "acp" && feats.onNativeEvent) {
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
			// cast is sound.
			emitToolUse(stream, blocks, activity.callId, activity.name, activity.args as Record<string, JsonValue>);
			return "parked";
		}
	}
}

/** The stream-json engine: persistent driver + toolUse round-trips. */
async function runTurnDriver(
	stream: AssistantMessageEventStream,
	model: Model<Api>,
	context: TranscriptContext,
	options: SimpleStreamOptions | undefined,
	entries: AgyModelEntry[],
	store: SessionStore,
	deps: DriverDeps,
): Promise<void> {
	const partial = newAssistant(model);
	const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };

	const cwd = (options as { cwd?: string } | undefined)?.cwd ?? deps.cwd ?? process.cwd();
	const key = sessionKey(options, cwd, deps.engine);
	// Ephemeral helper calls (pi compaction / branch summarization set
	// cacheRetention: "none"; cache warming / replay callers set
	// disableContinuation: true) must run in a fresh, isolated agy
	// conversation: never reuse or mutate the live session's SessionStore
	// binding, never claim dead/stranded tool results, and never arm
	// background watchers for throwaway turns.
	const ephemeral = options?.cacheRetention === "none" || options?.disableContinuation === true;
	let existing: AgySession | null = null;
	let turnFence: SessionFence = { clearEpoch: 0, clearId: null, target: null };
	if (!ephemeral) {
		const lookup = store.getChecked(key);
		if (!lookup.ok) {
			const msg = lookup.error.message || String(lookup.error);
			deps.log?.("turn-error", { reason: "session-store-read-failed", error: msg }, "error");
			finalize(stream, blocks, "error", `session store unavailable: ${msg}`);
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
	const collectibleIds = ephemeral || (compactionHandoff && !deps.driver.activeHandle)
		? []
		: deps.roundTrips.pendingIds;
	const results = collectToolResults(context.messages, collectibleIds);
	const isContinuation = results.length > 0;
	// Scanned before the resolve loop: the pending set must still contain the
	// parks being resolved. The steering floor is the session's dispatch
	// cursor when one exists (dispatch length + delivered-through), else the
	// first-pending-toolResult anchor fallback.
	const steerCursor = steerCursors.get(key);
	const savePendingSteers = (items: readonly SteeredUserMessage[]): void => {
		if (ephemeral || items.length === 0) return;
		pendingDetachedSteers.set(key, {
			steers: items.map((s) => ({
				index: s.index,
				fingerprint: boundaryFingerprint(context.messages[s.index]) ?? "",
				text: s.text,
				imageCount: s.images.length,
			})),
			snapshotLen: context.messages.length,
			tailFingerprint: boundaryFingerprint(context.messages[context.messages.length - 1]) ?? "",
		});
	};
	const recoverPendingSteers = (): SteeredUserMessage[] => {
		if (ephemeral) return [];
		const saved = pendingDetachedSteers.get(key);
		if (!saved || saved.steers.length === 0) return [];
		if (
			context.messages.length < saved.snapshotLen ||
			(saved.snapshotLen > 0 && (boundaryFingerprint(context.messages[saved.snapshotLen - 1]) ?? "") !== saved.tailFingerprint)
		) {
			pendingDetachedSteers.delete(key);
			return [];
		}
		const out: SteeredUserMessage[] = [];
		const seenIdx = new Set<number>();
		for (const ref of saved.steers) {
			const m = context.messages[ref.index];
			if (!m || m.role !== "user") {
				pendingDetachedSteers.delete(key);
				return [];
			}
			if ((boundaryFingerprint(m) ?? "") !== ref.fingerprint) {
				pendingDetachedSteers.delete(key);
				return [];
			}
			const parts = lastMessageParts(m);
			if ((parts.text ?? "") !== ref.text || parts.images.length !== ref.imageCount) {
				pendingDetachedSteers.delete(key);
				return [];
			}
			out.push({ index: ref.index, text: parts.text ?? "", images: parts.images });
			seenIdx.add(ref.index);
		}
		// Any completed assistant turn or tool result appended after the failure
		// snapshot means another turn/provider already answered the failed steer:
		// discard it so we never replay already-answered prompts or tool actions.
		for (let i = saved.snapshotLen; i < context.messages.length; i++) {
			if (seenIdx.has(i)) continue;
			const m = context.messages[i];
			if (m.role === "assistant") {
				const stopReason = (m as { stopReason?: string }).stopReason;
				if (stopReason === "error" || stopReason === "aborted") continue;
				pendingDetachedSteers.delete(key);
				return [];
			}
			if (m.role === "toolResult") {
				pendingDetachedSteers.delete(key);
				return [];
			}
			if (m.role !== "user") continue;
			if (isBacklogUserShape(blocksToText(m.content))) continue;
			const parts = lastMessageParts(m);
			if (!parts.text && parts.images.length === 0) continue;
			out.push({ index: i, text: parts.text ?? "", images: parts.images });
		}
		return out;
	};
	const recoveredSteers = recoverPendingSteers();
	const rawSteered = ephemeral
		? []
		: collectSteeredUserMessages(
				context.messages,
				deps.roundTrips.pendingIds,
				steerCursor ? Math.max(steerCursor.dispatchedAt, steerCursor.deliveredThrough) : undefined,
		  );
	const steered: SteeredUserMessage[] = (() => {
		if (recoveredSteers.length === 0) return rawSteered;
		if (rawSteered.length === 0) return isContinuation ? recoveredSteers : [];
		const byIdx = new Map<number, SteeredUserMessage>();
		for (const s of recoveredSteers) byIdx.set(s.index, s);
		for (const s of rawSteered) byIdx.set(s.index, s);
		return [...byIdx.values()].sort((a, b) => a.index - b.index);
	})();
	// Tracked for the main fresh-dispatch path when retrying a failed detached
	// steer (or a steerLedFresh dispatch): if that dispatch fails too, restore
	// the cursor and keep the steer queued for the next retry.
	let mainSteeredActive: SteeredUserMessage[] = [];
	let prevMainSteerCursor: { dispatchedAt: number; deliveredThrough: number } | undefined;
	let mainSteerCursorUpdated = false;
	const restoreMainSteerOnFailure = (): void => {
		if (mainSteerCursorUpdated) {
			if (prevMainSteerCursor) steerCursors.set(key, prevMainSteerCursor);
			else steerCursors.delete(key);
		}
		if (mainSteeredActive.length > 0) savePendingSteers(mainSteeredActive);
	};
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
	// Images ride tool results on BOTH engines (ACP probe 2026-09-05;
	// stream-json probe 2026-09-07: the CLI's MCP client delivers tool-result
	// image content to the model — two-tone PNG named from the result alone,
	// no decoders in the frame trail). The late-delivery PROMPT stays
	// text-only: image blocks ride driver.run images instead, so both
	// engines deliver them (ACP native prompt blocks; stream-json staged
	// files).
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
	const collectStranded = (
		anchor?: {
			conversationId?: string;
			fence?: SessionFence;
			outcome?: Promise<TurnOutcome>;
		},
		unanchoredOpts?: {
			allowForeignRedelivery: boolean;
			hasCurrentUserInput: boolean;
		},
	): LateToolResult[] => {
		let groupConv = anchor?.conversationId;
		let groupFence = anchor?.fence ? { ...anchor.fence } : undefined;
		let groupOutcome = anchor?.outcome;
		let groupExpectedStoreConv: string | null | undefined;
		let hasGroup = anchor !== undefined;
		const allowForeign = unanchoredOpts?.allowForeignRedelivery ?? false;
		const hasUserInput = unanchoredOpts?.hasCurrentUserInput ?? false;
		const claimed = deps.roundTrips.claimAllUndelivered((view) => {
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
		});
		if (claimed.length === 0) return [];
		if (groupConv !== undefined) redeliveryConversation ??= groupConv;
		if (groupFence) turnFence = mergeTurnFence(turnFence, groupFence);
		if (groupExpectedStoreConv !== undefined && (expectedStoreConv === null || groupExpectedStoreConv !== null)) {
			expectedStoreConv = groupExpectedStoreConv;
		}
		return claimed.map((view) => {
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
	/** Stream-json has no image channel in the turn input: stage the blocks
	 *  to temp files and let the note point the model at the bridge read
	 *  tool, whose result images the CLI delivers (probe 2026-09-07). ACP
	 *  rides native content blocks; no staging there. */
	const stageImageNote = (imgs: Array<{ data: string; mimeType: string }>): string => {
		if (deps.engine === "acp" || imgs.length === 0) return "";
		const staged = stagePromptImages(imgs);
		if (!staged) {
			deps.log?.("turn-warning", { reason: "image-staging-failed", count: imgs.length }, "warn");
			// Silence would strand the pixels forever: on a redelivery the claim
			// is already consumed, so the model must at least learn the image
			// existed and re-request it.
			return `\n\n[${imgs.length} image(s) could not be delivered to this turn; ask the user to re-attach or re-read the original path.]`;
		}
		return `\n\n${buildImageNote(staged.paths)}`;
	};

	const entry = entries.find((e) => e.id === model.id) ?? null;
	const agyModel = entry?.full ?? model.id;
	const effort = entry?.efforts?.length ? toAgyEffort(options?.reasoning, entry.efforts) : undefined;

	let handle: TurnHandle | undefined;
	// True when THIS pass dispatched a fresh driver.run on the digest flow
	// (the sync dispatch and live re-attaches leave it false): it keys the
	// settle contract below so a digest redelivery over a sync-latched
	// session settles digest-shaped.
	let digestDispatched = false;
	// The codemode note ships only when the engine's catalog actually has
	// the tool: pi registers codemode inactive by default, and the note
	// would otherwise point at scripts the engine cannot call. No probe
	// dep (tests) reads as "the configured mode is authoritative".
	let codemodeNote = false;
	if (config.bridgeTools === "codemode") {
		// A stale pi handle throws on getActiveTools after /reload or a
		// session replacement; fall back to the configured value rather
		// than killing the turn from the prompt-builder path.
		try {
			codemodeNote = deps.hasActiveTool?.("codemode") ?? true;
		} catch {
			codemodeNote = true;
		}
	}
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
	const acpToolsDirect = deps.engine === "acp" && config.bridgeTools === "all" && acpBashActive;
	// The sync orchestrator for THIS pass when the sync gate dispatched; the
	// settle (and the park persist) sit outside the fresh-pass block, so the
	// binding is function-level (the round-1 settle scope trap).
	let syncTurn: AcpHistorySync | undefined;
	// Name of the carrier agent staged for THIS turn's fresh conversation, if
	// any. Recorded into stagedAgentByConversation once the outcome binds the
	// conversation id, so later gate-closed turns pass the same agent.
	let stagedAgentName: string | undefined;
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
	const active = isContinuation ? deps.driver.reentry() : null;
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
		const run = extractTrailingUserRun(context.messages, watermark, boundaryTrusted);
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
			late.push(
				...collectStranded(
					late.length > 0
						? {
								conversationId:
									deadGroupConv ??
									redeliveryConversation ??
									(existingMatchesTurnFence() ? existing?.conversationId : undefined),
								fence: turnFence,
								outcome: deadGroupOutcome,
							}
						: undefined,
					{ allowForeignRedelivery, hasCurrentUserInput: hasEffectiveCurrentUserInput },
				),
			);
		}
		// Any undelivered steer (including one preceding a second park's
		// toolResult), or a trailing user prompt arriving alongside an escalated
		// tool result after a peer unbinds the old conversation, leads the fresh
		// dispatch instead of stopping quietly so the user message is answered
		// rather than dropped. The sweep below must not re-deliver what that
		// dispatch just shipped.
		const steerCanLead = steered.length > 0 || (escalatedNames.length > 0 && hasCurrentUserInput);
		if (isContinuation && late.length === 0 && steerCanLead) steerLedFresh = true;
		const activeSteers = steerLedFresh && steered.length > 0 ? steered : hasRecoveredSteers ? recoveredSteers : [];
		const useSteeredInput = activeSteers.length > 0;
		const steeredTexts = useSteeredInput ? activeSteers.map((s) => s.text).filter(Boolean) : [];
		const effectiveUserPrompt = useSteeredInput ? steeredTexts.join("\n\n") || userPrompt : userPrompt;
		const effectiveImages = useSteeredInput ? activeSteers.flatMap((s) => s.images) : images;
		const effectiveRunTexts = useSteeredInput ? steeredTexts : run.texts;
		const effectiveRunStart = useSteeredInput ? activeSteers[0].index : run.runStart;
		if (useSteeredInput) mainSteeredActive = activeSteers;
		if (isContinuation && late.length === 0 && !steerCanLead) {
			if (escalatedNames.length === 0) {
				deps.log?.("turn-error", { reason: "tool-result-no-active-turn" }, "warn");
				finalize(stream, blocks, "error", "tool result arrived but no antigravity turn is running");
				return;
			}
			// Escalated results, all already delivered through polls: the model
			// has them in context. Settle quietly instead of erroring.
			appendText(stream, blocks, `[bridge] ${escalatedNames.join(", ")} finished; the result is available via ${POLL_TOOL_NAME}.`);
			finalize(stream, blocks, "stop");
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
			finalize(stream, blocks, "stop");
			return;
		}
		// Resume pass (issue #8): pi's retry dropped the failed attempt from the
		// projected context, so the transcript ends in a toolResult or assistant
		// message and there is no user prompt, no pending park, and nothing
		// late. With a bound conversation, agy holds the task history: re-open
		// it with a synthetic resume prompt instead of the hard error below
		// (pi does not retry that error; it stalls unattended sessions). The
		// binding is required here: "continue" into a brand-new conversation
		// has no task to continue, so unbound tails take freshResume below and
		// ship the history. Restricted to the two retry tails: an empty
		// transcript (lastRole undefined) and a user tail both keep their
		// existing behavior.
		const hasCompactionSummary = findLastCompactionIdx(context.messages) >= 0;
		const resume =
			!effectiveUserPrompt &&
			effectiveImages.length === 0 &&
			late.length === 0 &&
			!tailHasRejectedDead &&
			Boolean(existing?.conversationId) &&
			(lastRole === "toolResult" || lastRole === "assistant");
		// A bound resume whose window since the trusted watermark holds turns
		// agy did not produce (another provider served steps after agy's last
		// turn, then failed over back mid-task): those turns ship in the bound
		// digest, trailing messages included, under a takeover prompt. A zero
		// watermark (an untrusted boundary) has no known window and keeps the
		// plain resume, as does a pure same-provider retry. Sync records zero
		// the watermark by contract: their confirmed checkpoint bounds the
		// window instead (see syncTakeover below).
		const syncHandoffActive =
			!ephemeral &&
			config.handoff === "sync" &&
			(deps.engine ?? config.engine) === "acp" &&
			!existing?.sync?.digestFallback;
		const syncCheckpointEnd =
			resume && watermark === 0 && syncHandoffActive && existing?.sync
				? checkpointMessageEnd(context.messages, existing.sync, syncExcluded)
				: undefined;
		const foreignResume =
			resume &&
			(watermark > 0
				? windowHasForeignTurns(context.messages, watermark)
				: syncCheckpointEnd !== undefined && windowHasForeignTurns(context.messages, syncCheckpointEnd));
		// Fresh-conversation resume: the same retry tails with NO bound
		// conversation. Seed a fresh agy conversation with the fresh-mode digest
		// including the trailing messages (includeLast) instead of failing with
		// the unretryable "No user message" error. Two shapes:
		// - compaction: session_compact rotated the old agy conversation (so
		//   existing is null) and pi's compacted transcript ends mid-tool-loop;
		//   the compaction summary leads the digest.
		// - handoff: the session never bound (or lost its binding), e.g. a
		//   failover from another provider after its tool calls; the digest
		//   carries the whole session history from index 0.
		const freshResume =
			!ephemeral &&
			!effectiveUserPrompt &&
			effectiveImages.length === 0 &&
			late.length === 0 &&
			!tailHasRejectedDead &&
			!existing?.conversationId &&
			(lastRole === "toolResult" || lastRole === "assistant");
		const compactionResume = freshResume && (compactionHandoff || hasCompactionSummary);
		// Sync handoff mode owns every takeover (bound or unbound): it rides
		// the sync coordinator so the settle leaves a confirmed checkpoint and
		// the next user turn continues instead of rebuilding over (and
		// re-sending) the takeover's history. A takeover whose sync input
		// exceeds the outbound frame budget falls back to the (truncating)
		// digest path and latches the session to digest (syncDigestLatch): a
		// checkpoint must never claim truncated history.
		const syncTakeover = syncHandoffActive && (resume || freshResume);
		const prompt = resume
			? foreignResume
				? BOUND_HANDOFF_RESUME_PROMPT
				: RESUME_PROMPT
			: compactionResume
				? COMPACTION_RESUME_PROMPT
				: freshResume
					? HANDOFF_RESUME_PROMPT
					: effectiveUserPrompt;
		if (resume) deps.log?.("resume-turn", { conversation: existing?.conversationId, foreign: foreignResume }, "error");
		// Synthetic resumes that carry the history the prompt refers to: the
		// trailing messages join the digest window (includeLast).
		const digestIncludesTail = freshResume || foreignResume;
		if (compactionResume) deps.log?.("compaction-resume-turn", { key, handoff: compactionHandoff }, "info");
		else if (freshResume) deps.log?.("handoff-resume-turn", { key, tail: lastRole }, "info");
		// An image-only message (no text) is valid on the ACP engine; only fail
		// when there is nothing at all to send (no text, no images, no late
		// tool results to deliver).
		if (!prompt && effectiveImages.length === 0 && late.length === 0) {
			deps.log?.("turn-error", { reason: tailHasRejectedDead ? "late-result-destination-mismatch" : "no-user-message" }, "error");
			finalize(
				stream,
				blocks,
				"error",
				tailHasRejectedDead
					? "Late tool result belongs to a different session store or conversation and cannot be delivered here."
					: "No user message to send to agy.",
			);
			return;
		}
		// Late and resume turns re-open the conversation with a synthetic
		// prompt; the digest would re-send context agy already holds (against a
		// stale watermark: a failed pass never advances it), so skip it.
		// Post-compaction handoff / freshResume / foreignResume always ship the
		// digest once even if config.digest is false: the fresh conversation
		// has no prior history, and a foreign window is history agy never saw;
		// the digest is the only carrier of either.
		const engine = deps.engine ?? config.engine;
		// A joined run can outgrow the stream-json silent-drop cap on its own
		// (issue #24): the digest budget used to absorb these bytes. Truncate
		// oldest-first, keeping the newest run members; synthetic resume
		// prompts have no run behind them and keep their existing behavior.
		let deliveredPrompt = prompt ?? "";
		let runTruncated = false;
		if (engine !== "acp" && effectiveRunTexts.length > 0) {
			const budget = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN;
			if (Buffer.byteLength(deliveredPrompt, "utf8") > budget) {
				const kept: string[] = [];
				let used = 0;
				for (let i = effectiveRunTexts.length - 1; i >= 0; i--) {
					const cost = Buffer.byteLength(effectiveRunTexts[i], "utf8") + 2;
					if (used + cost > budget - 16) break;
					kept.unshift(effectiveRunTexts[i]);
					used += cost;
				}
				runTruncated = true;
				if (kept.length > 0) {
					deliveredPrompt = `[truncated]\n${kept.join("\n\n")}`;
				} else {
					// A single member bigger than the whole budget: hard-slice it
					// (visible truncation) rather than ship a silently dropped
					// turn (issue #2) or an empty prompt.
					const head = Buffer.from(effectiveRunTexts[effectiveRunTexts.length - 1], "utf8").subarray(0, Math.max(0, budget - 32));
					deliveredPrompt = `[truncated]\n${head.toString("utf8")}`;
				}
			}
		}
		// --- sync handoff mode (opt-in via AGY_HANDOFF=sync, ACP-only) ---
		// The checkpoint/plan owns continuity instead of the digest: history
		// ships as a framed resource block, the record persists the zeroed
		// contract, and the settle bypasses the digest store writes. Late/strand
		// redelivery and the churn latch stay on the digest flow. Takeovers
		// (retry-dropped resumes, fresh/compaction seeding) ride sync so they
		// leave a checkpoint; one whose input exceeds the frame budget takes
		// the digest path and latches digestFallback instead.
		// A fresh dispatch of the trailing user run opens a new steering window:
		// everything up to here is the prompt the turn carries, so mid-park
		// steers must land strictly after this index. Handoffs that carry the
		// history (fresh/compaction seeding, a bound foreign window) open one
		// too: their digest delivered every user message up to here, so a
		// continuation scanning from an older cursor would re-send them as new
		// instructions; so does a sync takeover that rebuilds (its block is the
		// whole transcript), and the sync load-failure swap opens it when it
		// fires. Other synthetic prompts (late strands, the plain resume) do
		// NOT open one - their context may still hold undelivered steers.
		const handoffRuntime = deps.handoffRuntime;
		const syncTurnRequested = config.handoff === "sync" && engine === "acp";
		const plannedSync =
			syncTurnRequested &&
			!ephemeral &&
			!isContinuation &&
			!useSteeredInput &&
			late.length === 0 &&
			((!resume && !freshResume) || syncTakeover) &&
			!redeliveryConversation &&
			!existing?.sync?.digestFallback
				? new AcpHistorySync(syncMessages, existing, { isBacklogShape: isBacklogUserShape })
				: undefined;
		const syncImages = [...images, ...late.flatMap((l) => l.images ?? [])];
		// Takeover prompts by destination: a fresh (rebuilt) conversation gets
		// the seeding wording, a continued one the bound wording.
		const syncPrompt = (fresh: boolean): string =>
			!syncTakeover
				? (userPrompt ?? "")
				: fresh
					? compactionHandoff || hasCompactionSummary
						? COMPACTION_RESUME_PROMPT
						: windowHasForeignTurns(context.messages, 0)
							? HANDOFF_RESUME_PROMPT
							: RESUME_PROMPT
					: foreignResume
						? BOUND_HANDOFF_RESUME_PROMPT
						: RESUME_PROMPT;
		const syncRequest = (fresh: boolean) => ({
			prompt:
				buildFullPrompt(
					config.systemPrompt && fresh ? getCurrentSystemPrompt(context.messages) || undefined : undefined,
					"",
					syncPrompt(fresh),
					{ codemodeOnly: codemodeNote, acpToolsDirect },
				) + stageImageNote(syncImages),
			images: syncImages,
		});
		// An agy-only window continued in the bound conversation: agy already
		// holds every entry past the checkpoint (its own turns and the results
		// its parks delivered), so the plain resume ships no history block and
		// the settle's checkpoint claims the window truthfully.
		const syncAgyHeld = Boolean(plannedSync && syncTakeover && resume && !foreignResume && !plannedSync.freshConversation);
		let syncDigestLatch = false;
		if (plannedSync && syncTakeover && !syncAgyHeld) {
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
		// Window bounding the digest fallback of an over-budget bound foreign
		// takeover: the confirmed checkpoint (the sync record's watermark is 0).
		const digestWatermark = syncDigestLatch && watermark === 0 && syncCheckpointEnd !== undefined ? syncCheckpointEnd : watermark;
		if (syncDigestLatch) latchSync = { version: 1, epoch: (existing?.sync?.epoch ?? 0) + 1, digestFallback: true };
		const openSteerWindow = (): void => {
			if (mainSteerCursorUpdated) return;
			prevMainSteerCursor = steerCursors.get(key);
			mainSteerCursorUpdated = true;
			steerCursors.set(key, {
				dispatchedAt: messageCount,
				deliveredThrough: useSteeredInput ? activeSteers[activeSteers.length - 1].index + 1 : 0,
			});
		};
		if (late.length === 0 && (!resume || foreignResume || (plannedSync !== undefined && !syncDigestLatch && plannedSync.freshConversation))) {
			openSteerWindow();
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
			try {
				// inputFor hard-fails past the outbound frame budget and the
				// coordinator calls throw on invariants: both must fail the turn
				// visibly, not surface as an unhandled rejection.
				const input: { prompt: string; images?: Array<{ data: string; mimeType: string }>; contextBlock?: { uri: string; text: string } } =
					syncAgyHeld ? syncRequest(false) : turn.inputFor(syncRequest(turn.freshConversation));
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
					agent: config.agent,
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
							if (rec.conversationId && store.set(key, syncRecordForStore({ ...rec, conversationId: rec.conversationId }), turnWriteOpts())) {
								recordExpectedStoreConv(rec.conversationId, handle);
							}
						}
					},
					onSessionLoadFailed: () => {
						// session/load died: re-plan as a rebuild and ship the whole
						// history to a fresh conversation; the gate re-opens there.
						const fresh = turn.loadFailed(syncRequest(true));
						if (fresh.contextBlock) delivery = { mode: "sync", trimmed: false, takeover: syncTakeover };
						// The swap ships the whole transcript as history (any
						// shape, the agy-only continue included): every user
						// message up to here is delivered, so the steering window
						// opens at this dispatch like other history handoffs.
						openSteerWindow();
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
				finalize(stream, blocks, "error", err instanceof OutboundFrameBudgetError ? msg : `agy failed to start: ${msg}`);
				return;
			}
		}
		const promptBytes = Buffer.byteLength(deliveredPrompt, "utf8");
		// A truncated run ships alone: the digest budget is spent, and a
		// marker-only digest beside a sliced prompt is noise that also breaks
		// agy's server-side prompt cache.
		const wantDigest = (config.digest || compactionHandoff || freshResume || foreignResume) && !runTruncated;
		const maxChars = digestMaxCharsForEngine(engine, promptBytes);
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
			!syncTurn && wantDigest && maxChars !== null && !digestSkipsLate && (!resume || foreignResume);
		// A handoff digest (compaction handoff, fresh seeding, bound foreign
		// window) is the only carrier of history agy never saw: on stream-json
		// it is fitted to the remaining UTF-8 byte budget (truncated) rather
		// than dropped wholesale by the byte check below. Ordinary digests keep
		// the drop-and-hold path.
		const handoffDigest = compactionHandoff || freshResume || foreignResume;
		const digestRes = !digestBuildable
			? undefined
			: handoffDigest && engine !== "acp"
				? fitDigestToBytes(buildDigest, maxChars!, STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN - promptBytes)
				: buildDigest(maxChars!);
		const digest = digestRes?.text ?? "";
		// Byte-level fail closed (issue #2): the char budget over-reserves for
		// ASCII but a multibyte digest can still exceed the remaining byte
		// room. ACP carries no prompt cap, so the check is stream-json only.
		const digestFinal =
			digest &&
			engine !== "acp" &&
			promptBytes + STREAM_JSON_PROMPT_MARGIN + Buffer.byteLength(digest, "utf8") > STREAM_JSON_PROMPT_CAP
				? ""
				: digest;
		// Watermark delivery invariant (issue #25 follow-up): the record may
		// only claim what reached agy. When a built digest failed the byte
		// check, nothing shipped, so the settle write HOLDS the pre-turn
		// watermark - the whole window re-offers next turn, duplicating
		// nothing because nothing arrived. (maxChars null is defensive: a
		// spent budget co-occurs with runTruncated, which skips the digest
		// deliberately.) Partial renders (budget cut the oldest turns) still
		// advance: the hole can never re-fit under the newest-first budget,
		// and re-offering it every turn would re-embed cap-sized duplicate
		// blocks into agy's DB; the hole is logged instead.
		const digestDropped = wantDigest && (maxChars === null || (digest !== "" && !digestFinal));
		if (digestDropped) {
			nextCount = existing?.lastMessageCount ?? watermark;
			nextBoundary = existing?.digestBoundary;
		}
		if (!syncTurn)
			deps.log?.(
				"digest",
				{
					engine,
					bound: Boolean(existing?.conversationId),
					maxChars,
					bytes: digestFinal ? Buffer.byteLength(digestFinal, "utf8") : 0,
					windowStart: digestRes?.windowStart,
					windowEnd: digestRes?.windowEnd,
					deliveredFrom: digestRes?.deliveredFrom,
					shipped: Boolean(digestFinal),
				},
				digestDropped ? "warn" : "info",
			);
		// The delivered summary id persists only when a digest actually shipped:
		// late/resume/budget-skipped turns carry the previous id forward so the
		// summary is not lost to a turn that never delivered it.
		if (digestFinal) {
			const deliveredIdx = findLastCompactionIdx(context.messages);
			settleSummaryId = deliveredIdx >= 0 ? compactionFingerprint(context.messages[deliveredIdx]) : undefined;
		}
		// G1 delivery per engine. stream-json: digest rides inline in the prompt
		// (the CLI has no context channel). ACP: the server advertises
		// `embeddedContext`, so the digest ships as a native resource block
		// instead of prompt text (plan phase 3). The preamble framing goes INTO
		// the block: an unlabeled blob of other-agent turns is a mild injection
		// surface, and the model needs the use-for-continuity-only instruction.
		// The uri is suffixed per turn so a deduping server cannot serve stale
		// content on turn 2+.
		const embeddedDigest = deps.engine === "acp" && digestFinal ? digestFinal : undefined;
		// G10, fresh conversations only (bound conversations ride agy's own
		// history; re-sending would bloat every prompt and bust the cache).
		// stream-json delivery is a staged agent file, NOT prompt text: agy's
		// stream-json path silently drops any turn past a ~25KB input cap and
		// the dropped turn leaves the conversation permanently unresponsive
		// (issue #2, probed 2026-09-30), and the block routinely crossed it.
		// ACP keeps the inline block (JSON-RPC transport; --agent is a CLI
		// feature). A user-configured agent always wins: never clobber it.
		const gateOpen = config.systemPrompt && !existing?.conversationId;
		const rawSysPrompt = gateOpen ? getCurrentSystemPrompt(context.messages) || undefined : undefined;
		let sysPrompt = rawSysPrompt;
		let agent = config.agent;
		if (deps.engine !== "acp") {
			if (rawSysPrompt && !config.agent) {
				const stagedBody = [
					SYSTEM_PROMPT_PREAMBLE,
					rawSysPrompt,
					toolNotes({ codemodeOnly: codemodeNote, acpToolsDirect }),
				].join("\n\n");
				const stagedName = stageSyspromptAgent(stagedBody);
				if (stagedName) {
					// Issue #30 telemetry: separates "scrub ran, still 429" from
					// "pi reworded upstream and the scrub no longer matches".
					const scrub = carrierScrubInfo(stagedBody);
					deps.log?.("sysprompt-scrub", { opening: scrub.opening, docsLine: scrub.docsLine }, "info");
					agent = stagedName;
					sysPrompt = undefined;
					stagedAgentName = stagedName;
				}
				// Staging failed: inline fallback. The silent-drop guard below
				// keeps the resulting cap failure visible instead of quiet.
			} else if (rawSysPrompt && config.agent && !warnedUserAgentConflict) {
				warnedUserAgentConflict = true;
				deps.log?.(
					"sysprompt-agent-conflict",
					{ agent: config.agent, effect: "system prompt ships inline in the prompt (over-cap drop risk)" },
					"warn",
				);
			} else if (!rawSysPrompt && !config.agent && existing?.conversationId) {
				// Gate closed (bound conversation): pass the carrier staged for
				// THIS conversation, if any, so the driver profile never drifts on
				// "agent" and a respawned process reloads its own instructions.
				agent = stagedAgentByConversation.get(existing.conversationId);
			}
		}
		// Issue #25: an ACP session/load failure silently creates a fresh agy
		// conversation mid-turn, and the bound-mode prompt (G10 gate closed by
		// the binding, bound:true digest skipping own turns) would ship blind.
		// This variant is built as-if-fresh; the driver swaps it in only when
		// the load actually fails. stream-json cannot detect that drop, so it
		// is ACP-only.
		// Late/stranded image results ride driver.run images (the redelivery
		// prompt is text-only); user-message images ride them on ACP natively
		// and staged files on stream-json. Never attach the current session's
		// user prompt or images to a foreign redelivery (e.g. a pre-compaction
		// strand redelivering into the rotated-away conversation).
		const omitCurrentInputForForeignRedelivery =
			late.length > 0 &&
			requestConversation !== null &&
			(handoffArmedAtStart || existing?.conversationId !== requestConversation);
		const runImages = [
			...(omitCurrentInputForForeignRedelivery ? [] : effectiveImages),
			...late.flatMap((l) => l.images ?? []),
		];
		if (digestFinal) delivery = { mode: "digest", trimmed: !!digestRes?.trimmed, takeover: digestIncludesTail };
		let fallbackDelivery: HistoryDelivery | undefined;
		const acpFallback =
			!syncTurn && deps.engine === "acp" && requestConversation && (!resume || foreignResume) && late.length === 0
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
								buildFullPrompt(fbSys, "", foreignResume ? HANDOFF_RESUME_PROMPT : deliveredPrompt, { codemodeOnly: codemodeNote, acpToolsDirect }) +
								stageImageNote(runImages),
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
				: buildFullPrompt(sysPrompt, embeddedDigest ? "" : digestFinal, deliveredPrompt, { codemodeOnly: codemodeNote, acpToolsDirect, freshDigest: !existing?.conversationId }) +
					(freshLate ? `\n\n${buildLateResultPrompt(late)}` : "")) +
			stageImageNote(runImages);
		if (!syncTurn) {
			try {
				let confirmedDigestConv: string | undefined;
				handle = await deps.driver.run({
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
					agent,
					fallback: acpFallback,
					onSessionBound: ({ sessionId, fresh }) => {
						confirmedDigestConv = sessionId;
						if (acpFallback && fresh && sessionId !== requestConversation) delivery = fallbackDelivery;
						if (foreignResume && acpFallback && fresh && sessionId !== requestConversation) {
							adoptedFallbackConv = sessionId;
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
					contextBlock: embeddedDigest
						? {
								uri: `urn:pi-bridge:context-digest/${messageCount}`,
								text: `${digestPreamble(Boolean(existing?.conversationId))}\n\n${embeddedDigest}`,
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
				finalize(stream, blocks, "error", `agy failed to start: ${msg}`);
				return;
			}
		}
	}

	if (!handle) {
		// Unreachable in practice: every non-finalized path above dispatched a
		// turn. Fail visibly instead of arguing with the type checker.
		for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
		unclaimClaimedDead();
		finalize(stream, blocks, "error", "agy turn was not dispatched");
		return;
	}

	ensureStarted(stream, blocks);
	const diffCtx = new TurnDiffContext(createExecGitOps());
	// Background latch: one WaitMsBeforeAsync-shaped native call this turn is
	// enough; the watcher arms at the settled end, filtered by turnStartMs so
	// the cumulative task dir never re-reports older turns' logs.
	const turnStartMs = Date.now();
	let nativeBackgroundSeen = false;
	// Issue #16 guard: quota reclassification applies to text-only turns only.
	let sawToolOrThought = false;
	// Track streamed text per dispatch so a detached steer turn that finishes
	// with an outcome-only response (e.g. deadline-recovered answer) still emits
	// its text even if the earlier conversation A already opened blocks.textIdx.
	let sawTextThisDispatch = false;
	const feats: ActivityFeatures = {
		replay: deps.replay,
		nativeActive: deps.nativeActive,
		roundTrips: deps.roundTrips,
		engine: deps.engine,
		onNativeEvent: deps.onNativeEvent,
		onBackgroundArg: () => {
			nativeBackgroundSeen = true;
		},
		roster: deps.roster,
		log: deps.log,
	};

	const drainTurn = async (h: TurnHandle): Promise<"parked" | undefined> => {
		const turnFeats: ActivityFeatures = { ...feats, turnHandle: h };
		for (;;) {
			const activity = await h.next();
			if (!activity) break;
			if (activity.type === "text" && typeof activity.delta === "string" && activity.delta.length > 0) sawTextThisDispatch = true;
			if (activity.type !== "text" && activity.type !== "usage") sawToolOrThought = true;
			if (consumeActivity(stream, blocks, activity, diffCtx, cwd, turnFeats) === "parked") return "parked";
		}
	};
	if ((await drainTurn(handle)) === "parked") {
		reportDelivery();
		commitClaimedDead();
		if (!ephemeral && mainSteeredActive.length > 0) pendingDetachedSteers.delete(key);
		// A park proves agy got the prompt and is working in this conversation.
		// Persist a first-turn binding now: otherwise a first-ever turn that
		// parks and then dies (failed continuation, process restart) leaves no
		// record, and the retry-dropped tail (issue #8) has nothing to resume
		// into. Only when no record exists: an unbound run() cannot have
		// recreated a conversation, so the snapshot id is the real one, and
		// the staged agent must move with the binding or a stream-json resume
		// re-runs without its carrier-agent profile.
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
							syncRecordForStore({ ...rec, conversationId: rec.conversationId }),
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
					if (persisted) {
						recordExpectedStoreConv(parkedConv, handle);
						if (stagedAgentName) stagedAgentByConversation.set(parkedConv, stagedAgentName);
					}
				}
			}
		}
		return;
	}

	let outcome = await handle.outcome;
	if (outcome.promptAttempted === false) {
		// ACP failed or aborted during connection/session setup before invoking
		// session/prompt: release in-flight claims so a retry re-checks fences
		// and live ownership stamps instead of silently dropping the result.
		for (const l of late) if (l.callId) deps.roundTrips.unclaim(l.callId);
		unclaimClaimedDead();
	} else {
		commitClaimedDead();
	}
	if (outcome.conversationId) {
		deps.roundTrips.stampTurnConversation(handle.outcome, outcome.conversationId, turnFence);
	}
	// Issue #2 recovery paths. agy's stream-json prompt path silently drops an
	// over-cap turn (SUCCESS, empty response, zero usage, NO model step) and a
	// dropped turn leaves the conversation permanently unresponsive, so both
	// failures clear the binding instead of settling a quiet empty reply —
	// settling OK here would persist a dead conversation for every later turn
	// (probe 2026-09-30: resume of a dropped-turn conversation never returns
	// a result frame). stream-json only: the ACP driver leaves the evidence
	// fields undefined. modelOutputSeen === false keeps deadline kills of a
	// turn that demonstrably worked (it parked, so a model step arrived) on
	// the plain retryable error path: "conversation is dead" would be wrong
	// for a first turn, and deleting a park-time binding (issue #8) would
	// strip the retry of its conversation.
	const oldConv =
		outcome.conversationId ??
		deadGroupConv ??
		redeliveryConversation ??
		(existingMatchesTurnFence() ? existing?.conversationId : undefined) ??
		null;
	const liveStoreState =
		!ephemeral && isContinuation && !steerLedFresh && steered.length > 0 ? store.getChecked(key) : null;
	const steersMatchConv =
		steered.length > 0 &&
		Boolean(oldConv) &&
		!rotationGuardArmed() &&
		!isForeignRedelivery() &&
		existingMatchesTurnFence() &&
		liveStoreState !== null &&
		liveStoreState.ok &&
		fencesCompatible(store.currentFence(), turnFence) &&
		(liveStoreState.session === null
			? expectedStoreConv === null
			: liveStoreState.session.conversationId === oldConv);
	// A user cancellation must stop delivery, but an error/drop in the old
	// conversation A must not discard queued input meant for A's replacement.
	const hasDetachedSteers =
		!ephemeral &&
		isContinuation &&
		!steerLedFresh &&
		steered.length > 0 &&
		!steersMatchConv &&
		!outcome.aborted &&
		!options?.signal?.aborted;
	const silentDrop = outcome.status === "OK" && outcome.modelOutputSeen === false;
	const poisonedResume =
		outcome.status === "ERROR" &&
		outcome.deadline !== undefined &&
		outcome.sawResult === false &&
		outcome.modelOutputSeen === false &&
		Boolean(existing?.conversationId);
	if (silentDrop || poisonedResume) {
		if (!ephemeral && !rotationGuardArmed() && !isForeignRedelivery() && (existing?.conversationId || outcome.conversationId)) {
			store.delete(key, turnWriteOpts());
			if (outcome.conversationId) stagedAgentByConversation.delete(outcome.conversationId);
		}
		deps.log?.(
			"turn-error",
			{
				reason: silentDrop ? "silent-overcap-drop" : "poisoned-conversation",
				conversation: outcome.conversationId ?? null,
			},
			"error",
		);
		if (!hasDetachedSteers) {
			restoreMainSteerOnFailure();
			// A deadline with no model output is a stall/timeout, not the over-cap
			// signature: label it by its real cause (the deadline guard's recovered-
			// answer probe can settle OK with an empty response after the kill).
			const dropCause = outcome.deadline
				? "the turn hit its time limit and produced no model output"
				: "the prompt was silently dropped (agy discards prompts past ~25KB with no error)";
			finalize(
				stream,
				blocks,
				"error",
				silentDrop
					? `agy returned success but produced no model output: ${dropCause}. Common cause: a very large pasted prompt. The conversation binding was cleared; retry with a smaller prompt.`
					: "agy stopped responding on the resumed conversation (no response frame before the deadline; the conversation is dead). The binding was cleared, so the next antigravity turn starts a fresh conversation.",
			);
			return;
		}
	}
	// Issue #16: agy streams the account quota notice as agent text and ends
	// the turn OK; settle it as a retryable error so provider failover fires.
	// Text-only turns only, and the binding is untouched below: the
	// conversation itself is healthy, unlike the silentDrop signature above.
	let oldTurnQuota = false;
	if (outcome.status === "OK" && !silentDrop && !outcome.aborted && !sawToolOrThought) {
		const quota = detectQuotaNotice(outcome.response);
		if (quota) {
			oldTurnQuota = true;
			deps.log?.("turn-error", { reason: "quota-exhausted", resetsIn: quota.resetsIn ?? null }, "error");
			if (!hasDetachedSteers) {
				restoreMainSteerOnFailure();
				finalize(stream, blocks, "error", quotaErrorMessage(quota));
				return;
			}
		}
	}
	if (outcome.status === "OK" && !outcome.aborted && outcome.promptAttempted !== false && !silentDrop && !oldTurnQuota) reportDelivery();
	// Gap closer: the result landed while the turn was still live (reentry
	// above), the turn ended, and the model never polled. Same strand, same
	// fix: sweep and deliver as a late run in the same conversation. Single
	// shot: claims are single-use, so a re-delivered strand cannot reappear
	// here; a late run that parks hands recovery to the next pi pass.
	// A late-start failure must invalidate the sync contract below: its
	// checkpoint would claim the steer agy never received.
	let lateStartFailed = false;
	let detachedSteerSettled = false;
	const oldTurnHealthy = outcome.status === "OK" && !silentDrop && !poisonedResume && !oldTurnQuota;
	if (!ephemeral && isContinuation && !outcome.aborted && !options?.signal?.aborted && (oldTurnHealthy || hasDetachedSteers)) {
		const more =
			steerLedFresh || !oldTurnHealthy
				? []
				: collectStranded({
						conversationId:
							outcome.conversationId ??
							deadGroupConv ??
							redeliveryConversation ??
							(existingMatchesTurnFence() ? existing?.conversationId : undefined),
						fence: turnFence,
						outcome: handle.outcome,
					});
		// Steered messages join the same late run: pi delivered them into the
		// context while the turn was parked and the reentry pass sent nothing
		// to agy, so this sweep is the only delivery window left.
		if (!steerLedFresh && (more.length > 0 || steered.length > 0)) {
			const conv =
				outcome.conversationId ??
				deadGroupConv ??
				redeliveryConversation ??
				(existingMatchesTurnFence() ? existing?.conversationId : undefined) ??
				null;
			// Never deliver steered user input (text or images) to a stale or
			// foreign conversation after a clear, compaction rotation, or peer
			// rebind/unbind: route it independently to the current destination
			// instead, because holding a watermark alone cannot trigger another turn.
			const canDeliverSteersToConv =
				oldTurnHealthy &&
				steered.length > 0 &&
				Boolean(conv) &&
				!rotationGuardArmed() &&
				!isForeignRedelivery() &&
				existingMatchesTurnFence() &&
				liveStoreState !== null &&
				liveStoreState.ok &&
				fencesCompatible(store.currentFence(), turnFence) &&
				(liveStoreState.session === null
					? expectedStoreConv === null
					: liveStoreState.session.conversationId === conv);
			const attachedSteers = canDeliverSteersToConv ? steered : [];
			const detachedSteers = steered.length > 0 && !canDeliverSteersToConv ? steered : [];
			if (more.length > 0 || attachedSteers.length > 0) {
				const steerText = attachedSteers.map((s) => s.text).filter(Boolean).join("\n\n");
				const latePrompt = more.length > 0 ? buildLateResultPrompt(more, steerText || undefined) : steerText;
				// stream-json silently drops any prompt past the cap (issue #2) and
				// the dropped turn leaves the conversation unresponsive: slice the
				// steer visibly instead of killing it.
				const lateBudget = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN;
				let deliveredLatePrompt = latePrompt;
				if ((deps.engine ?? config.engine) !== "acp" && Buffer.byteLength(latePrompt, "utf8") > lateBudget) {
					deliveredLatePrompt = `[truncated]\n${Buffer.from(latePrompt, "utf8").subarray(0, Math.max(0, lateBudget - 32)).toString("utf8")}`;
					deps.log?.(
						"turn-warning",
						{ reason: "steer-prompt-truncated", bytes: Buffer.byteLength(latePrompt, "utf8"), budget: lateBudget },
						"warn",
					);
				}
				const moreImages = [...more.flatMap((s) => s.images ?? []), ...attachedSteers.flatMap((s) => s.images)];
				deps.log?.(
					"steered-redelivery-turn",
					{ tools: more.map((s) => s.name), steered: attachedSteers.length, conversation: conv },
					"info",
				);
				if (!conv) {
					// Unbindable: a brand-new conversation would answer the steer with
					// zero context. Release the claims and hold the watermark - the
					// digest re-offers the steer once a conversation is bound.
					for (const l of more) if (l.callId) deps.roundTrips.unclaim(l.callId);
					lateStartFailed = true;
					if (attachedSteers.length > 0) {
						nextCount = attachedSteers[0].index;
						nextBoundary = boundaryFingerprint(context.messages[attachedSteers[0].index - 1]);
					}
					deps.log?.("turn-warning", { reason: "steer-redelivery-unbound", steered: attachedSteers.length }, "warn");
				} else {
					const prevAttachedCursor = steerCursors.get(key) ? { ...steerCursors.get(key)! } : undefined;
					const attachedPrecedesNonUserTail =
						attachedSteers.length > 0 && attachedSteers[attachedSteers.length - 1].index < context.messages.length - 1;
					try {
						let confirmedLateConv: string | undefined;
						let lateHandle: TurnHandle | undefined;
						lateHandle = await deps.driver.run({
							cwd,
							model: agyModel,
							effort,
							mode: config.mode,
							skipPermissions: config.skipPermissions,
							timeoutMin: config.turnTimeoutMin,
							inactivityMin: config.inactivityTimeoutMin,
							conversationId: conv,
							prompt: deliveredLatePrompt + stageImageNote(moreImages),
							images: moreImages.length > 0 ? moreImages : undefined,
							agent: config.agent ?? (conv ? stagedAgentByConversation.get(conv) : undefined),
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
						// Accepted by agy from here on: a parked late run hands
						// recovery to the next pass, which must not re-collect it.
						const cursor = steerCursors.get(key);
						if (cursor && attachedSteers.length > 0) cursor.deliveredThrough = attachedSteers[attachedSteers.length - 1].index + 1;
						sawToolOrThought = false;
						sawTextThisDispatch = false;
						if ((await drainTurn(lateHandle)) === "parked") {
							if (attachedSteers.length > 0) pendingDetachedSteers.delete(key);
							return;
						}
						outcome = await lateHandle.outcome;
						if (outcome.promptAttempted === false) {
							for (const l of more) if (l.callId) deps.roundTrips.unclaim(l.callId);
						}
						if (outcome.conversationId) {
							deps.roundTrips.stampTurnConversation(lateHandle.outcome, outcome.conversationId, turnFence);
						}
						if (attachedSteers.length > 0) {
							const lateSilentDrop = outcome.status === "OK" && outcome.modelOutputSeen === false;
							const latePoisonedResume =
								outcome.status === "ERROR" &&
								outcome.deadline !== undefined &&
								outcome.sawResult === false &&
								outcome.modelOutputSeen === false &&
								Boolean(existing?.conversationId);
							const lateQuota =
								outcome.status === "OK" && !outcome.aborted && !sawToolOrThought ? detectQuotaNotice(outcome.response) : null;
							if (outcome.status !== "OK" || outcome.aborted || lateSilentDrop || latePoisonedResume || lateQuota) {
								if (prevAttachedCursor) steerCursors.set(key, prevAttachedCursor);
								else steerCursors.delete(key);
								savePendingSteers(attachedSteers);
								if (lateSilentDrop || latePoisonedResume) {
									if (!rotationGuardArmed() && !isForeignRedelivery() && (existing?.conversationId || outcome.conversationId)) {
										store.delete(key, turnWriteOpts());
										if (outcome.conversationId) stagedAgentByConversation.delete(outcome.conversationId);
									}
									deps.log?.(
										"turn-error",
										{
											reason: lateSilentDrop ? "silent-overcap-drop" : "poisoned-conversation",
											conversation: outcome.conversationId ?? null,
										},
										"error",
									);
									const dropCause = outcome.deadline
										? "the turn hit its time limit and produced no model output"
										: "the prompt was silently dropped (agy discards prompts past ~25KB with no error)";
									finalize(
										stream,
										blocks,
										"error",
										lateSilentDrop
											? `agy returned success but produced no model output: ${dropCause}. Common cause: a very large pasted prompt. The conversation binding was cleared; retry with a smaller prompt.`
											: "agy stopped responding on the resumed conversation (no response frame before the deadline; the conversation is dead). The binding was cleared, so the next antigravity turn starts a fresh conversation.",
									);
									return;
								}
								if (lateQuota) {
									deps.log?.("turn-error", { reason: "quota-exhausted", resetsIn: lateQuota.resetsIn ?? null }, "error");
									finalize(stream, blocks, "error", quotaErrorMessage(lateQuota));
									return;
								}
							} else {
								pendingDetachedSteers.delete(key);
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
						lateStartFailed = true;
						if (attachedSteers.length > 0) {
							if (prevAttachedCursor) steerCursors.set(key, prevAttachedCursor);
							else steerCursors.delete(key);
							savePendingSteers(attachedSteers);
							nextCount = attachedSteers[0].index;
							nextBoundary = boundaryFingerprint(context.messages[attachedSteers[0].index - 1]);
						}
						deps.log?.(
							"turn-error",
							{ reason: "redelivery-start-failed", error: msg },
							"error",
						);
						if (attachedPrecedesNonUserTail) {
							finalize(stream, blocks, "error", `agy failed to start: ${msg}`);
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
					savePendingSteers(detachedSteers);
					deps.log?.("steer-redelivery-deferred", { reason: "corrupt-store", steered: detachedSteers.length }, "warn");
					finalize(
						stream,
						blocks,
						"error",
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
					const steerEngine = deps.engine ?? config.engine;
					const steerTextRaw = detachedSteers.map((s) => s.text).filter(Boolean).join("\n\n");
					const steerImages = detachedSteers.flatMap((s) => s.images);
					const steerBudget = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN;
					let deliveredSteerPrompt = steerTextRaw;
					let steerTruncated = false;
					if (steerEngine !== "acp" && Buffer.byteLength(steerTextRaw, "utf8") > steerBudget) {
						steerTruncated = true;
						deliveredSteerPrompt = `[truncated]\n${Buffer.from(steerTextRaw, "utf8").subarray(0, Math.max(0, steerBudget - 32)).toString("utf8")}`;
						deps.log?.(
							"turn-warning",
							{ reason: "steer-prompt-truncated", bytes: Buffer.byteLength(steerTextRaw, "utf8"), budget: steerBudget },
							"warn",
						);
					}
					const curRawWatermark = curExisting?.lastMessageCount ?? 0;
					const curStoredBoundary = curExisting?.digestBoundary;
					const curBoundaryTrusted =
						curRawWatermark === 0 ||
						curStoredBoundary === undefined ||
						curStoredBoundary === boundaryFingerprint(context.messages[curRawWatermark - 1]);
					const curWatermark = curRawWatermark > 0 && curBoundaryTrusted ? curRawWatermark : 0;
					const curWantDigest = (config.digest || curCompactionHandoff) && !steerTruncated;
					const curMaxChars = digestMaxCharsForEngine(steerEngine, Buffer.byteLength(deliveredSteerPrompt, "utf8"));
					const curDigestRes =
						curWantDigest && curMaxChars !== null
							? buildContextDigestResult(context.messages, curWatermark, {
									bound: Boolean(curTargetConv),
									seenSummaryId: curExisting?.digestSummaryId,
									maxChars: curMaxChars,
									end: detachedSteers[0].index,
									excludeToolCallIds: curExcludedIds.size > 0 ? curExcludedIds : undefined,
								})
							: undefined;
					const curDigest = curDigestRes?.text ?? "";
					const curDigestFinal =
						curDigest &&
						steerEngine !== "acp" &&
						Buffer.byteLength(deliveredSteerPrompt, "utf8") + STREAM_JSON_PROMPT_MARGIN + Buffer.byteLength(curDigest, "utf8") > STREAM_JSON_PROMPT_CAP
							? ""
							: curDigest;
					const curDigestDropped = curWantDigest && (curMaxChars === null || (curDigest !== "" && !curDigestFinal));
					const curNextCount = curDigestDropped ? (curExisting?.lastMessageCount ?? curWatermark) : messageCount;
					const curNextBoundary = curDigestDropped ? curExisting?.digestBoundary : settleBoundary;
					const curSettleSummaryId = curDigestFinal
						? (() => {
								const idx = findLastCompactionIdx(context.messages);
								return idx >= 0 ? compactionFingerprint(context.messages[idx]) : undefined;
							})()
						: curExisting?.digestSummaryId;
					const curEmbeddedDigest = deps.engine === "acp" && curDigestFinal ? curDigestFinal : undefined;
					const curGateOpen = config.systemPrompt && !curTargetConv;
					const curRawSysPrompt = curGateOpen ? getCurrentSystemPrompt(context.messages) || undefined : undefined;
					let curSysPrompt = curRawSysPrompt;
					let curAgent = config.agent;
					let curStagedAgentName: string | undefined;
					if (deps.engine !== "acp") {
						if (curRawSysPrompt && !config.agent) {
							const stagedBody = [
								SYSTEM_PROMPT_PREAMBLE,
								curRawSysPrompt,
								toolNotes({ codemodeOnly: codemodeNote, acpToolsDirect }),
							].join("\n\n");
							const stagedName = stageSyspromptAgent(stagedBody);
							if (stagedName) {
								curAgent = stagedName;
								curSysPrompt = undefined;
								curStagedAgentName = stagedName;
							}
						} else if (!curRawSysPrompt && !config.agent && curTargetConv) {
							curAgent = stagedAgentByConversation.get(curTargetConv);
						}
					}
					const curAcpFallback =
						deps.engine === "acp" && curTargetConv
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
												acpToolsDirect,
											}) + stageImageNote(steerImages),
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
						buildFullPrompt(curSysPrompt, curEmbeddedDigest ? "" : curDigestFinal, deliveredSteerPrompt, {
							codemodeOnly: codemodeNote,
							acpToolsDirect,
							freshDigest: !curTargetConv,
						}) + stageImageNote(steerImages);
					deps.log?.(
						"steer-routed-current-destination",
						{ steered: detachedSteers.length, conversation: curTargetConv, fromConversation: conv },
						"info",
					);
					const prevSteerCursor = steerCursors.get(key);
					const restoreSteerCursor = (): void => {
						if (prevSteerCursor) steerCursors.set(key, prevSteerCursor);
						else steerCursors.delete(key);
						savePendingSteers(detachedSteers);
					};
					try {
						let confirmedSteerConv: string | undefined;
						let steerHandle: TurnHandle | undefined;
						steerHandle = await deps.driver.run({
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
							agent: curAgent,
							fallback: curAcpFallback,
							onSessionBound: ({ sessionId }) => {
								confirmedSteerConv = sessionId;
								if (steerHandle) {
									const meta = turnDispatchMeta.get(steerHandle.outcome);
									if (meta) meta.conversationId = sessionId;
									deps.roundTrips.stampTurnConversation(steerHandle.outcome, sessionId, curFence);
								}
							},
							contextBlock: curEmbeddedDigest
								? {
										uri: `urn:pi-bridge:context-digest/${messageCount}`,
										text: `${digestPreamble(Boolean(curTargetConv))}\n\n${curEmbeddedDigest}`,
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
						steerCursors.set(key, {
							dispatchedAt: messageCount,
							deliveredThrough: detachedSteers[detachedSteers.length - 1].index + 1,
						});
						sawToolOrThought = false;
						sawTextThisDispatch = false;
						if ((await drainTurn(steerHandle)) === "parked") {
							pendingDetachedSteers.delete(key);
							if (!curRotationGuardArmed() && !curExisting) {
								const parkedConv = confirmedSteerConv ?? deps.driver.snapshot().conversationId;
								if (parkedConv) {
									const persisted = store.set(
										key,
										{
											conversationId: parkedConv,
											lastStepIdx: -1,
											lastMessageCount: curNextCount,
											digestBoundary: curNextBoundary,
											digestSummaryId: curSettleSummaryId,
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
										if (curStagedAgentName) stagedAgentByConversation.set(parkedConv, curStagedAgentName);
									}
								}
							}
							return;
						}
						const steerOutcome = await steerHandle.outcome;
						if (steerOutcome.conversationId) {
							deps.roundTrips.stampTurnConversation(steerHandle.outcome, steerOutcome.conversationId, curFence);
						}
						const steerSilentDrop = steerOutcome.status === "OK" && steerOutcome.modelOutputSeen === false;
						const steerPoisonedResume =
							steerOutcome.status === "ERROR" &&
							steerOutcome.deadline !== undefined &&
							steerOutcome.sawResult === false &&
							steerOutcome.modelOutputSeen === false &&
							Boolean(curExisting?.conversationId);
						if (steerSilentDrop || steerPoisonedResume) {
							restoreSteerCursor();
							if (!curRotationGuardArmed() && (curExisting?.conversationId || steerOutcome.conversationId)) {
								store.delete(key, curWriteOpts());
								if (steerOutcome.conversationId) stagedAgentByConversation.delete(steerOutcome.conversationId);
							}
							deps.log?.(
								"turn-error",
								{
									reason: steerSilentDrop ? "silent-overcap-drop" : "poisoned-conversation",
									conversation: steerOutcome.conversationId ?? null,
								},
								"error",
							);
							const dropCause = steerOutcome.deadline
								? "the turn hit its time limit and produced no model output"
								: "the prompt was silently dropped (agy discards prompts past ~25KB with no error)";
							finalize(
								stream,
								blocks,
								"error",
								steerSilentDrop
									? `agy returned success but produced no model output: ${dropCause}. Common cause: a very large pasted prompt. The conversation binding was cleared; retry with a smaller prompt.`
									: "agy stopped responding on the resumed conversation (no response frame before the deadline; the conversation is dead). The binding was cleared, so the next antigravity turn starts a fresh conversation.",
							);
							return;
						}
						if (steerOutcome.status === "OK" && !steerOutcome.aborted && !sawToolOrThought) {
							const steerQuota = detectQuotaNotice(steerOutcome.response);
							if (steerQuota) {
								restoreSteerCursor();
								deps.log?.("turn-error", { reason: "quota-exhausted", resetsIn: steerQuota.resetsIn ?? null }, "error");
								finalize(stream, blocks, "error", quotaErrorMessage(steerQuota));
								return;
							}
						}
						if (steerOutcome.status !== "OK" || steerOutcome.aborted) {
							restoreSteerCursor();
						} else {
							pendingDetachedSteers.delete(key);
						}
						if (steerOutcome.conversationId) {
							if (curExisting?.conversationId && steerOutcome.conversationId !== curExisting.conversationId) {
								if (!curRotationGuardArmed()) {
									if (store.delete(key, curWriteOpts())) {
										stagedAgentByConversation.delete(curExisting.conversationId);
									}
								}
							} else if (steerOutcome.status === "OK" && !steerOutcome.aborted && !curRotationGuardArmed()) {
								const persisted = store.set(
									key,
									{
										conversationId: steerOutcome.conversationId,
										lastStepIdx: -1,
										lastMessageCount: curNextCount,
										digestBoundary: curNextBoundary,
										digestSummaryId: curSettleSummaryId,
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
									if (curStagedAgentName) stagedAgentByConversation.set(steerOutcome.conversationId, curStagedAgentName);
								}
							}
						}
						outcome = steerOutcome;
						detachedSteerSettled = true;
					} catch (err) {
						restoreSteerCursor();
						const msg = err instanceof Error ? err.message : String(err);
						lateStartFailed = true;
						deps.log?.("turn-error", { reason: "steer-redelivery-start-failed", error: msg }, "error");
						finalize(stream, blocks, "error", `agy failed to start: ${msg}`);
						return;
					}
				}
			}
		}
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
			const settleSync =
				syncTurn ??
				(() => {
					const recon = new AcpHistorySync(syncMessages, existing, {
						continuation: isContinuation,
						isBacklogShape: isBacklogUserShape,
					});
					recon.bound(key);
					recon.dispatching();
					return recon;
				})();
			const result = settleSync.finish(
				{
					// A late-start failure leaves the steer undelivered: a terminal
					// checkpoint would claim it. Invalidate so the next turn re-plans
					// and the rebuild re-ships the steer as the newest user entry.
					ok: outcome.status === "OK" && !lateStartFailed,
					conversationId: outcome.conversationId ?? null,
					aborted: outcome.aborted,
					promptAttempted: outcome.promptAttempted,
					promptTerminal: outcome.promptTerminal,
				},
				blocks.partial,
				syncMessages,
				existing?.conversationId,
			);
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
					syncRecordForStore({ ...record, conversationId: record.conversationId }),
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
		// conversation under us (ACP session-load fallback, stream-json CLI
		// dropping a stale --conversation). The recreated conversation has seen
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
				if (store.delete(key, turnWriteOpts())) {
					stagedAgentByConversation.delete(existing.conversationId);
				}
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
				if (persisted) {
					recordExpectedStoreConv(outcome.conversationId, handle);
					if (stagedAgentName) stagedAgentByConversation.set(outcome.conversationId, stagedAgentName);
				}
			}
		}
		// A failed or aborted turn on the SAME conversation keeps the pre-turn
		// record: whether the prompt actually landed in agy's DB is not
		// observable from here. Keeping the watermark re-delivers the missed
		// turn in the next digest (bounded by the digest cap); advancing it
		// would starve the conversation of context it may never have received.
	}
	if (outcome.aborted) {
		if (!detachedSteerSettled) restoreMainSteerOnFailure();
		finalize(stream, blocks, "aborted", "Operation aborted");
		return;
	}
	if (outcome.status === "ERROR") {
		if (!detachedSteerSettled) restoreMainSteerOnFailure();
		finalize(stream, blocks, "error", outcome.error ?? "agy turn failed");
		return;
	}
	if (!ephemeral && mainSteeredActive.length > 0 && !detachedSteerSettled) pendingDetachedSteers.delete(key);
	if (!sawTextThisDispatch && outcome.response) {
		const needsSep = blocks.textIdx !== null && textAt(blocks.partial, blocks.textIdx).text.length > 0;
		appendText(stream, blocks, needsSep ? `\n\n${outcome.response}` : outcome.response);
	}
	if (blocks.textIdx === null && blocks.thinkingIdx === null) {
		ensureTextOpen(stream, blocks);
	}
	if (!ephemeral && nativeBackgroundSeen && outcome.conversationId) {
		deps.onNativeBackground?.({ conversationId: outcome.conversationId, turnStartMs });
		deps.log?.("native-background-arm", { conversation: outcome.conversationId, turnStartMs }, "info");
	}
	// Multi-inference billing sums in usage.input + usage.cacheRead can exceed
	// model.contextWindow even when live occupancy (totalTokens) is well under
	// the window. Clamp before emitting stop so pi-ai's isContextOverflow()
	// Case 2 does not trigger a phantom overflow compaction on a healthy turn.
	clampOverflowUsage(blocks.partial.usage, model.contextWindow);
	finalize(stream, blocks, "stop");
}

/** Build the streamSimple closure. Captures the model catalog + session store
 *  resolved at extension load. When a driver is provided, turns run on the
 *  persistent stream-json engine (config.engine selects; stream remains as
 *  fallback). */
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

		// Fire the async turn; return the stream synchronously per pi's contract.
		// Engine selection: the latched load-time engine when the extension
		// provides one, else the per-call config read (tests). One loadConfig()
		// read per turn, shared with the session key below.
		const config = loadConfig();
		const engine = deps.engine ?? config.engine;
		const selected = engine === "acp" && deps.acpDriver ? deps.acpDriver : deps.driver;
		// Plan-shaped provider turns are fail-closed on BOTH engines because
		// agy does not enforce review-only writes. Stream-json, probed
		// 2026-10-07: the engine WARNS that --mode plan is a no-op while
		// --disable-slash-commands is set, executes file writes even with
		// slash expansion left on (it stages a plan.md and still writes in the
		// same turn), ignores --agent toolset restrictions, and file writes
		// bypass the permission system entirely. A plan-labeled turn here is
		// write-capable, so refuse visibly instead of running false safety.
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
		if (selected && roundTrips) {
			void runTurnDriver(stream, model, context, options, entries, store, {
				driver: selected,
				roundTrips,
				replay: deps.replay,
				nativeActive: deps.nativeActive,
				onNativeEvent: deps.onNativeEvent,
				onHistoryDelivered: deps.onHistoryDelivered,
				onNativeBackground: deps.onNativeBackground,
				roster: deps.roster,
				pendingCompactionHandoff: deps.pendingCompactionHandoff,
				handoffRuntime,
				hasActiveTool: deps.hasActiveTool,
				// Record the engine of the driver that will ACTUALLY run: if the
				// ACP driver is absent, the config switch falls back to stream,
				// and keying the session as @acp would store a stream
				// conversationId under the wrong engine scope.
				engine: selected === deps.acpDriver ? "acp" : "stream-json",
				cwd: deps.cwd?.(),
				log: deps.log,
			});
		} else {
			// Miswired extension: no driver means no engine. Fail the turn visibly
			// instead of silently producing an empty assistant message.
			const partial = newAssistant(model);
			const blocks: BlockState = { partial, textIdx: null, thinkingIdx: null, started: false };
			deps.log?.("turn-error", { reason: "driver-not-configured" }, "warn");
			finalize(stream, blocks, "error", "antigravity driver not configured");
		}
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

/** Append a text delta (opens the block on first use). Module-level so both
 *  engines share it. */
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
