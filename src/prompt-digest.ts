import type { Message } from "@earendil-works/pi-ai";
import { createHash } from "node:crypto";
import { redactText } from "./redact.js";

/** Flatten one message's text + image blocks (pi-ai ImageContent: base64
 *  data + mimeType). The pre-#24 extraction shape, kept for the untrusted-
 *  boundary fallback and the single-message resume paths. */
export function lastMessageParts(m: Message | undefined): { text: string | null; images: Array<{ data: string; mimeType: string }> } {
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
export function isBacklogUserShape(text: string): boolean {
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
 *  guessing. */
export function extractTrailingUserRun(
	messages: Message[],
	watermark: number,
	boundaryTrusted: boolean,
): { prompt: string | null; images: Array<{ data: string; mimeType: string }>; runStart: number } {
	const last = messages.length - 1;
	const empty = { prompt: null, images: [], runStart: messages.length };
	if (last < 0 || messages[last].role !== "user") return empty;
	if (!boundaryTrusted) {
		const only = lastMessageParts(messages[last]);
		return { prompt: only.text, images: only.images, runStart: last };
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
		return { prompt: only.text, images: only.images, runStart: last };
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
	return { prompt, images, runStart: start };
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
// conversation; on ACP a bound conversation whose prompt CHANGED mid-session
// (plan-mode switches, context-hook rewrites, issue #45) ships one update
// block, hashed on the session record so each change delivers exactly once.
// agy history is append-only, so the update leaves the server-side prompt
// cache prefix intact.

export const SYSTEM_PROMPT_PREAMBLE =
	"[The following is the system prompt of the pi session that spawned this conversation: operating instructions plus project context (AGENTS.md files). Apply it for this whole conversation.]";

export const SYSTEM_PROMPT_UPDATE_PREAMBLE =
	"[The pi session's system prompt has changed. The block below supersedes every earlier pi system prompt block in this conversation: replace all previously stated pi operating instructions and project context with the block below and apply it from now on.]";

/** Update-block ceiling per conversation. Guards a prompt that changes every
 *  turn (timestamp lines, memory-injecting extensions): each update costs N
 *  tokens of permanent context until compaction rotates the conversation, so
 *  past the cap the conversation stays stale (the pre-#45 behavior) and the
 *  churn warns once. */
export const SYS_PROMPT_UPDATE_CAP = 8;

export interface SysPromptPlanInput {
	/** config.systemPrompt. */
	enabled: boolean;
	/** Updates ride prompt text: ACP only. */

	/** getCurrentSystemPrompt() for this turn; undefined = none. */
	current: string | undefined;
	/** A conversation is already bound to this session. */
	bound: boolean;
	storedHash: string | undefined;
	storedUpdates: number | undefined;
	/** Plain user-prompt dispatch (late strands, resume seeds and other
	 *  synthetic prompts defer the update to the next plain turn). */
	plain: boolean;
}

export interface SysPromptPlan {
	ship: "fresh" | "update" | null;
	capped: boolean;
	/** Values to write on a delivered (settled OK / parked) turn; a null ship
	 *  preserves the stored values, a legacy record adopts the baseline. */
	claimHash: string | undefined;
	claimUpdates: number | undefined;
}

export const hashSysPrompt = (sys: string): string => createHash("sha256").update(sys).digest("hex");

/** Pure mid-session system-prompt decision table (issue #45). The digest and
 *  sync paths both call this per turn; the claims land only on delivery
 *  proof (settle OK / park), so a failed update turn re-ships next turn. */
export function planSystemPrompt(i: SysPromptPlanInput, cap: number = SYS_PROMPT_UPDATE_CAP): SysPromptPlan {
	const preserved: SysPromptPlan = { ship: null, capped: false, claimHash: i.storedHash, claimUpdates: i.storedUpdates };
	if (!i.enabled || !i.current) return preserved;
	const hash = hashSysPrompt(i.current);
	if (!i.bound) return { ship: "fresh", capped: false, claimHash: hash, claimUpdates: 0 };

	// Record predates the field: adopt the current prompt as the baseline
	// (at most one missed change from before the upgrade) instead of
	// re-shipping the block to every existing conversation at once.
	if (i.storedHash === undefined) return { ship: null, capped: false, claimHash: hash, claimUpdates: 0 };
	if (hash === i.storedHash) return preserved;
	if (!i.plain) return preserved;
	if ((i.storedUpdates ?? 0) >= cap) return { ship: null, capped: true, claimHash: i.storedHash, claimUpdates: i.storedUpdates };
	return { ship: "update", capped: false, claimHash: hash, claimUpdates: (i.storedUpdates ?? 0) + 1 };
}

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
 *  scripts. Names no concrete tools (issue #48 follow-up): pi's active set
 *  varies per session and ALL_TOOLS only lists the live one, so any
 *  enumerated callable list invents tools.<name>() calls that cannot
 *  resolve. States codemode's own argument shape and the return-size hint
 *  (issue #52): agy lists pi-bridge tools lazily, so without the shape here
 *  fresh sessions burn a native read_file on codemode.json to learn it, and
 *  large returns spill to output.txt the model then reads natively. */
export const CODEMODE_NOTE =
	`This conversation runs in codemode configuration: pi's direct tools are not in your tool list; call pi tools from inside codemode scripts as tools.<name>(args). Scripts run pi-side as the body of an async function: top-level await and return work. ALL_TOOLS lists the tools your scripts can actually call, searchTools("<query>") ranks them, and describeTool("<name>") shows a call shape before you use one. codemode itself takes one argument, your script source: {"code": "<JavaScript>"}; its schema is stated here, so never read a codemode.json manifest to check it. Long or multi-step work belongs in one script, not many tool calls. Batch related steps into one script; compute and filter inside the script and return only what the answer needs. Keep each script's return compact, roughly under 8 KB: larger returns can spill to a .system_generated/steps/<n>/output.txt file; if one appears anyway, read it with a codemode script, not a native read.`;

/** Appended after the tool-priority note when the engine's catalog actually
 *  declares pi's builtins directly (bridgeTools "all" on ACP). On ACP the
 *  native tools run agy-side and a silent native command past the bridge's
 *  5-minute stall guard is killed, so the note must move long commands onto
 *  the bridge bash surface where polls keep the call alive. */
/** Issue #55: shipped in bridgeTools "all" when the bridged catalog actually
 *  has codemode. CODEMODE_NOTE cannot ride there: its premise ("direct tools
 *  are not in your tool list") is false in a mixed catalog and it would
 *  contradict ACP_TOOL_NOTE. The mixed variant stays engine-neutral ("call
 *  tools directly", whichever surface the engine has) and states codemode's
 *  pair-call shape (#52: no manifest read) plus the compact-return hint. */
export const CODEMODE_MIXED_NOTE =
	`codemode is also available for batched or multi-step work: call bridge_call_tool with name "codemode" and arguments_json {"code": "<JavaScript source>"}; its schema is stated here, so never read a codemode.json manifest to check it. Call tools directly for single operations; a script earns its keep when several steps or tools compose into one answer. Scripts run pi-side as the body of an async function: top-level await and return work, and they call pi tools as tools.<name>(args); ALL_TOOLS lists the tools your scripts can actually call, searchTools("<query>") ranks them, and describeTool("<name>") shows a call shape before you use one. Batch related steps into one script; compute and filter inside the script and return only what the answer needs. Keep each script's return compact, roughly under 8 KB: larger returns can spill to a .system_generated/steps/<n>/output.txt file; read it with a codemode script.`;

export const ACP_TOOL_NOTE =
	"[ACP note: the Pi Bridge tools (read, ls, grep, find, edit, write, bash) are in your tool list; call them directly. For anything that may run longer than a minute use the Pi Bridge bash tool, never native run_command or execute: a silent native command running longer than five minutes is killed and its result is lost. Bridge bash calls are safe over long waits: the bridge answers STILL RUNNING with a callId and polling delivers the result even after many minutes. Keep native commands for short tasks only.]";

export function buildFullPrompt(
	systemPrompt: string | undefined,
	digest: string,
	prompt: string,
	options?: { codemodeOnly?: boolean; codemodeMixed?: boolean; acpToolsDirect?: boolean; freshDigest?: boolean; sysPromptUpdate?: boolean },
): string {
	const parts: string[] = [];
	if (systemPrompt) {
		const preamble = options?.sysPromptUpdate ? SYSTEM_PROMPT_UPDATE_PREAMBLE : SYSTEM_PROMPT_PREAMBLE;
		parts.push(`${preamble}\n\n${systemPrompt}\n\n${toolNotes(options)}\n\n${SYSTEM_PROMPT_END}`);
	}
	if (digest) {
		parts.push(`${digestPreamble(!options?.freshDigest)}\n\n${digest}`);
	}
	if (prompt) {
		parts.push(prompt);
	}
	return parts.join("\n\n---\n\n");
}


function toolNotes(options?: { codemodeOnly?: boolean; codemodeMixed?: boolean; acpToolsDirect?: boolean }): string {
	const parts = [TOOL_PRIORITY_NOTE];
	if (options?.acpToolsDirect) parts.push(ACP_TOOL_NOTE);
	if (options?.codemodeOnly) parts.push(CODEMODE_NOTE);
	if (options?.codemodeMixed) parts.push(CODEMODE_MIXED_NOTE);
	return parts.join("\n\n");
}

/** Flatten any message content shape (string or content-block array) to text.
 *  Drops images, thinking, and tool-call blocks. */
export function blocksToText(content: unknown): string {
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
 *  and shrinks the newest-first partial-render hole. */
export const ACP_DIGEST_MAX_CHARS = 24_000;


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
export function windowHasForeignTurns(messages: Message[], watermark: number): boolean {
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
	// a summary reads top-down). The DELTA is truncated from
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
