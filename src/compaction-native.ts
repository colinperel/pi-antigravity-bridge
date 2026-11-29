// Project persisted `agy-native-event` custom entries into Pi's compaction
// preparation so compaction summaries and `<read-files>` / `<modified-files>`
// retain native Antigravity tool work before `rotateSessionOnCompaction()`
// destroys the live agy conversation.
//
// Why ALL native events since the last compaction (including those after
// `firstKeptEntryId`): Pi's session projection ignores `type: "custom"`
// entries, so native tool events never survive in the kept tail sent to a
// rotated agy conversation. Without projecting them here, a mid-turn
// compaction after a large native read batch loses every file read and causes
// the fresh conversation to re-read the exact same files in a loop.

import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import {
	STREAM_JSON_PROMPT_CAP,
	STREAM_JSON_PROMPT_MARGIN,
	type NativeDisplayEvent,
} from "./provider.js";

export const AGY_NATIVE_EVENT_TYPE = "agy-native-event";

/** EventBus channel emitted by earlier-precedence `session_before_compact`
 *  extensions (e.g. local user extensions like `compaction-trim`) after they
 *  build their working copy of `preparation` and final `customInstructions`
 *  (and before calling `compact()`), so package extensions budget and enrich
 *  the exact preparation being summarized while leaving `event.preparation`
 *  untouched for Pi's default fallback. */
export const COMPACTION_PREPARE_EVENT = "compaction:prepare";

/** Total serialized character cap across all projected native tool calls,
 *  arguments, results, and framing notes per ACP compaction (~20k tokens). */
export const MAX_NATIVE_COMPACTION_CHARS = 80_000;

/** Per-event result body cap (below Pi's 2,000-char serializeConversation cap). */
export const MAX_NATIVE_EVENT_OUTPUT_CHARS = 1_500;

/** Total character cap on native paths appended to `<read-files>` / `<modified-files>`
 *  so a session with hundreds of long native paths cannot bloat the summary. */
export const MAX_NATIVE_FILE_OPS_CHARS = 16_000;

const NATIVE_READ_TOOLS = new Set(["read_file", "view_file"]);
const NATIVE_EDIT_TOOLS = new Set([
	"edit_file",
	"replace_file",
	"replace_file_content",
	"multi_replace_file_content",
]);
const NATIVE_WRITE_TOOLS = new Set(["write_file", "write_to_file", "create_file"]);

// Exact character/byte costs matching Pi's `serializeConversation()` (all ASCII framing):
//   Note:       `[Assistant]: ${text}` + `\n\n` separator
//   Tool pair:  `[Assistant tool calls]: ${name}(${argsStr})\n\n[Tool result]: ${body}` + `\n\n`
const NOTE_PREFIX_CHARS = "[Assistant]: ".length;
const PART_SEP_CHARS = 2; // "\n\n"
const TOOL_CALL_FIXED_CHARS =
	"[Assistant tool calls]: ".length + "()".length + PART_SEP_CHARS + "[Tool result]: ".length + PART_SEP_CHARS;
const PI_SERIALIZE_RESULT_CAP = 2_000;
const MAX_OVERFLOW_TOOL_NAME_CHARS = 48;
const TRUNC_SUFFIX = "\n[... truncated for compaction]";

// Pi's stream-json compaction prompt framing (tags + SUMMARIZATION_PROMPT /
// UPDATE_SUMMARIZATION_PROMPT / TURN_PREFIX_SUMMARIZATION_PROMPT) plus ~50B
// margin; companion extensions pass their final `customInstructions` on
// `compaction:prepare`, which `streamJsonNativeBudgets()` measures directly.
const STREAM_JSON_INIT_OVERHEAD_BYTES = 960;
const STREAM_JSON_UPDATE_OVERHEAD_BYTES = 1_420;
const STREAM_JSON_TURN_PREFIX_OVERHEAD_BYTES = 750;

const POST_CUT_SAME_HEADER =
	"[Antigravity native tool activity later in this split turn, recorded here because native events are lost on conversation rotation]:";
const POST_CUT_OTHER_HEADER =
	"[Antigravity native tool activity during the retained recent turn(s), recorded here because native events are lost on conversation rotation]:";

export interface CompactionFileOpsLike {
	read: Set<string>;
	written: Set<string>;
	edited: Set<string>;
}

export interface CompactionPreparationLike {
	firstKeptEntryId: string;
	messagesToSummarize: unknown[];
	turnPrefixMessages: unknown[];
	isSplitTurn: boolean;
	previousSummary?: string;
	fileOps: CompactionFileOpsLike;
}

export interface StreamJsonRequestBudgets {
	historyBytes: number;
	turnPrefixBytes: number;
}

export interface BranchEntryLike {
	type?: string;
	id?: string;
	customType?: string;
	timestamp?: string;
	firstKeptEntryId?: string;
	summary?: string;
	targetId?: string;
	replacement?: unknown;
	data?: unknown;
	message?: { role?: string };
}

interface ActiveEntry {
	rawIndex: number;
	activeIndex: number;
	entry: BranchEntryLike;
}

interface CollectedNativeEvent {
	activeIndex: number;
	rawIndex: number;
	timestamp: number;
	event: NativeDisplayEvent;
	zone: "history" | "turnPrefix" | "postCutSameTurn" | "postCutOtherTurns";
	toolName: string;
	rawToolName: string;
	fileOp?: "read" | "edited" | "written";
	args: Record<string, unknown>;
	argsStrSize: number;
	maxCallOverhead: number;
	rawBody: string;
}

interface BucketSelection {
	kept: CollectedNativeEvent[];
	omitted: CollectedNativeEvent[];
	budget: number;
}

/** Preparations already enriched (guards against double injection when both
 *  `compaction:prepare` and `session_before_compact` fire on the same event). */
const enrichedPreparations = new WeakSet<object>();

/** Symbol marker attached to every message synthesized by
 *  `injectNativeEventsForCompaction`. Shallow-copied preparations (e.g.
 *  `compaction-trim` running after a bridge-first `session_before_compact`)
 *  preserve message object references, so this prevents duplicate projection
 *  in either extension load order without touching serialized JSON output. */
const AGY_NATIVE_INJECTED = Symbol("agy-native-injected");

function isInjectedNativeMessage(m: unknown): boolean {
	return Boolean(m && typeof m === "object" && (m as Record<symbol, unknown>)[AGY_NATIVE_INJECTED]);
}

function collectMessageFileOps(messages: readonly unknown[]): CompactionFileOpsLike {
	const ops: CompactionFileOpsLike = { read: new Set(), written: new Set(), edited: new Set() };
	const record = (name: unknown, args: unknown): void => {
		const p = args && typeof args === "object" && "path" in args ? (args as { path?: unknown }).path : undefined;
		if (typeof p !== "string" || !p) return;
		if (name === "read") ops.read.add(p);
		else if (name === "write") ops.written.add(p);
		else if (name === "edit") ops.edited.add(p);
	};
	for (const msg of messages) {
		if (!msg || typeof msg !== "object") continue;
		const rec = msg as {
			role?: string;
			content?: unknown;
			nestedCalls?: { calls?: Array<{ name?: unknown; arguments?: unknown }> };
		};
		if (rec.role === "toolResult") {
			for (const call of rec.nestedCalls?.calls ?? []) record(call.name, call.arguments);
		} else if (rec.role === "assistant" && Array.isArray(rec.content)) {
			for (const block of rec.content) {
				if (block && typeof block === "object" && (block as { type?: string }).type === "toolCall") {
					const tc = block as { name?: unknown; arguments?: unknown };
					record(tc.name, tc.arguments);
				}
			}
		}
	}
	return ops;
}

/** Remove prior `AGY_NATIVE_INJECTED` messages from a shallow-copied working
 *  preparation (e.g. `compaction-trim` running after a bridge-first
 *  `session_before_compact`), along with `fileOps` entries contributed solely
 *  by those marked messages, so native projection recomputes cleanly against
 *  the trimmed copy while leaving the original preparation intact for fallback. */
function stripInjectedNativeMessages(preparation: CompactionPreparationLike): void {
	const stripped: unknown[] = [];
	const filterInPlace = (list: unknown[]): void => {
		const kept: unknown[] = [];
		for (const m of list) {
			if (isInjectedNativeMessage(m)) stripped.push(m);
			else kept.push(m);
		}
		if (kept.length !== list.length) list.splice(0, list.length, ...kept);
	};
	filterInPlace(preparation.messagesToSummarize);
	filterInPlace(preparation.turnPrefixMessages);
	if (stripped.length === 0) return;

	const fromStripped = collectMessageFileOps(stripped);
	const fromRemaining = collectMessageFileOps([
		...preparation.messagesToSummarize,
		...preparation.turnPrefixMessages,
	]);
	for (const p of fromStripped.read) {
		if (!fromRemaining.read.has(p)) preparation.fileOps.read.delete(p);
	}
	for (const p of fromStripped.written) {
		if (!fromRemaining.written.has(p)) preparation.fileOps.written.delete(p);
	}
	for (const p of fromStripped.edited) {
		if (!fromRemaining.edited.has(p)) preparation.fileOps.edited.delete(p);
	}
}

function measureText(text: string, useBytes: boolean): number {
	return useBytes ? Buffer.byteLength(text, "utf8") : text.length;
}

function sliceToBudget(raw: string, maxUnits: number, useBytes: boolean): string {
	if (maxUnits <= 0) return "";
	if (!useBytes) return raw.length <= maxUnits ? raw : raw.slice(0, maxUnits);
	if (Buffer.byteLength(raw, "utf8") <= maxUnits) return raw;
	// Walk Unicode code points so we never split a surrogate pair or UTF-8 sequence.
	let used = 0;
	let end = 0;
	for (const ch of raw) {
		const bytes = Buffer.byteLength(ch, "utf8");
		if (used + bytes > maxUnits) break;
		used += bytes;
		end += ch.length;
	}
	return raw.slice(0, end);
}

/** Compute independent remaining UTF-8 byte rooms for Pi's history summary
 *  request and split-turn prefix summary request when running on the
 *  `stream-json` engine so each single-message request stays within
 *  `STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN` (preserving newest
 *  native events and Pi's summarization + custom focus instructions). */
export function streamJsonNativeBudgets(
	preparation: CompactionPreparationLike,
	customInstructions?: string,
	promptBudgetBytes: number = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN,
): StreamJsonRequestBudgets {
	const unmarkedHist = preparation.messagesToSummarize.filter((m) => !isInjectedNativeMessage(m));
	const existingHist = Buffer.byteLength(
		serializeConversation(convertToLlm(unmarkedHist as never[])),
		"utf8",
	);
	const prevSummaryBytes = preparation.previousSummary ? Buffer.byteLength(preparation.previousSummary, "utf8") : 0;
	const customInstrBytes = customInstructions ? Buffer.byteLength(customInstructions, "utf8") + 24 : 0;
	const histFixed = preparation.previousSummary
		? STREAM_JSON_UPDATE_OVERHEAD_BYTES + prevSummaryBytes
		: STREAM_JSON_INIT_OVERHEAD_BYTES;
	const historyBytes = Math.max(0, promptBudgetBytes - existingHist - histFixed - customInstrBytes);

	const unmarkedPrefix = preparation.turnPrefixMessages.filter((m) => !isInjectedNativeMessage(m));
	const existingPrefix =
		preparation.isSplitTurn && unmarkedPrefix.length > 0
			? Buffer.byteLength(serializeConversation(convertToLlm(unmarkedPrefix as never[])), "utf8")
			: 0;
	const turnPrefixBytes = Math.max(
		0,
		promptBudgetBytes - existingPrefix - STREAM_JSON_TURN_PREFIX_OVERHEAD_BYTES - customInstrBytes,
	);
	return { historyBytes, turnPrefixBytes };
}

function isNativeDisplayEvent(value: unknown): value is NativeDisplayEvent {
	if (!value || typeof value !== "object") return false;
	const rec = value as Record<string, unknown>;
	return typeof rec.name === "string" && rec.name.length > 0 && rec.status !== "started";
}

function parseTimestamp(iso: string | undefined): number {
	if (!iso) return 0;
	const ms = Date.parse(iso);
	return Number.isFinite(ms) ? ms : 0;
}

function statusTag(event: NativeDisplayEvent): string {
	return event.status === "failed" ? "(failed)" : "(completed)";
}

function rawEventBody(event: NativeDisplayEvent): string {
	if (event.diff && event.status !== "failed") return event.diff;
	if (event.output) return event.output;
	return "";
}

function mapToolForCompaction(event: NativeDisplayEvent): {
	toolName: string;
	rawToolName: string;
	fileOp?: "read" | "edited" | "written";
} {
	if (event.mcpServer) {
		const qualified = `${event.mcpServer}:${event.name}`;
		return { toolName: qualified, rawToolName: qualified };
	}
	// Only successful local native file operations populate Pi's fileOps / read|edit|write.
	// Failed calls preserve their attempted args under the raw tool name without claiming success.
	if (event.status !== "failed" && event.path) {
		if (NATIVE_READ_TOOLS.has(event.name)) return { toolName: "read", rawToolName: event.name, fileOp: "read" };
		if (NATIVE_EDIT_TOOLS.has(event.name)) return { toolName: "edit", rawToolName: event.name, fileOp: "edited" };
		if (NATIVE_WRITE_TOOLS.has(event.name)) return { toolName: "write", rawToolName: event.name, fileOp: "written" };
	}
	return { toolName: event.name, rawToolName: event.name };
}

function buildToolArgs(event: NativeDisplayEvent): Record<string, unknown> {
	const args: Record<string, unknown> = {};
	if (event.path) args.path = event.path;
	if (typeof event.startLine === "number" && Number.isInteger(event.startLine) && event.startLine > 0) {
		args.startLine = event.startLine;
	}
	if (typeof event.endLine === "number" && Number.isInteger(event.endLine) && event.endLine > 0) {
		args.endLine = event.endLine;
	}
	if (event.command) args.command = event.command;
	if (event.cwd) args.cwd = event.cwd;
	if (event.query) args.query = event.query;
	return args;
}

function serializedArgsSize(args: Record<string, unknown>, useBytes: boolean): number {
	const entries = Object.entries(args);
	if (entries.length === 0) return 0;
	let size = (entries.length - 1) * 2; // ", "
	for (const [k, v] of entries) {
		size += measureText(`${k}=${JSON.stringify(v)}`, useBytes);
	}
	return size;
}

function callOverheadFromSizes(toolNameSize: number, argsStrSize: number): number {
	return TOOL_CALL_FIXED_CHARS + toolNameSize + argsStrSize;
}

function noteSerializedSize(text: string, useBytes: boolean): number {
	return NOTE_PREFIX_CHARS + measureText(text, useBytes) + PART_SEP_CHARS;
}

/** Mirrors Pi's `buildContextEntries()` + `buildSessionProjection()` so cut
 *  boundaries, `context_edit` latest-edit visibility, and active entry order
 *  match `prepareCompaction()`. */
function buildActiveEntries(branchEntries: readonly BranchEntryLike[]): {
	activeEntries: ActiveEntry[];
	lastCompactionIdx: number;
	omittedIds: Set<string>;
} {
	let lastCompactionIdx = -1;
	for (let i = branchEntries.length - 1; i >= 0; i--) {
		if (branchEntries[i]?.type === "compaction") {
			lastCompactionIdx = i;
			break;
		}
	}

	const activeEntries: ActiveEntry[] = [];
	const push = (rawIndex: number): void => {
		activeEntries.push({
			rawIndex,
			activeIndex: activeEntries.length,
			entry: branchEntries[rawIndex]!,
		});
	};

	if (lastCompactionIdx === -1) {
		for (let i = 0; i < branchEntries.length; i++) push(i);
	} else {
		push(lastCompactionIdx);
		const prevKeptId = branchEntries[lastCompactionIdx]?.firstKeptEntryId;
		if (prevKeptId) {
			const prevKeptIdx = branchEntries.findIndex((e) => e?.id === prevKeptId);
			if (prevKeptIdx >= 0 && prevKeptIdx < lastCompactionIdx) {
				for (let i = prevKeptIdx; i < lastCompactionIdx; i++) push(i);
			}
		}
		for (let i = lastCompactionIdx + 1; i < branchEntries.length; i++) push(i);
	}

	// Pi applies only the latest `context_edit` per targetId: a later replacement
	// restores an entry previously removed by a null edit.
	const latestEdits = new Map<string, BranchEntryLike>();
	for (const { entry } of activeEntries) {
		if (entry.type === "context_edit" && typeof entry.targetId === "string") {
			latestEdits.set(entry.targetId, entry);
		}
	}
	const omittedIds = new Set<string>();
	for (const [targetId, edit] of latestEdits) {
		if (edit.replacement === null) omittedIds.add(targetId);
	}

	return { activeEntries, lastCompactionIdx, omittedIds };
}

/** Matches Pi's `getMessagesFromProjectedEntryForCompaction()` (excluding
 *  `compaction`, `system` messages, and `context_edit`-omitted entries). */
function isProjectedMessageEntry(entry: BranchEntryLike, omittedIds: ReadonlySet<string>): boolean {
	if (entry.id && omittedIds.has(entry.id)) return false;
	if (entry.type === "message") return entry.message?.role !== "system";
	if (entry.type === "custom_message") return true;
	if (entry.type === "branch_summary") return Boolean(entry.summary);
	return false;
}

const TURN_START_MESSAGE_ROLES = new Set([
	"user",
	"bashExecution",
	"custom",
	"branchSummary",
	"compactionSummary",
]);

/** Matches Pi's `isProjectedTurnStart()` (`user`, `bashExecution`, `custom`,
 *  `branchSummary`, `compactionSummary`, plus `custom_message` and non-empty
 *  `branch_summary` entries). */
function isTurnStartActiveEntry(entry: BranchEntryLike, omittedIds: ReadonlySet<string>): boolean {
	if (entry.type === "compaction") return false;
	if (entry.id && omittedIds.has(entry.id)) return false;
	if (entry.type === "custom_message") return true;
	if (entry.type === "branch_summary") return Boolean(entry.summary);
	if (entry.type === "message") {
		return typeof entry.message?.role === "string" && TURN_START_MESSAGE_ROLES.has(entry.message.role);
	}
	return false;
}

/** Exact formatted length of Pi's `formatFileOperations(readFiles, modifiedFiles)`. */
function formattedFileOpsChars(readCount: number, readPathSum: number, modCount: number, modPathSum: number): number {
	const readSection =
		readCount > 0 ? "<read-files>\n".length + "\n</read-files>".length + readPathSum + (readCount - 1) : 0;
	const modSection =
		modCount > 0 ? "<modified-files>\n".length + "\n</modified-files>".length + modPathSum + (modCount - 1) : 0;
	if (readSection === 0 && modSection === 0) return 0;
	return 2 + readSection + modSection + (readSection > 0 && modSection > 0 ? 2 : 0);
}

function shortToolLabel(name: string): string {
	return name.length > MAX_OVERFLOW_TOOL_NAME_CHARS
		? `${name.slice(0, MAX_OVERFLOW_TOOL_NAME_CHARS - 3)}...`
		: name;
}

function formatOverflowNoteFromCounts(
	omittedCount: number,
	byTool: ReadonlyMap<string, number>,
	failed: number,
	shownCount: number,
): string {
	const nonzero = [...byTool.entries()].filter(([, count]) => count > 0);
	const breakdown = nonzero
		.sort((a, b) => b[1] - a[1])
		.slice(0, 6)
		.map(([name, count]) => `${count} ${shortToolLabel(name)}`)
		.join(", ");
	const tail = nonzero.length > 6 ? `, +${nonzero.length - 6} other tools` : "";
	if (shownCount === 0) {
		return `[Antigravity native activity truncated: ${omittedCount} native ${omittedCount === 1 ? "call" : "calls"} omitted (${breakdown}${tail}; ${failed} failed) due to compaction budget]`;
	}
	return `[Antigravity native activity truncated: ${omittedCount} earlier native ${omittedCount === 1 ? "call" : "calls"} omitted (${breakdown}${tail}; ${failed} failed); showing the ${shownCount} most recent ${shownCount === 1 ? "call" : "calls"} below]`;
}

function noteMessage(text: string, timestamp: number): Record<string, unknown> {
	return {
		[AGY_NATIVE_INJECTED]: true,
		role: "assistant",
		content: [{ type: "text", text }],
		timestamp,
	};
}

function clampBody(raw: string, maxUnits: number, useBytes: boolean): string {
	if (measureText(raw, useBytes) <= maxUnits) return raw;
	const suffixSize = measureText(TRUNC_SUFFIX, useBytes);
	if (maxUnits <= suffixSize) return sliceToBudget(raw, Math.max(0, maxUnits), useBytes);
	return `${sliceToBudget(raw, maxUnits - suffixSize, useBytes)}${TRUNC_SUFFIX}`;
}

function formatResultBody(
	item: CollectedNativeEvent,
	extraCap: number,
	maxPerEventUnits: number,
	useBytes: boolean,
): string {
	const tag = statusTag(item.event);
	if (item.rawBody.length === 0) return tag;
	const maxSnippet = Math.min(maxPerEventUnits - tag.length - 1, extraCap - 1);
	if (maxSnippet <= 0) return tag;
	let snippet = clampBody(item.rawBody, maxSnippet, useBytes);
	// Also stay within Pi's 2,000-char `serializeConversation` result cap so Pi never appends its own marker.
	const maxCharSnippet = PI_SERIALIZE_RESULT_CAP - tag.length - 1;
	if (snippet.length > maxCharSnippet) {
		snippet = clampBody(snippet, maxCharSnippet, false);
	}
	return `${tag}\n${snippet}`;
}

/** Select a strictly contiguous newest suffix of `items` whose exact serialized
 *  notes + tool calls + minimum terminal status markers fit within `budget`. */
function selectContiguousSuffix(
	items: readonly CollectedNativeEvent[],
	budget: number,
	useBytes: boolean,
	hasSplitRange: boolean,
): BucketSelection {
	if (items.length === 0) return { kept: [], omitted: [], budget };
	if (budget < NOTE_PREFIX_CHARS + PART_SEP_CHARS + 16) {
		return { kept: [], omitted: [...items], budget: 0 };
	}

	const minItemCost = (item: CollectedNativeEvent): number => item.maxCallOverhead + statusTag(item.event).length;
	const allPostCutSame = hasSplitRange && items.some((c) => c.zone === "postCutSameTurn");
	const allPostCutOther = items.some((c) => c.zone === "postCutOtherTurns");
	const allNotesSize =
		(allPostCutSame ? noteSerializedSize(POST_CUT_SAME_HEADER, useBytes) : 0) +
		(allPostCutOther ? noteSerializedSize(POST_CUT_OTHER_HEADER, useBytes) : 0);
	const allMinCost = items.reduce((sum, item) => sum + minItemCost(item), 0);

	if (allNotesSize + allMinCost <= budget) {
		return { kept: [...items], omitted: [], budget };
	}

	const omittedByTool = new Map<string, number>();
	let omittedFailed = 0;
	for (const item of items) {
		omittedByTool.set(item.toolName, (omittedByTool.get(item.toolName) ?? 0) + 1);
		if (item.event.status === "failed") omittedFailed += 1;
	}

	let startIdx = items.length;
	let suffixMinCost = 0;
	let suffixPostCutSame: boolean = false;
	let suffixPostCutOther: boolean = false;

	for (let i = items.length - 1; i >= 1; i--) {
		const item = items[i]!;
		const prevToolCount = omittedByTool.get(item.toolName) ?? 0;
		omittedByTool.set(item.toolName, Math.max(0, prevToolCount - 1));
		const nextOmittedFailed = omittedFailed - (item.event.status === "failed" ? 1 : 0);
		const nextKeptCount = items.length - i;
		const nextSuffixMinCost = suffixMinCost + minItemCost(item);
		const nextPostCutSame: boolean = suffixPostCutSame || (hasSplitRange && item.zone === "postCutSameTurn");
		const nextPostCutOther: boolean = suffixPostCutOther || item.zone === "postCutOtherTurns";

		const note = formatOverflowNoteFromCounts(i, omittedByTool, nextOmittedFailed, nextKeptCount);
		const candidateTotal =
			noteSerializedSize(note, useBytes) +
			(nextPostCutSame ? noteSerializedSize(POST_CUT_SAME_HEADER, useBytes) : 0) +
			(nextPostCutOther ? noteSerializedSize(POST_CUT_OTHER_HEADER, useBytes) : 0) +
			nextSuffixMinCost;

		if (candidateTotal <= budget) {
			startIdx = i;
			omittedFailed = nextOmittedFailed;
			suffixMinCost = nextSuffixMinCost;
			suffixPostCutSame = nextPostCutSame;
			suffixPostCutOther = nextPostCutOther;
		} else {
			break;
		}
	}

	return {
		kept: items.slice(startIdx),
		omitted: items.slice(0, startIdx),
		budget,
	};
}

function buildOverflowNoteForBucket(
	selection: BucketSelection,
	useBytes: boolean,
): string | undefined {
	if (selection.omitted.length === 0 || selection.budget === 0) return undefined;
	const omittedByTool = new Map<string, number>();
	let omittedFailed = 0;
	for (const item of selection.omitted) {
		omittedByTool.set(item.toolName, (omittedByTool.get(item.toolName) ?? 0) + 1);
		if (item.event.status === "failed") omittedFailed += 1;
	}
	let note = formatOverflowNoteFromCounts(
		selection.omitted.length,
		omittedByTool,
		omittedFailed,
		selection.kept.length,
	);
	if (selection.kept.length === 0 && noteSerializedSize(note, useBytes) > selection.budget) {
		note = sliceToBudget(note, Math.max(0, selection.budget - NOTE_PREFIX_CHARS - PART_SEP_CHARS), useBytes);
	}
	return note || undefined;
}

/** Mutate `preparation` in place to include persisted `agy-native-event`
 *  entries from `branchEntries` since the last compaction. Idempotent per
 *  `preparation` instance. Returns counts of injected events and file-op paths
 *  recorded.
 *
 *  Uses standard Pi `assistant` (`toolCall`) + `toolResult` message shapes so
 *  both Pi's default `compact()` and `session_before_compact` extensions (e.g.
 *  `compaction-trim`) serialize them and extract `<read-files>` /
 *  `<modified-files>` automatically. */
export function injectNativeEventsForCompaction(
	preparation: CompactionPreparationLike,
	branchEntries: readonly BranchEntryLike[],
	opts: {
		maxTotalChars?: number;
		maxTotalBytes?: number;
		requestBudgetsBytes?: StreamJsonRequestBudgets;
		maxPerEventChars?: number;
		maxFileOpsChars?: number;
	} = {},
): { injected: number; filesAdded: number; omitted: number } {
	if (enrichedPreparations.has(preparation)) {
		return { injected: 0, filesAdded: 0, omitted: 0 };
	}

	stripInjectedNativeMessages(preparation);

	const useBytes = opts.requestBudgetsBytes !== undefined || opts.maxTotalBytes !== undefined;
	const singleBudget =
		opts.maxTotalBytes !== undefined
			? Math.max(0, opts.maxTotalBytes)
			: Math.max(0, opts.maxTotalChars ?? MAX_NATIVE_COMPACTION_CHARS);
	const maxPerEventUnits = Math.min(
		PI_SERIALIZE_RESULT_CAP,
		Math.max(12, opts.maxPerEventChars ?? MAX_NATIVE_EVENT_OUTPUT_CHARS),
	);
	const maxFileOpsChars = Math.min(
		opts.maxFileOpsChars ?? MAX_NATIVE_FILE_OPS_CHARS,
		useBytes ? MAX_NATIVE_FILE_OPS_CHARS : Math.max(0, singleBudget),
	);

	const { activeEntries, lastCompactionIdx, omittedIds } = buildActiveEntries(branchEntries);
	const boundaryStartActiveIdx = lastCompactionIdx >= 0 ? 1 : 0;

	const firstKeptActiveIdx = (() => {
		const idx = activeEntries.findIndex(
			(a, i) => i >= boundaryStartActiveIdx && a.entry.id === preparation.firstKeptEntryId,
		);
		return idx >= 0 ? idx : activeEntries.length;
	})();

	const useTurnPrefix = preparation.isSplitTurn && preparation.turnPrefixMessages.length > 0;
	let turnStartActiveIdx = -1;
	if (useTurnPrefix) {
		for (let i = firstKeptActiveIdx - 1; i >= boundaryStartActiveIdx; i--) {
			if (isTurnStartActiveEntry(activeEntries[i]!.entry, omittedIds)) {
				turnStartActiveIdx = i;
				break;
			}
		}
	}
	const hasSplitRange = useTurnPrefix && turnStartActiveIdx >= boundaryStartActiveIdx;
	const historyEndActiveIdx = hasSplitRange ? turnStartActiveIdx : firstKeptActiveIdx;

	// Track whether a new turn starts inside the kept tail after firstKeptActiveIdx.
	let firstPostCutTurnStartActiveIdx = activeEntries.length;
	for (let i = firstKeptActiveIdx; i < activeEntries.length; i++) {
		if (isTurnStartActiveEntry(activeEntries[i]!.entry, omittedIds)) {
			firstPostCutTurnStartActiveIdx = i;
			break;
		}
	}

	const collected: CollectedNativeEvent[] = [];
	const seenIds = new Set<string>();

	for (const active of activeEntries) {
		// Only native events recorded strictly AFTER the last compaction entry are
		// unsummarized; older ones were already projected during that compaction.
		if (active.rawIndex <= lastCompactionIdx) continue;
		const { entry } = active;
		if (entry.type !== "custom" || entry.customType !== AGY_NATIVE_EVENT_TYPE) continue;
		if (!isNativeDisplayEvent(entry.data)) continue;
		if (typeof entry.id === "string" && entry.id.length > 0) {
			if (seenIds.has(entry.id)) continue;
			seenIds.add(entry.id);
		}
		const ev = entry.data;
		const { toolName, rawToolName, fileOp } = mapToolForCompaction(ev);

		let zone: CollectedNativeEvent["zone"];
		if (active.activeIndex < historyEndActiveIdx) {
			zone = "history";
		} else if (hasSplitRange && active.activeIndex < firstKeptActiveIdx) {
			zone = "turnPrefix";
		} else if (hasSplitRange && active.activeIndex < firstPostCutTurnStartActiveIdx) {
			zone = "postCutSameTurn";
		} else {
			zone = "postCutOtherTurns";
		}

		const args = buildToolArgs(ev);
		const argsStrSize = serializedArgsSize(args, useBytes);
		const maxNameSize = Math.max(measureText(toolName, useBytes), measureText(rawToolName, useBytes));
		collected.push({
			activeIndex: active.activeIndex,
			rawIndex: active.rawIndex,
			timestamp: parseTimestamp(entry.timestamp),
			event: ev,
			zone,
			toolName,
			rawToolName,
			fileOp,
			args,
			argsStrSize,
			maxCallOverhead: callOverheadFromSizes(maxNameSize, argsStrSize),
			rawBody: rawEventBody(ev),
		});
	}

	enrichedPreparations.add(preparation);
	if (collected.length === 0) return { injected: 0, filesAdded: 0, omitted: 0 };

	// Select kept vs omitted items. Under `requestBudgetsBytes` (stream-json),
	// history and split-turn prefix are separate CLI requests, so each gets its
	// own independent budget; otherwise a single shared budget applies.
	let historySelection: BucketSelection;
	let prefixSelection: BucketSelection;
	let unifiedSelection: BucketSelection | undefined;

	if (opts.requestBudgetsBytes) {
		const historyItems = collected.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns");
		const prefixItems = collected.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn");
		historySelection = selectContiguousSuffix(
			historyItems,
			Math.max(0, opts.requestBudgetsBytes.historyBytes),
			true,
			false,
		);
		prefixSelection = selectContiguousSuffix(
			prefixItems,
			Math.max(0, opts.requestBudgetsBytes.turnPrefixBytes),
			true,
			hasSplitRange,
		);
	} else {
		unifiedSelection = selectContiguousSuffix(collected, singleBudget, useBytes, hasSplitRange);
		historySelection = {
			kept: unifiedSelection.kept.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns"),
			omitted: unifiedSelection.omitted.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns"),
			budget: unifiedSelection.budget,
		};
		prefixSelection = {
			kept: unifiedSelection.kept.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn"),
			omitted: unifiedSelection.omitted.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn"),
			budget: unifiedSelection.budget,
		};
	}

	const kept = unifiedSelection
		? unifiedSelection.kept
		: [...historySelection.kept, ...prefixSelection.kept].sort((a, b) => a.activeIndex - b.activeIndex);
	const omitted = unifiedSelection
		? unifiedSelection.omitted
		: [...historySelection.omitted, ...prefixSelection.omitted].sort((a, b) => a.activeIndex - b.activeIndex);

	// Populate bounded `fileOps` strictly from kept events (never adding omitted
	// paths), accounting for inherited paths across compactions. Prioritize
	// modified files, then newest reads. Any successful edit that was omitted or
	// exceeded the file-list cap suppresses stale read-only classifications.
	let filesAdded = 0;
	const modifiedSet = new Set<string>([...preparation.fileOps.edited, ...preparation.fileOps.written]);
	const readOnlySet = new Set<string>([...preparation.fileOps.read].filter((f) => !modifiedSet.has(f)));
	const demotedModifiedPaths = new Set<string>();
	let modifiedPathSum = 0;
	for (const p of modifiedSet) modifiedPathSum += p.length;
	let readOnlyPathSum = 0;
	for (const p of readOnlySet) readOnlyPathSum += p.length;

	for (let i = kept.length - 1; i >= 0; i--) {
		const item = kept[i]!;
		if ((item.fileOp !== "edited" && item.fileOp !== "written") || !item.event.path) continue;
		const p = item.event.path;
		if (modifiedSet.has(p)) continue;
		if (demotedModifiedPaths.has(p)) {
			item.toolName = item.rawToolName;
			continue;
		}
		const wasReadOnly = readOnlySet.has(p);
		const nextReadCount = readOnlySet.size - (wasReadOnly ? 1 : 0);
		const nextReadSum = readOnlyPathSum - (wasReadOnly ? p.length : 0);
		const nextModCount = modifiedSet.size + 1;
		const nextModSum = modifiedPathSum + p.length;
		if (formattedFileOpsChars(nextReadCount, nextReadSum, nextModCount, nextModSum) <= maxFileOpsChars) {
			preparation.fileOps[item.fileOp].add(p);
			modifiedSet.add(p);
			modifiedPathSum = nextModSum;
			if (wasReadOnly) {
				readOnlySet.delete(p);
				readOnlyPathSum = nextReadSum;
			}
			filesAdded += 1;
		} else {
			if (wasReadOnly) {
				preparation.fileOps.read.delete(p);
				readOnlySet.delete(p);
				readOnlyPathSum = nextReadSum;
			}
			demotedModifiedPaths.add(p);
			item.toolName = item.rawToolName;
		}
	}

	// Successful edits dropped into the omitted prefix must not leave their target
	// classified as read-only via inherited fileOps or a later kept read.
	for (const item of omitted) {
		if ((item.fileOp !== "edited" && item.fileOp !== "written") || !item.event.path) continue;
		const p = item.event.path;
		if (modifiedSet.has(p)) continue;
		if (readOnlySet.has(p)) {
			preparation.fileOps.read.delete(p);
			readOnlySet.delete(p);
			readOnlyPathSum -= p.length;
		}
		demotedModifiedPaths.add(p);
	}

	for (let i = kept.length - 1; i >= 0; i--) {
		const item = kept[i]!;
		if (item.fileOp !== "read" || !item.event.path) continue;
		const p = item.event.path;
		if (demotedModifiedPaths.has(p)) {
			item.toolName = item.rawToolName;
			continue;
		}
		if (modifiedSet.has(p) || readOnlySet.has(p)) continue;
		const nextReadCount = readOnlySet.size + 1;
		const nextReadSum = readOnlyPathSum + p.length;
		if (formattedFileOpsChars(nextReadCount, nextReadSum, modifiedSet.size, modifiedPathSum) <= maxFileOpsChars) {
			preparation.fileOps.read.add(p);
			readOnlySet.add(p);
			readOnlyPathSum = nextReadSum;
			filesAdded += 1;
		} else {
			item.toolName = item.rawToolName;
		}
	}

	const postCutSameHeader =
		hasSplitRange && prefixSelection.kept.some((c) => c.zone === "postCutSameTurn")
			? POST_CUT_SAME_HEADER
			: undefined;
	const postCutOtherHeader = historySelection.kept.some((c) => c.zone === "postCutOtherTurns")
		? POST_CUT_OTHER_HEADER
		: undefined;

	let seq = 0;
	const makeMessageBuilder = (
		bucketKept: readonly CollectedNativeEvent[],
		bucketBudget: number,
		bucketNotes: ReadonlyArray<string | undefined>,
	) => {
		const notesSize = bucketNotes.reduce((sum, n) => sum + (n ? noteSerializedSize(n, useBytes) : 0), 0);
		const exactMinItemsSize = bucketKept.reduce(
			(sum, item) =>
				sum +
				callOverheadFromSizes(measureText(item.toolName, useBytes), item.argsStrSize) +
				statusTag(item.event).length,
			0,
		);
		let remainingExtraBudget = Math.max(0, bucketBudget - notesSize - exactMinItemsSize);
		let remainingWithBody = bucketKept.filter((c) => c.rawBody.length > 0).length;

		return (item: CollectedNativeEvent): unknown[] => {
			const callId = `agy-native-${++seq}`;
			const tag = statusTag(item.event);
			let body = tag;
			if (item.rawBody.length > 0) {
				const share = remainingWithBody > 0 ? Math.floor(remainingExtraBudget / remainingWithBody) : 0;
				remainingWithBody = Math.max(0, remainingWithBody - 1);
				body = formatResultBody(item, share, maxPerEventUnits, useBytes);
				const extraUsed = Math.max(0, measureText(body, useBytes) - tag.length);
				remainingExtraBudget = Math.max(0, remainingExtraBudget - extraUsed);
			}
			return [
				{
					[AGY_NATIVE_INJECTED]: true,
					role: "assistant",
					content: [
						{
							type: "toolCall",
							id: callId,
							name: item.toolName,
							arguments: item.args,
						},
					],
					timestamp: item.timestamp,
				},
				{
					[AGY_NATIVE_INJECTED]: true,
					role: "toolResult",
					toolCallId: callId,
					toolName: item.toolName,
					content: [{ type: "text", text: body }],
					isError: item.event.status === "failed",
					timestamp: item.timestamp,
				},
			];
		};
	};

	let buildHistoryMessages: (item: CollectedNativeEvent) => unknown[];
	let buildPrefixMessages: (item: CollectedNativeEvent) => unknown[];
	let historyOverflowNote: string | undefined;
	let prefixOverflowNote: string | undefined;

	if (unifiedSelection) {
		const unifiedOverflow = buildOverflowNoteForBucket(unifiedSelection, useBytes);
		const overflowInHistory =
			Boolean(unifiedOverflow) &&
			(unifiedSelection.omitted[0]?.zone === "history" ||
				unifiedSelection.omitted[0]?.zone === "postCutOtherTurns" ||
				!hasSplitRange);
		if (overflowInHistory) historyOverflowNote = unifiedOverflow;
		else prefixOverflowNote = unifiedOverflow;

		const sharedBuilder = makeMessageBuilder(unifiedSelection.kept, unifiedSelection.budget, [
			unifiedOverflow,
			postCutSameHeader,
			postCutOtherHeader,
		]);
		buildHistoryMessages = sharedBuilder;
		buildPrefixMessages = sharedBuilder;
	} else {
		historyOverflowNote = buildOverflowNoteForBucket(historySelection, useBytes);
		prefixOverflowNote = buildOverflowNoteForBucket(prefixSelection, useBytes);
		buildHistoryMessages = makeMessageBuilder(historySelection.kept, historySelection.budget, [
			historyOverflowNote,
			postCutOtherHeader,
		]);
		buildPrefixMessages = makeMessageBuilder(prefixSelection.kept, prefixSelection.budget, [
			prefixOverflowNote,
			postCutSameHeader,
		]);
	}

	const byActiveIndex = new Map<number, CollectedNativeEvent>();
	for (const item of kept) byActiveIndex.set(item.activeIndex, item);

	const interleaveZone = (
		target: unknown[],
		zoneStart: number,
		zoneEnd: number,
		zone: "history" | "turnPrefix",
		buildFn: (item: CollectedNativeEvent) => unknown[],
		leadingNote?: string,
	): void => {
		const hasZoneItems = kept.some((c) => c.zone === zone);
		if (!hasZoneItems && !leadingNote) return;
		const out: unknown[] = [];
		let msgCursor = 0;
		let noteEmitted = !leadingNote;
		for (let i = zoneStart; i < zoneEnd; i++) {
			const active = activeEntries[i]!;
			if (isProjectedMessageEntry(active.entry, omittedIds) && msgCursor < target.length) {
				out.push(target[msgCursor++]!);
				continue;
			}
			const item = byActiveIndex.get(active.activeIndex);
			if (item && item.zone === zone) {
				if (!noteEmitted && leadingNote) {
					out.push(noteMessage(leadingNote, item.timestamp));
					noteEmitted = true;
				}
				out.push(...buildFn(item));
			}
		}
		while (msgCursor < target.length) out.push(target[msgCursor++]!);
		if (!noteEmitted && leadingNote) {
			out.push(noteMessage(leadingNote, kept[0]?.timestamp ?? 0));
		}
		target.splice(0, target.length, ...out);
	};

	// History zone + post-cut other turns
	let historyOverflowEmitted = !historyOverflowNote;
	const histLeading =
		!historyOverflowEmitted && historySelection.kept.some((c) => c.zone === "history")
			? historyOverflowNote
			: undefined;
	if (histLeading) historyOverflowEmitted = true;
	interleaveZone(
		preparation.messagesToSummarize,
		boundaryStartActiveIdx,
		historyEndActiveIdx,
		"history",
		buildHistoryMessages,
		histLeading,
	);

	const postCutOther = historySelection.kept.filter((c) => c.zone === "postCutOtherTurns");
	if (postCutOther.length > 0) {
		if (!historyOverflowEmitted && historyOverflowNote) {
			preparation.messagesToSummarize.push(noteMessage(historyOverflowNote, postCutOther[0]!.timestamp));
			historyOverflowEmitted = true;
		}
		if (postCutOtherHeader) {
			preparation.messagesToSummarize.push(noteMessage(postCutOtherHeader, postCutOther[0]!.timestamp));
		}
		for (const item of postCutOther) {
			preparation.messagesToSummarize.push(...buildHistoryMessages(item));
		}
	}
	if (!historyOverflowEmitted && historyOverflowNote) {
		preparation.messagesToSummarize.push(
			noteMessage(historyOverflowNote, historySelection.omitted[0]?.timestamp ?? 0),
		);
	}

	// Turn-prefix zone + post-cut same turn
	if (hasSplitRange) {
		let prefixOverflowEmitted = !prefixOverflowNote;
		const prefixLeading =
			!prefixOverflowEmitted && prefixSelection.kept.some((c) => c.zone === "turnPrefix")
				? prefixOverflowNote
				: undefined;
		if (prefixLeading) prefixOverflowEmitted = true;
		interleaveZone(
			preparation.turnPrefixMessages,
			turnStartActiveIdx,
			firstKeptActiveIdx,
			"turnPrefix",
			buildPrefixMessages,
			prefixLeading,
		);

		const postCutSame = prefixSelection.kept.filter((c) => c.zone === "postCutSameTurn");
		if (postCutSame.length > 0) {
			if (!prefixOverflowEmitted && prefixOverflowNote) {
				preparation.turnPrefixMessages.push(noteMessage(prefixOverflowNote, postCutSame[0]!.timestamp));
				prefixOverflowEmitted = true;
			}
			if (postCutSameHeader) {
				preparation.turnPrefixMessages.push(noteMessage(postCutSameHeader, postCutSame[0]!.timestamp));
			}
			for (const item of postCutSame) {
				preparation.turnPrefixMessages.push(...buildPrefixMessages(item));
			}
		}
		if (!prefixOverflowEmitted && prefixOverflowNote) {
			preparation.turnPrefixMessages.push(
				noteMessage(prefixOverflowNote, prefixSelection.omitted[0]?.timestamp ?? 0),
			);
		}
	}

	return { injected: kept.length, filesAdded, omitted: omitted.length };
}
