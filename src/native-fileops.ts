// Compaction file lists for native ACP tool activity (#32): those calls are
// display-only entries the summarizer never sees, so their paths are folded
// into session_before_compact's preparation.fileOps instead.

import { buildSessionProjection } from "@earendil-works/pi-coding-agent";
import type { CustomEntry, FileOperations, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { NativeDisplayEvent } from "./provider.js";

/** agy ACP tools whose call lands content on disk; their paths belong in the
 *  modified list, not read-only. Shared with the provider's diff gate. */
export const ACP_MUTATING_TOOLS = new Set([
	"edit_file",
	"write_to_file",
	"create_file",
	"write_file",
	"replace_file_content",
	"multi_replace_file_content",
]);

export function createFileOps(): FileOperations {
	return { read: new Set(), written: new Set(), edited: new Set() };
}

/** Fold agy-native-event entries into fileOps. Only completed non-MCP calls
 *  count; agy's own brain artifacts are internal, not user files. Mutating
 *  tools land in `edited` so computeFileLists keeps their paths out of
 *  read-only. Pass only the span being summarized
 *  (`compactionSpanEntries`): pi carries earlier lists forward itself, and
 *  not at all after a hook-provided compaction, so branch-wide folding would
 *  resurrect pre-compaction paths in every later summary. */
export function collectNativeFileOps(entries: readonly SessionEntry[], into?: FileOperations): FileOperations {
	const fileOps = into ?? createFileOps();
	for (const entry of entries) {
		if (entry.type !== "custom" || (entry as CustomEntry).customType !== "agy-native-event") continue;
		const event = (entry as CustomEntry<NativeDisplayEvent>).data;
		if (!event?.path || event.status !== "completed") continue;
		if (event.mcpServer) continue;
		if (event.path.includes("/.system_generated/") || event.path.includes("/brain/")) continue;
		if (ACP_MUTATING_TOOLS.has(event.name)) fileOps.edited.add(event.path);
		else fileOps.read.add(event.path);
	}
	return fileOps;
}

/** The branch entries a compaction summarizes: everything after the previous
 *  compaction's checkpoint (its retained tail included) up to, but not
 *  including, the new first kept entry. Uses pi's own projection, as
 *  prepareCompaction does, so the span matches the messages pi summarizes
 *  (split-turn prefix included). An unknown firstKeptEntryId keeps the
 *  whole post-compaction span. */
export function compactionSpanEntries(branchEntries: SessionEntry[], firstKeptEntryId: string): SessionEntry[] {
	const projected = buildSessionProjection(branchEntries).entries;
	const start =
		projected.findIndex((e) => e.sourceEntry.type === "compaction" && e.messages.length > 0) + 1;
	const end = projected.findIndex((e, i) => i >= start && e.sourceEntry.id === firstKeptEntryId);
	return projected.slice(start, end < 0 ? projected.length : end).map((e) => e.sourceEntry);
}
