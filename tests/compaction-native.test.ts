import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import { createAssistantMessageEventStream, type AssistantMessage } from "@earendil-works/pi-ai";
import {
	buildSessionProjection,
	compact,
	convertToLlm,
	createEventBus,
	serializeConversation,
	SessionManager,
	type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";
import factory from "../extensions/index.js";
import {
	AGY_NATIVE_EVENT_TYPE,
	COMPACTION_PREPARE_EVENT,
	MAX_NATIVE_COMPACTION_CHARS,
	MAX_NATIVE_FILE_OPS_CHARS,
	injectNativeEventsForCompaction,
	streamJsonNativeBudgets,
	type BranchEntryLike,
	type CompactionPreparationLike,
} from "../src/compaction-native.js";
import {
	STREAM_JSON_PROMPT_CAP,
	STREAM_JSON_PROMPT_MARGIN,
	consumeActivity,
	type BlockState,
	type NativeDisplayEvent,
} from "../src/provider.js";
import { TurnDiffContext } from "../src/diff-render.js";

function emptyPrep(overrides: Partial<CompactionPreparationLike> = {}): CompactionPreparationLike {
	return {
		firstKeptEntryId: "kept-1",
		messagesToSummarize: [],
		turnPrefixMessages: [],
		isSplitTurn: false,
		fileOps: {
			read: new Set(),
			written: new Set(),
			edited: new Set(),
		},
		...overrides,
	};
}

function nativeEntry(
	id: string,
	data: NativeDisplayEvent,
	timestamp = "2026-11-29T16:20:00.000Z",
): BranchEntryLike {
	return {
		type: "custom",
		customType: AGY_NATIVE_EVENT_TYPE,
		id,
		timestamp,
		data,
	};
}

function makePartial(): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: "antigravity-cli",
		provider: "antigravity",
		model: "gemini-pro-orchestrator-neon",
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

test("injectNativeEventsForCompaction: captures native reads after firstKeptEntryId on split turn", () => {
	// Reproduces the paperless-ngx-eval mid-turn compaction bug: all native
	// read_file events sat AFTER firstKeptEntryId inside the active split turn.
	const branchEntries: BranchEntryLike[] = [
		{ type: "compaction", id: "comp-prev" },
		{ type: "message", id: "u1", message: { role: "user" } },
		{ type: "message", id: "kept-1", message: { role: "assistant" } },
		nativeEntry("n1", {
			name: "read_file",
			status: "completed",
			path: "/repo/n8n/README.md",
			output: "Showing lines 1-50 of 50\n1: # n8n\nWorkflow automation",
		}),
		nativeEntry("n2", {
			name: "read_file",
			status: "completed",
			path: "/repo/windmill/README.md",
			output: "Showing lines 1-40 of 40\n1: # Windmill",
		}),
		nativeEntry("n3", {
			name: "search_web",
			status: "completed",
			query: "paperless-ngx docker compose",
			output: "Official compose guide",
		}),
		{ type: "message", id: "a-bash", message: { role: "assistant" } },
		{ type: "message", id: "tr-bash", message: { role: "toolResult" } },
	];
	const prep = emptyPrep({
		firstKeptEntryId: "kept-1",
		isSplitTurn: true,
		turnPrefixMessages: [{ role: "user", content: "Evaluate paperless-ngx", timestamp: 1 }],
	});

	const res = injectNativeEventsForCompaction(prep, branchEntries);
	assert.equal(res.injected, 3);
	assert.equal(res.filesAdded, 2);
	assert.deepEqual([...prep.fileOps.read].sort(), ["/repo/n8n/README.md", "/repo/windmill/README.md"]);
	assert.equal(prep.messagesToSummarize.length, 0);

	const serialized = serializeConversation(
		convertToLlm(prep.turnPrefixMessages as Parameters<typeof convertToLlm>[0]),
	);
	assert.match(serialized, /read\(path="\/repo\/n8n\/README\.md"\)/);
	assert.match(serialized, /# n8n/);
	assert.match(serialized, /search_web\(query="paperless-ngx docker compose"\)/);
	assert.match(serialized, /Official compose guide/);
});

test("handler order: earlier local compaction handler sees bridge native events via compaction:prepare without double-injecting", async () => {
	// Simulates Pi 1.7 precedence: local extension (compaction-trim, rank 2)
	// runs session_before_compact BEFORE package extension (bridge, rank 4).
	const events = createEventBus();
	const handlers: Array<(event: { preparation: CompactionPreparationLike; branchEntries: BranchEntryLike[] }) => Promise<unknown>> = [];

	// Local extension (registered first, runs first) — mirrors compaction-trim
	// invoking Pi's real compact() with span-local fileOps rebuilt from messages.
	let seenSummaryPrompt = "";
	let compactionResult: Awaited<ReturnType<typeof compact>> | undefined;
	handlers.push(async (event) => {
		events.emit(COMPACTION_PREPARE_EVENT, event);
		const fileOps = { read: new Set<string>(), written: new Set<string>(), edited: new Set<string>() };
		for (const msg of [...event.preparation.messagesToSummarize, ...event.preparation.turnPrefixMessages] as Array<{
			role?: string;
			content?: Array<{ type?: string; name?: string; arguments?: { path?: string } }>;
		}>) {
			if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue;
			for (const b of msg.content) {
				if (b.type === "toolCall" && b.name === "read" && typeof b.arguments?.path === "string") {
					fileOps.read.add(b.arguments.path);
				}
			}
		}
		compactionResult = await compact(
			{
				...event.preparation,
				tokensBefore: 1000,
				fileOps,
				settings: { enabled: true, reserveTokens: 1000, keepRecentTokens: 200 },
			} as unknown as Parameters<typeof compact>[0],
			{
				id: "demo",
				name: "Demo",
				api: "antigravity-cli",
				provider: "antigravity",
				contextWindow: 1_000_000,
				maxTokens: 8192,
				reasoning: false,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			} as unknown as Parameters<typeof compact>[1],
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			((_model: unknown, ctx: unknown) => {
				seenSummaryPrompt += JSON.stringify(ctx);
				return {
					result: async () => ({
						...makePartial(),
						content: [{ type: "text", text: "## Goal\nChecked compose." }],
					}),
				};
			}) as unknown as Parameters<typeof compact>[7],
		);
		return { compaction: compactionResult };
	});

	// Bridge package extension (registered second, runs second)
	const enrich = (payload: unknown): void => {
		const ev = payload as { preparation: CompactionPreparationLike; branchEntries: BranchEntryLike[] };
		injectNativeEventsForCompaction(ev.preparation, ev.branchEntries);
	};
	events.on(COMPACTION_PREPARE_EVENT, enrich);
	handlers.push(async (event) => {
		enrich(event);
		return undefined;
	});

	const prep = emptyPrep({
		firstKeptEntryId: "kept-1",
		isSplitTurn: true,
		turnPrefixMessages: [{ role: "user", content: "Inspect compose", timestamp: 1 }],
	});
	const branchEntries: BranchEntryLike[] = [
		{ type: "message", id: "u1", message: { role: "user" } },
		{ type: "message", id: "kept-1", message: { role: "assistant" } },
		nativeEntry("n1", {
			name: "read_file",
			status: "completed",
			path: "/repo/compose.yaml",
			output: "services:\n  paperless:",
		}),
	];

	for (const h of handlers) {
		await h({ preparation: prep, branchEntries });
	}

	assert.match(seenSummaryPrompt, /paperless:/);
	assert.deepEqual((compactionResult?.details as { readFiles?: string[] } | undefined)?.readFiles, [
		"/repo/compose.yaml",
	]);
	assert.match(compactionResult?.summary ?? "", /<read-files>\n\/repo\/compose\.yaml\n<\/read-files>/);
	// Second invocation via session_before_compact was a no-op (no double injection).
	const toolCallCount = (prep.turnPrefixMessages as Array<{ role?: string; content?: Array<{ type?: string }> }>)
		.filter((m) => m.role === "assistant" && m.content?.some((b) => b.type === "toolCall")).length;
	assert.equal(toolCallCount, 1);
});

test("split-turn boundaries: respects custom_message and branch_summary turn starts and preserves chronology", () => {
	// Mirrors Pi's prepareCompaction when custom_message starts a split turn:
	// native read from the preceding user turn stays chronologically inside
	// messagesToSummarize between u1 and a1, NOT attributed to custom_message.
	const ts = "2026-11-29T16:00:00.000Z";
	const entries: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: ts, message: { role: "user" } },
		nativeEntry(
			"n-first-turn",
			{
				name: "read_file",
				status: "completed",
				path: "/repo/first-turn.md",
				output: "first turn read body",
			},
			ts,
		),
		{ type: "message", id: "a1", timestamp: ts, message: { role: "assistant" } },
		{ type: "custom_message", id: "cm-split", timestamp: ts },
		nativeEntry(
			"n-custom-turn",
			{
				name: "read_file",
				status: "completed",
				path: "/repo/custom-turn.md",
				output: "custom turn read body",
			},
			ts,
		),
		{ type: "message", id: "a2", timestamp: ts, message: { role: "assistant" } },
	];

	const prep = emptyPrep({
		firstKeptEntryId: "a2",
		isSplitTurn: true,
		messagesToSummarize: [
			{ role: "user", content: "First user request", timestamp: 1 },
			{ ...makePartial(), content: [{ type: "text", text: "Answered first turn." }], timestamp: 2 },
		],
		turnPrefixMessages: [
			{ role: "custom", customType: "notice", content: "Custom split-turn request", display: true, timestamp: 3 },
		],
	});

	injectNativeEventsForCompaction(prep, entries);

	const histText = serializeConversation(
		convertToLlm(prep.messagesToSummarize as Parameters<typeof convertToLlm>[0]),
	);
	const turnText = serializeConversation(
		convertToLlm(prep.turnPrefixMessages as Parameters<typeof convertToLlm>[0]),
	);

	// First-turn native read sits chronologically between u1 and a1 in history.
	const u1Pos = histText.indexOf("First user request");
	const firstReadPos = histText.indexOf("first-turn.md");
	const a1Pos = histText.indexOf("Answered first turn.");
	assert.ok(u1Pos >= 0 && firstReadPos > u1Pos && a1Pos > firstReadPos, `chronology broken:\n${histText}`);
	assert.doesNotMatch(turnText, /first-turn\.md/);

	// Custom-turn native read sits in turnPrefixMessages after the custom_message.
	assert.match(turnText, /Custom split-turn request/);
	assert.match(turnText, /custom-turn\.md/);

	// Also verify branch_summary starts a split turn.
	const branchEntries: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: ts, message: { role: "user" } },
		nativeEntry("n-before-branch", { name: "read_file", status: "completed", path: "/repo/pre.md", output: "pre" }, ts),
		{ type: "branch_summary", id: "bs-1", timestamp: ts, summary: "Branched here" },
		nativeEntry("n-in-branch", { name: "read_file", status: "completed", path: "/repo/in.md", output: "in" }, ts),
		{ type: "message", id: "kept-a", timestamp: ts, message: { role: "assistant" } },
	];
	const prepBranch = emptyPrep({
		firstKeptEntryId: "kept-a",
		isSplitTurn: true,
		messagesToSummarize: [{ role: "user", content: "Earlier", timestamp: 1 }],
		turnPrefixMessages: [{ role: "branchSummary", summary: "Branched here", fromId: "u1", timestamp: 2 }],
	});
	injectNativeEventsForCompaction(prepBranch, branchEntries);
	const bHist = serializeConversation(convertToLlm(prepBranch.messagesToSummarize as Parameters<typeof convertToLlm>[0]));
	const bTurn = serializeConversation(convertToLlm(prepBranch.turnPrefixMessages as Parameters<typeof convertToLlm>[0]));
	assert.match(bHist, /pre\.md/);
	assert.doesNotMatch(bTurn, /pre\.md/);
	assert.match(bTurn, /in\.md/);
});

test("injectNativeEventsForCompaction: preserves repeated identical commands in execution order (no text dedup)", () => {
	const branchEntries: BranchEntryLike[] = [
		{ type: "message", id: "u1", message: { role: "user" } },
		nativeEntry("cmd-1", { name: "run_command", status: "completed", command: "svc start", output: "ok" }),
		nativeEntry("cmd-2", { name: "run_command", status: "completed", command: "svc stop", output: "ok" }),
		nativeEntry("cmd-3", { name: "run_command", status: "completed", command: "svc start", output: "ok" }),
		{ type: "message", id: "kept-1", message: { role: "user" } },
	];
	const prep = emptyPrep({
		firstKeptEntryId: "kept-1",
		messagesToSummarize: [{ role: "user", content: "toggle service", timestamp: 1 }],
	});

	const res = injectNativeEventsForCompaction(prep, branchEntries);
	assert.equal(res.injected, 3);
	const serialized = serializeConversation(
		convertToLlm(prep.messagesToSummarize as Parameters<typeof convertToLlm>[0]),
	);
	const firstStart = serialized.indexOf('command="svc start"');
	const stop = serialized.indexOf('command="svc stop"');
	const secondStart = serialized.lastIndexOf('command="svc start"');
	assert.ok(firstStart >= 0 && stop > firstStart && secondStart > stop, `expected start -> stop -> start:\n${serialized}`);
});

test("injectNativeEventsForCompaction: bounds total serialized size on 1000 large commands and summarizes overflow", () => {
	const branchEntries: BranchEntryLike[] = [{ type: "message", id: "u1", message: { role: "user" } }];
	for (let i = 0; i < 1000; i++) {
		branchEntries.push(
			nativeEntry(`cmd-${i}`, {
				name: "run_command",
				status: "completed",
				command: `echo step-${i} ` + "x".repeat(470),
				// Outputless successful call must still emit a compact status.
			}),
		);
	}
	branchEntries.push({ type: "message", id: "kept-1", message: { role: "user" } });

	const prep = emptyPrep({
		firstKeptEntryId: "kept-1",
		messagesToSummarize: [{ role: "user", content: "run batch", timestamp: 1 }],
	});

	const budget = 10_000;
	const res = injectNativeEventsForCompaction(prep, branchEntries, { maxTotalChars: budget });
	assert.ok(res.omitted > 900, `expected most calls summarized into overflow note, got omitted=${res.omitted}`);
	assert.ok(res.injected > 0 && res.injected < 30);

	const serialized = serializeConversation(
		convertToLlm(prep.messagesToSummarize as Parameters<typeof convertToLlm>[0]),
	);
	assert.ok(serialized.length <= budget + 200, `expected bounded serialization near ${budget}, got ${serialized.length}`);
	assert.match(serialized, /Antigravity native activity truncated:/);
	// Most recent final command is preserved with compact terminal status.
	assert.match(serialized, /step-999/);
	assert.match(serialized, /\(completed\)/);
});

test("injectNativeEventsForCompaction: excludes external MCP tools and failed calls from local fileOps", () => {
	const branchEntries: BranchEntryLike[] = [
		{ type: "message", id: "u1", message: { role: "user" } },
		nativeEntry("mcp-1", {
			name: "read_file",
			mcpServer: "github-mcp",
			status: "completed",
			path: "/remote/file.md",
			output: "remote content",
		}),
		nativeEntry("fail-1", {
			name: "read_file",
			status: "failed",
			path: "/repo/missing.md",
			output: "ENOENT",
		}),
		nativeEntry("fail-2", {
			name: "search_web",
			status: "failed",
			query: "paperless backup",
			output: "timeout",
		}),
		nativeEntry("fail-3", {
			name: "search_web",
			status: "failed",
			query: "paperless ocr",
			output: "timeout",
		}),
		{ type: "message", id: "kept-1", message: { role: "user" } },
	];
	const prep = emptyPrep({
		firstKeptEntryId: "kept-1",
		messagesToSummarize: [{ role: "user", content: "check", timestamp: 1 }],
	});

	const res = injectNativeEventsForCompaction(prep, branchEntries);
	assert.equal(res.injected, 4);
	assert.equal(res.filesAdded, 0);
	assert.equal(prep.fileOps.read.size, 0);

	const serialized = serializeConversation(
		convertToLlm(prep.messagesToSummarize as Parameters<typeof convertToLlm>[0]),
	);
	assert.match(serialized, /github-mcp:read_file/);
	assert.match(serialized, /read_file\(path="\/repo\/missing\.md"\)/);
	assert.match(serialized, /paperless backup/);
	assert.match(serialized, /paperless ocr/);
});

test("consumeActivity (ACP): allowlists local path extraction, ignores external MCP args, and keeps args on tool_error", () => {
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "compaction-native-"));
	try {
		const target = path.join(tmpDir, "notes.md");
		fs.writeFileSync(target, "hello world\n");
		const events: NativeDisplayEvent[] = [];
		const stream = createAssistantMessageEventStream();
		const blocks: BlockState = { partial: makePartial(), textIdx: null, thinkingIdx: null, started: false };
		let diffCalls = 0;
		const diffCtx = new TurnDiffContext({
			toplevel: () => {
				diffCalls++;
				return null;
			},
			showHead: () => null,
		});

		// Local read_file captures resolved path without running git diff.
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 1, name: "read_file", args: { Path: "notes.md" }, output: "1: hello world" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// External MCP tool with `profile` / `file_content` does NOT get mapped to local path.
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 2,
				name: "upload_doc",
				mcpServer: "external-mcp",
				args: { profile: "prod", file_content: "secret", query: "ignored" },
				output: "uploaded",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// Local run_command with an incidental `profile` arg keeps command and no bogus path.
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 3,
				name: "run_command",
				args: { CommandLine: "echo hi", profile: "default" },
				output: "hi",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// Failed native search_web retains attempted query.
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_error",
				stepId: 4,
				name: "search_web",
				args: { query: "paperless-ngx arm64" },
				message: "rate limited",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);

		assert.equal(events.length, 4);
		assert.equal(diffCalls, 0);

		assert.equal(events[0]?.path, target);
		assert.equal(events[0]?.diff, undefined);

		assert.equal(events[1]?.mcpServer, "external-mcp");
		assert.equal(events[1]?.path, undefined);
		assert.equal(events[1]?.query, undefined);

		assert.equal(events[2]?.command, "echo hi");
		assert.equal(events[2]?.path, undefined);

		assert.equal(events[3]?.status, "failed");
		assert.equal(events[3]?.query, "paperless-ngx arm64");
		assert.equal(events[3]?.output, "rate limited");
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
});

test("serialized native projection stays within 80k chars and bounds native fileOps", () => {
	// Repro 1: 60 external calls across 6 long tool names + 85 native reads.
	const extEntries: BranchEntryLike[] = [];
	const longToolNames = Array.from({ length: 6 }, (_, i) => `very_long_external_tool_name_${i}_${"x".repeat(80)}`);
	for (let i = 0; i < 60; i++) {
		extEntries.push({
			type: "custom",
			id: `ext-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: `2026-11-29T13:00:${String(i).padStart(2, "0")}Z`,
			data: {
				name: longToolNames[i % longToolNames.length]!,
				mcpServer: "long-external-mcp-server-name-for-budget-test",
				status: "completed",
				output: "y".repeat(600),
			},
		});
	}
	for (let i = 0; i < 85; i++) {
		extEntries.push({
			type: "custom",
			id: `rd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:02:00Z",
			data: {
				name: "read_file",
				status: "completed",
				path: `/repo/deep/${"segment/".repeat(40)}file-${i}.md`,
				output: "z".repeat(800),
			},
		});
	}
	const prep1 = emptyPrep({ firstKeptEntryId: "missing" });
	injectNativeEventsForCompaction(prep1, extEntries);
	const serialized1 = serializeConversation(
		convertToLlm([...(prep1.messagesToSummarize as never[]), ...(prep1.turnPrefixMessages as never[])]),
	);
	assert.ok(
		serialized1.length <= MAX_NATIVE_COMPACTION_CHARS,
		`expected serialized length <= ${MAX_NATIVE_COMPACTION_CHARS}, got ${serialized1.length}`,
	);

	// Repro 2: 300 distinct long native reads must neither record omitted paths
	// nor produce an unbounded <read-files> block.
	const readEntries: BranchEntryLike[] = [];
	const allPaths: string[] = [];
	for (let i = 0; i < 300; i++) {
		const p = `/repo/${"dir-".repeat(90)}f-${String(i).padStart(3, "0")}.ts`;
		allPaths.push(p);
		readEntries.push({
			type: "custom",
			id: `r300-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:05:00Z",
			data: { name: "read_file", status: "completed", path: p, output: "ok" },
		});
	}
	const prep2 = emptyPrep({ firstKeptEntryId: "missing" });
	const stats2 = injectNativeEventsForCompaction(prep2, readEntries);
	assert.ok(stats2.omitted > 0, "expected overflow omission for 300 long reads");
	for (let i = 0; i < stats2.omitted; i++) {
		assert.equal(prep2.fileOps.read.has(allPaths[i]!), false, `omitted path ${i} must not enter fileOps.read`);
	}
	const readBlockLen = `<read-files>\n${[...prep2.fileOps.read].join("\n")}\n</read-files>`.length;
	assert.ok(
		readBlockLen <= MAX_NATIVE_FILE_OPS_CHARS,
		`expected <read-files> <= ${MAX_NATIVE_FILE_OPS_CHARS}, got ${readBlockLen}`,
	);
	// Even compaction-trim-style extraction over messagesToSummarize only sees the bounded `read` tool calls.
	const extractedReads = new Set<string>();
	for (const msg of prep2.messagesToSummarize as Array<{ role?: string; content?: Array<{ type?: string; name?: string; arguments?: { path?: string } }> }>) {
		if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue;
		for (const block of msg.content) {
			if (block.type === "toolCall" && block.name === "read" && block.arguments?.path) {
				extractedReads.add(block.arguments.path);
			}
		}
	}
	assert.deepEqual([...extractedReads].sort(), [...prep2.fileOps.read].sort());
});

test("terminal status marker distinguishes failed vs succeeded calls with identical output", () => {
	const entries: BranchEntryLike[] = [
		{
			type: "custom",
			id: "cmd-fail",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:10:00Z",
			data: { name: "run_command", status: "failed", command: "make check", output: "same output" },
		},
		{
			type: "custom",
			id: "cmd-ok",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:10:01Z",
			data: { name: "run_command", status: "completed", command: "make check", output: "same output" },
		},
		{
			type: "custom",
			id: "cmd-fail-long",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:10:02Z",
			data: { name: "run_command", status: "failed", command: "make test", output: "E".repeat(4000) },
		},
	];
	const prep = emptyPrep({ firstKeptEntryId: "missing" });
	injectNativeEventsForCompaction(prep, entries, { maxPerEventChars: 80 });
	const serialized = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
	assert.match(serialized, /\[Tool result\]: \(failed\)\nsame output/);
	assert.match(serialized, /\[Tool result\]: \(completed\)\nsame output/);
	assert.match(serialized, /\[Tool result\]: \(failed\)\nE+/);
});

test("restored context_edit turn boundary keeps earlier turn commands out of turnPrefixMessages", () => {
	const sm = SessionManager.inMemory("/repo");
	sm.appendMessage({ role: "user", content: "first request", timestamp: 1 });
	sm.appendCustomEntry(AGY_NATIVE_EVENT_TYPE, {
		name: "run_command",
		status: "completed",
		command: "first-turn-cmd",
		output: "ok",
	});
	sm.appendMessage({
		role: "assistant",
		content: [{ type: "text", text: "first reply" }],
		api: "anthropic-messages",
		provider: "anthropic",
		model: "test",
		usage: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: 2,
	});
	const req2Id = sm.appendMessage({ role: "user", content: "second request", timestamp: 3 });
	// Remove req2 then restore it with a later context_edit (Pi applies latest edit).
	sm.appendContextEdit(req2Id, null);
	sm.appendContextEdit(req2Id, { content: "restored second request" });
	// Long assistant replies in turn 2 so prepareCompaction splits inside turn 2.
	for (let i = 0; i < 6; i++) {
		sm.appendMessage({
			role: "assistant",
			content: [{ type: "text", text: `reply ${i} ${"x".repeat(4000)}` }],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "test",
			usage: { input: 100, output: 1000, cacheRead: 0, cacheWrite: 0, totalTokens: 1100, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
			stopReason: "stop",
			timestamp: 4 + i,
		});
	}
	const branch = sm.getBranch();
	// Verify Pi's own session projection restores req2 as a visible user turn.
	const proj = buildSessionProjection(branch);
	const restoredUser = proj.entries.find((e) => e.sourceEntry.id === req2Id);
	assert.equal(restoredUser?.messages.length, 1);

	// Split inside turn 2 (at the 4th assistant message of turn 2).
	const turn2AssistantEntries = branch.filter((e) => e.type === "message" && e.message.role === "assistant").slice(1);
	const firstKeptId = turn2AssistantEntries[3]!.id;
	const prep = emptyPrep({
		firstKeptEntryId: firstKeptId,
		isSplitTurn: true,
		messagesToSummarize: proj.entries
			.filter((e) => e.sourceEntry.id !== req2Id && !turn2AssistantEntries.some((a) => a.id === e.sourceEntry.id))
			.flatMap((e) => e.messages),
		turnPrefixMessages: [
			...restoredUser!.messages,
			...proj.entries
				.filter((e) => turn2AssistantEntries.slice(0, 3).some((a) => a.id === e.sourceEntry.id))
				.flatMap((e) => e.messages),
		],
	});

	injectNativeEventsForCompaction(prep, branch as unknown as BranchEntryLike[]);
	const histText = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
	const prefixText = serializeConversation(convertToLlm(prep.turnPrefixMessages as never[]));
	assert.match(histText, /first-turn-cmd/);
	assert.doesNotMatch(prefixText, /first-turn-cmd/);
});

test("distinct paths longer than 1,000 characters keep separate fileOps identities", () => {
	const prefix = `/repo/${"nested/".repeat(150)}`;
	const pathA = `${prefix}alpha.ts`;
	const pathB = `${prefix}beta.ts`;
	assert.ok(pathA.length > 1000 && pathB.length > 1000);
	const entries: BranchEntryLike[] = [
		{
			type: "custom",
			id: "long-a",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:12:00Z",
			data: { name: "read_file", status: "completed", path: pathA, output: "a" },
		},
		{
			type: "custom",
			id: "long-b",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:12:01Z",
			data: { name: "read_file", status: "completed", path: pathB, output: "b" },
		},
	];
	const prep = emptyPrep({ firstKeptEntryId: "missing" });
	const stats = injectNativeEventsForCompaction(prep, entries);
	assert.equal(stats.filesAdded, 2);
	assert.equal(prep.fileOps.read.has(pathA), true);
	assert.equal(prep.fileOps.read.has(pathB), true);
});

test("overflow selection keeps a strictly contiguous newest suffix", () => {
	const entries: BranchEntryLike[] = [
		{
			type: "custom",
			id: "cmd-0",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:15:00Z",
			data: { name: "run_command", status: "completed", command: "SHORT_CMD_0", output: "ok" },
		},
	];
	for (let i = 1; i <= 200; i++) {
		entries.push({
			type: "custom",
			id: `cmd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:15:01Z",
			data: {
				name: "run_command",
				status: "completed",
				command: `LONG_CMD_${String(i).padStart(3, "0")}_${"a".repeat(480)}`,
				output: "ok",
			},
		});
	}
	const prep = emptyPrep({ firstKeptEntryId: "missing" });
	const stats = injectNativeEventsForCompaction(prep, entries);
	assert.ok(stats.omitted > 0 && stats.injected > 0);
	const serialized = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
	assert.ok(serialized.length <= MAX_NATIVE_COMPACTION_CHARS);
	// Old short command 0 must NOT survive when commands 1..omitted-1 were omitted.
	assert.doesNotMatch(serialized, /SHORT_CMD_0/);
	const firstKeptNum = stats.omitted;
	assert.match(serialized, new RegExp(`LONG_CMD_${String(firstKeptNum).padStart(3, "0")}_`));
	assert.doesNotMatch(serialized, new RegExp(`LONG_CMD_${String(firstKeptNum - 1).padStart(3, "0")}_`));
	assert.match(serialized, /LONG_CMD_200_/);
	assert.match(serialized, new RegExp(`${stats.omitted} earlier native calls omitted.*showing the ${stats.injected} most recent calls below`));
});

test("consumeActivity preserves replace_file_content, multi_replace_file_content, find_by_name glob/name, and exact trailing-space paths", () => {
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-meta-"));
	try {
		const spacedFile = path.join(tmpDir, "report ");
		fs.writeFileSync(spacedFile, "spaced body\n");
		const stream = createAssistantMessageEventStream();
		const blocks: BlockState = { partial: makePartial(), textIdx: null, thinkingIdx: null, started: false };
		const diffCtx = new TurnDiffContext({ toplevel: () => tmpDir, showHead: () => "old line\n" });
		const events: NativeDisplayEvent[] = [];

		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_error",
				stepId: 1,
				name: "replace_file_content",
				args: { TargetFile: "src/a.ts" },
				message: "not found",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_error",
				stepId: 2,
				name: "multi_replace_file_content",
				args: { TargetFile: "src/b.ts" },
				message: "conflict",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 3,
				name: "find_by_name",
				args: { glob: "*.spec.ts", SearchDirectory: "tests" },
				output: "tests/a.spec.ts",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 4,
				name: "find_by_name",
				args: { name: "README.md" },
				output: "README.md",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// Exact path with trailing space must NOT be trimmed (neither on read nor on edit diff lookup).
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 5,
				name: "read_file",
				args: { Path: "report " },
				output: "hello",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 6,
				name: "edit_file",
				args: { Path: "report " },
				output: "updated",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// External MCP find_by_name / replace_file_content must NOT map local paths or queries.
		consumeActivity(
			stream,
			blocks,
			{
				type: "tool_done",
				stepId: 7,
				name: "find_by_name",
				mcpServer: "other-mcp",
				args: { glob: "secret*", Path: "/etc/passwd" },
				output: "ok",
			},
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);

		assert.equal(events[0]?.path, path.join(tmpDir, "src/a.ts"));
		assert.equal(events[1]?.path, path.join(tmpDir, "src/b.ts"));
		assert.equal(events[2]?.query, "*.spec.ts");
		assert.equal(events[2]?.path, path.join(tmpDir, "tests"));
		assert.equal(events[3]?.query, "README.md");
		assert.equal(events[4]?.path, spacedFile);
		assert.equal(events[5]?.path, spacedFile);
		assert.match(events[5]?.diff ?? "", /spaced body/);
		assert.equal(events[6]?.path, undefined);
		assert.equal(events[6]?.query, undefined);
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
});

test("successive default compactions keep cumulative <read-files> within MAX_NATIVE_FILE_OPS_CHARS", () => {
	const inheritedRead = new Set<string>();
	const inheritedWritten = new Set<string>();
	const inheritedEdited = new Set<string>();

	for (let round = 1; round <= 3; round++) {
		const entries: BranchEntryLike[] = [];
		for (let i = 0; i < 60; i++) {
			const p = `/repo/round-${round}/${"nested-dir/".repeat(20)}file-${String(i).padStart(2, "0")}.ts`;
			entries.push({
				type: "custom",
				id: `r${round}-read-${i}`,
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: `2026-11-29T13:${String(20 + round).padStart(2, "0")}:00Z`,
				data: { name: "read_file", status: "completed", path: p, output: "ok" },
			});
		}
		// Simulate Pi's default prepareCompaction carrying previous fileOps forward.
		const prep = emptyPrep({
			firstKeptEntryId: "missing",
			fileOps: {
				read: new Set(inheritedRead),
				written: new Set(inheritedWritten),
				edited: new Set(inheritedEdited),
			},
		});
		injectNativeEventsForCompaction(prep, entries);
		const readList = [...prep.fileOps.read].sort();
		const formatted = readList.length > 0 ? `\n\n<read-files>\n${readList.join("\n")}\n</read-files>` : "";
		assert.ok(
			formatted.length <= MAX_NATIVE_FILE_OPS_CHARS,
			`round ${round}: expected <read-files> <= ${MAX_NATIVE_FILE_OPS_CHARS}, got ${formatted.length}`,
		);
		for (const p of prep.fileOps.read) inheritedRead.add(p);
		for (const p of prep.fileOps.written) inheritedWritten.add(p);
		for (const p of prep.fileOps.edited) inheritedEdited.add(p);
	}
});

test("SDK CustomMessage (type: message, role: custom) acts as a split-turn start boundary", () => {
	const sm = SessionManager.inMemory("/repo");
	sm.appendMessage({ role: "user", content: "first user task", timestamp: 1 });
	sm.appendCustomEntry(AGY_NATIVE_EVENT_TYPE, {
		name: "run_command",
		status: "completed",
		command: "task-one-cmd",
		output: "ok",
	});
	sm.appendMessage({
		role: "assistant",
		content: [{ type: "text", text: "done task one" }],
		api: "anthropic-messages",
		provider: "anthropic",
		model: "test",
		usage: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "stop",
		timestamp: 2,
	});
	// Persists as { type: "message", message: { role: "custom", ... } }.
	const customMsgId = sm.appendMessage({
		role: "custom",
		customType: "task-injection",
		content: "second custom task",
		display: true,
		timestamp: 3,
	});
	const turn2AssistantIds: string[] = [];
	for (let i = 0; i < 4; i++) {
		turn2AssistantIds.push(
			sm.appendMessage({
				role: "assistant",
				content: [{ type: "text", text: `custom reply ${i}` }],
				api: "anthropic-messages",
				provider: "anthropic",
				model: "test",
				usage: { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: "stop",
				timestamp: 4 + i,
			}),
		);
	}

	const branch = sm.getBranch();
	const proj = buildSessionProjection(branch);
	const prep = emptyPrep({
		firstKeptEntryId: turn2AssistantIds[2]!,
		isSplitTurn: true,
		messagesToSummarize: proj.entries
			.filter((e) => e.sourceEntry.id !== customMsgId && !turn2AssistantIds.includes(e.sourceEntry.id))
			.flatMap((e) => e.messages),
		turnPrefixMessages: proj.entries
			.filter((e) => e.sourceEntry.id === customMsgId || turn2AssistantIds.slice(0, 2).includes(e.sourceEntry.id))
			.flatMap((e) => e.messages),
	});

	injectNativeEventsForCompaction(prep, branch as unknown as BranchEntryLike[]);
	const histText = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
	const prefixText = serializeConversation(convertToLlm(prep.turnPrefixMessages as never[]));
	assert.match(histText, /task-one-cmd/);
	assert.doesNotMatch(prefixText, /task-one-cmd/);
});

test("consumeActivity preserves verbatim whitespace in local search queries", () => {
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-query-"));
	try {
		const stream = createAssistantMessageEventStream();
		const blocks: BlockState = { partial: makePartial(), textIdx: null, thinkingIdx: null, started: false };
		const diffCtx = new TurnDiffContext({ toplevel: () => null, showHead: () => null });
		const events: NativeDisplayEvent[] = [];

		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 1, name: "grep_search", args: { Query: "  return " }, output: "a.ts:1" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 2, name: "grep_search", args: { Query: "   " }, output: "a.ts:2" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 3, name: "find_by_name", args: { glob: " *.ts " }, output: "a.ts" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);

		assert.equal(events[0]?.query, "  return ");
		assert.equal(events[1]?.query, "   ");
		assert.equal(events[2]?.query, " *.ts ");
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
});

test("stream-json compaction budget preserves newest native commands and Pi instructions under the 20,904-byte cap", async () => {
	const entries: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: "2026-11-29T13:30:00Z", message: { role: "user" } },
	];
	for (let i = 0; i < 32; i++) {
		entries.push({
			type: "custom",
			id: `sj-cmd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:30:01Z",
			data: {
				name: "run_command",
				status: "completed",
				command: `step-${String(i).padStart(2, "0")} --run`,
				cwd: "/repo/app",
				output: `output-${i} ${"x".repeat(1450)}`,
			},
		});
	}
	const prep = emptyPrep({
		firstKeptEntryId: "missing",
		messagesToSummarize: [{ role: "user", content: "Summarize my build run.", timestamp: 1 }],
	});
	const budgets = streamJsonNativeBudgets(prep);
	assert.ok(budgets.historyBytes > 0 && budgets.historyBytes < STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN);
	const stats = injectNativeEventsForCompaction(prep, entries, { requestBudgetsBytes: budgets });
	assert.equal(stats.injected, 32);

	let capturedPrompt = "";
	const fakeModel = {
		id: "gemini-pro",
		name: "Gemini",
		api: "antigravity",
		provider: "antigravity",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200000,
		maxTokens: 8192,
	} as never;
	const fakeStream = ((_model: unknown, context: { messages: Array<{ role?: string; content: string | Array<{ text?: string }> }> }) => {
		const userMsg = context.messages.find((m) => m.role === "user");
		const raw = userMsg?.content;
		capturedPrompt = typeof raw === "string" ? raw : (raw?.map((b) => b.text ?? "").join("") ?? "");
		return {
			result: async () => ({
				role: "assistant",
				content: [{ type: "text", text: "## Goal\nBuild done." }],
				stopReason: "stop",
				usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				timestamp: Date.now(),
			}),
		};
	}) as never;

	await compact(
		{ ...prep, tokensBefore: 50000, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 } } as never,
		fakeModel,
		"fake-key",
		undefined,
		undefined,
		undefined,
		undefined,
		fakeStream,
	);
	const promptBytes = Buffer.byteLength(capturedPrompt, "utf8");
	assert.ok(
		promptBytes <= STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN,
		`expected stream-json compaction prompt <= ${STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN} bytes, got ${promptBytes}`,
	);
	assert.match(capturedPrompt, /step-31 --run/);
	assert.match(capturedPrompt, /## Goal/);

	// When existing prompt already fills the stream-json cap, inject 0 messages.
	const fullPrep = emptyPrep({
		firstKeptEntryId: "missing",
		messagesToSummarize: [{ role: "user", content: "A".repeat(22000), timestamp: 1 }],
	});
	const zeroBudgets = streamJsonNativeBudgets(fullPrep);
	assert.equal(zeroBudgets.historyBytes, 0);
	const zeroStats = injectNativeEventsForCompaction(fullPrep, entries, { requestBudgetsBytes: zeroBudgets });
	assert.equal(zeroStats.injected, 0);
	assert.equal(fullPrep.messagesToSummarize.length, 1);
});

test("stream-json split-turn compaction budgets history and turn-prefix requests independently with customInstructions", async () => {
	const cap = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN;
	const fakeModel = {
		id: "gemini-pro",
		name: "Gemini",
		api: "agy-bridge",
		provider: "antigravity",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 200000,
		maxTokens: 8192,
	} as never;

	const runCompactCapture = async (prep: CompactionPreparationLike, customInstructions?: string): Promise<string[]> => {
		const prompts: string[] = [];
		const fakeStream = ((_model: unknown, context: { messages: Array<{ role?: string; content: string | Array<{ text?: string }> }> }) => {
			const userMsg = context.messages.find((m) => m.role === "user");
			const raw = userMsg?.content;
			prompts.push(typeof raw === "string" ? raw : (raw?.map((b) => b.text ?? "").join("") ?? ""));
			return {
				result: async () => ({
					role: "assistant",
					content: [{ type: "text", text: "## Goal\nSummary." }],
					stopReason: "stop",
					usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
					timestamp: Date.now(),
				}),
			};
		}) as never;
		await compact(
			{ ...prep, tokensBefore: 50000, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 } } as never,
			fakeModel,
			"fake-key",
			undefined,
			customInstructions,
			undefined,
			undefined,
			fakeStream,
		);
		return prompts;
	};

	// Case 1: Large 20,000-char history (0 bytes left) must not starve 32 native commands in a tiny split-turn prefix.
	const entries1: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: "2026-11-29T13:30:00Z", message: { role: "user" } },
		{ type: "message", id: "u2", timestamp: "2026-11-29T13:31:00Z", message: { role: "user" } },
	];
	for (let i = 0; i < 32; i++) {
		entries1.push({
			type: "custom",
			id: `split-cmd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:31:01Z",
			data: { name: "run_command", status: "completed", command: `prefix-cmd-${i}`, output: "ok" },
		});
	}
	entries1.push({ type: "message", id: "kept-a", timestamp: "2026-11-29T13:32:00Z", message: { role: "assistant" } });

	const prep1 = emptyPrep({
		firstKeptEntryId: "kept-a",
		isSplitTurn: true,
		messagesToSummarize: [{ role: "user", content: "H".repeat(20_000), timestamp: 1 }],
		turnPrefixMessages: [{ role: "user", content: "Start split turn", timestamp: 2 }],
	});
	const budgets1 = streamJsonNativeBudgets(prep1);
	assert.equal(budgets1.historyBytes, 0);
	assert.ok(budgets1.turnPrefixBytes > 15_000, `expected generous prefix budget, got ${budgets1.turnPrefixBytes}`);
	const stats1 = injectNativeEventsForCompaction(prep1, entries1, { requestBudgetsBytes: budgets1 });
	assert.equal(stats1.injected, 32);
	const prompts1 = await runCompactCapture(prep1);
	assert.equal(prompts1.length, 2);
	// History alone already exceeded the cap before enrichment (unchanged by bridge); prefix request stays under cap.
	assert.ok(Buffer.byteLength(prompts1[1]!, "utf8") <= cap, `prefix prompt exceeded cap: ${Buffer.byteLength(prompts1[1]!, "utf8")}`);
	assert.match(prompts1[1]!, /prefix-cmd-0/);
	assert.match(prompts1[1]!, /prefix-cmd-31/);

	// Case 2: 12,000-char split-turn prefix + 4,009-byte custom focus must keep the entire focus within 20,904 bytes.
	const focusTail = "END_FOCUS_MARKER_999";
	const customFocus = `${"F".repeat(4_009 - focusTail.length)}${focusTail}`;
	assert.equal(Buffer.byteLength(customFocus, "utf8"), 4_009);
	const entries2: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: "2026-11-29T13:30:00Z", message: { role: "user" } },
		{ type: "message", id: "u2", timestamp: "2026-11-29T13:31:00Z", message: { role: "user" } },
	];
	for (let i = 0; i < 32; i++) {
		entries2.push({
			type: "custom",
			id: `focus-cmd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:31:01Z",
			data: { name: "run_command", status: "completed", command: `focus-cmd-${i}`, output: "z".repeat(400) },
		});
	}
	entries2.push({ type: "message", id: "kept-b", timestamp: "2026-11-29T13:32:00Z", message: { role: "assistant" } });

	const prep2 = emptyPrep({
		firstKeptEntryId: "kept-b",
		isSplitTurn: true,
		messagesToSummarize: [{ role: "user", content: "Prior turn", timestamp: 1 }],
		turnPrefixMessages: [{ role: "user", content: "P".repeat(12_000), timestamp: 2 }],
	});
	const budgets2 = streamJsonNativeBudgets(prep2, customFocus);
	injectNativeEventsForCompaction(prep2, entries2, { requestBudgetsBytes: budgets2 });
	const prompts2 = await runCompactCapture(prep2, customFocus);
	assert.equal(prompts2.length, 2);
	const prefixPromptBytes = Buffer.byteLength(prompts2[1]!, "utf8");
	assert.ok(prefixPromptBytes <= cap, `prefix prompt with custom focus exceeded ${cap} bytes: ${prefixPromptBytes}`);
	assert.match(prompts2[1]!, /END_FOCUS_MARKER_999/);
	assert.match(prompts2[1]!, /focus-cmd-31/);
});

test("editing an inherited read-only path near the 16k fileOps cap never leaves it classified as read-only", () => {
	const inheritedRead = new Set<string>();
	let targetPath = "";
	// Fill inherited <read-files> to ~15,988 chars (just below 16,000, leaving no room to open <modified-files>).
	let acc = "\n\n<read-files>\n\n</read-files>".length;
	for (let i = 0; i < 65; i++) {
		const p = `/repo/${"segment/".repeat(28)}file-${String(i).padStart(2, "0")}.ts`;
		if (acc + p.length + (inheritedRead.size > 0 ? 1 : 0) > MAX_NATIVE_FILE_OPS_CHARS - 8) break;
		if (!targetPath) targetPath = p;
		inheritedRead.add(p);
		acc += p.length + (inheritedRead.size > 1 ? 1 : 0);
	}
	// Pad with one last path so remaining room is < 35 chars (<modified-files> wrapper won't fit).
	const rem = MAX_NATIVE_FILE_OPS_CHARS - acc - 10;
	if (rem > 10) {
		inheritedRead.add(`/repo/${"p".repeat(rem - 7)}`);
	}
	const prep = emptyPrep({
		firstKeptEntryId: "missing",
		fileOps: { read: new Set(inheritedRead), written: new Set(), edited: new Set() },
	});
	const entries: BranchEntryLike[] = [
		{
			type: "custom",
			id: "edit-inherited",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:35:00Z",
			data: { name: "edit_file", status: "completed", path: targetPath, diff: "+changed" },
		},
	];
	injectNativeEventsForCompaction(prep, entries);
	const modified = new Set([...prep.fileOps.edited, ...prep.fileOps.written]);
	const readOnly = [...prep.fileOps.read].filter((f) => !modified.has(f));
	// Target must NEVER remain in readOnly after a successful edit.
	assert.equal(readOnly.includes(targetPath), false);
});

test("omitted successful edit suppresses read-only classification from both later kept reads and inherited fileOps", () => {
	const editedPath = "/repo/edited.ts";
	const entries: BranchEntryLike[] = [
		{ type: "message", id: "u1", timestamp: "2026-11-29T13:35:00Z", message: { role: "user" } },
		{
			type: "custom",
			id: "omitted-edit",
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:35:01Z",
			data: { name: "edit_file", status: "completed", path: editedPath, diff: "+fixed" },
		},
	];
	for (let i = 0; i < 500; i++) {
		entries.push({
			type: "custom",
			id: `pad-cmd-${i}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:35:02Z",
			data: {
				name: "run_command",
				status: "completed",
				command: `step-${String(i).padStart(3, "0")} --arg=${"a".repeat(120)}`,
				output: "ok",
			},
		});
	}
	entries.push({
		type: "custom",
		id: "kept-read-after-edit",
		customType: AGY_NATIVE_EVENT_TYPE,
		timestamp: "2026-11-29T13:36:00Z",
		data: { name: "read_file", status: "completed", path: editedPath, output: "content" },
	});

	const prep = emptyPrep({
		firstKeptEntryId: "missing",
		fileOps: { read: new Set([editedPath]), written: new Set(), edited: new Set() },
	});
	const stats = injectNativeEventsForCompaction(prep, entries);
	assert.ok(stats.omitted > 0, "expected the early edit to fall into the omitted prefix");

	const modified = new Set([...prep.fileOps.edited, ...prep.fileOps.written]);
	const readOnly = [...prep.fileOps.read].filter((f) => !modified.has(f));
	assert.equal(readOnly.includes(editedPath), false, "edited file must not be classified as read-only");
	// Kept read call must also be demoted to raw tool name so compaction-trim's trimPreparation cannot re-classify it as read-only.
	const serialized = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
	assert.doesNotMatch(serialized, /read\(path="\/repo\/edited\.ts"/);
	assert.match(serialized, /read_file\(path="\/repo\/edited\.ts"/);
});

test("consumeActivity and compaction preserve command cwd and read_file startLine/endLine ranges", () => {
	const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-cwd-range-"));
	try {
		const stream = createAssistantMessageEventStream();
		const blocks: BlockState = { partial: makePartial(), textIdx: null, thinkingIdx: null, started: false };
		const diffCtx = new TurnDiffContext({ toplevel: () => null, showHead: () => null });
		const events: NativeDisplayEvent[] = [];

		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 1, name: "run_command", args: { CommandLine: "touch done", Cwd: "/repo/a" }, output: "" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 2, name: "run_command", args: { CommandLine: "touch done", Cwd: "sub/b" }, output: "" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 3, name: "read_file", args: { Path: "src/app.ts", StartLine: 1, EndLine: 50 }, output: "" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_error", stepId: 4, name: "read_file", args: { Path: "src/app.ts", StartLine: 51, EndLine: 100 }, message: "EOF" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);
		// External MCP must not map local cwd/line ranges.
		consumeActivity(
			stream,
			blocks,
			{ type: "tool_done", stepId: 5, name: "read_file", mcpServer: "ext", args: { Path: "a.ts", StartLine: 1, EndLine: 10, Cwd: "/tmp" }, output: "ok" },
			diffCtx,
			tmpDir,
			{ engine: "acp", onNativeEvent: (e) => events.push(e) },
		);

		assert.equal(events[0]?.cwd, "/repo/a");
		assert.equal(events[1]?.cwd, path.resolve(tmpDir, "sub/b"));
		assert.equal(events[2]?.startLine, 1);
		assert.equal(events[2]?.endLine, 50);
		assert.equal(events[3]?.startLine, 51);
		assert.equal(events[3]?.endLine, 100);
		assert.equal(events[4]?.cwd, undefined);
		assert.equal(events[4]?.startLine, undefined);

		const entries: BranchEntryLike[] = events.slice(0, 4).map((ev, idx) => ({
			type: "custom",
			id: `cr-${idx}`,
			customType: AGY_NATIVE_EVENT_TYPE,
			timestamp: "2026-11-29T13:40:00Z",
			data: ev,
		}));
		const prep = emptyPrep({ firstKeptEntryId: "missing" });
		injectNativeEventsForCompaction(prep, entries);
		const serialized = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
		assert.match(serialized, /run_command\(command="touch done", cwd="\/repo\/a"\)/);
		assert.match(serialized, new RegExp(`run_command\\(command="touch done", cwd=${JSON.stringify(path.resolve(tmpDir, "sub/b")).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\)`));
		assert.match(serialized, /read\(path=.*, startLine=1, endLine=50\)/);
		assert.match(serialized, /read_file\(path=.*, startLine=51, endLine=100\)/);
	} finally {
		fs.rmSync(tmpDir, { recursive: true, force: true });
	}
});

test("extension hook budgets saved ACP native events under stream-json cap when resumed on stream-json engine", async () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-engine-switch-"));
	const agentDir = path.join(root, "agent");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.writeFileSync(
		path.join(agentDir, "antigravity-bridge", "config.json"),
		JSON.stringify({ engine: "stream-json", askTool: false, webTools: false, bridgeTools: "none" }),
	);
	const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
	const prevEngineEnv = process.env.AGY_ENGINE;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	delete process.env.AGY_ENGINE;
	try {
		const bus = createEventBus();
		const handlers = new Map<string, Array<(ev: unknown, ctx: unknown) => unknown>>();
		const fakePi = new Proxy(
			{
				events: bus,
				on(event: string, fn: (ev: unknown, ctx: unknown) => unknown) {
					const list = handlers.get(event) ?? [];
					list.push(fn);
					handlers.set(event, list);
				},
				getAllTools: () => [],
				getActiveTools: () => [],
			},
			{
				get(target, prop, receiver) {
					if (prop in target) return Reflect.get(target, prop, receiver);
					return () => {};
				},
			},
		) as unknown as ExtensionAPI;

		await factory(fakePi);

		const entries: BranchEntryLike[] = [
			{ type: "message", id: "u1", timestamp: "2026-11-29T13:50:00Z", message: { role: "user" } },
		];
		for (let i = 0; i < 32; i++) {
			entries.push({
				type: "custom",
				id: `sw-${i}`,
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:50:01Z",
				data: { name: "run_command", status: "completed", command: `cmd-${i}`, output: "y".repeat(1450) },
			});
		}
		const prep = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "Summarize build.", timestamp: 1 }],
		});
		// Simulate compaction:prepare firing from compaction-trim on an Antigravity stream-json model.
		for (const h of handlers.get("session_start") ?? []) {
			await h(
				{ type: "session_start", reason: "resume" },
				{ model: { api: "agy-bridge", provider: "antigravity" }, sessionManager: { getEntries: () => [] } },
			);
		}
		bus.emit(COMPACTION_PREPARE_EVENT, { preparation: prep, branchEntries: entries });
		for (const h of handlers.get("session_before_compact") ?? []) {
			await h({ preparation: prep, branchEntries: entries }, { model: { api: "agy-bridge", provider: "antigravity" } });
		}
		const serialized = serializeConversation(convertToLlm(prep.messagesToSummarize as never[]));
		const bytes = Buffer.byteLength(serialized, "utf8");
		assert.ok(
			bytes < STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN - 900,
			`expected stream-json extension hook to leave room for Pi instructions, got ${bytes} bytes`,
		);
		assert.match(serialized, /cmd-31/);

		// Switching to another provider (e.g. OpenAI) must NOT apply the stream-json CLI cap
		// even when the bridge is configured for stream-json and history exceeds 22 KB.
		for (const h of handlers.get("model_select") ?? []) {
			await h(
				{ type: "model_select", model: { api: "openai-responses", provider: "openai" }, source: "set" },
				{ hasUI: false, cwd: root, sessionManager: { getEntries: () => [] } },
			);
		}
		const readEntries: BranchEntryLike[] = [
			{ type: "message", id: "u1", timestamp: "2026-11-29T13:55:00Z", message: { role: "user" } },
			{
				type: "custom",
				id: "r1",
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:55:01Z",
				data: { name: "read_file", status: "completed", path: "/repo/important.ts", output: "code" },
			},
		];
		const otherProviderPrep = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "H".repeat(22_000), timestamp: 1 }],
		});
		// Test compaction:prepare path (payload without explicit model, matching compaction-trim).
		bus.emit(COMPACTION_PREPARE_EVENT, { preparation: otherProviderPrep, branchEntries: readEntries });
		assert.equal(otherProviderPrep.fileOps.read.has("/repo/important.ts"), true);
		assert.ok(otherProviderPrep.messagesToSummarize.length > 1);

		// Test session_before_compact path with explicit non-bridge ctx.model even if activeModel was agy-bridge.
		for (const h of handlers.get("model_select") ?? []) {
			await h(
				{ type: "model_select", model: { api: "agy-bridge", provider: "antigravity" }, source: "set" },
				{ hasUI: false, cwd: root, sessionManager: { getEntries: () => [] } },
			);
		}
		const directPrep = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "H".repeat(22_000), timestamp: 1 }],
		});
		for (const h of handlers.get("session_before_compact") ?? []) {
			await h(
				{ preparation: directPrep, branchEntries: readEntries },
				{ model: { api: "anthropic-messages", provider: "anthropic" } },
			);
		}
		assert.equal(directPrep.fileOps.read.has("/repo/important.ts"), true);
		assert.ok(directPrep.messagesToSummarize.length > 1);

		// And when activeModel IS agy-bridge on stream-json with 22 KB history, compaction:prepare applies the cap (0 bytes left).
		const cappedPrep = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "H".repeat(22_000), timestamp: 1 }],
		});
		bus.emit(COMPACTION_PREPARE_EVENT, { preparation: cappedPrep, branchEntries: readEntries });
		assert.equal(cappedPrep.messagesToSummarize.length, 1);

		// Companion compaction-trim pipeline: strip cumulative file lists from previousSummary
		// and rebuild span-local fileOps BEFORE emitting compaction:prepare on the working copy.
		// Case A: 15,830-byte previousSummary whose bulk is <read-files>, 5,500B user text, and 1 saved ACP read.
		const fakeModel = {
			id: "gemini-pro",
			name: "Gemini",
			api: "agy-bridge",
			provider: "antigravity",
			baseUrl: "",
			reasoning: false,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 200000,
			maxTokens: 8192,
		} as never;
		const longReadFiles = Array.from({ length: 350 }, (_, i) => `/repo/old/path-${String(i).padStart(3, "0")}-${"x".repeat(25)}.ts`).join("\n");
		const origPrevSummary = `## Goal\nContinue work.\n\n<read-files>\n${longReadFiles}\n</read-files>`;
		assert.ok(Buffer.byteLength(origPrevSummary, "utf8") >= 15_800);
		const origPrepA = emptyPrep({
			firstKeptEntryId: "missing",
			previousSummary: origPrevSummary,
			messagesToSummarize: [{ role: "user", content: "U".repeat(5_500), timestamp: 1 }],
			fileOps: { read: new Set(["/repo/stale.ts"]), written: new Set(), edited: new Set() },
		});
		const trimmedPrepA: CompactionPreparationLike = {
			...origPrepA,
			messagesToSummarize: [...origPrepA.messagesToSummarize],
			turnPrefixMessages: [...origPrepA.turnPrefixMessages],
			previousSummary: origPrepA.previousSummary
				?.replace(/^<read-files>\n(?:.+\n)+?<\/read-files>$/gm, "")
				.replace(/^<modified-files>\n(?:.+\n)+?<\/modified-files>$/gm, "")
				.trim(),
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
		};
		const pruningInstr = "Prune stale history and aim for at most about 2,000 words.";
		bus.emit(COMPACTION_PREPARE_EVENT, {
			preparation: trimmedPrepA,
			branchEntries: readEntries,
			customInstructions: pruningInstr,
			model: { api: "agy-bridge", provider: "antigravity" },
		});
		let capturedPromptA = "";
		const compactResA = await compact(
			{ ...trimmedPrepA, tokensBefore: 50000, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 } } as never,
			fakeModel,
			"fake-key",
			undefined,
			pruningInstr,
			undefined,
			undefined,
			((_m: unknown, context: { messages: Array<{ role?: string; content: string | Array<{ text?: string }> }> }) => {
				const raw = context.messages.find((m) => m.role === "user")?.content;
				capturedPromptA = typeof raw === "string" ? raw : (raw?.map((b) => b.text ?? "").join("") ?? "");
				return {
					result: async () => ({
						role: "assistant",
						content: [{ type: "text", text: "## Goal\nUpdated." }],
						stopReason: "stop",
						usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
						timestamp: Date.now(),
					}),
				};
			}) as never,
		);
		assert.ok(Buffer.byteLength(capturedPromptA, "utf8") <= STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN);
		assert.match(capturedPromptA, /\/repo\/important\.ts/);
		const detailsA = compactResA.details as { readFiles?: string[]; modifiedFiles?: string[] } | undefined;
		assert.deepEqual(detailsA?.readFiles, ["/repo/important.ts"]);
		// Untrimmed fallback preparation remains completely untouched.
		assert.equal(origPrepA.messagesToSummarize.length, 1);
		assert.equal(origPrepA.fileOps.read.has("/repo/important.ts"), false);

		// Case B: Omitted native edit + 500 native commands + genuine Pi read in trimmed span-local fileOps.
		const editedPath = "/repo/edited-pi-read.ts";
		const entriesWithOmittedEdit: BranchEntryLike[] = [
			{ type: "message", id: "u1", timestamp: "2026-11-29T13:55:00Z", message: { role: "user" } },
			{
				type: "custom",
				id: "om-edit-1",
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:55:01Z",
				data: { name: "edit_file", status: "completed", path: editedPath, diff: "+edited" },
			},
		];
		for (let i = 0; i < 500; i++) {
			entriesWithOmittedEdit.push({
				type: "custom",
				id: `om-pad-${i}`,
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:55:02Z",
				data: { name: "run_command", status: "completed", command: `cmd-${i}-${"a".repeat(120)}`, output: "ok" },
			});
		}
		entriesWithOmittedEdit.push({ type: "message", id: "pi-a1", timestamp: "2026-11-29T13:56:00Z", message: { role: "assistant" } });
		const piReadMsg = {
			role: "assistant",
			content: [{ type: "toolCall", id: "pi-r1", name: "read", arguments: { path: editedPath } }],
			timestamp: 2,
		};
		// Switch back to non-stream-json model to exercise full ACP budget (500 commands push edit into omitted prefix).
		const trimmedPrepB = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "Check edited file", timestamp: 1 }, piReadMsg],
			// Mirrors trimPreparation() rebuilding span-local fileOps from genuine Pi read toolCall.
			fileOps: { read: new Set([editedPath]), written: new Set(), edited: new Set() },
		});
		bus.emit(COMPACTION_PREPARE_EVENT, {
			preparation: trimmedPrepB,
			branchEntries: entriesWithOmittedEdit,
			model: { api: "openai-responses", provider: "openai" },
		});
		const compactResB = await compact(
			{ ...trimmedPrepB, tokensBefore: 50000, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 } } as never,
			fakeModel,
			"fake-key",
			undefined,
			undefined,
			undefined,
			undefined,
			((() => ({
				result: async () => ({
					role: "assistant",
					content: [{ type: "text", text: "## Goal\nChecked." }],
					stopReason: "stop",
					usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
					timestamp: Date.now(),
				}),
			})) as never),
		);
		const detailsB = compactResB.details as { readFiles?: string[]; modifiedFiles?: string[] } | undefined;
		assert.deepEqual(detailsB?.readFiles, []);
		assert.deepEqual(detailsB?.modifiedFiles, []);
		// Genuine Pi read message itself was not modified.
		assert.equal(piReadMsg.content[0]?.name, "read");

		// Case C: Bridge-first load order (e.g. `pi -e ./extensions` before auto-discovered compaction-trim).
		// Bridge enriches original preparation in session_before_compact, then companion copies messages into
		// trimmed preparation and emits compaction:prepare. Native commands must be injected ONCE (100, not 200).
		const entries100: BranchEntryLike[] = [
			{ type: "message", id: "u1", timestamp: "2026-11-29T13:58:00Z", message: { role: "user" } },
		];
		for (let i = 0; i < 100; i++) {
			entries100.push({
				type: "custom",
				id: `bf-cmd-${i}`,
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:58:01Z",
				data: { name: "run_command", status: "completed", command: `bf-step-${i}`, output: "y".repeat(600) },
			});
		}
		const bridgeFirstOrig = emptyPrep({
			firstKeptEntryId: "missing",
			messagesToSummarize: [{ role: "user", content: "Run 100 commands", timestamp: 1 }],
		});
		for (const h of handlers.get("session_before_compact") ?? []) {
			await h(
				{ preparation: bridgeFirstOrig, branchEntries: entries100 },
				{ model: { api: "openai-responses", provider: "openai" } },
			);
		}
		const bridgeFirstTrimmed: CompactionPreparationLike = {
			...bridgeFirstOrig,
			messagesToSummarize: [...bridgeFirstOrig.messagesToSummarize],
			turnPrefixMessages: [...bridgeFirstOrig.turnPrefixMessages],
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
		};
		bus.emit(COMPACTION_PREPARE_EVENT, {
			preparation: bridgeFirstTrimmed,
			branchEntries: entries100,
			model: { api: "openai-responses", provider: "openai" },
		});
		const bfSerialized = serializeConversation(convertToLlm(bridgeFirstTrimmed.messagesToSummarize as never[]));
		const bfCallMatches = bfSerialized.match(/\[Assistant tool calls\]: run_command\(/g) ?? [];
		assert.equal(bfCallMatches.length, 100, `expected 100 calls in bridge-first order, got ${bfCallMatches.length}`);
		assert.ok(bfSerialized.length <= MAX_NATIVE_COMPACTION_CHARS + 100, `serialized length exceeded cap: ${bfSerialized.length}`);

		// Case D: Bridge-first load order on stream-json where Pass 1 only had room for a tiny truncation note
		// (~47 bytes left due to a 13.7KB <read-files> in previousSummary), and companion trim then frees 13KB+.
		// Pass 2 must strip the marked note, ignore it when budgeting, and project the saved native read cleanly
		// while leaving the Pass-1 original preparation intact for Pi's fallback.
		const savedEntries: BranchEntryLike[] = [
			{ type: "message", id: "u1", timestamp: "2026-11-29T13:59:00Z", message: { role: "user" } },
			{
				type: "custom",
				id: "saved-r1",
				customType: AGY_NATIVE_EVENT_TYPE,
				timestamp: "2026-11-29T13:59:01Z",
				data: { name: "read_file", status: "completed", path: "/repo/saved.ts", output: "saved file body" },
			},
		];
		const bulkyReadFiles = Array.from({ length: 280 }, (_, i) => `/repo/prev/f-${String(i).padStart(3, "0")}-${"z".repeat(28)}.ts`).join("\n");
		const bulkyPrevSummary = `## Goal\nKeep going.\n\n<read-files>\n${bulkyReadFiles}\n</read-files>`;
		const userLen =
			STREAM_JSON_PROMPT_CAP -
			STREAM_JSON_PROMPT_MARGIN -
			512 -
			1_420 -
			Buffer.byteLength(bulkyPrevSummary, "utf8") -
			"[User]: ".length -
			47;
		assert.ok(userLen > 1_000, `expected positive user text length, got ${userLen}`);
		const bfStreamOrig = emptyPrep({
			firstKeptEntryId: "missing",
			previousSummary: bulkyPrevSummary,
			messagesToSummarize: [{ role: "user", content: "U".repeat(userLen), timestamp: 1 }],
		});
		// Pass 1: bridge-first session_before_compact on agy-bridge stream-json (~47B room -> emits only truncated note).
		for (const h of handlers.get("session_before_compact") ?? []) {
			await h(
				{ preparation: bfStreamOrig, branchEntries: savedEntries },
				{ model: { api: "agy-bridge", provider: "antigravity" } },
			);
		}
		assert.equal(bfStreamOrig.messagesToSummarize.length, 2, "expected Pass 1 to emit truncation note into origPrep");
		assert.equal(bfStreamOrig.fileOps.read.has("/repo/saved.ts"), false);

		// Companion trims previousSummary (freeing ~13.7KB) and copies messages into working copy.
		const bfStreamTrimmed: CompactionPreparationLike = {
			...bfStreamOrig,
			messagesToSummarize: [...bfStreamOrig.messagesToSummarize],
			turnPrefixMessages: [...bfStreamOrig.turnPrefixMessages],
			previousSummary: bfStreamOrig.previousSummary
				?.replace(/^<read-files>\n(?:.+\n)+?<\/read-files>$/gm, "")
				.trim(),
			fileOps: { read: new Set(), written: new Set(), edited: new Set() },
		};
		bus.emit(COMPACTION_PREPARE_EVENT, {
			preparation: bfStreamTrimmed,
			branchEntries: savedEntries,
			customInstructions: pruningInstr,
			model: { api: "agy-bridge", provider: "antigravity" },
		});
		let capturedPromptD = "";
		const compactResD = await compact(
			{ ...bfStreamTrimmed, tokensBefore: 50000, settings: { enabled: true, reserveTokens: 16384, keepRecentTokens: 20000 } } as never,
			fakeModel,
			"fake-key",
			undefined,
			pruningInstr,
			undefined,
			undefined,
			((_m: unknown, context: { messages: Array<{ role?: string; content: string | Array<{ text?: string }> }> }) => {
				const raw = context.messages.find((m) => m.role === "user")?.content;
				capturedPromptD = typeof raw === "string" ? raw : (raw?.map((b) => b.text ?? "").join("") ?? "");
				return {
					result: async () => ({
						role: "assistant",
						content: [{ type: "text", text: "## Goal\nUpdated." }],
						stopReason: "stop",
						usage: { input: 10, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 15, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
						timestamp: Date.now(),
					}),
				};
			}) as never,
		);
		const detailsD = compactResD.details as { readFiles?: string[]; modifiedFiles?: string[] } | undefined;
		assert.ok(Buffer.byteLength(capturedPromptD, "utf8") <= STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN);
		assert.match(capturedPromptD, /\/repo\/saved\.ts/);
		assert.doesNotMatch(capturedPromptD, /Antigravity native activity truncated/);
		assert.deepEqual(detailsD?.readFiles, ["/repo/saved.ts"]);
		// Original fallback preparation still holds its Pass-1 projection untouched.
		assert.equal(bfStreamOrig.messagesToSummarize.length, 2);
		assert.equal(bfStreamOrig.fileOps.read.has("/repo/saved.ts"), false);
	} finally {
		if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
		else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
		if (prevEngineEnv === undefined) delete process.env.AGY_ENGINE;
		else process.env.AGY_ENGINE = prevEngineEnv;
		fs.rmSync(root, { recursive: true, force: true });
	}
});
