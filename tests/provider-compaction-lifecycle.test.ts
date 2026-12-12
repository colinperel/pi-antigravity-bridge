// Compaction & silent-overflow lifecycle tests for pi-antigravity-bridge:
//
//   1. Phantom silent-overflow prevention (follow-up to issue #12):
//      pi-ai's isContextOverflow() Case 2 checks `usage.input + usage.cacheRead
//      > contextWindow` on stopReason === "stop". Multi-step billing sums can
//      exceed contextWindow even when live occupancy (totalTokens) is well
//      inside the window; clampOverflowUsage scales input + cacheRead down
//      proportionally while leaving normal turns and genuine overflows alone.
//   2. Ephemeral helper turn isolation (disableContinuation):
//      Those calls must run in a fresh agy conversation without reading,
//      mutating, or deleting the live SessionStore binding, claiming stranded
//      tool results, or arming background-task watchers.
//   3. Post-compaction rotation & handoff:
//      rotateSessionOnCompaction drops the bound agy conversation so backend
//      context is freed alongside pi's transcript, guarantees a one-shot
//      compaction handoff even when config.digest is disabled, and handles
//      mid-tool-loop compacted tails (toolResult/assistant) via
//      COMPACTION_RESUME_PROMPT + includeLast instead of hard-erroring.
//
//   4. Issue #33: compaction must never lose a live parked turn's answer or
//      the handoff digest. An ephemeral pass never
//      resolves a pending park or reenters the live turn, and a post-rotation
//      handoff pass with no continuable turn dispatches the digest instead of
//      settling quietly over a stale escalated ack.
//
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, test } from "vitest";
import { isContextOverflow } from "@earendil-works/pi-ai/utils/overflow";
import { AcpDriver } from "../src/acp/driver.js";
import {
	normalizeContext,
	type Api,
	type AssistantMessage,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import {
	COMPACTION_RESUME_PROMPT,
	FRESH_DIGEST_PREAMBLE,
	HANDOFF_RESUME_PROMPT,
	ToolRoundTrips,
	buildContextDigest,
	createStreamSimple,
	rotateSessionOnCompaction,
	sessionKey,
} from "../src/provider.js";
import { clampOverflowUsage } from "../src/stream-events.js";
import { preemptParkedTurnForCompaction } from "../src/compaction-preempt.js";
import { SessionStore } from "../src/sessions.js";
import type { TurnDriver, DriverTurnRequest } from "../src/driver-types.js";
import type { DriverActivity, TurnHandle, TurnOutcome } from "../src/driver-types.js";

// Isolate loadConfig() from any live agent dir on the test runner's machine
// (matches tests/provider-streaming.test.ts).
const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
const fakeAgentRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-compact-home-"));
process.env.PI_CODING_AGENT_DIR = path.join(fakeAgentRoot, ".pi", "agent");
afterAll(() => {
	if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
	fs.rmSync(fakeAgentRoot, { recursive: true, force: true });
});

const COMP_PREFIX =
	"The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
const COMP_SUFFIX = "\n</summary>";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.8 Flash",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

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

function user(content: string, timestamp = 1000): Message {
	return { role: "user", content, timestamp };
}

function compaction(summary: string, timestamp = 2000): Message {
	return user(COMP_PREFIX + summary + COMP_SUFFIX, timestamp);
}

function assistantMsg(text: string, provider = "antigravity", timestamp = 3000): Message {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "agy-bridge" as never,
		provider: provider as never,
		model: model.id,
		usage: zeroUsage(),
		stopReason: "stop",
		timestamp,
	};
}

function toolResultMsg(toolCallId: string, toolName: string, text: string, timestamp = 4000): Message {
	return {
		role: "toolResult",
		toolCallId,
		toolName,
		content: [{ type: "text", text }],
		isError: false,
		timestamp,
	};
}

interface TurnScript {
	outcome: TurnOutcome;
	activities?: DriverActivity[];
}

function makeFakeDriver(scripts: TurnScript[], requests: DriverTurnRequest[]): TurnDriver & { setActiveHandle(handle: TurnHandle | null): void } {
	let idx = 0;
	let liveHandle: TurnHandle | null = null;
	const driver = {
		get activeHandle() {
			return liveHandle;
		},
		setActiveHandle(handle: TurnHandle | null) {
			liveHandle = handle;
		},
		kickIdle: () => {},
		reentry: () => null,
		snapshot: () => ({ state: "ready", conversationId: undefined, stats: {} }),
		run: async (opts: DriverTurnRequest) => {
			requests.push(opts);
			const script = scripts[Math.min(idx, scripts.length - 1)]!;
			idx += 1;
			const activities = [...(script.activities ?? [])];
			return {
				id: `fake-turn-${idx}`,
				outcome: Promise.resolve(script.outcome),
				next: async () => activities.shift() ?? null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;
		},
	};
	return driver as unknown as TurnDriver & { setActiveHandle(handle: TurnHandle | null): void };
}

function okOutcome(conversationId: string | undefined, response = "ok"): TurnOutcome {
	return {
		status: "OK",
		response,
		finished: true,
		aborted: false,
		conversationId,

	};
}

async function drainTerminal(
	stream: ReturnType<ReturnType<typeof createStreamSimple>>,
): Promise<{ type: "done" | "error"; message: AssistantMessage }> {
	for await (const ev of stream) {
		if (ev.type === "done") return { type: "done", message: ev.message };
		if (ev.type === "error") return { type: "error", message: ev.error };
	}
	throw new Error("stream ended without a terminal event");
}

function withEnv(values: Record<string, string>, fn: () => Promise<void>): Promise<void> {
	const prev: Record<string, string | undefined> = {};
	for (const [k, v] of Object.entries(values)) {
		prev[k] = process.env[k];
		process.env[k] = v;
	}
	return fn().finally(() => {
		for (const [k, v] of Object.entries(prev)) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
}

describe("clampOverflowUsage and pi-ai silent-overflow parity", () => {
	test("proportionally clamps multi-inference billing sums that exceed contextWindow", () => {
		const usage = { input: 400_000, output: 20_000, cacheRead: 3_600_000, totalTokens: 280_000 };
		clampOverflowUsage(usage, 1_000_000);

		assert.equal(usage.input, 26_000);
		assert.equal(usage.cacheRead, 234_000);
		assert.equal(usage.input + usage.cacheRead, 260_000);
		assert.equal(usage.input + usage.cacheRead + usage.output, 280_000);
		assert.equal(usage.totalTokens, 280_000);

		const msg = {
			role: "assistant",
			stopReason: "stop",
			usage: { ...zeroUsage(), ...usage },
		} as AssistantMessage;
		assert.equal(isContextOverflow(msg, 1_000_000), false);
	});

	test("leaves normal turns below contextWindow untouched", () => {
		const usage = { input: 1000, output: 50, cacheRead: 800, totalTokens: 1450 };
		clampOverflowUsage(usage, 1_000_000);
		assert.deepEqual(usage, { input: 1000, output: 50, cacheRead: 800, totalTokens: 1450 });
	});

	test("preserves genuine silent overflow when totalTokens exceeds contextWindow", () => {
		const usage = { input: 300_000, output: 10_000, cacheRead: 900_000, totalTokens: 1_150_000 };
		clampOverflowUsage(usage, 1_000_000);
		assert.deepEqual(usage, { input: 300_000, output: 10_000, cacheRead: 900_000, totalTokens: 1_150_000 });

		const msg = {
			role: "assistant",
			stopReason: "stop",
			usage: { ...zeroUsage(), ...usage },
		} as AssistantMessage;
		assert.equal(isContextOverflow(msg, 1_000_000), true);
	});

	test("handles exact boundary (totalTokens === contextWindow) without rounding overshoot", () => {
		const usage = { input: 333_333, output: 0, cacheRead: 1_666_667, totalTokens: 1_000_000 };
		clampOverflowUsage(usage, 1_000_000);
		assert.equal(usage.input + usage.cacheRead, 1_000_000);

		const msg = {
			role: "assistant",
			stopReason: "stop",
			usage: { ...zeroUsage(), ...usage },
		} as AssistantMessage;
		assert.equal(isContextOverflow(msg, 1_000_000), false);
	});

	test("handles output >= totalTokens without producing negative values", () => {
		const usage = { input: 800_000, output: 50_000, cacheRead: 800_000, totalTokens: 40_000 };
		clampOverflowUsage(usage, 1_000_000);
		assert.equal(usage.input, 20_000);
		assert.equal(usage.cacheRead, 20_000);
		assert.equal(usage.input + usage.cacheRead, 40_000);
	});

	test("provider clamps multi-step usage on finalized stop turns", async () => {
		{
			const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-overflow-"));
			try {
				const requests: DriverTurnRequest[] = [];
				const driver = makeFakeDriver(
					[
						{
							outcome: okOutcome("conv-1"),
							activities: [
								{
									type: "usage",
									usage: {
										input_tokens: 500_000,
										output_tokens: 15_000,
										cache_read_tokens: 4_500_000,
										total_tokens: 215_000,
									},
								},
								{ type: "text", delta: "done" },
							],
						},
					],
					requests,
				);
				const store = new SessionStore(path.join(dir, "sessions.json"));
				const streamSimple = createStreamSimple({
					entries: [{ id: model.id, full: "gemini-3.8-flash" }],
					store,
					driver,
					roundTrips: new ToolRoundTrips(driver),
				});
				const terminal = await drainTerminal(
					streamSimple(
						model,
						normalizeContext({ messages: [user("run tests")] }),
						{ cwd: dir, sessionId: "s-overflow" } as unknown as SimpleStreamOptions,
					),
				);
				assert.equal(terminal.type, "done");
				assert.equal(isContextOverflow(terminal.message, model.contextWindow), false);
				assert.equal(terminal.message.usage.totalTokens, 215_000);
				assert.equal(terminal.message.usage.input + terminal.message.usage.cacheRead, 200_000);
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		}
	});
});

describe("ephemeral turn isolation (disableContinuation)", () => {
	test("a helper refuses Pi tools and shadow approvals without parking or blocking the next turn", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-helper-"));
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
			extraEnv: { ACP_FAKE_SCENARIO: "happy" },
		});
		const rt = new ToolRoundTrips(driver);
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const decisions: boolean[] = [];
		rt.approvalPark = { has: () => true, resolve: (_, decision) => { decisions.push(decision.allow); return true; } };
		let tool: Promise<unknown> | undefined;
		const run = driver.run.bind(driver);
		driver.run = async (request) => {
			const handle = await run(request);
			if (!tool) {
				tool = rt.onToolCall("helper-call", "read", {}, new AbortController().signal);
				void tool.catch(() => {});
				rt.onApproval("helper-approval", { toolCall: { name: "run_command", args: { CommandLine: "echo hi" } } });
			}
			return handle;
		};
		try {
			const stream = createStreamSimple({ entries: [{ id: model.id, full: "gemini-3.8-flash" }], store, driver, roundTrips: rt });
			const context = normalizeContext({ messages: [user("summarize")] });
			const options = { sessionId: "live", cwd: dir };
			const result = await drainTerminal(stream(model, context, { ...options, disableContinuation: true }));
			assert.equal(result.message.stopReason, "stop");
			assert.deepEqual(rt.pendingIds, []);
			assert.deepEqual(rt.deadIds, []);
			assert.deepEqual(decisions, [false]);
			assert.ok(tool);
			await assert.rejects(tool, /helper/);
			assert.equal(store.size, 0);
			assert.equal(driver.activeHandle, null);
			assert.equal((await drainTerminal(stream(model, normalizeContext({ messages: [user("continue")] }), options))).message.stopReason, "stop");
			await store.flush();
			assert.equal(store.size, 1);
		} finally {
			rt.failAll("cleanup");
			await driver.close("shutdown");
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("does not persist throwaway summarization session IDs to SessionStore", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ephemeral-"));
		try {
			const requests: DriverTurnRequest[] = [];
			const driver = makeFakeDriver([{ outcome: okOutcome("conv-throwaway", "summary") }], requests);
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: new ToolRoundTrips(driver),
			});

			const terminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({ systemPrompt: "Summarize conversation.", messages: [user("transcript")] }),
					{ cwd: dir, sessionId: "random-uuidv7", disableContinuation: true } as unknown as SimpleStreamOptions,
				),
			);
			assert.equal(terminal.type, "done");
			assert.equal(requests[0]?.conversationId, null);
			assert.equal(store.size, 0);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("runs fresh without reading, mutating, or deleting a live bound session or arming background watchers", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ephemeral-live-"));
		try {
			const requests: DriverTurnRequest[] = [];
			const backgroundArms: Array<{ conversationId: string; turnStartMs: number }> = [];
			const driver = makeFakeDriver(
				[
					{ outcome: okOutcome("conv-live", "turn 1") },
					{
						outcome: okOutcome("conv-summary", "compacted summary"),
						activities: [
							{
								type: "tool_start",
								name: "run_command",
								args: { CommandLine: "sleep 1", WaitMsBeforeAsync: 500 },
							},
							{ type: "text", delta: "compacted summary" },
						],
					},
					// Ambiguous ephemeral failure must not invalidate the live binding.
					{
						outcome: {
							status: "ERROR",
							response: "",
							finished: true,
							aborted: false,
							conversationId: "conv-drop",
							promptAttempted: true, promptTerminal: false,
						},
					},
					{ outcome: okOutcome("conv-live", "turn 2") },
				],
				requests,
			);
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const rt = new ToolRoundTrips(driver);
			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
				onNativeBackground: (info) => backgroundArms.push(info),
			});
			const baseOpts = { cwd: dir, sessionId: "live-sess" } as unknown as SimpleStreamOptions;
			const key = sessionKey(baseOpts, dir, "acp");

			// Turn 1 binds conv-live.
			await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("hello")] }), baseOpts));
			assert.equal(store.get(key)?.conversationId, "conv-live");
			const originalWatermark = store.get(key)?.lastMessageCount;

			// Ephemeral summarization with the SAME sessionId must start fresh and leave the binding alone.
			const sumTerminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({ systemPrompt: "Summarize", messages: [user("summarize this")] }),
					{ ...baseOpts, disableContinuation: true } as unknown as SimpleStreamOptions,
				),
			);
			assert.equal(sumTerminal.type, "done");
			assert.equal(requests[1]?.conversationId, null);
			assert.equal(store.get(key)?.conversationId, "conv-live");
			assert.equal(store.get(key)?.lastMessageCount, originalWatermark);
			assert.equal(backgroundArms.length, 0);

			// An uncertain helper submission must NOT clear the live binding.
			const dropTerminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({ messages: [user("huge summarization prompt")] }),
					{ ...baseOpts, disableContinuation: true } as unknown as SimpleStreamOptions,
				),
			);
			assert.equal(dropTerminal.type, "error");
			assert.equal(store.get(key)?.conversationId, "conv-live");

			// Next real turn still resumes conv-live cleanly.
			await drainTerminal(
				streamSimple(model, normalizeContext({ messages: [user("hello"), user("follow-up")] }), { ...baseOpts, cacheRetention: "none" }),
			);
			assert.equal(requests[3]?.conversationId, "conv-live");
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("ephemeral turn does not steal a live session's dead park tombstone or stranded escalation", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ephemeral-late-"));
		try {
			const requests: DriverTurnRequest[] = [];
			const activeHandle = {
				id: "parked-turn",
				outcome: new Promise<never>(() => {}),
				next: async () => null,
				pushExternal: () => {},
			};
			const driver = {
				get activeHandle() {
					return activeHandle;
				},
				kickIdle: () => {},
				reentry: () => null,
				snapshot: () => ({ state: "ready", conversationId: "conv-live", stats: {} }),
				run: async (opts: DriverTurnRequest) => {
					requests.push(opts);
					return {
						id: `fake-turn-${requests.length}`,
						outcome: Promise.resolve(okOutcome(opts.conversationId ?? "conv-new", "ok")),
						next: async () => null,
						pushExternal: () => {},
					} satisfies TurnHandle as unknown as TurnHandle;
				},
			} as unknown as TurnDriver;

			const store = new SessionStore(path.join(dir, "sessions.json"));
			const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 1 });
			const opts = { cwd: dir, sessionId: "late-sess" } as unknown as SimpleStreamOptions;
			const key = sessionKey(opts, dir, "acp");
			store.set(key, { conversationId: "conv-live", lastStepIdx: -1, lastMessageCount: 1 });

			// Create a dead park tombstone (aborted/expired park whose tool result hasn't arrived yet).
			const deadSettled = rt
				.onToolCall("dead-call-1", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved",
					() => "rejected",
				);
			rt.failAll("expired");
			await deadSettled;
			assert.deepEqual(rt.deadIds, ["dead-call-1"]);

			// Create a done-but-undelivered escalated call.
			const esc = await rt.onToolCall("esc-call-1", "ask_user_question", {}, new AbortController().signal);
			assert.equal("escalated" in esc && esc.escalated, true);
			rt.stampConversation("conv-live");
			rt.resolve("esc-call-1", "user answered yes", false);

			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
			});

			// Ephemeral summarization turn must NOT claim either the dead tombstone or the stranded escalation.
			const ephTerminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						systemPrompt: "Summarize",
						messages: [toolResultMsg("dead-call-1", "AskClaude", "LATE"), user("summarize")],
					}),
					{ ...opts, disableContinuation: true } as unknown as SimpleStreamOptions,
				),
			);
			assert.equal(ephTerminal.type, "done");
			assert.equal(requests[0]?.conversationId, null);
			assert.equal(requests[0]?.prompt.includes("Late tool delivery"), false);
			assert.deepEqual(rt.deadIds, ["dead-call-1"]);

			// The next real turn claims and delivers both cleanly into conv-live.
			const realTerminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [toolResultMsg("dead-call-1", "AskClaude", "LATE"), user("continue")],
					}),
					opts,
				),
			);
			assert.equal(realTerminal.type, "done");
			assert.equal(requests[1]?.conversationId, "conv-live");
			assert.match(requests[1]?.prompt ?? "", /Late tool delivery/);
			assert.match(requests[1]?.prompt ?? "", /LATE/);
			assert.match(requests[1]?.prompt ?? "", /user answered yes/);
			assert.deepEqual(rt.deadIds, []);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("post-compaction session rotation and handoff", () => {
	test("rotateSessionOnCompaction clears bound key and returns rotated conversation id", () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-rotate-"));
		try {
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const handoff = new Set<string>();
			const key = "sid:s1@acp";

			assert.equal(rotateSessionOnCompaction(store, key, handoff), null);
			assert.equal(handoff.has(key), false);

			store.set(key, { conversationId: "conv-old", lastStepIdx: -1, lastMessageCount: 10 });
			assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
			assert.equal(store.get(key), null);
			assert.equal(handoff.has(key), true);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("rotates to a fresh agy conversation and delivers compaction summary once even with AGY_DIGEST=0", async () => {
		await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-compact-handoff-"));
			try {
				const requests: DriverTurnRequest[] = [];
				const driver = makeFakeDriver(
					[
						{ outcome: okOutcome("conv-old", "before compact") },
						// First post-compaction attempt fails: handoff must survive for the retry.
						{
							outcome: {
								status: "ERROR",
								response: "",
								error: "transient failure",
								finished: true,
								aborted: false,
								conversationId: "conv-failed",
							},
						},
						{ outcome: okOutcome("conv-fresh", "after compact") },
						{ outcome: okOutcome("conv-fresh", "steady state") },
					],
					requests,
				);
				const store = new SessionStore(path.join(dir, "sessions.json"));
				const handoff = new Set<string>();
				const streamSimple = createStreamSimple({
					entries: [{ id: model.id, full: "gemini-3.8-flash" }],
					store,
					driver,

					roundTrips: new ToolRoundTrips(driver),
					pendingCompactionHandoff: handoff,
				});
				const opts = { cwd: dir, sessionId: "compact-sess" } as unknown as SimpleStreamOptions;
				const key = sessionKey(opts, dir, "acp");

				// Turn 1 binds conv-old.
				await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("initial task")] }), opts));
				assert.equal(store.get(key)?.conversationId, "conv-old");

				// Simulate pi session_compact hook.
				assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");

				const compactedCtx: TranscriptContext = normalizeContext({
					messages: [compaction("Key decision: keep SQLite schema v2."), user("continue task")],
				});

				// Failed attempt starts fresh with the summary and preserves handoff for retry.
				const failed = await drainTerminal(streamSimple(model, compactedCtx, opts));
				assert.equal(failed.type, "error");
				assert.equal(requests[1]?.conversationId, null);
				assert.match(requests[1]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
				assert.equal(handoff.has(key), true);

				// Retry succeeds in a fresh conversation, binds conv-fresh, and clears the one-shot handoff.
				const recovered = await drainTerminal(streamSimple(model, compactedCtx, opts));
				assert.equal(recovered.type, "done");
				assert.equal(requests[2]?.conversationId, null);
				assert.match(requests[2]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
				assert.equal(store.get(key)?.conversationId, "conv-fresh");
				await store.flush();
				assert.equal(handoff.has(key), false);

				// Steady-state turn with AGY_DIGEST=0 resumes conv-fresh with no digest.
				await drainTerminal(
					streamSimple(
						model,
						normalizeContext({
							messages: [
								compaction("Key decision: keep SQLite schema v2."),
								user("continue task"),
								assistantMsg("after compact"),
								user("next question"),
							],
						}),
						opts,
					),
				);
				assert.equal(requests[3]?.conversationId, "conv-fresh");
				assert.equal(requests[3]?.contextBlock, undefined);
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		});
	});

	test("buildContextDigest with includeLast: true preserves trailing toolResult after compaction", () => {
		const msgs = [
			compaction("Finished step 1"),
			assistantMsg("Running build check"),
			toolResultMsg("call-9", "bash", "tests passed: 42"),
		];
		const digest = buildContextDigest(msgs, 0, { bound: false, includeLast: true });
		assert.match(digest, /Finished step 1/);
		assert.match(digest, /Running build check/);
		assert.match(digest, /\[tool result: bash\]/);
		assert.match(digest, /tests passed: 42/);
	});

	test("post-compaction mid-tool-loop tail resumes into a fresh conversation instead of hard-erroring", async () => {
		{
			await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
				const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-compact-resume-"));
				try {
					const requests: DriverTurnRequest[] = [];
					const driver = makeFakeDriver(
						[{ outcome: okOutcome("conv-old") }, { outcome: okOutcome("conv-fresh") }],
						requests,
					);
					const store = new SessionStore(path.join(dir, "sessions.json"));
					const handoff = new Set<string>();
					const streamSimple = createStreamSimple({
						entries: [{ id: model.id, full: "gemini-3.8-flash" }],
						store,
						driver,

						roundTrips: new ToolRoundTrips(driver),
						pendingCompactionHandoff: handoff,
					});
					const opts = { cwd: dir, sessionId: `mid-loop-acp` } as unknown as SimpleStreamOptions;
					const key = sessionKey(opts, dir, "acp");

					await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("start")] }), opts));
					rotateSessionOnCompaction(store, key, handoff);

					const terminal = await drainTerminal(
						streamSimple(
							model,
							normalizeContext({
								messages: [
									compaction("Compacted progress up to tool call."),
									assistantMsg("Inspecting test output"),
									toolResultMsg("call-42", "bash", "3 failures in parser.test.ts"),
								],
							}),
							opts,
						),
					);
					assert.equal(terminal.type, "done");
					assert.equal(requests[1]?.conversationId, null);
					assert.equal(store.get(key)?.conversationId, "conv-fresh");
					await store.flush();
					assert.equal(handoff.has(key), false);

					assert.equal(requests[1]?.prompt, COMPACTION_RESUME_PROMPT);
					assert.match(requests[1]?.contextBlock?.text ?? "", /Compacted progress up to tool call/);
					assert.match(requests[1]?.contextBlock?.text ?? "", /3 failures in parser\.test\.ts/);
				} finally {
					fs.rmSync(dir, { recursive: true, force: true });
				}
			});
		}
	});

	test("unbound toolResult tail WITHOUT compaction seeds a fresh conversation with the handoff prompt", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-unbound-tail-"));
		try {
			const requests: DriverTurnRequest[] = [];
			const driver = makeFakeDriver([{ outcome: okOutcome("conv-unused") }], requests);
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: new ToolRoundTrips(driver),
			});
			const terminal = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("do task"), assistantMsg("calling"), toolResultMsg("call-1", "bash", "ok")],
					}),
					{ cwd: dir, sessionId: "never-bound" } as unknown as SimpleStreamOptions,
				),
			);
			assert.equal(terminal.type, "done");
			assert.equal(requests.length, 1);
			assert.equal(requests[0]?.conversationId, null);
			// No compaction summary: the takeover prompt, not the compaction one.
			assert.equal(requests[0]?.prompt, HANDOFF_RESUME_PROMPT);
			const block = requests[0]?.contextBlock?.text ?? "";
			assert.ok(block.startsWith(FRESH_DIGEST_PREAMBLE));
			assert.match(block, /do task/);
			assert.match(block, /\[tool result: bash\]\nok/);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("rotation landing mid-park survives the continuation's completion (no rebind, latch kept)", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-rotate-midpark-"));
		try {
			const requests: DriverTurnRequest[] = [];
			// The parked agy turn lives in the OLD conversation and is still
			// running: a live activeHandle parks the bridge call, and a live
			// reentry handle whose outcome still reports that id is the mid-park
			// continuation shape.
			const parkedHandle = {
				id: "original-turn",
				outcome: new Promise<never>(() => {}),
				next: async () => null,
				pushExternal: () => {},
			};
			const reentryHandle = {
				id: "parked-turn",
				outcome: Promise.resolve(okOutcome("conv-old", "parked work finished")),
				next: async () => null,
				pushExternal: () => {},
			};
			const driver = {
				get activeHandle() {
					return parkedHandle;
				},
				kickIdle: () => {},
				reentry: () => reentryHandle,
				snapshot: () => ({ state: "ready", conversationId: "conv-old", stats: {} }),
				run: async (opts: DriverTurnRequest) => {
					// First run binds conv-old; later fresh runs land conv-fresh.
					const conv = requests.length === 0 ? "conv-old" : "conv-fresh";
					requests.push(opts);
					return {
						id: `fake-turn-${requests.length}`,
						outcome: Promise.resolve(okOutcome(conv, "ok")),
						next: async () => null,
						pushExternal: () => {},
					} satisfies TurnHandle as unknown as TurnHandle;
				},
			} as unknown as TurnDriver;
			const store = new SessionStore(path.join(dir, "sessions.json"));
			// Non-escalated parks at compaction are closed by the preempt handler
			// (issue #33); the reachable rotation-mid-park shape is the SPARED
			// escalated call, whose turn stays alive and re-enters after rotation.
			const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 1 });
			const handoff = new Set<string>();
			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
				pendingCompactionHandoff: handoff,
			});
			const opts = { cwd: dir, sessionId: "midpark-sess" } as unknown as SimpleStreamOptions;
			const key = sessionKey(opts, dir, "acp");

			await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("initial task")] }), opts));
			assert.equal(store.get(key)?.conversationId, "conv-old");

			// session_compact fires while the bridge call below is still parked.
			assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
			const parkedPromise = rt
				.onToolCall("parked-call-1", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved",
					() => "rejected",
				);

			// The continuation pass completes the parked turn in conv-old; it must
			// not rebind the rotated-away conversation nor consume the handoff.
			const continuation = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("initial task"), toolResultMsg("parked-call-1", "AskClaude", "late answer")],
					}),
					opts,
				),
			);
			assert.equal(await parkedPromise, "resolved");
			assert.equal(continuation.type, "done");
			assert.equal(store.get(key), null);
			assert.equal(handoff.has(key), true);

			// The surviving handoff still delivers: the next tail turn seeds a
			// fresh conversation with the compaction summary and consumes the latch.
			await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [
							compaction("Key decision: keep SQLite schema v2."),
							toolResultMsg("parked-call-1", "AskClaude", "late answer"),
						],
					}),
					opts,
				),
			);
			assert.equal(requests[1]?.conversationId, null);
			assert.match(requests[1]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
			assert.equal(store.get(key)?.conversationId, "conv-fresh");
			await store.flush();
			assert.equal(handoff.has(key), false);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});

	test("rotation survives a strand redelivery into the old conversation (no rebind, latch kept)", async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-rotate-strand-"));
		try {
			const requests: DriverTurnRequest[] = [];
			let endOriginal!: (o: TurnOutcome) => void;
			const parkedHandle = {
				id: "original-turn",
				outcome: new Promise<TurnOutcome>((r) => (endOriginal = r)),
				next: async () => null,
				pushExternal: () => {},
			};
			// Strand redelivery targets the OLD conversation (stampConversation);
			// the follow-up pass lands a fresh one.
			const convByRequest = ["conv-old", "conv-old", "conv-fresh"];
			const driver = {
				get activeHandle() {
					return parkedHandle;
				},
				kickIdle: () => {},
				reentry: () => null,
				snapshot: () => ({ state: "ready", conversationId: "conv-old", stats: {} }),
				run: async (opts: DriverTurnRequest) => {
					const conv = convByRequest[Math.min(requests.length, convByRequest.length - 1)];
					requests.push(opts);
					return {
						id: `fake-turn-${requests.length}`,
						outcome: Promise.resolve(okOutcome(conv, "ok")),
						next: async () => null,
						pushExternal: () => {},
					} satisfies TurnHandle as unknown as TurnHandle;
				},
			} as unknown as TurnDriver;
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 1 });
			const handoff = new Set<string>();
			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
				pendingCompactionHandoff: handoff,
			});
			const opts = { cwd: dir, sessionId: "strand-sess" } as unknown as SimpleStreamOptions;
			const key = sessionKey(opts, dir, "acp");

			await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("initial task")] }), opts));
			assert.equal(store.get(key)?.conversationId, "conv-old");

			// A bridge call escalated, the model ended its turn without polling,
			// and the answer landed as a strand stamped with the old conversation.
			const esc = await rt.onToolCall("strand-call-1", "ask_user_question", {}, new AbortController().signal);
			assert.equal("escalated" in esc && esc.escalated, true);
			// The turn ended cleanly (review R6: only such an owner redelivers on its own).
			endOriginal(okOutcome("conv-old", "ok"));
			rt.stampConversation("conv-old");
			rt.resolve("strand-call-1", "user answered yes", false);

			// session_compact fires before the next user prompt.
			assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");

			// A non-user continuation/toolResult pass sweeps the strand and re-delivers
			// it into the OLD conversation; it must not rebind it nor consume the handoff.
			await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [
							{
								role: "toolResult",
								toolCallId: "strand-call-1",
								toolName: "ask_user_question",
								content: [{ type: "text", text: "user answered yes" }],
								isError: false,
								timestamp: Date.now(),
							} as unknown as Message,
						],
					}),
					opts,
				),
			);
			assert.equal(requests[1]?.conversationId, "conv-old");
			assert.match(requests[1]?.prompt ?? "", /user answered yes/);
			assert.equal(store.get(key), null);
			assert.equal(handoff.has(key), true);

			// Strand consumed: the next prompt opens the fresh conversation,
			// binds it, and consumes the one-shot handoff.
			await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("and one more")] }), opts));
			assert.equal(requests[2]?.conversationId, null);
			assert.equal(store.get(key)?.conversationId, "conv-fresh");
			await store.flush();
			assert.equal(handoff.has(key), false);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("issue #33: compaction vs parked turns", () => {
	{
		test(`[acp] ephemeral pass never resolves a pending park or reenters the live turn`, async () => {
			const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-ephemeral-acp-`));
			try {
				const requests: DriverTurnRequest[] = [];
				const parkedHandle = {
					id: "parked-turn",
					outcome: Promise.resolve(okOutcome("conv-old", "hijacked summary")),
					next: async () => null,
					pushExternal: () => {},
				};
				const driver = {
					get activeHandle() {
						return parkedHandle;
					},
					kickIdle: () => {},
					reentry: () => parkedHandle,
					snapshot: () => ({ state: "ready", conversationId: "conv-old", stats: {} }),
					run: async (opts: DriverTurnRequest) => {
						requests.push(opts);
						return {
							id: `fake-turn-${requests.length}`,
							outcome: Promise.resolve(okOutcome(undefined, "fresh summary")),
							next: async () => null,
							pushExternal: () => {},
						} satisfies TurnHandle as unknown as TurnHandle;
					},
				} as unknown as TurnDriver;
				const rt = new ToolRoundTrips(driver);
				const streamSimple = createStreamSimple({
					entries: [{ id: model.id, full: "gemini-3.8-flash" }],
					store: new SessionStore(path.join(dir, "sessions.json")),
					driver,
					roundTrips: rt,
				});
				const opts = { cwd: dir, sessionId: "park-sess" } as unknown as SimpleStreamOptions;

				// A bridge call is parked against the live turn; pi's toolResult for
				// it rides in the summarizer's context (cache-warming-shaped caller).
				const parked = rt
					.onToolCall("park-1", "AskClaude", {}, new AbortController().signal)
					.then(
						() => "resolved" as const,
						() => "rejected" as const,
					);
				const raced = (): Promise<"resolved" | "rejected" | "pending"> =>
					Promise.race([parked, delay(50).then(() => "pending" as const)]);

				const terminal = await drainTerminal(
					streamSimple(
						model,
						normalizeContext({
							messages: [user("task"), toolResultMsg("park-1", "AskClaude", "tool result")],
						}),
						{ ...opts, disableContinuation: true } as unknown as SimpleStreamOptions,
					),
				);
				// The gated pass falls through to the unbound-toolResult-tail rule:
				// a throwaway caller errors visibly instead of consuming the live
				// turn, and the park stays pending for the real continuation.
				assert.equal(terminal.type, "error");
				assert.equal(await raced(), "pending");
				assert.equal(requests.length, 0);
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		});

		test(`[acp] handoff pass with no continuable turn dispatches the digest instead of settling quietly`, async () => {
			const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-handoff-acp-`));
			try {
				const requests: DriverTurnRequest[] = [];
				let handle: TurnHandle | null = null;
				const driver = {
					get activeHandle() {
						return handle;
					},
					kickIdle: () => {},
					reentry: () => null,
					snapshot: () => ({ state: "ready", conversationId: undefined, stats: {} }),
					run: async (opts: DriverTurnRequest) => {
						requests.push(opts);
						return {
							id: `fake-turn-${requests.length}`,
							outcome: Promise.resolve(okOutcome(requests.length === 1 ? "conv-old" : "conv-fresh", "digest turn")),
							next: async () => null,
							pushExternal: () => {},
						} satisfies TurnHandle as unknown as TurnHandle;
					},
				} as unknown as TurnDriver;
				const store = new SessionStore(path.join(dir, "sessions.json"));
				const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 1 });
				const handoff = new Set<string>();
				const streamSimple = createStreamSimple({
					entries: [{ id: model.id, full: "gemini-3.8-flash" }],
					store,
					driver,
					roundTrips: rt,
					pendingCompactionHandoff: handoff,
				});
				const opts = { cwd: dir, sessionId: "handoff-sess" } as unknown as SimpleStreamOptions;
				const key = sessionKey(opts, dir, "acp");

				await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("hello")] }), opts));
				assert.equal(store.get(key)?.conversationId, "conv-old");
				assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");

				// Escalation in flight when compaction lands: the bridge call was
				// answered with a poll handle, so its ack toolResult is in the
				// transcript while the park is still pending. The turn dies before
				// the post-rotation pass (the preempt shape).
				handle = {
					id: "old-turn",
					outcome: new Promise<never>(() => {}),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
				const ack = rt.onToolCall("esc-1", "run_command", {}, new AbortController().signal);
				const settled = (await ack) as { escalated?: boolean };
				assert.equal(settled.escalated, true);
				handle = null;

				const terminal = await drainTerminal(
					streamSimple(
						model,
						normalizeContext({
							messages: [user("hello"), toolResultMsg("esc-1", "run_command", "escalated ack")],
						}),
						opts,
					),
				);
				assert.equal(terminal.type, "done");
				assert.equal(messageText(terminal.message), "digest turn");
				assert.equal(requests.length, 2);
				assert.equal(requests[1]?.conversationId, null);
				await store.flush();
				assert.equal(handoff.has(key), false);
				assert.equal(requests[1]?.prompt, COMPACTION_RESUME_PROMPT);
			} finally {
				fs.rmSync(dir, { recursive: true, force: true });
			}
		});
	}
});

// The preempt (#33) tombstones the parked call and session_compact rotates
// the binding. The next pass then sees the tombstone's toolResult in the
// kept tail: its late delivery must reach the FRESH conversation together
// with the compaction digest, not as a context-free late prompt, and the
// handoff latch must be consumed by a pass that actually shipped it.
test(`late tombstone delivery into a fresh conversation ships the digest and binds`, async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-late-fresh-acp-`));
	try {
		const requests: DriverTurnRequest[] = [];
		const driver = makeFakeDriver([{ outcome: okOutcome("conv-fresh", "late turn") }], requests);
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const rt = new ToolRoundTrips(driver);
		driver.onTurnEnd = (outcome) => rt.failAll(`turn end (${outcome.status})`);
		const handoff = new Set<string>();
		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver,
			roundTrips: rt,
			pendingCompactionHandoff: handoff,
		});
		const opts = { cwd: dir, sessionId: "late-fresh-sess" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		// The real #33 preempt: its close settles the parked turn ERROR and
		// the turn-end hook tombstones the park; then the rotation deletes the
		// binding. The failed owner is the bridge's own close, so the result
		// still late-delivers (review R6).
		let settleParked!: (o: TurnOutcome) => void;
		const parkedHandle = {
			id: "parked-turn",
			outcome: new Promise<TurnOutcome>((r) => (settleParked = r)),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		driver.setActiveHandle(parkedHandle);
		Object.assign(driver, {
			close: async (reason: string, cause?: string) => {
				driver.setActiveHandle(null);
				const out = { status: "ERROR", response: "", error: `driver ${reason} mid-turn (${cause})`, finished: true, aborted: false } as TurnOutcome;
				settleParked(out);
				driver.onTurnEnd?.(out);
			},
		});
		const parkedPromise = rt
			.onToolCall("park-1", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		assert.equal(await preemptParkedTurnForCompaction(driver, rt, { closeTimeoutMs: 200 }), true);
		assert.equal(await parkedPromise, "rejected");
		assert.equal(rotateSessionOnCompaction(store, key, handoff), null);
		assert.deepEqual(rt.deadIds, ["park-1"]);

		await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [compaction("Key decision: keep SQLite schema v2."), toolResultMsg("park-1", "AskClaude", "the parked result")],
				}),
				opts,
			),
		);
		assert.equal(requests.length, 1);
		const prompt = requests[0]?.prompt ?? "";
		assert.ok(prompt.includes("the parked result"), "late tombstone result must ride the prompt");
		assert.match(requests[0]?.contextBlock?.text ?? "", /keep SQLite schema v2/, "digest must ship to the fresh conversation");
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
		await store.flush();
		assert.equal(handoff.has(key), false, "latch consumed by the pass that shipped the digest");
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

// Real-world #33 preempt on a BOUND conversation: the parked call is stamped
// with conv-old and the store's fence before failAll tombstones it and
// rotateSessionOnCompaction clears the binding. The post-compaction handoff
// must deliver the tombstone + compaction digest into a FRESH conversation
// (not fail closed as foreign and not route back into conv-old), while a
// cross-clear tombstone remains rejected.
test(`bound-session preempt tombstone hands off into fresh conversation with digest`, async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-bound-preempt-acp-`));
	try {
		const requests: DriverTurnRequest[] = [];
		let liveHandle: TurnHandle | null = null;
		let snapshotConv: string | undefined;
		const scripts = [okOutcome("conv-old", "bound turn"), okOutcome("conv-fresh", "handoff turn")];
		let idx = 0;
		const driver = {
			get activeHandle() {
				return liveHandle;
			},
			kickIdle: () => {},
			reentry: () => null,
			snapshot: () => ({ state: "ready", conversationId: snapshotConv, stats: {} }),
			run: async (opts: DriverTurnRequest) => {
				requests.push(opts);
				const outcome = scripts[Math.min(idx, scripts.length - 1)]!;
				idx += 1;
				return {
					id: `fake-turn-${idx}`,
					outcome: Promise.resolve(outcome),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
			},
		} as unknown as TurnDriver;
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const rt = new ToolRoundTrips(driver, undefined, { getFence: () => store.currentFence() });
		const handoff = new Set<string>();
		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver,
			roundTrips: rt,
			pendingCompactionHandoff: handoff,
		});
		const opts = { cwd: dir, sessionId: "bound-preempt-sess" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("start")] }), opts));
		await store.flush();
		assert.equal(store.get(key)?.conversationId, "conv-old");

		const parkedHandle = {
			id: "parked-turn",
			outcome: new Promise<never>(() => {}),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		const preRotateFence = store.currentFence();
		liveHandle = parkedHandle;
		snapshotConv = "conv-old";
		const parkedPromise = rt
			.onToolCall("park-bound", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
		rt.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await parkedPromise, "rejected");
		const deadBound = rt.peekDeadEntry("park-bound");
		assert.equal(deadBound?.conversationId, "conv-old", "preempted tombstone must carry conv-old stamp");
		assert.deepEqual(deadBound?.fence, preRotateFence, "preempted tombstone must carry store fence");
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
		await store.flush();

		const terminal = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: keep SQLite schema v2."),
						toolResultMsg("park-bound", "AskClaude", "the bound parked result"),
					],
				}),
				opts,
			),
		);
		assert.equal(terminal.type, "done");
		assert.equal(requests.length, 2);
		assert.equal(requests[1]?.conversationId, null, "must start a fresh conversation, not resume conv-old");
		const prompt = requests[1]?.prompt ?? "";
		assert.ok(prompt.includes("the bound parked result"), "preempted tombstone must ship with fresh handoff");
		assert.match(requests[1]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
		await store.flush();
		assert.equal(handoff.has(key), false);

		// Cross-clear tombstone must still fail closed even during a compaction handoff.
		const preClearFence = store.currentFence();
		liveHandle = parkedHandle;
		snapshotConv = "conv-fresh";
		const clearedPark = rt
			.onToolCall("park-cleared", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
		rt.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await clearedPark, "rejected");
		const deadCleared = rt.peekDeadEntry("park-cleared");
		assert.equal(deadCleared?.conversationId, "conv-fresh");
		assert.deepEqual(deadCleared?.fence, preClearFence);
		await store.clearNow();
		store.set(key, { conversationId: "conv-fresh", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-fresh");
		await store.flush();

		const blocked = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: after clear."),
						toolResultMsg("park-cleared", "AskClaude", "SECRET_PRE_CLEAR"),
					],
				}),
				opts,
			),
		);
		assert.equal(blocked.type, "error");
		assert.match(blocked.message.errorMessage ?? "", /different session store or conversation/);
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

// R1 regressions for bound-session preempt tombstones:
// 1. A settled sibling escalation from the same pre-compaction backend turn
//    must be deferred rather than redirecting the fresh handoff back to conv-old.
// 2. If driver.run() throws before startup, the preempted tombstone is restored
//    so a retry still delivers it (and rechecks its fence after /agy clear).
// 3. A same-conversation redelivery park (conversationId === redeliveryConversation
//    === conv-old) hands off fresh, while a foreign redelivery park stays rejected.
test(`preempted tombstone keeps fresh handoff with sibling escalation and restores on startup failure`, async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-r1-regressions-acp-`));
	try {
		const requests: DriverTurnRequest[] = [];
		let liveHandle: TurnHandle | null = null;
		let snapshotConv: string | undefined;
		let failNextStart = false;
		const scripts = [
			okOutcome("conv-old", "bound turn"),
			okOutcome("conv-fresh", "handoff turn"),
			okOutcome("conv-after-retry", "retry handoff turn"),
		];
		let idx = 0;
		const driver = {
			get activeHandle() {
				return liveHandle;
			},
			kickIdle: () => {},
			reentry: () => null,
			snapshot: () => ({ state: "ready", conversationId: snapshotConv, stats: {} }),
			run: async (opts: DriverTurnRequest) => {
				if (failNextStart) {
					failNextStart = false;
					throw new Error("simulated startup failure");
				}
				requests.push(opts);
				const outcome = scripts[Math.min(idx, scripts.length - 1)]!;
				idx += 1;
				return {
					id: `fake-turn-${idx}`,
					outcome: Promise.resolve(outcome),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
			},
		} as unknown as TurnDriver;
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const rt = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: (name) => (name === "slow_cmd" ? 1 : 60_000),
			getFence: () => store.currentFence(),
		});
		const handoff = new Set<string>();
		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver,
			roundTrips: rt,
			pendingCompactionHandoff: handoff,
		});
		const opts = { cwd: dir, sessionId: "r1-reg-sess" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("bind")] }), opts));
		await store.flush();
		assert.equal(store.get(key)?.conversationId, "conv-old");

		// 1) Sibling escalation + preempted park share the same pre-compaction backend turn.
		const sharedOutcome = new Promise<TurnOutcome>(() => {});
		const sharedHandle = {
			id: "shared-turn",
			outcome: sharedOutcome,
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		liveHandle = sharedHandle;
		snapshotConv = "conv-old";
		const escAck = (await rt.onToolCall("esc-sib", "slow_cmd", {}, new AbortController().signal)) as { escalated?: boolean };
		assert.equal(escAck.escalated, true);
		rt.stampConversation("conv-old", store.currentFence());
		rt.resolve("esc-sib", "sibling escalation output", false, []);
		assert.equal(rt.poll("esc-sib")?.state, "done");

		const parkedP = rt
			.onToolCall("park-sib", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
		rt.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await parkedP, "rejected");
		assert.equal(rt.peekDeadEntry("park-sib")?.conversationId, "conv-old");
		assert.equal(rt.peekDeadEntry("park-sib")?.ownerOutcome, sharedOutcome);
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
		await store.flush();

		// 2) Inject startup failure first: tombstone must be restored for retry.
		failNextStart = true;
		const failedStart = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: keep SQLite schema v2."),
						toolResultMsg("park-sib", "AskClaude", "preempted result"),
						user("continue after compaction"),
					],
				}),
				opts,
			),
		);
		assert.equal(failedStart.type, "error");
		assert.equal(rt.peekDeadEntry("park-sib")?.conversationId, "conv-old", "tombstone must be restored when driver.run fails");
		assert.equal(handoff.has(key), true, "handoff must remain armed after startup failure");

		// Retry succeeds: fresh destination carries summary + preempted result + user prompt, deferring conv-old sibling.
		const retryDone = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: keep SQLite schema v2."),
						toolResultMsg("park-sib", "AskClaude", "preempted result"),
						user("continue after compaction"),
					],
				}),
				opts,
			),
		);
		assert.equal(retryDone.type, "done");
		assert.equal(requests.length, 2);
		assert.equal(requests[1]?.conversationId, null, "sibling escalation must not redirect fresh handoff to conv-old");
		const prompt = requests[1]?.prompt ?? "";
		assert.ok(prompt.includes("preempted result"), "retried handoff must include restored preempted tombstone");
		assert.ok(prompt.includes("continue after compaction"), "retried handoff must keep trailing user prompt");
		assert.ok(!prompt.includes("sibling escalation output"), "conv-old sibling escalation must stay deferred");
		assert.match(requests[1]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
		await store.flush();
		assert.equal(handoff.has(key), false);

		// Fence re-check after startup failure + /agy clear: restored tombstone is rejected on retry.
		// (Mark the earlier deferred sibling escalation delivered so this sub-case isolates park-retry-clear.)
		rt.markDelivered("esc-sib");
		liveHandle = sharedHandle;
		snapshotConv = "conv-fresh";
		const clearedPark = rt
			.onToolCall("park-retry-clear", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
		rt.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await clearedPark, "rejected");
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-fresh");
		await store.flush();

		failNextStart = true;
		const failedBeforeClear = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: before clear."),
						toolResultMsg("park-retry-clear", "AskClaude", "SECRET_RETRY_PRE_CLEAR"),
					],
				}),
				opts,
			),
		);
		assert.equal(failedBeforeClear.type, "error");
		assert.equal(rt.peekDeadEntry("park-retry-clear")?.conversationId, "conv-fresh");

		await store.clearNow();
		store.set(key, { conversationId: "conv-fresh", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-fresh");
		await store.flush();

		const blockedAfterClear = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: after clear."),
						toolResultMsg("park-retry-clear", "AskClaude", "SECRET_RETRY_PRE_CLEAR"),
					],
				}),
				opts,
			),
		);
		assert.equal(blockedAfterClear.type, "error");
		assert.match(blockedAfterClear.message.errorMessage ?? "", /different session store or conversation/);
		assert.equal(rt.peekDeadEntry("park-retry-clear")?.conversationId, "conv-fresh", "rejected tombstone must remain unconsumed");
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

test(`same-conversation redelivery park preempted hands off fresh while foreign redelivery stays rejected`, async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-redeliv-preempt-acp-`));
	try {
		const requests: DriverTurnRequest[] = [];
		let liveHandle: TurnHandle | null = null;
		let snapshotConv: string | undefined;
		let parkOnRedelivery: ((handle: TurnHandle) => void) | null = null;
		const driver = {
			get activeHandle() {
				return liveHandle;
			},
			kickIdle: () => {},
			reentry: () => null,
			snapshot: () => ({ state: "ready", conversationId: snapshotConv, stats: {} }),
			run: async (opts: DriverTurnRequest) => {
				requests.push(opts);
				if (parkOnRedelivery) {
					const hook = parkOnRedelivery;
					parkOnRedelivery = null;
					const q: Array<unknown> = [];
					let wake: (() => void) | null = null;
					let resolveOutcome!: (o: TurnOutcome) => void;
					const outcome = new Promise<TurnOutcome>((r) => (resolveOutcome = r));
					const handle = {
						id: `redeliv-turn-${requests.length}`,
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift()!;
							return await new Promise<unknown>((r) => {
								wake = () => r(q.shift() ?? null);
							});
						},
						pushExternal: (a: unknown) => {
							q.push(a);
							const fn = wake;
							wake = null;
							fn?.();
						},
						finish: (o: TurnOutcome) => {
							q.push(null);
							const fn = wake;
							wake = null;
							fn?.();
							resolveOutcome(o);
						},
					};
					liveHandle = handle as unknown as TurnHandle;
					snapshotConv = opts.conversationId ?? undefined;
					setTimeout(() => hook(handle as unknown as TurnHandle), 0);
					return handle as unknown as TurnHandle;
				}
				const conv = requests.length === 1 ? "conv-old" : "conv-fresh";
				return {
					id: `fake-turn-${requests.length}`,
					outcome: Promise.resolve(okOutcome(conv, "done")),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
			},
		} as unknown as TurnDriver;
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const rt = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: (name) => (name === "slow_cmd" ? 1 : 60_000),
			getFence: () => store.currentFence(),
		});
		const handoff = new Set<string>();
		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver,
			roundTrips: rt,
			pendingCompactionHandoff: handoff,
		});
		const opts = { cwd: dir, sessionId: "redeliv-preempt-sess" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("bind")] }), opts));
		await store.flush();
		assert.equal(store.get(key)?.conversationId, "conv-old");

		// Seed a settled escalation for conv-old (its turn ended cleanly, review
		// R6), then run a redelivery into conv-old that parks & is preempted.
		liveHandle = {
			id: "seed-turn",
			outcome: Promise.resolve(okOutcome("conv-old", "ok")),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		snapshotConv = "conv-old";
		await rt.onToolCall("esc-old", "slow_cmd", {}, new AbortController().signal);
		rt.stampConversation("conv-old", store.currentFence());
		rt.resolve("esc-old", "done in conv-old", false, []);
		liveHandle = null;
		snapshotConv = undefined;

		let parkedPromise!: Promise<"resolved" | "rejected">;
		parkOnRedelivery = (h) => {
			parkedPromise = rt
				.onToolCall("park-same-redeliv", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved" as const,
					() => "rejected" as const,
				);
			// Yield so provider parks cleanly, then simulate #33 preempt (failAll + turn end).
			setTimeout(() => {
				rt.noteBridgeClose(h.outcome); // the #33 preempt marks the turn it closes
				rt.failAll("turn end (ERROR)");
				liveHandle = null;
				snapshotConv = undefined;
				(h as unknown as { finish: (o: TurnOutcome) => void }).finish({
					status: "ERROR",
					response: "",
					error: "compaction",
					finished: true,
					aborted: false,
					conversationId: "conv-old",
				});
			}, 5);
		};
		await drainTerminal(
			streamSimple(
				model,
				normalizeContext({ messages: [user("bind"), toolResultMsg("esc-old", "slow_cmd", "done in conv-old")] }),
				opts,
			),
		);
		assert.equal(await parkedPromise, "rejected");
		const deadSame = rt.peekDeadEntry("park-same-redeliv");
		assert.equal(deadSame?.conversationId, "conv-old");
		assert.equal(deadSame?.redeliveryConversation, "conv-old");

		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
		await store.flush();

		const handedOff = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: keep SQLite schema v2."),
						toolResultMsg("park-same-redeliv", "AskClaude", "same-conv redelivery parked result"),
					],
				}),
				opts,
			),
		);
		assert.equal(handedOff.type, "done");
		assert.equal(requests[2]?.conversationId, null, "same-conv redelivery tombstone must hand off fresh, not to conv-old");
		const prompt = requests[2]?.prompt ?? "";
		assert.ok(prompt.includes("same-conv redelivery parked result"));
		assert.match(requests[2]?.contextBlock?.text ?? "", /keep SQLite schema v2/);
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
		await store.flush();
		assert.equal(handoff.has(key), false);

		// Foreign redelivery (redeliveryConversation === "conv-other" !== rotatedFromConv) must stay rejected.
		liveHandle = {
			id: "seed-foreign",
			outcome: Promise.resolve(okOutcome("conv-other", "ok")),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		snapshotConv = "conv-other";
		await rt.onToolCall("esc-foreign", "slow_cmd", {}, new AbortController().signal);
		rt.stampConversation("conv-other", store.currentFence());
		rt.resolve("esc-foreign", "done in conv-other", false, []);
		liveHandle = null;
		snapshotConv = undefined;

		let foreignParkP!: Promise<"resolved" | "rejected">;
		parkOnRedelivery = (h) => {
			foreignParkP = rt
				.onToolCall("park-foreign-redeliv", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved" as const,
					() => "rejected" as const,
				);
			setTimeout(() => {
				rt.noteBridgeClose(h.outcome); // the #33 preempt marks the turn it closes
				rt.failAll("turn end (ERROR)");
				liveHandle = null;
				snapshotConv = undefined;
				(h as unknown as { finish: (o: TurnOutcome) => void }).finish({
					status: "ERROR",
					response: "",
					error: "compaction",
					finished: true,
					aborted: false,
					conversationId: "conv-other",
				});
			}, 5);
		};
		await drainTerminal(
			streamSimple(
				model,
				normalizeContext({ messages: [toolResultMsg("esc-foreign", "slow_cmd", "done in conv-other")] }),
				opts,
			),
		);
		assert.equal(await foreignParkP, "rejected");
		const deadForeign = rt.peekDeadEntry("park-foreign-redeliv");
		assert.equal(deadForeign?.redeliveryConversation, "conv-other");

		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-fresh");
		await store.flush();

		const blockedForeign = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: foreign must not leak."),
						toolResultMsg("park-foreign-redeliv", "AskClaude", "SECRET_FOREIGN_REDELIV"),
					],
				}),
				opts,
			),
		);
		assert.equal(blockedForeign.type, "error");
		assert.match(blockedForeign.message.errorMessage ?? "", /different session store or conversation/);
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

// A stale escalated ack in the kept tail makes a post-rotation pass look
// like a continuation. The orphaned escalation must be redelivered into
// the fresh conversation (or a new one), never into the rotated-away id:
// settling there would destroy the fresh binding.
test(`orphaned escalation redelivers into the fresh binding, not the rotated-away id`, async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-33-orphan-acp-`));
	try {
		const requests: DriverTurnRequest[] = [];
		// Request 0 binds conv-old; later dispatches land conv-fresh.
		const convByRequest = ["conv-old", "conv-fresh"];
		let orphanHandle: TurnHandle | null = null;
		const driver = {
			get activeHandle() {
				return orphanHandle;
			},
			kickIdle: () => {},
			reentry: () => null,
			snapshot: () => ({ state: "ready", conversationId: undefined, stats: {} }),
			run: async (opts: DriverTurnRequest) => {
				requests.push(opts);
				const idx = Math.min(requests.length - 1, convByRequest.length - 1);
				return {
					id: `fake-turn-${idx}`,
					outcome: Promise.resolve(okOutcome(convByRequest[idx]!, "orphan turn")),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
			},
		} as unknown as TurnDriver;
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 1 });
		const handoff = new Set<string>();
		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver,
			roundTrips: rt,
			pendingCompactionHandoff: handoff,
		});
		const opts = { cwd: dir, sessionId: "orphan-sess" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		await drainTerminal(streamSimple(model, normalizeContext({ messages: [user("bind")] }), opts));
		assert.equal(store.get(key)?.conversationId, "conv-old");

		// Escalation stamped with the old conversation, then compaction
		// rotation: the ack toolResult stays in the kept tail while the
		// escalation stays pending (spared).
		orphanHandle = {
			id: "old-turn",
			outcome: new Promise<never>(() => {}),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		const ack = rt.onToolCall("esc-1", "run_command", {}, new AbortController().signal);
		await ack;
		rt.stampConversation("conv-old");
		orphanHandle = null;
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");

		// Gated handoff pass: the stale ack must not steer this into the old
		// conversation; the digest dispatches fresh and the orphan is claimed
		// for the fresh conversation.
		await drainTerminal(
			streamSimple(
				model,
				normalizeContext({ messages: [compaction("Key decision: keep SQLite schema v2."), toolResultMsg("esc-1", "run_command", "escalated ack")] }),
				opts,
			),
		);
		assert.equal(requests.length, 2, "digest dispatch, no quiet settle (request 0 = the bind pass)");
		assert.equal(requests[1]?.conversationId, null, "must not redeliver into the rotated-away conversation");
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
		await store.flush();
		assert.equal(handoff.has(key), false);

		// A later user prompt over the stale ack must dispatch into the fresh
		// binding and leave it intact, without letting the pre-compaction
		// foreign escalation hijack the user prompt into conv-old.
		const terminal = await drainTerminal(
			streamSimple(
				model,
				normalizeContext({ messages: [compaction("Key decision: keep SQLite schema v2."), toolResultMsg("esc-1", "run_command", "escalated ack"), user("now do the next step")] }),
				opts,
			),
		);
		assert.equal(terminal.type, "done");
		assert.equal(requests.length, 3);
		assert.equal(requests[2]?.conversationId, "conv-fresh");
		assert.match(requests[2]?.prompt ?? "", /now do the next step/);
		assert.doesNotMatch(requests[2]?.prompt ?? "", /escalated ack/);
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

// R2 regression 1: real AcpDriver initialization/setup failure settles with
// status "ERROR" and promptAttempted: false (driver.run() returns a handle
// before setup finishes). The claimed preempted tombstone must unclaim so the
// retry delivers both compaction summary and tool result. A definitive
// rejection also releases the claim, unlike a mid-prompt disconnect.
test("AcpDriver releases a preempted result on setup failure or auth rejection, but not on ambiguous execution", async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r2-acp-preprompt-"));
	const fakeServer = fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url));
	const logPath = path.join(dir, "fake-acp.jsonl");
	let attempts = 0;
	const acpDriver = new AcpDriver({
		bin: process.execPath,
		binArgs: [fakeServer],
		extraEnv: { ACP_FAKE_SCENARIO: "prompt-auth", ACP_FAKE_LOG: logPath },
		log: () => {},
	});
	try {
		const store = new SessionStore(path.join(dir, "sessions.json"));
		const handoff = new Set<string>();
		const opts = { cwd: dir, sessionId: "s-r2-acp" } as unknown as SimpleStreamOptions;
		const key = sessionKey(opts, dir, "acp");

		// Pre-compaction bound conversation + conversation-stamped preempted tombstone.
		store.set(key, { conversationId: "conv-old", lastStepIdx: -1, lastMessageCount: 2 });
		await store.flush();
		const preRotateFence = store.currentFence();
		const origRun = acpDriver.run.bind(acpDriver);
		let liveHandle: TurnHandle | null = null;
		let snapshotConv: string | undefined;
		const wrappedDriver = {
			get activeHandle() {
				return liveHandle ?? acpDriver.activeHandle;
			},
			kickIdle: () => acpDriver.kickIdle(),
			reentry: () => acpDriver.reentry(),
			snapshot: () => (snapshotConv ? { state: "ready", conversationId: snapshotConv, stats: {} } : acpDriver.snapshot()),
			run: (req: DriverTurnRequest) => {
				attempts += 1;
				const shouldFailSetup = attempts === 1;
				return origRun({
					...req,
					onBeforePrompt: shouldFailSetup
						? () => {
								throw new Error("simulated ACP setup failure before session/prompt");
							}
						: req.onBeforePrompt,
				});
			},
		} as unknown as AcpDriver;

		const rtWrapped = new ToolRoundTrips(wrappedDriver, undefined, { getFence: () => store.currentFence() });
		const parkedHandle = {
			id: "park-acp-old",
			outcome: new Promise<TurnOutcome>(() => {}),
			next: async () => null,
			pushExternal: () => {},
		} satisfies TurnHandle as unknown as TurnHandle;
		liveHandle = parkedHandle;
		snapshotConv = "conv-old";
		const parkedP = rtWrapped
			.onToolCall("park-acp-1", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rtWrapped.noteBridgeClose(parkedHandle.outcome); // the #33 preempt marks the turn it closes
		rtWrapped.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await parkedP, "rejected");
		assert.equal(rtWrapped.peekDeadEntry("park-acp-1")?.conversationId, "conv-old");
		assert.deepEqual(rtWrapped.peekDeadEntry("park-acp-1")?.fence, preRotateFence);
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-old");
		await store.flush();

		const streamSimple = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver: wrappedDriver as unknown as TurnDriver,
			roundTrips: rtWrapped,
			pendingCompactionHandoff: handoff,
		});

		const messages = [
			compaction("Key decision: preserve ACP retry payload."),
			toolResultMsg("park-acp-1", "AskClaude", "PREEMPTED_ACP_TOOL_RESULT"),
			user("continue after ACP setup failure"),
		];

		// Attempt 1: AcpDriver returns a handle, then fails before session/prompt
		// (outcome.promptAttempted === false). Tombstone must unclaim.
		const first = await drainTerminal(streamSimple(model, normalizeContext({ messages }), opts));
		assert.equal(first.type, "error");
		assert.match(first.message.errorMessage ?? "", /before-prompt hook failed/);
		assert.equal(rtWrapped.peekDeadEntry("park-acp-1")?.conversationId, "conv-old", "pre-prompt ACP failure must unclaim tombstone");
		assert.equal(handoff.has(key), true);

		// Attempt 2 reaches session/prompt but is rejected before execution.
		const second = await drainTerminal(streamSimple(model, normalizeContext({ messages }), opts));
		assert.equal(second.type, "error");
		assert.match(second.message.errorMessage ?? "", /ACP authentication required/);
		assert.equal(rtWrapped.peekDeadEntry("park-acp-1")?.conversationId, "conv-old");
		assert.equal(handoff.has(key), true);

		const third = await drainTerminal(streamSimple(model, normalizeContext({ messages }), opts));
		assert.equal(third.type, "done");
		assert.equal(rtWrapped.peekDeadEntry("park-acp-1"), undefined, "successful prompt delivery must commit tombstone");
		assert.ok(store.get(key)?.conversationId, "fresh ACP conversation must bind on retry");
		await store.flush();
		assert.equal(handoff.has(key), false);

		const logLines = fs
			.readFileSync(logPath, "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { method?: string; params?: { prompt?: Array<{ type?: string; text?: string; resource?: { text?: string } }> } });
		const prompts = logLines.filter((l) => l.method === "session/prompt");
		assert.equal(prompts.length, 2, "one rejected prompt and one deliberate retry");
		const blocks = prompts[1]?.params?.prompt ?? [];
		const promptText = blocks.map((b) => b.text ?? "").join("\n");
		const resourceText = blocks.map((b) => b.resource?.text ?? "").join("\n");
		assert.ok(promptText.includes("PREEMPTED_ACP_TOOL_RESULT"), "retried ACP session/prompt must carry unclaimed tombstone result");
		assert.ok(promptText.includes("continue after ACP setup failure"));
		assert.ok(resourceText.includes("preserve ACP retry payload"), "retried ACP session/prompt must carry compaction digest");

		// Negative case: when ACP fails AFTER promptStarted (promptAttempted: true),
		// the tombstone commits and is NOT re-sent on a subsequent retry.
		const fakeRequests: DriverTurnRequest[] = [];
		const postPromptDriver = {
			get activeHandle() {
				return liveHandle;
			},
			kickIdle: () => {},
			reentry: () => null,
			snapshot: () => ({ state: "ready", conversationId: snapshotConv, stats: {} }),
			run: async (req: DriverTurnRequest) => {
				fakeRequests.push(req);
				return {
					id: `post-prompt-${fakeRequests.length}`,
					outcome: Promise.resolve({
						status: "ERROR",
						response: "",
						error: "mid-prompt disconnect",
						finished: true,
						aborted: false,
						promptAttempted: true,
					} satisfies TurnOutcome),
					next: async () => null,
					pushExternal: () => {},
				} satisfies TurnHandle as unknown as TurnHandle;
			},
		} as unknown as AcpDriver;
		const rtPost = new ToolRoundTrips(postPromptDriver, undefined, { getFence: () => store.currentFence() });
		const boundBefore = store.get(key)!.conversationId;
		liveHandle = parkedHandle;
		snapshotConv = boundBefore;
		const p2 = rtPost
			.onToolCall("park-acp-2", "AskClaude", {}, new AbortController().signal)
			.then(
				() => "resolved" as const,
				() => "rejected" as const,
			);
		rtPost.noteBridgeClose(parkedHandle.outcome); // the #33 preempt marks the turn it closes
		rtPost.failAll("turn end (ERROR)");
		liveHandle = null;
		snapshotConv = undefined;
		assert.equal(await p2, "rejected");
		assert.equal(rotateSessionOnCompaction(store, key, handoff), boundBefore);
		await store.flush();

		const streamPost = createStreamSimple({
			entries: [{ id: model.id, full: "gemini-3.8-flash" }],
			store,
			driver: postPromptDriver as unknown as TurnDriver,
			roundTrips: rtPost,
			pendingCompactionHandoff: handoff,
		});
		const failedAfterPrompt = await drainTerminal(
			streamPost(
				model,
				normalizeContext({
					messages: [
						compaction("Key decision: after prompt started."),
						toolResultMsg("park-acp-2", "AskClaude", "ALREADY_SENT_RESULT"),
					],
				}),
				opts,
			),
		);
		assert.equal(failedAfterPrompt.type, "error");
		assert.equal(rtPost.peekDeadEntry("park-acp-2"), undefined, "promptAttempted: true must commit tombstone");
	} finally {
		await acpDriver.close("shutdown");
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

// R2 regression 2: while a dead-tombstone redelivery waits in the driver queue
// or ACP pre-prompt setup, the original owner turn can settle and confirm its
// conversation id (conv-A). Keeping the tombstone claimed in place in #dead
// ensures stampTurnConversation() updates it live, so after pre-prompt failure
// and a same-fence rebind to conv-B, retrying fails closed instead of leaking
// conv-A's tool result into conv-B.
test.each(["run-throw", "acp-pre-prompt"] as const)(
	`owner confirmation while redelivery is queued updates claimed tombstone in place and blocks rebind leak`,
	async (failureMode) => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-r2-live-stamp-${failureMode}-`));
		try {
			const store = new SessionStore(path.join(dir, "sessions.json"));

			const opts = { cwd: dir, sessionId: `s-r2-stamp-${failureMode}` } as unknown as SimpleStreamOptions;
			const key = sessionKey(opts, dir, "acp");

			let resolveOwner!: (o: TurnOutcome) => void;
			const ownerOutcome = new Promise<TurnOutcome>((r) => {
				resolveOwner = r;
			});
			const ownerHandle = {
				id: "owner-turn",
				outcome: ownerOutcome,
				next: async () => null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;

			let liveHandle: TurnHandle | null = ownerHandle;
			let releaseQueued!: () => void;
			const queuedGate = new Promise<void>((r) => {
				releaseQueued = r;
			});
			let redeliveryEntered!: () => void;
			const enteredP = new Promise<void>((r) => {
				redeliveryEntered = r;
			});
			const requests: DriverTurnRequest[] = [];
			const driver = {
				get activeHandle() {
					return liveHandle;
				},
				kickIdle: () => {},
				reentry: () => null,
				snapshot: () => ({ state: "ready", conversationId: undefined, stats: {} }),
				run: async (req: DriverTurnRequest) => {
					requests.push(req);
					if (requests.length === 1) {
						redeliveryEntered();
						if (failureMode === "run-throw") {
							await queuedGate;
							throw new Error("queued driver startup failed");
						}
						return {
							id: "acp-preprompt-fail",
							outcome: queuedGate.then(
								() =>
									({
										status: "ERROR",
										response: "",
										error: "ACP session setup failed",
										finished: true,
										aborted: false,
										promptAttempted: false,
									}) satisfies TurnOutcome,
							),
							next: async () => null,
							pushExternal: () => {},
						} satisfies TurnHandle as unknown as TurnHandle;
					}
					return {
						id: `unexpected-${requests.length}`,
						outcome: Promise.resolve(okOutcome("conv-B", "should not run")),
						next: async () => null,
						pushExternal: () => {},
					} satisfies TurnHandle as unknown as TurnHandle;
				},
			} as unknown as TurnDriver;

			const rt = new ToolRoundTrips(driver, undefined, { getFence: () => store.currentFence() });
			const parkedP = rt
				.onToolCall("park-race", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved" as const,
					() => "rejected" as const,
				);
			rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
			rt.failAll("turn end (ERROR)");
			liveHandle = null;
			assert.equal(await parkedP, "rejected");
			assert.equal(rt.peekDeadEntry("park-race")?.conversationId, undefined, "tombstone starts unstamped before owner settles");

			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
			});

			// Start redelivery while ownerOutcome is still unresolved; it claims park-race
			// and blocks in the driver queue / pre-prompt setup.
			const attempt1P = drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("start"), toolResultMsg("park-race", "AskClaude", "SECRET_FROM_CONV_A")],
					}),
					opts,
				),
			);
			await enteredP;
			assert.equal(rt.peekDeadEntry("park-race"), undefined, "claimed tombstone is hidden while in flight");

			// Original owner settles and confirms conv-A while redelivery is waiting.
			const ownerFence = store.currentFence();
			resolveOwner(okOutcome("conv-A", "owner finished"));
			rt.stampTurnConversation(ownerOutcome, "conv-A", ownerFence);
			await delay(10);

			// Now fail redelivery before prompt dispatch.
			releaseQueued();
			const attempt1 = await attempt1P;
			assert.equal(attempt1.type, "error");
			assert.equal(
				rt.peekDeadEntry("park-race")?.conversationId,
				"conv-A",
				"unclaimed tombstone must carry conv-A stamped while claimed",
			);

			// Rebind the session on the SAME fence to conv-B and retry: must reject A's result.
			store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 1 });
			await store.flush();
			const attempt2 = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("start"), toolResultMsg("park-race", "AskClaude", "SECRET_FROM_CONV_A")],
					}),
					opts,
				),
			);
			assert.equal(attempt2.type, "error");
			assert.match(attempt2.message.errorMessage ?? "", /different session store or conversation/);
			assert.equal(requests.length, 1, "retry must not dispatch conv-A's tool result to conv-B");
			assert.equal(rt.peekDeadEntry("park-race")?.conversationId, "conv-A");
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	},
);

// R3 regression: an unstamped tombstone has no ownership proof for an already-
// bound conversation (e.g. a peer bound conv-B before conv-A confirmed). It must
// be deferred on both toolResult-only passes and successful user-prompt passes
// into conv-B, rather than dispatched into conv-B while conv-A confirms in the
// background; once the owner confirms matching ownership (conv-B), it delivers.
test(
	`unstamped tombstone is deferred on bound conv-B (including successful user-prompt dispatch) until ownership matches`,
	async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), `agy-r3-unstamped-bound-acp-`));
		try {
			const store = new SessionStore(path.join(dir, "sessions.json"));
			const opts = { cwd: dir, sessionId: `s-r3-unstamped-acp` } as unknown as SimpleStreamOptions;
			const key = sessionKey(opts, dir, "acp");

			let resolveOwnerA!: (o: TurnOutcome) => void;
			const ownerOutcomeA = new Promise<TurnOutcome>((r) => {
				resolveOwnerA = r;
			});
			const ownerHandleA = {
				id: "owner-a",
				outcome: ownerOutcomeA,
				next: async () => null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;

			let liveHandle: TurnHandle | null = ownerHandleA;
			const requests: DriverTurnRequest[] = [];
			const driver = {
				get activeHandle() {
					return liveHandle;
				},
				kickIdle: () => {},
				reentry: () => null,
				snapshot: () => ({ state: "ready", conversationId: undefined, stats: {} }),
				run: async (req: DriverTurnRequest) => {
					requests.push(req);
					return {
						id: `dispatch-${requests.length}`,
						outcome: Promise.resolve(okOutcome("conv-B", "answered on B")),
						next: async () => null,
						pushExternal: () => {},
					} satisfies TurnHandle as unknown as TurnHandle;
				},
			} as unknown as TurnDriver;

			const rt = new ToolRoundTrips(driver, undefined, { getFence: () => store.currentFence() });
			const parkedA = rt
				.onToolCall("park-unstamped-a", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved" as const,
					() => "rejected" as const,
				);
			rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
			rt.failAll("turn end (ERROR)");
			liveHandle = null;
			assert.equal(await parkedA, "rejected");
			assert.equal(rt.peekDeadEntry("park-unstamped-a")?.conversationId, undefined);

			// Peer binds conv-B on the same fence before conv-A settles.
			store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 1 });
			await store.flush();

			const streamSimple = createStreamSimple({
				entries: [{ id: model.id, full: "gemini-3.8-flash" }],
				store,
				driver,
				roundTrips: rt,
			});

			// 1. ToolResult-only pass on bound conv-B must fail closed and leave the tombstone unclaimed.
			const blockedOnly = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("start"), toolResultMsg("park-unstamped-a", "AskClaude", "SECRET_UNSTAMPED_A")],
					}),
					opts,
				),
			);
			assert.equal(blockedOnly.type, "error");
			assert.match(blockedOnly.message.errorMessage ?? "", /different session store or conversation/);
			assert.equal(requests.length, 0, "must not dispatch unstamped tombstone to bound conv-B");
			assert.ok(rt.deadIds.includes("park-unstamped-a"), "deferred tombstone must remain unclaimed");

			// 2. Successful user-prompt dispatch to bound conv-B must NOT attach or digest the unstamped tombstone.
			const userTurn = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [
							user("start"),
							toolResultMsg("park-unstamped-a", "AskClaude", "SECRET_UNSTAMPED_A"),
							user("new question on B"),
						],
					}),
					opts,
				),
			);
			assert.equal(userTurn.type, "done");
			assert.equal(requests.length, 1);
			assert.equal(requests[0]?.conversationId, "conv-B");
			assert.ok((requests[0]?.prompt ?? "").includes("new question on B"));
			assert.ok(!(requests[0]?.prompt ?? "").includes("SECRET_UNSTAMPED_A"), "must not leak unstamped A result into B prompt");
			assert.ok(
				!(requests[0]?.contextBlock?.text ?? "").includes("SECRET_UNSTAMPED_A"),
				"must not leak unstamped A result into B contextBlock",
			);
			assert.ok(rt.deadIds.includes("park-unstamped-a"), "deferred tombstone stays unclaimed for its real owner");

			// When owner A subsequently confirms conv-A, tombstone gets stamped conv-A and remains rejected on conv-B.
			resolveOwnerA(okOutcome("conv-A", "owner A settled"));
			rt.stampTurnConversation(ownerOutcomeA, "conv-A", store.currentFence());
			await delay(10);
			assert.equal(rt.peekDeadEntry("park-unstamped-a")?.conversationId, "conv-A");

			// 3. Positive control: an unstamped tombstone whose owner later confirms conv-B DOES deliver to conv-B.
			let resolveOwnerB!: (o: TurnOutcome) => void;
			const ownerOutcomeB = new Promise<TurnOutcome>((r) => {
				resolveOwnerB = r;
			});
			liveHandle = {
				id: "owner-b",
				outcome: ownerOutcomeB,
				next: async () => null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;
			const parkedB = rt
				.onToolCall("park-unstamped-b", "AskClaude", {}, new AbortController().signal)
				.then(
					() => "resolved" as const,
					() => "rejected" as const,
				);
			rt.noteBridgeClose(driver.activeHandle!.outcome); // the #33 preempt marks the turn it closes
			rt.failAll("turn end (ERROR)");
			liveHandle = null;
			assert.equal(await parkedB, "rejected");

			// Confirm ownership matches conv-B, then redeliver.
			resolveOwnerB(okOutcome("conv-B", "owner B settled"));
			rt.stampTurnConversation(ownerOutcomeB, "conv-B", store.currentFence());
			await delay(10);
			const deliveredB = await drainTerminal(
				streamSimple(
					model,
					normalizeContext({
						messages: [user("start"), toolResultMsg("park-unstamped-b", "AskClaude", "CONFIRMED_B_RESULT")],
					}),
					opts,
				),
			);
			assert.equal(deliveredB.type, "done");
			assert.equal(requests.length, 2);
			assert.equal(requests[1]?.conversationId, "conv-B");
			assert.ok((requests[1]?.prompt ?? "").includes("CONFIRMED_B_RESULT"));
			assert.equal(rt.peekDeadEntry("park-unstamped-b"), undefined);
		} finally {
			fs.rmSync(dir, { recursive: true, force: true });
		}
	},
);

function messageText(message: AssistantMessage): string {
	return message.content
		.filter((c): c is { type: "text"; text: string } => c.type === "text")
		.map((c) => c.text)
		.join("");
}

function delay(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}
