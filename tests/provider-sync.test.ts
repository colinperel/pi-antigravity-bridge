// Provider wiring for sync handoff mode (opt-in via AGY_HANDOFF=sync):
//
//   1. Sync dispatch shape: fresh conversations ride a gate-open prompt with
//      no context block and no digest fallback; warm conversations ride the
//      owed delta as the framed history block.
//   2. The sync settle persists the zeroed record (lastMessageCount 0, sync
//      snapshot, no digest watermark fields) and never emits digest events.
//   3. Digest mode stays byte-identical: no AGY_HANDOFF means the digest
//      flow, and stream-json never syncs even when the env asks for it.
//   4. The churn gate: a session latched digestFallback runs the digest flow
//      again, and three consecutive warm-session rebuilds latch it.
//
// Harness mirrors tests/provider-fallback.test.ts (fake driver + real store).

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterAll, test } from "vitest";
import {
	normalizeContext,
	type Api,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import {
	BOUND_HANDOFF_RESUME_PROMPT,
	COMPACTION_RESUME_PROMPT,
	HANDOFF_RESUME_PROMPT,
	RESUME_PROMPT,
	SYSTEM_PROMPT_PREAMBLE,
	SYSTEM_PROMPT_UPDATE_PREAMBLE,
	ToolRoundTrips,
	createStreamSimple,
	hashSysPrompt,
} from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import type { TurnDriver, DriverTurnRequest } from "../src/driver-types.js";
import type { DriverActivity, TurnHandle, TurnOutcome } from "../src/driver-types.js";

const SYS = "You are pi. Follow AGENTS.md.";

const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
const fakeAgentRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sync-home-"));
process.env.PI_CODING_AGENT_DIR = path.join(fakeAgentRoot, ".pi", "agent");
afterAll(() => {
	if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
	fs.rmSync(fakeAgentRoot, { recursive: true, force: true });
});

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

function user(content: string, ts = 1000): Message {
	return { role: "user", content, timestamp: ts };
}

function foreignUser(content: string, ts: number): Message {
	return { role: "user", content, timestamp: ts };
}

function ownTurn(text: string, ts = 2000): Message {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "agy-bridge" as never,
		provider: "antigravity",
		model: model.id,
		usage: zeroUsage(),
		stopReason: "stop",
		timestamp: ts,
	};
}

interface TurnScript {
	conversationId: string;
	response?: string;
	activities?: DriverActivity[];
	/** When set, the turn resolves as a failed outcome (ERROR, terminal). */
	failure?: string;
	/** Fire onSessionLoadFailed (ignore its rebuild input) before resolving. */
	fireLoadFail?: boolean;
	/** When set, the turn parks on a bridge tool call so the next pass runs as a live continuation. */
	parkCall?: { id: string; name: string; args?: Record<string, unknown> };
}

function makeFakeDriver(
	scripts: TurnScript[],
	requests: DriverTurnRequest[],
	roundTripsRef: { current?: ToolRoundTrips },
): TurnDriver {
	let idx = 0;
	let parkedHandle: TurnHandle | null = null;
	let lastConv: string | undefined;
	const driver = {
		get activeHandle() {
			return parkedHandle;
		},
		kickIdle: () => {},
		// Production reentry() is repeatable (returns the live handle without
		// clearing it): the steer-carry probe and the continuation branch both
		// consult it in one pass.
		reentry: () => parkedHandle,
		snapshot: () => ({ state: "ready", conversationId: lastConv, stats: {} }),
		run: async (opts: DriverTurnRequest) => {
			requests.push(opts);
			const script = scripts[Math.min(idx, scripts.length - 1)]!;
			idx += 1;
			lastConv = script.conversationId;
			if (script.fireLoadFail) opts.onSessionLoadFailed?.({ sessionId: script.conversationId, error: "session/load failed (fake)" });
			const outcome: TurnOutcome = script.failure
				? {
						status: "ERROR",
						response: "",
						finished: true,
						aborted: false,
						conversationId: script.conversationId,

						promptAttempted: true,
						promptTerminal: true,
						error: script.failure,
					}
				: {
						status: "OK",
						response: script.response ?? "ok",
						finished: true,
						aborted: false,
						conversationId: script.conversationId,

						promptAttempted: true,
						promptTerminal: true,
					};
			const activities = [...(script.activities ?? [])];
			const external: DriverActivity[] = [];
			const handle: TurnHandle = {
				id: `fake-turn-${idx}`,
				outcome: Promise.resolve(outcome),
				next: async () => external.shift() ?? activities.shift() ?? null,
				pushExternal: (ev: DriverActivity) => {
					external.push(ev);
				},
			} as unknown as TurnHandle;
			if (script.parkCall) {
				parkedHandle = handle;
				const { id, name, args } = script.parkCall;
				void roundTripsRef.current?.onToolCall(id, name, args ?? {}, new AbortController().signal);
			}
			return handle;
		},
	};
	return driver as unknown as TurnDriver;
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

interface Harness {
	requests: DriverTurnRequest[];
	logs: Array<{ event: string; data?: unknown; level?: string }>;
	store: SessionStore;
	dir: string;
}

function harness(scripts: TurnScript[]): Harness {
	const requests: DriverTurnRequest[] = [];
	const logs: Harness["logs"] = [];
	const roundTripsRef: { current?: ToolRoundTrips } = {};
	const driver = makeFakeDriver(scripts, requests, roundTripsRef);
	const roundTrips = new ToolRoundTrips(driver);
	roundTripsRef.current = roundTrips;
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sync-"));
	const store = new SessionStore(path.join(dir, "sessions.json"));
	const streamSimple = createStreamSimple({
		entries: [{ id: model.id, full: "gemini-3.8-flash" }],
		store,
		driver,

		roundTrips,
		log: (event, data, level) => logs.push({ event, data, level }),
	});
	const h: Harness = { requests, logs, store, dir };
	(h as Harness & { stream: unknown }).stream = streamSimple;
	return h;
}

async function runTurn(h: Harness, messages: Message[], systemPrompt?: string): Promise<void> {
	const streamFn = (h as Harness & { stream: ReturnType<typeof createStreamSimple> }).stream;
	const ctx: TranscriptContext = normalizeContext({ systemPrompt, messages });
	const stream = streamFn(model, ctx, { cwd: h.dir, sessionId: "s-1" } as unknown as SimpleStreamOptions);
	for await (const ev of stream) void ev;
}

async function readRecord(h: Harness): Promise<Record<string, unknown>> {
	await h.store.flush();
	const raw = fs.readFileSync(path.join(h.dir, "sessions.json"), "utf8");
	const all = JSON.parse(raw) as Record<string, Record<string, unknown>>;
	const key = Object.keys(all)[0]!;
	return all[key] as Record<string, unknown>;
}

function cleanup(h: Harness): void {
	fs.rmSync(h.dir, { recursive: true, force: true });
}

const promptText = (req: DriverTurnRequest | undefined): string =>
	(req?.prompt ?? "");

test("sync mode: fresh conversation dispatches gate-open prompt without a context block", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([{ conversationId: "conv-1" }]);
		try {
			await runTurn(h, [user("first task", 1)], SYS);
			const req = h.requests[0];
			assert.ok(req, "the turn dispatched");
			assert.equal(req.conversationId, null, "a fresh sync conversation binds nothing");
			assert.ok(promptText(req).includes("first task"), "the user run is the prompt");
			assert.equal(req.contextBlock, undefined, "no history exists on the first turn");
			assert.equal(req.fallback, undefined, "sync builds no digest fallback");
			assert.ok(h.logs.some((l) => l.event === "sync-plan"), "the sync plan is logged");
			assert.ok(!h.logs.some((l) => l.event === "digest"), "digest telemetry stays silent");
			const record = await readRecord(h);
			assert.equal(record.conversationId, "conv-1");
			assert.equal(record.lastMessageCount, 0, "the zeroed persist contract");
			assert.ok(record.sync && typeof record.sync === "object", "the sync snapshot persists");
			assert.equal(record.digestBoundary, undefined, "no digest watermark on sync records");
		} finally {
			cleanup(h);
		}
	});
});

test("sync mode: warm conversation re-binds and ships the foreign delta as history", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1", response: "gamma-turn", activities: [{ type: "text", delta: "gamma-turn" } as DriverActivity] },
			{ conversationId: "conv-1" },
		]);
		try {
			// turn 1: [a] settles; turn 2 grows a foreign-provider exchange
			await runTurn(h, [user("alpha-root", 1)], SYS);
			await runTurn(
				h,
				[user("alpha-root", 1), ownTurn("gamma-turn", 2), foreignUser("from other agent", 3), ownTurn("foreign reply", 4), user("b", 5)],
				SYS,
			);
			assert.equal(h.requests.length, 2);
			const warm = h.requests[1]!;
			assert.equal(warm.conversationId, "conv-1", "the warm session re-binds");
			assert.ok(!promptText(warm).includes(SYS), "gate stays closed on a warm conversation");
			const block = warm.contextBlock as { uri: string; text: string } | undefined;
			assert.ok(block, "the owed delta ships as the history block");
			assert.equal(block.uri, "urn:pi-bridge:history:v1");
			assert.ok(block.text.includes("from other agent"), "the foreign exchange is the delta");
			assert.ok(!block.text.includes("alpha-root"), "checkpoint-covered history stays out");
			assert.ok(!block.text.includes("gamma-turn"), "the echoed assistant absorbed into the checkpoint");
		} finally {
			cleanup(h);
		}
	});
});

test("sync mode: a changed prompt on a warm conversation ships one update block (issue #45)", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const SYS2 = "You are pi in plan mode. Read-only until the plan is approved.";
		const h = harness([{ conversationId: "conv-1" }, { conversationId: "conv-1" }]);
		try {
			await runTurn(h, [user("alpha-root", 1)], SYS);
			await runTurn(
				h,
				[user("alpha-root", 1), ownTurn("gamma-turn", 2), user("b", 3)],
				SYS2,
			);
			const warm = h.requests[1]!;
			const text = promptText(warm);
			assert.ok(text.startsWith(SYSTEM_PROMPT_UPDATE_PREAMBLE), "the update block leads the warm prompt");
			assert.ok(text.includes(SYS2));
			assert.ok(!text.includes(SYSTEM_PROMPT_PREAMBLE), "the fresh preamble never rides an update");
			const block = warm.contextBlock as { uri: string; text: string } | undefined;
			assert.ok(block, "the history delta still ships beside the update");
			await h.store.flush();
			const record = await readRecord(h);
			assert.equal(record.systemPromptUpdates, 1, "the settle claims the update");
		} finally {
			cleanup(h);
		}
	});
});

test("sync mode: a load failure re-plans the prompt claim for the fresh conversation", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const SYS2 = "You are pi in plan mode. Read-only until the plan is approved.";
		const h = harness([
			{ conversationId: "conv-1", response: "gamma-turn", activities: [{ type: "text", delta: "gamma-turn" } as DriverActivity] },
			{ conversationId: "conv-2", fireLoadFail: true },
		]);
		try {
			await runTurn(h, [user("alpha-root", 1)], SYS);
			// A warm continue with a changed prompt plans an update ship, but
			// session/load dies: the swap dispatch is a fresh ship into conv-2
			// and the settle must claim THAT plan. Keeping the bound plan would
			// land the dead binding's update claim on the new conversation.
			await runTurn(h, [user("alpha-root", 1), ownTurn("gamma-turn", 2), user("b", 3)], SYS2);
			assert.equal(h.requests.length, 2, "one dispatch per turn (the fake ignores the swap input)");
			const settle = h.logs.find((l) => l.event === "sync-settle");
			assert.ok(settle, "the re-armed settle ran");
			await h.store.flush();
			const record = await readRecord(h);
			assert.equal(record.conversationId, "conv-2");
			assert.equal(record.systemPromptHash, hashSysPrompt(SYS2), "the settle claims the swap plan's hash");
			assert.equal(record.systemPromptUpdates, 0, "the dead binding's update claim never lands");
		} finally {
			cleanup(h);
		}
	});
});

test("sync mode: a rebuild (branch) reopens with the fresh preamble and the new prompt", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const SYS2 = "You are pi in plan mode. Read-only until the plan is approved.";
		const h = harness([{ conversationId: "conv-1" }, { conversationId: "conv-2" }]);
		try {
			await runTurn(h, [user("alpha-root", 1)], SYS);
			// A different root message moves the checkpoint prefix: rebuild into a
			// fresh conversation carrying the whole history.
			await runTurn(h, [user("branched-root", 1), user("b", 2)], SYS2);
			const rebuilt = h.requests[1]!;
			assert.ok(promptText(rebuilt).startsWith(SYSTEM_PROMPT_PREAMBLE), "a rebuild ships the fresh block");
			assert.ok(promptText(rebuilt).includes(SYS2));
			assert.ok(!promptText(rebuilt).includes(SYSTEM_PROMPT_UPDATE_PREAMBLE));
			await h.store.flush();
			const record = await readRecord(h);
			assert.equal(record.conversationId, "conv-2");
			assert.equal(record.systemPromptUpdates, 0, "a fresh conversation resets the update count");
		} finally {
			cleanup(h);
		}
	});
});

test("digest mode stays the default and writes the digest watermark", async () => {
	await withEnv({}, async () => {
		const h = harness([{ conversationId: "conv-1" }]);
		try {
			await runTurn(h, [user("first task", 1)], SYS);
			assert.ok(h.logs.some((l) => l.event === "digest"), "the digest telemetry runs");
			assert.ok(!h.logs.some((l) => l.event === "sync-plan"), "no sync plan is logged");
			const record = await readRecord(h);
			// the system prompt rides context.messages as a message, so the
			// digest watermark counts it: [system, user] = 2
			assert.equal(record.lastMessageCount, 2, "the digest watermark advances");
			assert.equal(record.sync, undefined, "no sync snapshot on digest records");
		} finally {
			cleanup(h);
		}
	});
});


test("a digestFallback latch forces the digest flow back on", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([{ conversationId: "conv-d" }]);
		try {
			// Seed a warm record whose sync state carries the churn latch.
			await h.store.set("sid:s-1@acp", {
				conversationId: "conv-old",
				lastStepIdx: -1,
				lastMessageCount: 0,
				sync: { version: 1, epoch: 4, digestFallback: true },
			});
			await h.store.flush();
			await runTurn(h, [user("first task", 1)], SYS);
			assert.ok(h.logs.some((l) => l.event === "digest"), "the digest flow ran");
			assert.ok(!h.logs.some((l) => l.event === "sync-plan"), "the latch excludes sync");
			const req = h.requests[0]!;
			assert.equal(req.conversationId, "conv-old", "digest reuses the stored binding");
		} finally {
			cleanup(h);
		}
	});
});

test("three consecutive warm-session rebuilds latch digestFallback", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1" },
			{ conversationId: "conv-2" },
			{ conversationId: "conv-3" },
			{ conversationId: "conv-3" },
		]);
		try {
			// Seed a warm record whose checkpoint matches NOTHING (simulating
			// per-turn context-hook rewrites), then rewrite the transcript's
			// first message text before every turn so every plan rebuilds.
			await h.store.set("sid:s-1@acp", {
				conversationId: "conv-0",
				lastStepIdx: -1,
				lastMessageCount: 0,
				sync: {
					version: 1,
					epoch: 0,
					checkpoint: { entryCount: 1, hash: "0".repeat(64) },
				},
			});
			await h.store.flush();
			for (let i = 1; i <= 3; i++) {
				await runTurn(h, [user(`rewritten ${i}`, 1)], SYS);
			}
			const latched = await readRecord(h);
			const syncState = latched.sync as { digestFallback?: boolean } | undefined;
			assert.equal(syncState?.digestFallback, true, "the churn gate latched after three rebuilds");
			assert.ok(!h.logs.some((l) => l.event === "digest"), "the first three turns stayed on sync");
			// The next turn falls back to digest, reusing the stored binding
			// (a mismatched id would hit the binding-diff delete instead).
			await runTurn(h, [user("rewritten 4", 1), ownTurn("x", 2), user("after", 3)], SYS);
			assert.ok(h.logs.some((l) => l.event === "digest"), "the fourth turn ran the digest flow");
			// The latch must survive the digest settle, or the gate re-opens on
			// the following turn and the session alternates rebuild/digest.
			const afterDigest = await readRecord(h);
			const latch = (afterDigest.sync as { digestFallback?: boolean } | undefined)?.digestFallback;
			assert.equal(latch, true, "the latch survives the digest turn");
		} finally {
			cleanup(h);
		}
	});
});

test("failure-induced rebuilds never latch the churn gate", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1" },
			{ conversationId: "conv-e", failure: "boom" },
			{ conversationId: "conv-e", failure: "boom" },
			{ conversationId: "conv-e", failure: "boom" },
			{ conversationId: "conv-5" },
		]);
		try {
			// Turn 1 confirms a checkpoint; turn 2 continues warm but fails
			// (unconfirmed-turn invalidation); turns 3-4 rebuild over the
			// invalidReason. Those are failure-induced rebuilds: they must
			// never count toward the churn latch, or three transient errors
			// would pin the session to digest for its lifetime.
			for (let i = 1; i <= 5; i++) {
				await runTurn(h, [user("stable task", 1)], SYS);
			}
			assert.ok(!h.logs.some((l) => l.event === "sync-churn-fallback"), "no churn latch from failures");
			const plans = h.logs.filter((l) => l.event === "sync-plan");
			assert.equal(plans.length, 5, "every turn stayed on sync");
			const lastReq = h.requests[4]!;
			assert.equal(lastReq.conversationId, null, "the fifth turn still rebuilt fresh over the invalid state");
		} finally {
			cleanup(h);
		}
	});
});

test("a load failure re-arms and settles terminal on the fresh conversation", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([{ conversationId: "conv-fresh", fireLoadFail: true }]);
		try {
			// The hook re-plans as a rebuild; the provider must re-arm the
			// settle (bound+dispatching) or the settle finds a non-settleable
			// coordinator and forces a second full rebuild next turn.
			await runTurn(h, [user("only task", 1)], SYS);
			const settle = h.logs.find((l) => l.event === "sync-settle");
			assert.equal((settle?.data as { settled?: string } | undefined)?.settled, "terminal", "the re-armed settle terminalized");
			const rec = await readRecord(h);
			assert.equal(rec.conversationId, "conv-fresh", "the fresh conversation was adopted");
			assert.ok((rec.sync as { checkpoint?: unknown } | undefined)?.checkpoint, "the fresh conversation was checkpointed");
		} finally {
			cleanup(h);
		}
	});
});

test("an over-budget history finalizes the turn with a dispatch error", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		// The production-real shape: the oversize rides in the framed HISTORY
		// (resource block), not the prompt. The dispatch must hard-fail
		// visibly, not hang the stream; runTurn resolving is the no-hang proof.
		const h = harness([{ conversationId: "conv-x" }]);
		try {
			await runTurn(h, [user("y".repeat(3 * 1024 * 1024 + 4000), 1), ownTurn("r", 2), user("question", 3)], "");
			const terr = h.logs.find((l) => l.event === "turn-error");
			assert.ok(terr && (terr.data as { reason?: string })?.reason === "dispatch-failed", "the dispatch failure logged");
			assert.ok(String((terr.data as { error?: string })?.error).includes("outbound frame budget"), "the refusal names the budget");
			assert.ok(!h.requests.length, "the oversized frame never reached the driver");
		} finally {
			cleanup(h);
		}
	});
});

test("an over-sized current prompt fails the dispatch with the budget refusal", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		// A lone oversized user message is CURRENT INPUT (no framed history);
		// inputFor counts the prompt bytes too and must refuse the same way.
		const h = harness([{ conversationId: "conv-x" }]);
		try {
			await runTurn(h, [user("y".repeat(3 * 1024 * 1024 + 4000), 1)], "");
			const terr = h.logs.find((l) => l.event === "turn-error");
			assert.ok(terr && (terr.data as { reason?: string })?.reason === "dispatch-failed", "the dispatch failure logged");
			assert.ok(String((terr.data as { error?: string })?.error).includes("outbound frame budget"), "the refusal names the budget");
			assert.ok(!h.requests.length, "the oversized frame never reached the driver");
		} finally {
			cleanup(h);
		}
	});
});

// --- Sync-mode takeover lifecycles (review rounds 2-3) ----------------------
// Every retry-dropped takeover in sync mode (a toolResult/assistant tail with
// no user input) must leave the record consistent for the NEXT user turn:
// either a sync checkpoint covering what agy actually received, or - when the
// sync input would exceed the outbound frame budget - a digestFallback latch
// with a digest watermark. Each test runs the takeover and the follow-up user
// turn together and checks the follow-up neither rebuilds nor re-sends.

const KEY = "sid:s-1@acp";
const HISTORY_URI = "urn:pi-bridge:history:v1";
const BIG = "x".repeat(3_200_000); // past the 3 MiB outbound frame budget

function foreignCall(text: string, callId: string, ts: number): Message {
	return {
		role: "assistant",
		content: [
			{ type: "text", text },
			{ type: "toolCall", id: callId, name: "bash", arguments: { command: "npm test" } },
		],
		provider: "google-ai-ultra",
		api: "google-generative-ai",
		model: "gemini-4-neon",
		usage: zeroUsage(),
		stopReason: "toolUse",
		timestamp: ts,
	} as unknown as Message;
}

function ownCall(callId: string, ts: number): Message {
	return { ...foreignCall("checking", callId, ts), provider: "antigravity", api: "agy-bridge", model: model.id } as unknown as Message;
}

function bashResult(callId: string, text: string, ts: number): Message {
	return { role: "toolResult", toolCallId: callId, toolName: "bash", content: [{ type: "text", text }], isError: false, timestamp: ts } as Message;
}

/** A turn that answers `text` (streamed, so pi's echo absorbs into the
 *  checkpoint) in `conv`. */
function answers(conv: string, text: string, extra: Partial<TurnScript> = {}): TurnScript {
	return { conversationId: conv, response: text, activities: [{ type: "text", delta: text } as DriverActivity], ...extra };
}

async function storeRecord(h: Harness): Promise<{ conversationId?: string; lastMessageCount?: number; sync?: { checkpoint?: { entryCount: number }; digestFallback?: boolean; invalidReason?: string } }> {
	return (await readRecord(h)) as never;
}

const block = (req: DriverTurnRequest | undefined): { uri: string; text: string } | undefined =>
	req?.contextBlock as { uri: string; text: string } | undefined;

/** Follow-up user turn after a takeover: same conversation, nothing re-sent. */
async function assertFollowUpContinues(h: Harness, transcript: Message[], conv: string, takeoverReply: string, stale: string[]): Promise<void> {
	const before = h.requests.length;
	await runTurn(h, [...transcript, ownTurn(takeoverReply, 100), user("now update the changelog", 101)]);
	assert.equal(h.requests.length, before + 1, "the follow-up reached the driver");
	const next = h.requests[before]!;
	assert.equal(next.conversationId, conv, "the follow-up continues the takeover's conversation");
	assert.ok(promptText(next).includes("now update the changelog"));
	for (const text of stale) assert.ok(!(block(next)?.text ?? "").includes(text), `the follow-up does not re-send ${text.slice(0, 30)}`);
	assert.ok(!(block(next)?.text ?? "").includes(BIG.slice(0, 1000)), "the follow-up does not re-send the large result");
	const plans = h.logs.filter((l) => l.event === "sync-plan");
	if (!(await storeRecord(h)).sync?.digestFallback && plans.length > 0) {
		assert.equal((plans.at(-1)!.data as { kind: string }).kind, "continue", "the follow-up continues the checkpoint");
	}
}

test("sync takeover (unbound fresh): the history rides a sync rebuild and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			const tail = [user("fix the failing parser tests", 1), foreignCall("running the suite", "call-g1", 2), bashResult("call-g1", "3 failures in parser.test.ts", 3)];
			await runTurn(h, tail);
			const takeover = h.requests[0]!;
			assert.equal(takeover.conversationId, null);
			assert.ok(promptText(takeover).includes(HANDOFF_RESUME_PROMPT));
			assert.equal(block(takeover)?.uri, HISTORY_URI, "the history rides the sync block");
			assert.ok(block(takeover)!.text.includes("3 failures in parser.test.ts"));
			const rec = await storeRecord(h);
			assert.equal(rec.conversationId, "conv-1");
			assert.equal(rec.sync?.checkpoint?.entryCount, tail.length, "the checkpoint covers the delivered history");
			await assertFollowUpContinues(h, tail, "conv-1", "suite fixed", ["fix the failing parser tests", "3 failures in parser.test.ts"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover refuses an oversized history image instead of silently switching to a text digest", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "unexpected")]);
		try {
			const image = { type: "image", mimeType: "image/png", data: "A".repeat(3_200_000) };
			const result = { ...bashResult("c1", "", 3), content: [image] } as Message;
			await runTurn(h, [user("inspect the screenshot", 1), foreignCall("capturing", "c1", 2), result]);
			assert.equal(h.requests.length, 0);
			assert.equal(h.store.size, 0);
			assert.ok(h.logs.some(log => log.event === "turn-error" && JSON.stringify(log.data).includes("outbound frame budget")));
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (unbound fresh, history past the frame budget): the digest fallback latches and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			const tail = [
				user("fix the failing parser tests", 1),
				foreignCall("dumping the log", "call-g0", 2),
				bashResult("call-g0", BIG, 3),
				foreignCall("running the suite", "call-g1", 4),
				bashResult("call-g1", "3 failures in parser.test.ts", 5),
			];
			await runTurn(h, tail);
			assert.equal(h.requests.length, 1, "the takeover dispatched");
			const takeover = h.requests[0]!;
			assert.ok(promptText(takeover).includes(HANDOFF_RESUME_PROMPT));
			assert.ok(block(takeover)?.uri.startsWith("urn:pi-bridge:context-digest/"), "the truncating digest carries the history");
			assert.ok(block(takeover)!.text.includes("3 failures in parser.test.ts"));
			const rec = await storeRecord(h);
			assert.equal(rec.conversationId, "conv-1");
			assert.equal(rec.sync?.digestFallback, true, "the session latches to digest");
			assert.equal(rec.sync?.checkpoint, undefined, "no checkpoint claims the truncated history");
			assert.equal(rec.lastMessageCount, tail.length, "the digest watermark covers the takeover");
			await assertFollowUpContinues(h, tail, "conv-1", "suite fixed", ["fix the failing parser tests", "3 failures in parser.test.ts"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (unbound after compaction): the summary rides a sync rebuild and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "loader migrated"), answers("conv-1", "changelog updated")]);
		try {
			const tail = [
				user("The conversation history before this point was compacted into the following summary:\n\n<summary>\nscaffolded the loader\n</summary>", 1),
				user("now migrate the config loader", 2),
				foreignCall("reading the loader", "call-m1", 3),
				bashResult("call-m1", "loader.ts: 212 lines", 4),
			];
			await runTurn(h, tail);
			const takeover = h.requests[0]!;
			assert.equal(takeover.conversationId, null);
			assert.ok(promptText(takeover).includes(COMPACTION_RESUME_PROMPT));
			assert.equal(block(takeover)?.uri, HISTORY_URI);
			assert.ok(block(takeover)!.text.includes("scaffolded the loader"));
			assert.ok(block(takeover)!.text.includes("loader.ts: 212 lines"));
			assert.equal((await storeRecord(h)).sync?.checkpoint?.entryCount, tail.length);
			await assertFollowUpContinues(h, tail, "conv-1", "loader migrated", ["scaffolded the loader", "now migrate the config loader"]);
		} finally {
			cleanup(h);
		}
	});
});

const bind = [user("set up the parser", 1)];
const foreignTail = [
	...bind,
	ownTurn("parser scaffolded", 2),
	foreignUser("now fix the failing parser tests", 3),
	foreignCall("running the suite", "call-g1", 4),
	bashResult("call-g1", "3 failures in parser.test.ts", 5),
];

test("sync takeover (bound foreign): the delta rides the bound conversation and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			await runTurn(h, bind);
			await runTurn(h, foreignTail);
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, "conv-1", "the bound conversation re-opens");
			assert.ok(promptText(takeover).includes(BOUND_HANDOFF_RESUME_PROMPT), "the takeover prompt, not the plain resume");
			assert.equal(block(takeover)?.uri, HISTORY_URI, "the delta rides the sync history block");
			assert.ok(block(takeover)!.text.includes("now fix the failing parser tests"), "the foreign request ships");
			assert.ok(block(takeover)!.text.includes("3 failures in parser.test.ts"), "the foreign result ships");
			assert.ok(!block(takeover)!.text.includes("set up the parser"), "checkpoint-covered history stays out");
			const rec = await storeRecord(h);
			assert.equal(rec.lastMessageCount, 0, "the zeroed persist contract");
			assert.equal(rec.sync?.checkpoint?.entryCount, foreignTail.length, "the checkpoint advances over the delivered delta");
			await assertFollowUpContinues(h, foreignTail, "conv-1", "suite fixed", ["now fix the failing parser tests", "3 failures in parser.test.ts"]);
		} finally {
			cleanup(h);
		}
	});
});

// Fork (issue #45 port): a sync takeover dispatches a synthetic resume
// prompt, so a changed system prompt defers to the next plain user turn
// instead of riding the takeover (the digest path defers resume seeds too).
test("sync takeover (bound foreign) defers a changed system prompt to the next plain turn", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const SYS2 = "You are pi in plan mode. Read-only until the plan is approved.";
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			await runTurn(h, bind, SYS);
			await runTurn(h, foreignTail, SYS2);
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, "conv-1");
			assert.ok(promptText(takeover).includes(BOUND_HANDOFF_RESUME_PROMPT));
			assert.ok(!promptText(takeover).includes(SYS2), "the takeover carries no system prompt block");
			assert.equal((await readRecord(h)).systemPromptHash, hashSysPrompt(SYS), "the stored baseline is untouched");
			await runTurn(h, [...foreignTail, ownTurn("suite fixed", 100), user("now update the changelog", 101)], SYS2);
			const next = h.requests[2]!;
			assert.equal(next.conversationId, "conv-1");
			assert.ok(promptText(next).startsWith(SYSTEM_PROMPT_UPDATE_PREAMBLE), "the plain turn ships the update");
			const rec = await readRecord(h);
			assert.equal(rec.systemPromptHash, hashSysPrompt(SYS2));
			assert.equal(rec.systemPromptUpdates, 1);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (bound foreign, delta past the frame budget): a bound digest from the checkpoint latches and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			await runTurn(h, bind);
			const tail = [...foreignTail.slice(0, 4), bashResult("call-g1", BIG, 5)];
			await runTurn(h, tail);
			assert.equal(h.requests.length, 2, "the takeover dispatched");
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, "conv-1");
			assert.ok(promptText(takeover).includes(BOUND_HANDOFF_RESUME_PROMPT));
			assert.ok(block(takeover)?.uri.startsWith("urn:pi-bridge:context-digest/"), "a bound digest carries the delta");
			assert.ok(block(takeover)!.text.includes("now fix the failing parser tests"));
			assert.ok(!block(takeover)!.text.includes("set up the parser"), "the window starts at the checkpoint");
			const rec = await storeRecord(h);
			assert.equal(rec.sync?.digestFallback, true);
			assert.equal(rec.lastMessageCount, tail.length);
			await assertFollowUpContinues(h, tail, "conv-1", "suite fixed", ["now fix the failing parser tests"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (bound agy-only): the plain resume ships nothing, the checkpoint advances, and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-1", "two of three fixed"), answers("conv-1", "changelog updated")]);
		try {
			await runTurn(h, bind);
			// Assistant tail: a toolResult tail answering agy's own call is a
			// continuation, not a resume (same shape as the digest-mode pin).
			const tail = [...bind, ownTurn("parser scaffolded", 2), user("now fix the parser tests", 3), ownCall("call-a1", 4), bashResult("call-a1", "3 failures in parser.test.ts", 5), ownTurn("one fixed", 6)];
			await runTurn(h, tail);
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, "conv-1");
			assert.equal(takeover.prompt, RESUME_PROMPT);
			assert.equal(takeover.contextBlock, undefined);
			const rec = await storeRecord(h);
			// The bridge's own call result is excluded from the sync projection,
			// so the checkpoint counts one entry fewer than the transcript.
			assert.equal(rec.sync?.checkpoint?.entryCount, tail.length - 1, "agy holds the window: the checkpoint claims it");
			await assertFollowUpContinues(h, tail, "conv-1", "two of three fixed", ["3 failures in parser.test.ts"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (bound agy-only, invalidated state): the takeover rebuilds once and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-2", "two of three fixed"), answers("conv-2", "changelog updated")]);
		try {
			await runTurn(h, bind);
			const rec0 = await storeRecord(h);
			h.store.set(KEY, { ...(rec0 as object), sync: { ...(rec0.sync as object), version: 1, epoch: 1, invalidReason: "unconfirmed-turn" } } as never);
			const tail = [...bind, ownTurn("parser scaffolded", 2), user("now fix the parser tests", 3), ownCall("call-a1", 4), bashResult("call-a1", "3 failures in parser.test.ts", 5), ownTurn("one fixed", 6)];
			await runTurn(h, tail);
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, null, "the invalidated session rebuilds now, not on the follow-up");
			assert.ok(promptText(takeover).includes(RESUME_PROMPT), "agy-only history keeps the resume wording");
			assert.equal(block(takeover)?.uri, HISTORY_URI);
			assert.equal((await storeRecord(h)).sync?.checkpoint?.entryCount, tail.length - 1);
			await assertFollowUpContinues(h, tail, "conv-2", "two of three fixed", ["set up the parser", "3 failures in parser.test.ts"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (load-failure swap): the replacement conversation is adopted with the full history and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-2", "suite fixed", { fireLoadFail: true }), answers("conv-2", "changelog updated")]);
		try {
			await runTurn(h, bind);
			await runTurn(h, foreignTail);
			assert.equal(h.requests[1]!.conversationId, "conv-1", "the takeover asked for the bound conversation");
			const rec = await storeRecord(h);
			assert.equal(rec.conversationId, "conv-2", "the replacement is adopted");
			assert.equal(rec.sync?.checkpoint?.entryCount, foreignTail.length);
			assert.equal(rec.sync?.invalidReason, undefined);
			await assertFollowUpContinues(h, foreignTail, "conv-2", "suite fixed", ["set up the parser", "now fix the failing parser tests"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (non-reconciling checkpoint): the takeover rebuilds with the takeover wording and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "parser scaffolded"), answers("conv-2", "suite fixed"), answers("conv-2", "changelog updated")]);
		try {
			await runTurn(h, bind);
			// The prefix moved under the checkpoint (a context hook rewrote it).
			const tail = [user("set up the parser (rewritten)", 1), ...foreignTail.slice(1)];
			await runTurn(h, tail);
			const takeover = h.requests[1]!;
			assert.equal(takeover.conversationId, null, "a changed prefix rebuilds");
			assert.ok(promptText(takeover).includes(HANDOFF_RESUME_PROMPT));
			assert.ok(block(takeover)!.text.includes("now fix the failing parser tests"));
			assert.equal((await storeRecord(h)).sync?.checkpoint?.entryCount, tail.length);
			await assertFollowUpContinues(h, tail, "conv-2", "suite fixed", ["set up the parser", "now fix the failing parser tests"]);
		} finally {
			cleanup(h);
		}
	});
});

test("sync takeover (digestFallback latch): the digest flow ships the foreign window, the latch survives, and the follow-up continues", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness([answers("conv-1", "suite fixed"), answers("conv-1", "changelog updated")]);
		try {
			h.store.set(KEY, {
				conversationId: "conv-1",
				lastStepIdx: -1,
				lastMessageCount: 2,
				digestBoundary: "assistant:2",
				sync: { version: 1, epoch: 3, digestFallback: true },
			} as never);
			await runTurn(h, foreignTail);
			const takeover = h.requests[0]!;
			assert.equal(takeover.conversationId, "conv-1");
			assert.ok(promptText(takeover).includes(BOUND_HANDOFF_RESUME_PROMPT));
			assert.ok(block(takeover)?.uri.startsWith("urn:pi-bridge:context-digest/"));
			assert.ok(block(takeover)!.text.includes("now fix the failing parser tests"));
			const rec = await storeRecord(h);
			assert.equal(rec.sync?.digestFallback, true, "the latch survives the takeover");
			assert.equal(rec.lastMessageCount, foreignTail.length);
			await assertFollowUpContinues(h, foreignTail, "conv-1", "suite fixed", ["now fix the failing parser tests"]);
		} finally {
			cleanup(h);
		}
	});
});

// --- Churn-gate latch after a sync delivery (review round 4) ----------------
// The third consecutive changed-prefix rebuild latches digestFallback while it
// still delivers through sync. The record it writes must carry the digest
// watermark at the boundary sync confirmed, not the zeroed contract's 0, or
// the next digest-flow call re-sends delivered history (normal turn) or reads
// no window at all (foreign takeover). Each pass rewrites the root request
// (a context hook changing the prefix) to drive the real churn gate.

async function churnLatchedTakeover(h: Harness): Promise<Message[]> {
	const root = (n: number) => user(`set up the parser (rev ${n})`, 1);
	await runTurn(h, [root(0)]);
	await runTurn(h, [root(1), ownTurn("parser scaffolded", 2), user("add a lexer", 3)]);
	await runTurn(h, [root(2), ownTurn("parser scaffolded", 2), user("add a lexer", 3), ownTurn("lexer added", 4), user("add tests", 5)]);
	const tail = [
		root(3),
		ownTurn("parser scaffolded", 2),
		user("add a lexer", 3),
		ownTurn("lexer added", 4),
		user("add tests", 5),
		ownTurn("tests added", 6),
		foreignUser("now fix the failing parser tests", 7),
		foreignCall("running the suite", "call-g1", 8),
		bashResult("call-g1", "OLD-RESULT 3 failures", 9),
	];
	await runTurn(h, tail);
	assert.ok(h.logs.some((l) => l.event === "sync-churn-fallback"), "the third changed-prefix rebuild latched the churn gate");
	const takeover = h.requests[3]!;
	assert.equal(block(takeover)?.uri, HISTORY_URI, "the latching takeover still delivered through sync");
	assert.ok(block(takeover)!.text.includes("OLD-RESULT 3 failures"));
	const rec = await storeRecord(h);
	assert.equal(rec.sync?.digestFallback, true);
	assert.equal(rec.lastMessageCount, tail.length, "the digest watermark resumes at the delivered boundary");
	return tail;
}

const churnScripts = (): TurnScript[] => [
	answers("conv-1", "parser scaffolded"),
	answers("conv-2", "lexer added"),
	answers("conv-3", "tests added"),
	answers("conv-4", "suite fixed"),
	answers("conv-4", "next done"),
];

test("churn latch after a sync takeover: a normal follow-up does not re-send the delivered result", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness(churnScripts());
		try {
			const tail = await churnLatchedTakeover(h);
			await runTurn(h, [...tail, ownTurn("suite fixed", 10), user("now update the changelog", 11)]);
			assert.equal(h.requests.length, 5);
			const next = h.requests[4]!;
			assert.equal(next.conversationId, "conv-4");
			assert.ok(promptText(next).includes("now update the changelog"));
			assert.ok(!(block(next)?.text ?? "").includes("OLD-RESULT"), "the delivered foreign result is not re-sent");
			assert.ok(!(block(next)?.text ?? "").includes("now fix the failing parser tests"));
		} finally {
			cleanup(h);
		}
	});
});

test("churn latch after a sync takeover: a second foreign takeover ships only its new window", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const h = harness(churnScripts());
		try {
			const tail = await churnLatchedTakeover(h);
			const second = [
				...tail,
				ownTurn("suite fixed", 10),
				foreignUser("now run the linter", 11),
				foreignCall("linting", "call-g2", 12),
				bashResult("call-g2", "NEW-RESULT 2 lint errors", 13),
			];
			await runTurn(h, second);
			assert.equal(h.requests.length, 5);
			const takeover = h.requests[4]!;
			assert.equal(takeover.conversationId, "conv-4");
			assert.ok(promptText(takeover).includes(BOUND_HANDOFF_RESUME_PROMPT), "a foreign takeover, not the plain resume");
			assert.ok(block(takeover)?.text.includes("NEW-RESULT 2 lint errors"), "the new foreign result ships");
			assert.ok(!block(takeover)!.text.includes("OLD-RESULT"), "the delivered window is not re-sent");
		} finally {
			cleanup(h);
		}
	});
});

function toolUseTurn(callId: string, name: string, ts = 4000): Message {
	return {
		role: "assistant",
		content: [{ type: "toolCall", id: callId, name, arguments: {} }],
		api: "agy-bridge" as never,
		provider: "antigravity",
		model: model.id,
		usage: zeroUsage(),
		stopReason: "toolUse",
		timestamp: ts,
	} as unknown as Message;
}

function toolResultMsg(callId: string, toolName: string, text: string, ts = 5000): Message {
	return {
		role: "toolResult",
		toolCallId: callId,
		toolName,
		content: [{ type: "text", text }],
		isError: false,
		timestamp: ts,
	} as unknown as Message;
}

test("sync continuation: prefix trimmed mid-turn invalidates instead of checkpointing stale conversation", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1", response: "saw alpha" },
			{ conversationId: "conv-1", response: "saw beta", parkCall: { id: "c1", name: "read", args: { path: "beta.txt" } } },
			{ conversationId: "conv-2", response: "fresh answer" },
		]);
		try {
			// Turn 1 establishes a warm sync session on conv-1.
			await runTurn(h, [user("read alpha", 1)], SYS);
			// Turn 2 parks on a bridge tool call (read beta.txt) inside conv-1.
			await runTurn(h, [user("read alpha", 1), ownTurn("saw alpha", 2), user("read beta", 3)], SYS);

			// Before the continuation settles, a context-paging extension trims
			// Turn 1 out of context.messages and inserts a paging notice.
			const trimmedContinuation: Message[] = [
				user("[Context paging notice: older turns evicted]", 3500),
				user("read beta", 3),
				toolUseTurn("c1", "read", 4000),
				toolResultMsg("c1", "read", "beta contents", 5000),
			];
			await runTurn(h, trimmedContinuation, SYS);

			const settles = h.logs.filter((l) => l.event === "sync-settle");
			const contSettle = settles[settles.length - 1]?.data as { settled?: string; reason?: string } | undefined;
			assert.equal(contSettle?.settled, "invalidated", "diverged continuation must invalidate, not terminalize");
			assert.equal(contSettle?.reason, "changed-inflight-prefix");

			const recAfterCont = await readRecord(h);
			assert.equal(
				(recAfterCont.sync as { invalidReason?: string } | undefined)?.invalidReason,
				"changed-inflight-prefix",
				"invalidReason persists for the next user turn",
			);

			// Turn 3 must rebuild a fresh ACP conversation from the trimmed
			// transcript instead of continuing warm on the stale conv-1.
			await runTurn(h, [...trimmedContinuation, ownTurn("saw beta", 6000), user("next question", 7000)], SYS);

			assert.equal(h.requests.length, 3, "turn 3 dispatched a fresh run");
			const turn3Req = h.requests[2]!;
			assert.equal(turn3Req.conversationId, null, "turn 3 rebuilt a fresh conversation");
			assert.ok(turn3Req.contextBlock?.text.includes("read beta"), "trimmed history includes beta turn");
			assert.ok(!turn3Req.contextBlock?.text.includes("read alpha"), "evicted alpha turn is absent from rebuilt history");
			assert.ok(!h.logs.some((l) => l.event === "sync-churn-fallback"), "changed-inflight-prefix does not trip churn gate");

			const recAfterTurn3 = await readRecord(h);
			assert.equal(recAfterTurn3.conversationId, "conv-2", "session adopted the rebuilt conversation");
		} finally {
			cleanup(h);
		}
	});
});

test("sync continuation: intact prefix still settles terminal and continues warm", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1", response: "saw alpha" },
			{ conversationId: "conv-1", response: "saw beta", parkCall: { id: "c1", name: "read", args: { path: "beta.txt" } } },
			{ conversationId: "conv-1", response: "warm answer" },
		]);
		try {
			await runTurn(h, [user("read alpha", 1)], SYS);
			await runTurn(h, [user("read alpha", 1), ownTurn("saw alpha", 2), user("read beta", 3)], SYS);

			const intactContinuation: Message[] = [
				user("read alpha", 1),
				ownTurn("saw alpha", 2),
				user("read beta", 3),
				toolUseTurn("c1", "read", 4000),
				toolResultMsg("c1", "read", "beta contents", 5000),
			];
			await runTurn(h, intactContinuation, SYS);

			const settles = h.logs.filter((l) => l.event === "sync-settle");
			const contSettle = settles[settles.length - 1]?.data as { settled?: string } | undefined;
			assert.equal(contSettle?.settled, "terminal", "intact continuation settles terminal");

			await runTurn(h, [...intactContinuation, ownTurn("saw beta", 6000), user("next question", 7000)], SYS);

			assert.equal(h.requests.length, 3);
			assert.equal(h.requests[2]!.conversationId, "conv-1", "turn 3 continues warm on conv-1");
		} finally {
			cleanup(h);
		}
	});
});

test("sync continuation: a mid-park steer still settles terminal and stays warm", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "on" }, async () => {
		const h = harness([
			{ conversationId: "conv-1", response: "saw alpha" },
			{ conversationId: "conv-1", response: "saw beta", parkCall: { id: "c1", name: "read", args: { path: "beta.txt" } } },
			{ conversationId: "conv-1", response: "steered answer" },
		]);
		try {
			await runTurn(h, [user("read alpha", 1)], SYS);
			await runTurn(h, [user("read alpha", 1), ownTurn("saw alpha", 2), user("read beta", 3)], SYS);

			// A steer typed mid-park lands right after the tool result (pi's
			// steering poll) and late-delivers into the same conversation, so
			// a new-user-during-turn plan is not divergence: settlement must
			// stay terminal and warm.
			const steeredContinuation: Message[] = [
				user("read alpha", 1),
				ownTurn("saw alpha", 2),
				user("read beta", 3),
				toolUseTurn("c1", "read", 4000),
				toolResultMsg("c1", "read", "beta contents", 5000),
				user("also read gamma", 5200),
			];
			await runTurn(h, steeredContinuation, SYS);

			const settles = h.logs.filter((l) => l.event === "sync-settle");
			const contSettle = settles[settles.length - 1]?.data as { settled?: string; reason?: string } | undefined;
			assert.equal(contSettle?.settled, "terminal", "steered continuation must stay terminal, not invalidate");

			const recAfterCont = await readRecord(h);
			assert.equal(recAfterCont.conversationId, "conv-1", "steered continuation keeps the conversation binding");
			assert.equal((recAfterCont.sync as { invalidReason?: string } | undefined)?.invalidReason, undefined, "no invalidation is persisted");

			await runTurn(h, [...steeredContinuation, ownTurn("steered answer", 6000), user("next question", 7000)], SYS);

			// Fork: the steer late-delivers into conv-1 as its own run (request
			// 3) instead of riding upstream's steering carrier.
			assert.equal(h.requests.length, 4);
			assert.equal(h.requests[2]!.conversationId, "conv-1", "the steer late-delivers into conv-1");
			assert.ok(promptText(h.requests[2]!).includes("also read gamma"));
			assert.equal(h.requests[3]!.conversationId, "conv-1", "turn 3 continues warm on conv-1 after the steer");
		} finally {
			cleanup(h);
		}
	});
});
