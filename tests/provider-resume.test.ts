// Resume turns (issue #8): when pi retries after a failed attempt, pi core
// drops the failed attempt from the projected context (context_edit with
// replacement:null, agent-session.js _omitRecoveryAttempt). The transcript
// then ends in a toolResult or assistant message with no live agy turn:
// extractUserPrompt returns null, nothing is pending or late, and the fresh
// pass used to hard-error "No user message to send to agy.", an error pi
// does not retry, stalling unattended sessions for hours. With a bound
// conversation, agy already holds the task history, so the provider must
// re-open it with a synthetic resume prompt instead.
//
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import {
	normalizeContext,
	type Api,
	type AssistantMessage,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
	ToolRoundTrips,
	createStreamSimple,
	BOUND_HANDOFF_RESUME_PROMPT,
	DIGEST_PREAMBLE,
	FRESH_DIGEST_PREAMBLE,
	HANDOFF_RESUME_PROMPT,
	RESUME_PROMPT,
	STREAM_JSON_PROMPT_CAP,
	buildContextDigestResult,
	rotateSessionOnCompaction,
} from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import type {
	StreamDriver,
	DriverActivity,
	DriverTurnRequest,
} from "../src/driver.js";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.6 Flash (Medium)",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

function tmpStorePath(): string {
	return path.join(
		fs.mkdtempSync(path.join(os.tmpdir(), "agy-resume-")),
		"sessions.json",
	);
}

/** Fake driver whose OK outcome binds a conversation id, so the first turn
 *  establishes a binding the resume turn can re-open. */
function fakeDriver(
	seen: { opts?: DriverTurnRequest },
	conversationId?: string,
) {
	const fakeHandle = {
		id: "fake-turn",
		outcome: Promise.resolve({
			status: "OK" as const,
			response: "ok",
			finished: true,
			aborted: false,
			conversationId,
		}),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	};
	return {
		get activeHandle() {
			return fakeHandle;
		},
		kickIdle: () => {},
		reentry: () => null,
		run: async (opts: DriverTurnRequest) => {
			seen.opts = opts;
			return fakeHandle;
		},
	} as unknown as StreamDriver;
}

function toolResultMessage(
	callId: string,
	text: string,
	isError = false,
): Message {
	return {
		role: "toolResult",
		toolCallId: callId,
		content: [{ type: "text", text }],
		isError,
		timestamp: Date.now(),
	} as unknown as Message;
}

function assistantMessage(text: string, provider = "antigravity"): Message {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		provider,
		timestamp: Date.now(),
	} as unknown as Message;
}

function makeStreamSimple(
	driver: StreamDriver,
	rt: ToolRoundTrips,
	store: SessionStore,
	engine?: "stream-json" | "acp",
) {
	return createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver,
		...(engine === "acp" ? { acpDriver: driver, engine: "acp" as const } : {}),
		roundTrips: rt,
	});
}

async function collect(
	stream: ReturnType<ReturnType<typeof createStreamSimple>>,
): Promise<AssistantMessage[]> {
	const errors: AssistantMessage[] = [];
	for await (const ev of stream) {
		if (ev.type === "error") errors.push(ev.error);
	}
	return errors;
}

const options = {
	cwd: process.cwd(),
	sessionId: "resume-test",
} as unknown as SimpleStreamOptions;

/** Run a binding turn (plain user message) so the store holds a conversation,
 *  then run the retry-shaped context against the same store. Returns the
 *  second pass's driver request and errors. */
async function bindThenRetry(
	engine: "stream-json" | "acp" | undefined,
	retryMessages: Message[],
	configure?: (env: NodeJS.ProcessEnv) => void,
): Promise<{ seen: { opts?: DriverTurnRequest }; errors: AssistantMessage[] }> {
	const seen: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const rt = new ToolRoundTrips(fakeDriver(seen));
	const streamSimple = makeStreamSimple(
		fakeDriver(seen, "conv-1"),
		rt,
		store,
		engine,
	);

	const bindErrors = await collect(
		streamSimple(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(bindErrors.length, 0);
	assert.equal(seen.opts?.conversationId, null); // fresh binding turn starts unbound
	seen.opts = undefined;

	if (configure) {
		configure(process.env);
		try {
			const errors = await collect(
				streamSimple(
					model,
					normalizeContext({
						systemPrompt: undefined,
						messages: retryMessages,
					}),
					options,
				),
			);
			return { seen, errors };
		} finally {
			delete process.env.AGY_DIGEST;
		}
	}
	const errors = await collect(
		streamSimple(
			model,
			normalizeContext({ systemPrompt: undefined, messages: retryMessages }),
			options,
		),
	);
	return { seen, errors };
}

test("resume: toolResult tail after a retry-dropped attempt re-opens the bound conversation", async () => {
	const { seen, errors } = await bindThenRetry(undefined, [
		{ role: "user", content: "do the task", timestamp: Date.now() } as Message,
		assistantMessage("let me call the tool"),
		toolResultMessage("call-x", "TOOL OUTPUT"),
	]);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts, "driver.run was called");
	assert.equal(seen.opts.conversationId, "conv-1");
	assert.match(
		seen.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
	assert.match(seen.opts.prompt, /Do not repeat completed actions/);
	// The original user prompt is not re-sent.
	assert.equal(seen.opts.prompt.includes("do the task"), false);
});

test("resume: assistant tail also resumes", async () => {
	const { seen, errors } = await bindThenRetry(undefined, [
		{ role: "user", content: "do the task", timestamp: Date.now() } as Message,
		assistantMessage("partial answer before the failure"),
	]);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(seen.opts.conversationId, "conv-1");
	assert.match(
		seen.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
});

test("resume: same fix on the ACP engine", async () => {
	const { seen, errors } = await bindThenRetry("acp", [
		{ role: "user", content: "do the task", timestamp: Date.now() } as Message,
		assistantMessage("let me call the tool"),
		toolResultMessage("call-x", "TOOL OUTPUT"),
	]);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(seen.opts.conversationId, "conv-1");
	assert.match(
		seen.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
});

test("resume: without a bound conversation a toolResult tail seeds a fresh conversation", async () => {
	const seen: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const rt = new ToolRoundTrips(fakeDriver(seen));
	const streamSimple = makeStreamSimple(fakeDriver(seen), rt, store);
	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [
			{ role: "user", content: "do the task", timestamp: Date.now() },
			assistantMessage("let me call the tool"),
			toolResultMessage("call-x", "TOOL OUTPUT"),
		],
	});
	const errors = await collect(streamSimple(model, context, options));
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(seen.opts.conversationId, null);
	// The unbound conversation holds nothing: own-provider turns ship too.
	assert.ok(seen.opts.prompt.includes("let me call the tool"));
	assert.ok(seen.opts.prompt.includes("TOOL OUTPUT"));
	assert.ok(seen.opts.prompt.endsWith(HANDOFF_RESUME_PROMPT));
});

test("resume: empty transcript still errors", async () => {
	const seen: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const rt = new ToolRoundTrips(fakeDriver(seen));
	const streamSimple = makeStreamSimple(fakeDriver(seen, "conv-1"), rt, store);
	// Bind first.
	await collect(
		streamSimple(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	seen.opts = undefined;
	const errors = await collect(
		streamSimple(
			model,
			normalizeContext({ systemPrompt: undefined, messages: [] }),
			options,
		),
	);
	assert.equal(seen.opts, undefined);
	assert.equal(errors.length, 1);
	assert.equal(errors[0].errorMessage, "No user message to send to agy.");
});

/** Park a bridge call, then fail it the way the abort/timeout/recycle paths
 *  do, settling the park rejection. */
async function parkAndFail(
	rt: ToolRoundTrips,
	callId: string,
	name: string,
	reason: string,
): Promise<void> {
	const settled = rt
		.onToolCall(callId, name, {}, new AbortController().signal)
		.then(
			() => "resolved",
			(err: unknown) => (err instanceof Error ? err.message : "rejected"),
		);
	rt.failAll(reason);
	await settled;
}

test("resume: a late tool result present means no resume text (late delivery wins)", async () => {
	const seen1: { opts?: DriverTurnRequest } = {};
	const seen2: { opts?: DriverTurnRequest } = {};
	const driver1 = fakeDriver(seen1, "conv-1");
	const driver2 = fakeDriver(seen2);
	const store = new SessionStore(tmpStorePath());
	const rt = new ToolRoundTrips(driver1);
	await parkAndFail(rt, "call-1", "AskClaude", "expired");
	const streamSimple = makeStreamSimple(driver1, rt, store);
	await collect(
		streamSimple(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	// Retry-shaped tail plus a deliverable tombstone: late delivery, no resume.
	const errors = await collect(
		makeStreamSimple(driver2, rt, store)(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					assistantMessage("let me call the tool"),
					toolResultMessage("call-x", "TOOL OUTPUT"),
					toolResultMessage("call-1", "LATE OUTPUT"),
				],
			}),
			options,
		),
	);
	assert.equal(errors.length, 0);
	assert.ok(seen2.opts);
	assert.match(seen2.opts.prompt, /Late tool delivery/);
	assert.match(seen2.opts.prompt, /LATE OUTPUT/);
	assert.equal(
		seen2.opts.prompt.includes("previous attempt of this turn failed"),
		false,
	);
});

test("resume: digest is skipped on the resume turn", async () => {
	// The tool result sits past the watermark, so a bound digest built here
	// would be non-empty; without the resume gate this prompt would carry
	// DIGEST_PREAMBLE. (An other-provider turn in the window is the
	// cross-provider failover case below, which does ship the digest.)
	const { seen, errors } = await bindThenRetry(
		undefined,
		[
			{
				role: "user",
				content: "do the task",
				timestamp: Date.now(),
			} as Message,
			assistantMessage("let me call the tool"),
			toolResultMessage("call-x", "TOOL OUTPUT"),
		],
		(env) => {
			env.AGY_DIGEST = "1";
		},
	);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(seen.opts.prompt.includes(DIGEST_PREAMBLE), false);
	assert.equal(seen.opts.contextBlock, undefined);
});

test("digest control: the same transcript with a user tail does carry the digest", async () => {
	const { seen, errors } = await bindThenRetry(
		undefined,
		[
			{
				role: "user",
				content: "do the task",
				timestamp: Date.now(),
			} as Message,
			assistantMessage("compaction summary from pi", "other"),
			{ role: "user", content: "follow-up", timestamp: Date.now() } as Message,
		],
		(env) => {
			env.AGY_DIGEST = "1";
		},
	);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(seen.opts.prompt.includes(DIGEST_PREAMBLE), true);
});

/** Driver whose first turn emits one bridge_call (parks the provider) and
 *  never settles an outcome. snapshot() reports the live conversation, the
 *  way a parked stream-json/ACP turn does. */
function parkingDriver(
	seen: { opts?: DriverTurnRequest },
	conversationId?: string,
) {
	const activities: DriverActivity[] = [
		{ type: "bridge_call", callId: "call-1", name: "AskClaude", args: {} },
	];
	const fakeHandle = {
		id: "park-turn",
		outcome: new Promise<never>(() => {}),
		next: async (): Promise<DriverActivity | null> =>
			activities.shift() ?? null,
		pushExternal: (_a: DriverActivity) => {},
	};
	return {
		get activeHandle() {
			return fakeHandle;
		},
		kickIdle: () => {},
		reentry: () => null,
		run: async (opts: DriverTurnRequest) => {
			seen.opts = opts;
			return fakeHandle;
		},
		snapshot: () => ({ state: "busy", conversationId, stats: {} }),
	} as unknown as StreamDriver;
}

/** Stream-json session key used by every test here (options.sessionId +
 *  stream-json scope). */
const STORE_KEY = "sid:resume-test";

test("resume: a first turn that parks then dies still leaves a binding for the retry", async () => {
	const seen1: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const parking = parkingDriver(seen1, "conv-park");
	const stream1 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: parking,
		roundTrips: new ToolRoundTrips(parking),
	});
	const pass1Errors = await collect(
		stream1(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(pass1Errors.length, 0);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-park");

	// Simulate the process restart: in-memory round-trips and tombstones die,
	// only the store survives. The retry-dropped tail then has a conversation
	// to resume into.
	const seen2: { opts?: DriverTurnRequest } = {};
	const rt2 = new ToolRoundTrips(fakeDriver(seen2));
	const stream2 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: fakeDriver(seen2, "conv-park"),
		roundTrips: rt2,
	});
	const errors = await collect(
		stream2(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{
						role: "user",
						content: "do the task",
						timestamp: Date.now(),
					} as Message,
					assistantMessage("let me call the tool"),
					toolResultMessage("call-1", "TOOL OUTPUT"),
				],
			}),
			options,
		),
	);
	assert.equal(errors.length, 0);
	assert.ok(seen2.opts);
	assert.equal(seen2.opts.conversationId, "conv-park");
	assert.match(
		seen2.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
});

test("resume: park without a snapshot conversation id leaves no binding, the retry seeds a fresh conversation", async () => {
	const seen1: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const parking = parkingDriver(seen1, undefined);
	const stream1 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: parking,
		roundTrips: new ToolRoundTrips(parking),
	});
	await collect(
		stream1(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(store.get(STORE_KEY), null);

	const seen2: { opts?: DriverTurnRequest } = {};
	const stream2 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: fakeDriver(seen2),
		roundTrips: new ToolRoundTrips(fakeDriver(seen2)),
	});
	const errors = await collect(
		stream2(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{
						role: "user",
						content: "do the task",
						timestamp: Date.now(),
					} as Message,
					assistantMessage("let me call the tool"),
					toolResultMessage("call-1", "TOOL OUTPUT"),
				],
			}),
			options,
		),
	);
	assert.equal(errors.length, 0);
	assert.ok(seen2.opts);
	assert.equal(seen2.opts.conversationId, null);
	assert.ok(seen2.opts.prompt.includes("do the task"));
	assert.ok(seen2.opts.prompt.endsWith(HANDOFF_RESUME_PROMPT));
});

test("resume: a park does not overwrite an existing binding", async () => {
	const seenBind: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const rt = new ToolRoundTrips(fakeDriver(seenBind));
	const streamBind = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: fakeDriver(seenBind, "conv-A"),
		roundTrips: rt,
	});
	await collect(
		streamBind(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-A");

	// Next turn parks on a DIFFERENT conversation: the record must not move.
	const parking = parkingDriver({}, "conv-park");
	const streamPark = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: parking,
		roundTrips: new ToolRoundTrips(parking),
	});
	await collect(
		streamPark(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "follow-up", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-A");
});

test("resume: an ERROR outcome after the park keeps the park-time binding", async () => {
	const seen1: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const parking = parkingDriver(seen1, "conv-park");
	const stream1 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: parking,
		roundTrips: new ToolRoundTrips(parking),
	});
	await collect(
		stream1(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-park");

	// Retry pass fails outright; the binding from the park must survive.
	const errorHandle = {
		id: "err-turn",
		outcome: Promise.resolve({
			status: "ERROR" as const,
			error: "agy died",
			finished: true,
			aborted: false,
			conversationId: "conv-park",
		}),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	};
	const errorDriver = {
		get activeHandle() {
			return errorHandle;
		},
		kickIdle: () => {},
		reentry: () => null,
		run: async () => errorHandle,
		snapshot: () => ({ state: "busy", conversationId: "conv-park", stats: {} }),
	} as unknown as StreamDriver;
	const seen2: { opts?: DriverTurnRequest } = {};
	const stream2 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: errorDriver,
		roundTrips: new ToolRoundTrips(fakeDriver(seen2)),
	});
	const retryErrors = await collect(
		stream2(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{
						role: "user",
						content: "do the task",
						timestamp: Date.now(),
					} as Message,
					assistantMessage("let me call the tool"),
					toolResultMessage("call-1", "TOOL OUTPUT"),
				],
			}),
			options,
		),
	);
	assert.equal(retryErrors.length, 1);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-park");

	// A later retry still has the conversation to resume into.
	const seen3: { opts?: DriverTurnRequest } = {};
	const stream3 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: fakeDriver(seen3, "conv-park"),
		roundTrips: new ToolRoundTrips(fakeDriver(seen3)),
	});
	const errors = await collect(
		stream3(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{
						role: "user",
						content: "do the task",
						timestamp: Date.now(),
					} as Message,
					assistantMessage("let me call the tool"),
					toolResultMessage("call-1", "TOOL OUTPUT"),
				],
			}),
			options,
		),
	);
	assert.equal(errors.length, 0);
	assert.ok(seen3.opts);
	assert.equal(seen3.opts.conversationId, "conv-park");
	assert.match(
		seen3.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
});

test("resume: a deadline kill of a turn that parked keeps the binding and the retryable timeout error", async () => {
	const seen1: { opts?: DriverTurnRequest } = {};
	const store = new SessionStore(tmpStorePath());
	const parking = parkingDriver(seen1, "conv-park");
	const stream1 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: parking,
		roundTrips: new ToolRoundTrips(parking),
	});
	await collect(
		stream1(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "do the task", timestamp: Date.now() },
				],
			}),
			options,
		),
	);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-park");

	// The parked turn then hits the overall cap. modelOutputSeen proves the
	// turn worked, so this must NOT take the poisoned-resume branch (which
	// would delete the binding and replace the retryable timeout message with
	// "conversation is dead").
	const deadlineHandle = {
		id: "deadline-turn",
		outcome: Promise.resolve({
			status: "ERROR" as const,
			error: "agy exceeded the 15m turn timeout",
			finished: true,
			aborted: false,
			conversationId: "conv-park",
			deadline: "timeout" as const,
			sawResult: false,
			modelOutputSeen: true,
		}),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	};
	const deadlineDriver = {
		get activeHandle() {
			return deadlineHandle;
		},
		kickIdle: () => {},
		reentry: () => null,
		run: async () => deadlineHandle,
		snapshot: () => ({ state: "busy", conversationId: "conv-park", stats: {} }),
	} as unknown as StreamDriver;
	const seen2: { opts?: DriverTurnRequest } = {};
	const stream2 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: deadlineDriver,
		roundTrips: new ToolRoundTrips(fakeDriver(seen2)),
	});
	const retryMessages: Message[] = [
		{ role: "user", content: "do the task", timestamp: Date.now() } as Message,
		assistantMessage("let me call the tool"),
		toolResultMessage("call-1", "TOOL OUTPUT"),
	];
	const retryErrors = await collect(
		stream2(
			model,
			normalizeContext({ systemPrompt: undefined, messages: retryMessages }),
			options,
		),
	);
	assert.equal(retryErrors.length, 1);
	assert.match(retryErrors[0].errorMessage ?? "", /turn timeout/);
	assert.equal(store.get(STORE_KEY)?.conversationId, "conv-park");

	// The next retry resumes into conv-park instead of hard-erroring.
	const seen3: { opts?: DriverTurnRequest } = {};
	const stream3 = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: fakeDriver(seen3, "conv-park"),
		roundTrips: new ToolRoundTrips(fakeDriver(seen3)),
	});
	const errors = await collect(
		stream3(
			model,
			normalizeContext({ systemPrompt: undefined, messages: retryMessages }),
			options,
		),
	);
	assert.equal(errors.length, 0);
	assert.ok(seen3.opts);
	assert.equal(seen3.opts.conversationId, "conv-park");
	assert.match(
		seen3.opts.prompt,
		/previous attempt of this turn failed and was discarded/,
	);
});

test("resume: an image-only user tail does not resume (images ride normally)", async () => {
	const { seen, errors } = await bindThenRetry(undefined, [
		{
			role: "user",
			content: [{ type: "image", data: "aGVsbG8=", mimeType: "image/png" }],
			timestamp: Date.now(),
		} as unknown as Message,
	]);
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.equal(
		seen.opts.prompt.includes("previous attempt of this turn failed"),
		false,
	);
	assert.equal(seen.opts.images?.length, 1);
});

// --- Cross-provider handoff ---------------------------------------------------
//
// A session driven by another provider fails over to antigravity mid-turn
// (observed live: google-ai-ultra hit a 429 after tool calls and an extension
// switched the model for pi's automatic retry). pi's retry drops the failed
// assistant message, so the transcript ends in a toolResult (or assistant)
// message, and the session has never bound an agy conversation. The provider
// must seed a fresh conversation with the whole session history and a
// takeover prompt instead of the unretryable "No user message" error.

const FOREIGN = "google-ai-ultra";

function foreignToolCall(text: string, callId: string, ts: number): Message {
	return {
		role: "assistant",
		content: [
			{ type: "text", text },
			{ type: "toolCall", id: callId, name: "bash", arguments: { command: "npm test" } },
		],
		provider: FOREIGN,
		api: "google-generative-ai",
		model: "gemini-4-neon",
		stopReason: "toolUse",
		timestamp: ts,
	} as unknown as Message;
}

function bashToolResult(callId: string, text: string, ts: number): Message {
	return {
		role: "toolResult",
		toolCallId: callId,
		toolName: "bash",
		content: [{ type: "text", text }],
		isError: false,
		timestamp: ts,
	} as unknown as Message;
}

function foreignText(text: string, ts: number): Message {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		provider: FOREIGN,
		api: "google-generative-ai",
		model: "gemini-4-neon",
		stopReason: "stop",
		timestamp: ts,
	} as unknown as Message;
}

async function withEnv<T>(env: Record<string, string>, fn: () => Promise<T>): Promise<T> {
	const prev: Record<string, string | undefined> = {};
	for (const [k, v] of Object.entries(env)) {
		prev[k] = process.env[k];
		process.env[k] = v;
	}
	try {
		return await fn();
	} finally {
		for (const [k, v] of Object.entries(prev)) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	}
}

/** Capturing driver: every run() request is recorded; each OK outcome binds
 *  the given conversation id. */
function recordingDriver(requests: DriverTurnRequest[], conversationId: string) {
	const handle = () => ({
		id: `turn-${requests.length}`,
		outcome: Promise.resolve({
			status: "OK" as const,
			response: "ok",
			finished: true,
			aborted: false,
			conversationId,
		}),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	});
	let current = handle();
	return {
		get activeHandle() {
			return current;
		},
		kickIdle: () => {},
		reentry: () => null,
		run: async (opts: DriverTurnRequest) => {
			requests.push(opts);
			current = handle();
			return current;
		},
	} as unknown as StreamDriver;
}

for (const engine of ["stream-json", "acp"] as const) {
	/** The digest the request carried, wherever the engine puts it. */
	const digestOf = (req: DriverTurnRequest): string =>
		engine === "acp" ? (req.contextBlock?.text ?? "") : req.prompt;

	test(`[${engine}] cross-provider handoff: unbound toolResult tail seeds a fresh conversation with the history and a takeover prompt`, async () => {
		// Digest off: the fresh conversation's only carrier of the task is the
		// digest, so it must ship regardless.
		await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const requests: DriverTurnRequest[] = [];
			const driver = recordingDriver(requests, "conv-h");
			const store = new SessionStore(tmpStorePath());
			const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), store, engine);
			const t = Date.now();
			const errors = await collect(
				streamSimple(
					model,
					normalizeContext({
						systemPrompt: undefined,
						messages: [
							{ role: "user", content: "fix the failing parser tests", timestamp: t } as Message,
							foreignToolCall("running the suite", "call-g1", t + 1),
							bashToolResult("call-g1", "3 failures in parser.test.ts", t + 2),
						],
					}),
					{ ...options, sessionId: `handoff-tool-${engine}` } as unknown as SimpleStreamOptions,
				),
			);
			assert.deepEqual(errors, []);
			assert.equal(requests.length, 1);
			const req = requests[0];
			assert.equal(req.conversationId, null);
			const digest = digestOf(req);
			assert.ok(digest.startsWith(FRESH_DIGEST_PREAMBLE), "fresh-conversation preamble");
			assert.equal(digest.includes(DIGEST_PREAMBLE), false, "bound preamble would claim history agy lacks");
			assert.match(digest, /\[earlier user message\]\nfix the failing parser tests/);
			assert.match(digest, /\[assistant turn from google-ai-ultra\]\nrunning the suite\n\[tool call: bash\(/);
			// includeLast: the trailing toolResult ships in the digest.
			assert.match(digest, /\[tool result: bash\]\n3 failures in parser\.test\.ts/);
			if (engine === "acp") assert.equal(req.prompt, HANDOFF_RESUME_PROMPT);
			else assert.ok(req.prompt.endsWith(HANDOFF_RESUME_PROMPT));
			assert.equal(store.get(`sid:handoff-tool-${engine}${engine === "acp" ? "@acp" : ""}`)?.conversationId, "conv-h");
		});
	});

	test(`[${engine}] cross-provider handoff: unbound assistant tail also seeds a fresh conversation`, async () => {
		await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
			const requests: DriverTurnRequest[] = [];
			const driver = recordingDriver(requests, "conv-h");
			const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), engine);
			const t = Date.now();
			const errors = await collect(
				streamSimple(
					model,
					normalizeContext({
						systemPrompt: undefined,
						messages: [
							{ role: "user", content: "summarize the design doc", timestamp: t } as Message,
							foreignText("partial summary before the 429", t + 1),
						],
					}),
					{ ...options, sessionId: `handoff-asst-${engine}` } as unknown as SimpleStreamOptions,
				),
			);
			assert.deepEqual(errors, []);
			assert.equal(requests.length, 1);
			assert.equal(requests[0].conversationId, null);
			const digest = digestOf(requests[0]);
			assert.ok(digest.startsWith(FRESH_DIGEST_PREAMBLE));
			assert.match(digest, /summarize the design doc/);
			assert.match(digest, /\[assistant turn from google-ai-ultra\]\npartial summary before the 429/);
			assert.ok(requests[0].prompt.endsWith(HANDOFF_RESUME_PROMPT));
		});
	});

	test(`[${engine}] cross-provider handoff: the next user turn resumes the bound conversation without re-shipping the digest`, async () => {
		await withEnv({ AGY_DIGEST: "1", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const requests: DriverTurnRequest[] = [];
			const driver = recordingDriver(requests, "conv-h");
			const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), engine);
			const opts = { ...options, sessionId: `handoff-next-${engine}` } as unknown as SimpleStreamOptions;
			const t = Date.now();
			const handoff: Message[] = [
				{ role: "user", content: "fix the failing parser tests", timestamp: t } as Message,
				foreignToolCall("running the suite", "call-g1", t + 1),
				bashToolResult("call-g1", "3 failures in parser.test.ts", t + 2),
			];
			assert.deepEqual(await collect(streamSimple(model, normalizeContext({ systemPrompt: undefined, messages: handoff }), opts)), []);
			const next: Message[] = [
				...handoff,
				assistantMessage("fixed the parser; all tests pass"),
				{ role: "user", content: "now update the changelog", timestamp: t + 4 } as Message,
			];
			assert.deepEqual(await collect(streamSimple(model, normalizeContext({ systemPrompt: undefined, messages: next }), opts)), []);
			assert.equal(requests.length, 2);
			const req = requests[1];
			assert.equal(req.conversationId, "conv-h");
			assert.equal(req.prompt, "now update the changelog");
			assert.equal(req.contextBlock, undefined);
		});
	});
}

function ownToolCall(text: string, callId: string, ts: number): Message {
	return {
		role: "assistant",
		content: [
			{ type: "text", text },
			{ type: "toolCall", id: callId, name: "bash", arguments: { command: "npm test" } },
		],
		provider: "antigravity",
		api: "agy-bridge",
		model: "gemini-flash",
		stopReason: "toolUse",
		timestamp: ts,
	} as unknown as Message;
}

function ownText(text: string, ts: number): Message {
	return { ...(assistantMessage(text) as object), timestamp: ts } as unknown as Message;
}

/** Run each transcript as one pass against one store and recording driver
 *  (every OK outcome binds conv-1). Fixed timestamps keep the stored digest
 *  boundary trusted across passes, so the window starts at the watermark. */
async function runPasses(
	engine: "stream-json" | "acp",
	sessionId: string,
	passes: Message[][],
): Promise<{ requests: DriverTurnRequest[]; errors: AssistantMessage[][] }> {
	const requests: DriverTurnRequest[] = [];
	const driver = recordingDriver(requests, "conv-1");
	const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), engine);
	const opts = { ...options, sessionId } as unknown as SimpleStreamOptions;
	const errors: AssistantMessage[][] = [];
	for (const messages of passes) {
		errors.push(await collect(streamSimple(model, normalizeContext({ systemPrompt: undefined, messages }), opts)));
	}
	return { requests, errors };
}

for (const engine of ["stream-json", "acp"] as const) {
	const digestOf = (req: DriverTurnRequest): string =>
		engine === "acp" ? (req.contextBlock?.text ?? "") : req.prompt;
	const T = 1_700_000_000_000;
	const bind: Message[] = [{ role: "user", content: "set up the parser", timestamp: T } as Message];
	// Bound session: agy served the first turn, then another provider served
	// a user turn with tool calls and failed (its failed attempt dropped by
	// pi's retry), and the session failed over back to antigravity.
	const foreignTail: Message[] = [
		...bind,
		ownText("parser scaffolded", T + 1),
		{ role: "user", content: "now fix the failing parser tests", timestamp: T + 2 } as Message,
		foreignToolCall("running the suite", "call-g1", T + 3),
		bashToolResult("call-g1", "3 failures in parser.test.ts", T + 4),
	];

	test(`[${engine}] bound failover: a foreign window since the watermark ships the bound digest with a takeover prompt`, async () => {
		await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const { requests, errors } = await runPasses(engine, `bound-foreign-${engine}`, [bind, foreignTail]);
			assert.deepEqual(errors, [[], []]);
			assert.equal(requests.length, 2);
			const req = requests[1];
			assert.equal(req.conversationId, "conv-1");
			const digest = digestOf(req);
			// Bound preamble: agy's own turns ARE in its history.
			assert.ok(digest.startsWith(DIGEST_PREAMBLE), "bound preamble");
			assert.match(digest, /\[earlier user message\]\nnow fix the failing parser tests/);
			assert.match(digest, /\[assistant turn from google-ai-ultra\]\nrunning the suite\n\[tool call: bash\(/);
			assert.match(digest, /\[tool result: bash\]\n3 failures in parser\.test\.ts/);
			// agy's own turn is already in its conversation: not re-sent.
			assert.equal(digest.includes("parser scaffolded"), false);
			if (engine === "acp") {
				assert.equal(req.prompt, BOUND_HANDOFF_RESUME_PROMPT);
				// session/load failure lands in an empty conversation: the
				// as-if-fresh variant carries the whole history, own turns
				// included, with the fresh takeover prompt.
				assert.ok(req.fallback?.prompt.endsWith(HANDOFF_RESUME_PROMPT));
				const fb = req.fallback?.contextBlock?.text ?? "";
				assert.ok(fb.startsWith(FRESH_DIGEST_PREAMBLE));
				assert.match(fb, /parser scaffolded/);
				assert.match(fb, /3 failures in parser\.test\.ts/);
			} else {
				assert.ok(req.prompt.endsWith(BOUND_HANDOFF_RESUME_PROMPT));
				assert.equal(req.fallback, undefined);
			}
			assert.equal(req.prompt.includes(RESUME_PROMPT), false);
		});
	});

	test(`[${engine}] bound failover: the next user turn does not re-ship the foreign window`, async () => {
		await withEnv({ AGY_DIGEST: "1", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const next: Message[] = [
				...foreignTail,
				ownText("fixed the three failures", T + 5),
				{ role: "user", content: "now update the changelog", timestamp: T + 6 } as Message,
			];
			const { requests, errors } = await runPasses(engine, `bound-foreign-next-${engine}`, [bind, foreignTail, next]);
			assert.deepEqual(errors, [[], [], []]);
			assert.equal(requests.length, 3);
			assert.equal(requests[2].conversationId, "conv-1");
			assert.equal(requests[2].prompt, "now update the changelog");
			assert.equal(requests[2].contextBlock, undefined);
		});
	});

	test(`[${engine}] bound resume: an agy-only window keeps the plain resume prompt and no digest`, async () => {
		// Digest ON and a trusted watermark: the window holds agy's own turns,
		// a user message agy answered, and the result of agy's own tool call
		// (a bound digest of it would be non-empty).
		await withEnv({ AGY_DIGEST: "1", AGY_SYSTEM_PROMPT: "off" }, async () => {
			const agyOnly: Message[] = [
				...bind,
				ownText("parser scaffolded", T + 1),
				{ role: "user", content: "now fix the failing parser tests", timestamp: T + 2 } as Message,
				ownToolCall("running the suite", "call-a1", T + 3),
				bashToolResult("call-a1", "3 failures in parser.test.ts", T + 4),
				// Assistant tail: a toolResult tail answering agy's own call is
				// the park-continuation path, not the retry resume.
				ownText("two of three fixed", T + 5),
			];
			const { requests, errors } = await runPasses(engine, `bound-own-${engine}`, [bind, agyOnly]);
			assert.deepEqual(errors, [[], []]);
			assert.equal(requests.length, 2);
			assert.equal(requests[1].conversationId, "conv-1");
			assert.equal(requests[1].prompt, RESUME_PROMPT);
			assert.equal(requests[1].contextBlock, undefined);
		});
	});
}

test("cross-provider handoff: an ephemeral helper call with an unbound toolResult tail still errors", async () => {
	const requests: DriverTurnRequest[] = [];
	const driver = recordingDriver(requests, "conv-h");
	const store = new SessionStore(tmpStorePath());
	const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), store);
	const t = Date.now();
	const errors = await collect(
		streamSimple(
			model,
			normalizeContext({
				systemPrompt: undefined,
				messages: [
					{ role: "user", content: "fix the failing parser tests", timestamp: t } as Message,
					foreignToolCall("running the suite", "call-g1", t + 1),
					bashToolResult("call-g1", "3 failures in parser.test.ts", t + 2),
				],
			}),
			{ ...options, sessionId: "handoff-ephemeral", cacheRetention: "none" } as unknown as SimpleStreamOptions,
		),
	);
	assert.equal(requests.length, 0);
	assert.equal(errors.length, 1);
	assert.equal(errors[0].errorMessage, "No user message to send to agy.");
	assert.equal(store.get("sid:handoff-ephemeral"), null);
});

// --- Review round 1 regressions ---------------------------------------------

/** Driver whose next run() can park on one bridge call (the provider's
 *  round-trip pushes it into the live handle) and whose parked turn settles
 *  OK once pi resolves that call. Every request is recorded; optionally a
 *  run simulates an ACP session/load failure by binding a replacement
 *  conversation through onSessionBound. */
class TakeoverDriver {
	requests: DriverTurnRequest[] = [];
	conv = "conv-1";
	parkNext = false;
	loadFailTo: string | undefined;
	/** Inputs a sync load-failure hook swapped in. */
	swaps: Array<{ prompt: string; contextBlock?: { uri: string; text: string } }> = [];
	rt!: ToolRoundTrips;
	#live: ReturnType<TakeoverDriver["handle"]> | null = null;
	#current: ReturnType<TakeoverDriver["handle"]> | null = null;
	handle(park: boolean, conv: string) {
		const queue: DriverActivity[] = [];
		let wake: (() => void) | null = null;
		let closed = !park;
		let settle!: (o: unknown) => void;
		const ok = {
			status: "OK" as const,
			response: "ok",
			finished: true,
			aborted: false,
			conversationId: conv,
			promptAttempted: true,
			promptTerminal: true,
		};
		const outcome = park ? new Promise((r) => (settle = r)) : Promise.resolve(ok);
		return {
			id: `turn-${this.requests.length}`,
			outcome,
			next: async (): Promise<DriverActivity | null> => {
				while (queue.length === 0) {
					if (closed) return null;
					await new Promise<void>((r) => (wake = r));
				}
				return queue.shift()!;
			},
			pushExternal: (a: DriverActivity) => {
				queue.push(a);
				wake?.();
			},
			finish: () => {
				closed = true;
				wake?.();
				settle?.(ok);
			},
		};
	}
	get activeHandle() {
		return this.#current;
	}
	kickIdle(): void {}
	reentry() {
		return this.#live;
	}
	snapshot() {
		return { state: "busy", conversationId: this.conv, stats: {} };
	}
	async run(opts: DriverTurnRequest) {
		this.requests.push(opts);
		if (this.loadFailTo && opts.conversationId) {
			const swap = opts.onSessionLoadFailed?.({ sessionId: opts.conversationId, error: "session/load failed (fake)" });
			if (swap) this.swaps.push(swap);
			this.conv = this.loadFailTo;
			this.loadFailTo = undefined;
			await opts.onSessionBound?.({ sessionId: this.conv, reused: false, fresh: true });
		}
		const park = this.parkNext;
		this.parkNext = false;
		const h = this.handle(park, this.conv);
		this.#current = h;
		if (park) {
			this.#live = h;
			setTimeout(() => {
				void this.rt.onToolCall("c-park", "bash", {}, new AbortController().signal).then(() => {
					this.#live = null;
					h.finish();
				});
			}, 0);
		}
		return h;
	}
}

function takeoverStream(engine: "stream-json" | "acp", handoff?: Set<string>) {
	const deliveries: unknown[] = [];
	const d = new TakeoverDriver();
	d.rt = new ToolRoundTrips(d as unknown as StreamDriver);
	const store = new SessionStore(tmpStorePath());
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: d as unknown as StreamDriver,
		...(engine === "acp" ? { acpDriver: d as unknown as StreamDriver, engine: "acp" as const } : { engine }),
		roundTrips: d.rt,
		onHistoryDelivered: (delivery) => deliveries.push(delivery),
		...(handoff ? { pendingCompactionHandoff: handoff } : {}),
	});
	return { d, store, streamSimple, deliveries };
}

const RT = 1_700_000_100_000;
/** The takeover's own bridge call and its result, appended by pi. */
const parkedCall: Message[] = [
	{
		role: "assistant",
		content: [{ type: "toolCall", id: "c-park", name: "bash", arguments: { command: "npm test" } }],
		provider: "antigravity",
		api: "agy-bridge",
		model: "gemini-flash",
		stopReason: "toolUse",
		timestamp: RT + 50,
	} as unknown as Message,
	bashToolResult("c-park", "all tests pass", RT + 51),
];

for (const engine of ["stream-json", "acp"] as const) {
	const bind: Message[] = [{ role: "user", content: "set up the parser", timestamp: RT } as Message];
	const foreignTail: Message[] = [
		...bind,
		ownText("parser scaffolded", RT + 1),
		{ role: "user", content: "now fix the failing parser tests", timestamp: RT + 2 } as Message,
		foreignToolCall("running the suite", "call-g1", RT + 3),
		bashToolResult("call-g1", "3 failures in parser.test.ts", RT + 4),
	];

	test(`[${engine}] a trimmed takeover reports once on delivery, not on continuation`, async () => {
		await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
			const { d, streamSimple, deliveries } = takeoverStream(engine);
			const opts = { ...options, sessionId: "trimmed-takeover" } as unknown as SimpleStreamOptions;
			const ctx = (messages: Message[]) => normalizeContext({ systemPrompt: undefined, messages });
			const messages = [...foreignTail.slice(0, -1), bashToolResult("call-g1", "x".repeat(5000), RT + 4)];
			d.parkNext = true;
			assert.deepEqual(await collect(streamSimple(model, ctx(messages), opts)), []);
			assert.deepEqual(deliveries, [{ mode: "digest", trimmed: true, takeover: true }]);
			assert.deepEqual(await collect(streamSimple(model, ctx([...messages, ...parkedCall]), opts)), []);
			assert.equal(deliveries.length, 1);
		});
	});

	test(`[${engine}] takeover steering: a bound foreign takeover that parks does not re-send the delivered user messages`, async () => {
		await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
			const { d, streamSimple, deliveries } = takeoverStream(engine);
			const opts = { ...options, sessionId: `steer-foreign-${engine}` } as unknown as SimpleStreamOptions;
			const ctx = (messages: Message[]) => normalizeContext({ systemPrompt: undefined, messages });
			assert.deepEqual(await collect(streamSimple(model, ctx(bind), opts)), []);
			d.parkNext = true;
			assert.deepEqual(await collect(streamSimple(model, ctx(foreignTail), opts)), []);
			assert.equal(d.requests.length, 2);
			assert.ok(d.requests[1].prompt.includes(BOUND_HANDOFF_RESUME_PROMPT));
			assert.deepEqual(deliveries, [{ mode: "digest", trimmed: false, takeover: true }]);
			// Continuation: the takeover's bridge call settles; no user input.
			assert.deepEqual(await collect(streamSimple(model, ctx([...foreignTail, ...parkedCall]), opts)), []);
			assert.equal(d.requests.length, 2, "no late run re-sends the digest's user messages as steers");
		});
	});

	test(`[${engine}] takeover steering: a compaction takeover that parks does not re-send the summarized user messages`, async () => {
		await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
			const handoff = new Set<string>();
			const { d, store, streamSimple } = takeoverStream(engine, handoff);
			const sessionId = `steer-compact-${engine}`;
			const opts = { ...options, sessionId } as unknown as SimpleStreamOptions;
			const ctx = (messages: Message[]) => normalizeContext({ systemPrompt: undefined, messages });
			assert.deepEqual(await collect(streamSimple(model, ctx(bind), opts)), []);
			rotateSessionOnCompaction(store, `sid:${sessionId}${engine === "acp" ? "@acp" : ""}`, handoff);
			const compacted: Message[] = [
				{
					role: "user",
					content: "The conversation history before this point was compacted into the following summary:\n\n<summary>\nscaffolded the parser\n</summary>",
					timestamp: RT + 10,
				} as Message,
				{ role: "user", content: "now fix the failing parser tests", timestamp: RT + 11 } as Message,
				foreignToolCall("running the suite", "call-g1", RT + 12),
				bashToolResult("call-g1", "3 failures in parser.test.ts", RT + 13),
			];
			d.parkNext = true;
			assert.deepEqual(await collect(streamSimple(model, ctx(compacted), opts)), []);
			assert.equal(d.requests.length, 2);
			assert.equal(d.requests[1].conversationId, null);
			assert.deepEqual(await collect(streamSimple(model, ctx([...compacted, ...parkedCall]), opts)), []);
			assert.equal(d.requests.length, 2, "no late run re-sends the digest's user messages as steers");
		});
	});
}

test("[stream-json] handoff bytes: a fresh handoff digest over the byte budget is truncated, not dropped", async () => {
	await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const requests: DriverTurnRequest[] = [];
		const driver = recordingDriver(requests, "conv-h");
		const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), "stream-json");
		const errors = await collect(
			streamSimple(
				model,
				normalizeContext({
					systemPrompt: undefined,
					messages: [
						{ role: "user", content: "translate the glossary into Japanese", timestamp: RT } as Message,
						foreignText("漢".repeat(7_500), RT + 1),
					],
				}),
				{ ...options, sessionId: "bytes-fresh" } as unknown as SimpleStreamOptions,
			),
		);
		assert.deepEqual(errors, []);
		const prompt = requests[0].prompt;
		assert.ok(prompt.includes(FRESH_DIGEST_PREAMBLE), "the handoff digest shipped");
		assert.ok(prompt.includes("translate the glossary into Japanese"), "the request survives the cut");
		assert.ok(prompt.includes("漢".repeat(100)), "the newest history is kept as a tail slice");
		assert.ok(prompt.endsWith(HANDOFF_RESUME_PROMPT));
		assert.ok(Buffer.byteLength(prompt, "utf8") <= STREAM_JSON_PROMPT_CAP);
	});
});

test("[stream-json] handoff bytes: a bound foreign window over the byte budget is truncated, not dropped", async () => {
	await withEnv({ AGY_DIGEST: "0", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const bind: Message[] = [{ role: "user", content: "set up the glossary", timestamp: RT } as Message];
		const { requests, errors } = await runPasses("stream-json", "bytes-bound", [
			bind,
			[
				...bind,
				ownText("glossary scaffolded", RT + 1),
				{ role: "user", content: "translate the glossary into Japanese", timestamp: RT + 2 } as Message,
				foreignText("漢".repeat(7_500), RT + 3),
			],
		]);
		assert.deepEqual(errors, [[], []]);
		const prompt = requests[1].prompt;
		assert.equal(requests[1].conversationId, "conv-1");
		assert.ok(prompt.includes(DIGEST_PREAMBLE), "the foreign window shipped");
		assert.ok(prompt.includes("translate the glossary into Japanese"));
		assert.ok(prompt.endsWith(BOUND_HANDOFF_RESUME_PROMPT));
		assert.ok(Buffer.byteLength(prompt, "utf8") <= STREAM_JSON_PROMPT_CAP);
	});
});

test("[acp] handoff digest: the latest user request survives a char-budget cut", async () => {
	await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
		const requests: DriverTurnRequest[] = [];
		const driver = recordingDriver(requests, "conv-h");
		const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), "acp");
		const errors = await collect(
			streamSimple(
				model,
				normalizeContext({
					systemPrompt: undefined,
					messages: [
						{ role: "user", content: "audit the release notes", timestamp: RT } as Message,
						foreignText("x".repeat(30_000), RT + 1),
						foreignToolCall("checking the changelog", "call-g1", RT + 2),
						bashToolResult("call-g1", "CHANGELOG ok", RT + 3),
					],
				}),
				{ ...options, sessionId: "pin-acp" } as unknown as SimpleStreamOptions,
			),
		);
		assert.deepEqual(errors, []);
		const block = requests[0].contextBlock?.text ?? "";
		assert.ok(block.startsWith(FRESH_DIGEST_PREAMBLE));
		assert.match(block, /\[earlier user message\]\naudit the release notes/);
		assert.match(block, /\[truncated\]/);
		assert.match(block, /CHANGELOG ok/);
	});
});

for (const digest of ["1", "0"]) {
	test(`[acp] load-failure fallback: a bound foreign resume adopts the replacement conversation (AGY_DIGEST=${digest})`, async () => {
		await withEnv({ AGY_DIGEST: digest, AGY_SYSTEM_PROMPT: "off" }, async () => {
			const { d, store, streamSimple } = takeoverStream("acp");
			const sessionId = `fallback-adopt-${digest}`;
			const opts = { ...options, sessionId } as unknown as SimpleStreamOptions;
			const ctx = (messages: Message[]) => normalizeContext({ systemPrompt: undefined, messages });
			const bind: Message[] = [{ role: "user", content: "set up the parser", timestamp: RT } as Message];
			const foreignTail: Message[] = [
				...bind,
				ownText("parser scaffolded", RT + 1),
				{ role: "user", content: "now fix the failing parser tests", timestamp: RT + 2 } as Message,
				foreignToolCall("running the suite", "call-g1", RT + 3),
				bashToolResult("call-g1", "3 failures in parser.test.ts", RT + 4),
			];
			assert.deepEqual(await collect(streamSimple(model, ctx(bind), opts)), []);
			d.loadFailTo = "conv-2";
			assert.deepEqual(await collect(streamSimple(model, ctx(foreignTail), opts)), []);
			assert.equal(d.requests[1].conversationId, "conv-1");
			assert.ok(d.requests[1].fallback?.contextBlock?.text.includes("now fix the failing parser tests"));
			const rec = store.get(`sid:${sessionId}@acp`);
			assert.equal(rec?.conversationId, "conv-2");
			assert.equal(rec?.lastMessageCount, foreignTail.length);
			const next: Message[] = [
				...foreignTail,
				ownText("fixed the three failures", RT + 5),
				{ role: "user", content: "now update the changelog", timestamp: RT + 6 } as Message,
			];
			assert.deepEqual(await collect(streamSimple(model, ctx(next), opts)), []);
			assert.equal(d.requests.length, 3);
			assert.equal(d.requests[2].conversationId, "conv-2");
			assert.equal(d.requests[2].prompt, "now update the changelog");
			assert.equal(d.requests[2].contextBlock, undefined);
		});
	});
}

// --- Review round 2: an undelivered summary must not starve the request ---

const SUMMARY_PREFIX =
	"The conversation history before this point was compacted into the following summary:\n\n<summary>\n";

function compactedTail(summaryBody: string): Message[] {
	return [
		{ role: "user", content: `${SUMMARY_PREFIX}${summaryBody}\n</summary>`, timestamp: RT } as Message,
		{ role: "user", content: "now migrate the config loader", timestamp: RT + 1 } as Message,
		foreignToolCall("reading the loader", "call-m1", RT + 2),
		bashToolResult("call-m1", "loader.ts: 212 lines", RT + 3),
	];
}

for (const maxChars of [8_000, 24_000]) {
	test(`handoff digest: a ${maxChars}-char budget keeps the request and result beside a 25k summary`, () => {
		const res = buildContextDigestResult(compactedTail("s".repeat(25_000)), 0, {
			bound: false,
			includeLast: true,
			pinLastUser: true,
			maxChars,
		});
		assert.ok(res.text.includes("[pi compaction summary]"), "the summary head still ships");
		assert.ok(res.text.includes("now migrate the config loader"), "the new request survives");
		assert.ok(res.text.includes("loader.ts: 212 lines"), "the newest result survives");
		assert.ok(res.text.length <= maxChars + 64, "the budget holds");
		assert.equal(res.deliveredFrom, 1, "the watermark claims only the delivered window");
	});
}

test("[stream-json] handoff bytes: a compaction takeover with a multibyte 25k summary keeps the request within the byte cap", async () => {
	await withEnv({ AGY_SYSTEM_PROMPT: "off" }, async () => {
		const requests: DriverTurnRequest[] = [];
		const driver = recordingDriver(requests, "conv-h");
		const streamSimple = makeStreamSimple(driver, new ToolRoundTrips(driver), new SessionStore(tmpStorePath()), "stream-json");
		const errors = await collect(
			streamSimple(
				model,
				normalizeContext({ systemPrompt: undefined, messages: compactedTail("要".repeat(25_000)) }),
				{ ...options, sessionId: "bytes-summary" } as unknown as SimpleStreamOptions,
			),
		);
		assert.deepEqual(errors, []);
		const prompt = requests[0].prompt;
		assert.ok(prompt.includes("[pi compaction summary]"));
		assert.ok(prompt.includes("now migrate the config loader"), "the request survives the summary");
		assert.ok(prompt.includes("loader.ts: 212 lines"));
		assert.ok(Buffer.byteLength(prompt, "utf8") <= STREAM_JSON_PROMPT_CAP);
	});
});

// --- Takeover steering: a load-failure swap delivers the full history -------

test("[acp sync] takeover steering: an agy-only continue whose load failure swaps in the full history does not re-send its user messages", async () => {
	await withEnv({ AGY_HANDOFF: "sync", AGY_SYSTEM_PROMPT: "off" }, async () => {
		const { d, store, streamSimple } = takeoverStream("acp");
		const sessionId = "steer-sync-swap";
		const opts = { ...options, sessionId } as unknown as SimpleStreamOptions;
		const ctx = (messages: Message[]) => normalizeContext({ systemPrompt: undefined, messages });
		const bind: Message[] = [{ role: "user", content: "set up the parser", timestamp: RT } as Message];
		assert.deepEqual(await collect(streamSimple(model, ctx(bind), opts)), []);
		assert.ok(store.get(`sid:${sessionId}@acp`)?.sync?.checkpoint, "the bind turn settled a sync checkpoint");
		// agy's own window past the checkpoint: a user request it answered,
		// its own tool call and result, then the retry-dropped attempt.
		const agyOnly: Message[] = [
			...bind,
			ownText("parser scaffolded", RT + 1),
			{ role: "user", content: "now fix the failing parser tests", timestamp: RT + 2 } as Message,
			ownToolCall("running the suite", "call-a1", RT + 3),
			bashToolResult("call-a1", "3 failures in parser.test.ts", RT + 4),
			ownText("one fixed", RT + 5),
		];
		d.loadFailTo = "conv-2";
		d.parkNext = true;
		assert.deepEqual(await collect(streamSimple(model, ctx(agyOnly), opts)), []);
		assert.equal(d.requests.length, 2);
		assert.equal(d.requests[1].prompt, RESUME_PROMPT, "the continue itself ships no history");
		assert.equal(d.requests[1].contextBlock, undefined);
		assert.equal(d.swaps.length, 1, "the load failure swapped in the rebuild");
		assert.ok(d.swaps[0].contextBlock?.text.includes("now fix the failing parser tests"), "the swap carries the full history");
		// Continuation: the takeover's bridge call settles; no user input.
		assert.deepEqual(await collect(streamSimple(model, ctx([...agyOnly, ...parkedCall]), opts)), []);
		assert.equal(d.requests.length, 2, "no late run re-sends the swapped history's user messages as steers");
	});
});
