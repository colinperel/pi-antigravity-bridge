// ACP image delivery on ordinary turns and after bridge parks.
//
// Regression source: 2026-10-22 couch session — gemini-3.8-flash read a
// screenshot, the park escalated, the model never called bridge_poll_result,
// and the stranded redelivery carried text only, so the image never reached
// it (it fell back to hunting OCR libraries).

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
import { ToolRoundTrips, createStreamSimple, sessionKey } from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import type { TurnDriver, DriverActivity, DriverTurnRequest } from "../src/driver-types.js";

const model: Model<Api> = {
	id: "gemini-flash",
	name: "Gemini 3.8 Flash (Medium)",
	api: "agy-bridge" as Api,
	provider: "antigravity",
	baseUrl: "agy-bridge://antigravity",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65_536,
};

const IMG = { data: Buffer.from("png-pixels-0").toString("base64"), mimeType: "image/png" };

function tmpStorePath(): string {
	return path.join(fs.mkdtempSync(path.join(os.tmpdir(), "agy-imgdeliv-")), "sessions.json");
}

function fakeDriver(seen: { opts?: DriverTurnRequest }) {
	const fakeHandle = {
		id: "fake-turn",
		outcome: Promise.resolve({ status: "OK" as const, response: "ok", finished: true, aborted: false }),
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
	} as unknown as TurnDriver;
}

function userMessageWithImage(data = IMG.data): Message {
	return {
		role: "user",
		content: [
			{ type: "text", text: "what does this say?" },
			{ type: "image", data, mimeType: IMG.mimeType },
		],
		timestamp: Date.now(),
	} as unknown as Message;
}

function toolResultMessage(callId: string, text: string, withImage = false): Message {
	const content: Array<Record<string, unknown>> = [{ type: "text", text }];
	if (withImage) content.unshift({ type: "image", data: IMG.data, mimeType: IMG.mimeType });
	return {
		role: "toolResult",
		toolCallId: callId,
		content,
		isError: false,
		timestamp: Date.now(),
	} as unknown as Message;
}

function makeStreamSimple(
	driver: TurnDriver,
	rt: ToolRoundTrips,

	store?: SessionStore,
) {
	return createStreamSimple({
		entries: [{ full: "gemini-3.8-flash-high", id: "gemini-flash" }],
		store: store ?? new SessionStore(tmpStorePath()),
		driver,
		roundTrips: rt,
	});
}

async function collect(stream: ReturnType<ReturnType<typeof createStreamSimple>>): Promise<AssistantMessage[]> {
	const errors: AssistantMessage[] = [];
	for await (const ev of stream) {
		if (ev.type === "error") errors.push(ev.error);
	}
	return errors;
}


test("oversized image refuses the complete turn before dispatch without claiming a binding", async () => {
	const seen: { opts?: DriverTurnRequest } = {};
	const driver = fakeDriver(seen);
	const store = new SessionStore(tmpStorePath());
	const stream = makeStreamSimple(driver, new ToolRoundTrips(driver), store);
	const errors = await collect(stream(model, normalizeContext({
		messages: [userMessageWithImage("A".repeat(3_200_000))],
	})));
	assert.equal(seen.opts === undefined, true);
	assert.equal(store.size, 0);
	assert.match(errors[0]?.errorMessage ?? "", /outbound frame budget.*resize/i);
});

test("acp: user image blocks ride request.images with no staging note", async () => {
	const seen: { opts?: DriverTurnRequest } = {};
	const driver = fakeDriver(seen);
	const rt = new ToolRoundTrips(driver);
	const context: TranscriptContext = normalizeContext({
		systemPrompt: undefined,
		messages: [userMessageWithImage()],
	});
	const errors = await collect(makeStreamSimple(driver, rt)(model, context, { cwd: process.cwd() } as unknown as SimpleStreamOptions));
	assert.equal(errors.length, 0);
	assert.ok(seen.opts);
	assert.deepEqual(seen.opts.images, [IMG]);
	assert.doesNotMatch(seen.opts.prompt, /pi-bridge-img-/);
});

test("late delivery: a tombstoned image result redelivers its image", async () => {
	{
		const seen: { opts?: DriverTurnRequest } = {};
		const driver = fakeDriver(seen);
		const rt = new ToolRoundTrips(driver);
		const settled = rt
			.onToolCall("call-1", "read", { path: "/tmp/shot.png" }, new AbortController().signal)
			.then(
				() => "resolved",
				() => "rejected",
			);
		rt.failAll("agy disconnected before the tool result arrived");
		await settled;
		const context: TranscriptContext = normalizeContext({
			systemPrompt: undefined,
			messages: [toolResultMessage("call-1", "Read image file [image/png]", true)],
		});
		const errors = await collect(makeStreamSimple(driver, rt)(model, context, { cwd: process.cwd() } as unknown as SimpleStreamOptions));
		assert.equal(errors.length, 0);
		assert.ok(seen.opts);
		assert.match(seen.opts.prompt, /Late tool delivery/);
		assert.deepEqual(seen.opts.images, [IMG]);
		assert.doesNotMatch(seen.opts.prompt, /pi-bridge-img-/);
	}
});

test("stranded escalated image result redelivers via a new prompt carrying the image", async () => {
	{
		const seen: { opts?: DriverTurnRequest } = {};
		const driver = fakeDriver(seen);
		const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 5 });
		const parked = rt.onToolCall("call-9", "read", { path: "/tmp/shot.png" }, new AbortController().signal);
		await new Promise((r) => setTimeout(r, 20));
		const ack = await parked;
		assert.ok(typeof ack === "object" && "escalated" in ack, "call escalated");
		// The owning turn ends without a poll: stamp the conversation, then the
		// result settles in the registry with its image.
		rt.stampConversation("conv-1");
		rt.resolve("call-9", "Read image file [image/png]", false, [IMG]);
		const store = new SessionStore(tmpStorePath());
		const key = sessionKey({ cwd: process.cwd() } as unknown as SimpleStreamOptions, process.cwd(), "acp");
		store.set(key, { conversationId: "conv-1", lastStepIdx: 0, lastMessageCount: 0 });
		await store.flush();
		const context: TranscriptContext = normalizeContext({
			systemPrompt: undefined,
			messages: [{ role: "user", content: "also check the build", timestamp: Date.now() }],
		});
		const errors = await collect(makeStreamSimple(driver, rt, store)(model, context, { cwd: process.cwd() } as unknown as SimpleStreamOptions));
		assert.equal(errors.length, 0);
		assert.ok(seen.opts);
		assert.match(seen.opts.prompt, /settled after your turn ended/);
		assert.deepEqual(seen.opts.images, [IMG]);
		assert.doesNotMatch(seen.opts.prompt, /pi-bridge-img-/);
	}
});

test("more sweep: an image result stranded mid-turn redelivers with its image on ACP", async () => {
	// Live-turn reentry harness: pass 1 must go live FIRST (past its start-time
	// claim point, with an empty registry), THEN the bridge call parks,
	// escalates and settles — that is the production order for a result
	// stranded inside a live turn. Pass 2 arrives with the pi toolResult as its
	// last message (isContinuation), the driver hands back the same live
	// handle, and the post-outcome gap closer must sweep the stranded image
	// through a second driver.run with staged files.
	const seen: { opts?: DriverTurnRequest } = {};
	const handle = {
		id: "t1",
		outcome: Promise.resolve({ status: "OK" as const, response: "ok", finished: true, aborted: false, conversationId: "conv-1" }),
		next: async (): Promise<DriverActivity | null> => null,
		pushExternal: (_a: DriverActivity) => {},
	};
	const driver = {
		get activeHandle() {
			return handle;
		},
		kickIdle: () => {},
		reentry: () => handle,
		run: async (opts: DriverTurnRequest) => {
			seen.opts = opts;
			return handle;
		},
	} as unknown as TurnDriver;
	const rt = new ToolRoundTrips(driver, undefined, { escalateAfterMs: 5 });
	const pass1 = collect(
		makeStreamSimple(driver, rt)(model, normalizeContext({ systemPrompt: undefined, messages: [{ role: "user", content: "kick off", timestamp: Date.now() }] }), { cwd: process.cwd() } as unknown as SimpleStreamOptions),
	);
	await new Promise((r) => setTimeout(r, 10));
	const parked = rt.onToolCall("call-9", "read", { path: "/tmp/shot.png" }, new AbortController().signal);
	await new Promise((r) => setTimeout(r, 20));
	const ack = await parked;
	assert.ok(typeof ack === "object" && "escalated" in ack, "call escalated");
	rt.stampConversation("conv-1");
	rt.resolve("call-9", "Read image file [image/png]", false, [IMG]);
	const errors2 = await collect(
		makeStreamSimple(driver, rt)(model, normalizeContext({ systemPrompt: undefined, messages: [toolResultMessage("call-9", "Read image file [image/png]", true)] }), { cwd: process.cwd() } as unknown as SimpleStreamOptions),
	);
	assert.equal(errors2.length, 0, errors2.map((e) => String(e)).join("; "));
	await pass1;
	assert.ok(seen.opts);
	assert.match(seen.opts.prompt, /settled after your turn ended/);
	assert.doesNotMatch(seen.opts.prompt, /pi-bridge-img-/);
	assert.deepEqual(seen.opts.images, [IMG]);
});
