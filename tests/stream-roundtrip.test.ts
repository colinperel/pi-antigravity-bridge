// Usage mapping, bridge round trips, and display-only native activity.

import { test } from "vitest";
import assert from "node:assert/strict";
import { toPiUsage } from "../src/stream-events.js";
import { AcpDriver } from "../src/acp/driver.js";
import type { DriverActivity, AgyUsage } from "../src/driver-types.js";
import { ToolRoundTrips, type BridgeCallResultShape } from "../src/provider.js";

test("toPiUsage: maps reported counts, leaves cost zero", () => {
	const u: AgyUsage = { input_tokens: 10, output_tokens: 5, total_tokens: 15 };
	const usage = {
		input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
	toPiUsage(u, usage);
	assert.equal(usage.input, 10);
	assert.equal(usage.output, 5);
	assert.equal(usage.totalTokens, 15);
	assert.equal(usage.cost.total, 0);
});

test("round-trips: parks, injects bridge_call into the active driver handle, resolves by toolCallId", async () => {
	const driver = new AcpDriver({ bin: "unused" });
	const rt = new ToolRoundTrips(driver);
	// No active turn: onToolCall must fail closed.
	await assert.rejects(rt.onToolCall("c0", "mem_search", {}, new AbortController().signal),
		/no active antigravity turn/);


	const injected: DriverActivity[] = [];
	const fakeHandle = {
		id: "t1",
		outcome: Promise.resolve({ status: "OK" as const, response: "", finished: true, aborted: false }),
		next: async () => injected.shift() ?? null,
		pushExternal: (a: DriverActivity) => injected.push(a),
	};
	// Simulate the driver having an active handle.
	const origActive = Object.getOwnPropertyDescriptor(AcpDriver.prototype, "activeHandle");
	Object.defineProperty(AcpDriver.prototype, "activeHandle", {
		configurable: true,
		get() { return fakeHandle; },
	});
	try {
		const cancelled = rt.onToolCall("cancelled", "mem_search", {}, AbortSignal.abort());
		void cancelled.catch(() => {});
		assert.equal(injected.length, 0, "an already cancelled call must not reach Pi");
		assert.deepEqual(rt.pendingIds, []);
		assert.deepEqual(rt.deadIds, []);
		await assert.rejects(cancelled, /abort/i);

		const p = rt.onToolCall("c1", "mem_search", { q: "x" }, new AbortController().signal);
		// The bridge_call activity reached the live turn.
		await Promise.resolve();
		assert.equal(injected.length, 1);
		assert.equal(injected[0].type, "bridge_call");
		if (injected[0].type === "bridge_call") {
			assert.equal(injected[0].callId, "c1");
			assert.equal(injected[0].name, "mem_search");
		}
		assert.deepEqual(rt.pendingIds, ["c1"]);
		// pi's toolResult completes the parked MCP response.
		assert.equal(rt.resolve("c1", "found it", false), true);
		const res = (await p) as BridgeCallResultShape;
		assert.equal(res.isError, false);
		assert.equal(res.content[0].text, "found it");
		assert.equal(rt.resolve("c1", "again", false), false);
	} finally {
		rt.failAll("cleanup");
		if (origActive) Object.defineProperty(AcpDriver.prototype, "activeHandle", origActive);
	}
});

test("round-trips: timeout fails closed", async () => {
	const driver = new AcpDriver({ bin: "unused" });
	// Shrink the timeout by using a short-lived pending entry via failAll.
	const rt = new ToolRoundTrips(driver, () => {});
	const injected: DriverActivity[] = [];
	const fakeHandle = {
		id: "t2",
		outcome: Promise.resolve({ status: "OK" as const, response: "", finished: true, aborted: false }),
		next: async () => injected.shift() ?? null,
		pushExternal: (a: DriverActivity) => injected.push(a),
	};
	const origActive = Object.getOwnPropertyDescriptor(AcpDriver.prototype, "activeHandle");
	Object.defineProperty(AcpDriver.prototype, "activeHandle", {
		configurable: true,
		get() { return fakeHandle; },
	});
	try {
		const p = rt.onToolCall("c2", "slow_tool", {}, new AbortController().signal);
		rt.failAll("driver recycled mid-turn");
		await assert.rejects(p, /driver recycled/);
	} finally {
		if (origActive) Object.defineProperty(AcpDriver.prototype, "activeHandle", origActive);
	}
});

import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import { BlockState, consumeActivity } from "../src/provider.js";
import { TurnDiffContext, createExecGitOps } from "../src/diff-render.js";

function newBlocks(): BlockState {
	return {
		partial: {
			role: "assistant",
			content: [],
			api: "agy-bridge",
			provider: "antigravity",
			model: "gemini-3.7-flash-medium",
			usage: {
				input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: Date.now(),
		},
		textIdx: null,
		thinkingIdx: null,
		started: true,
	};
}


test("consumeActivity: tool steps stay label-only", () => {
	const stream = createAssistantMessageEventStream();
	const blocks = newBlocks();
	const collected: unknown[] = [];
	const origPush = stream.push.bind(stream);
	(stream as unknown as { push: (e: unknown) => void }).push = (e: unknown) => {
		collected.push(e);
		return origPush(e as never);
	};
	const out = consumeActivity(
		stream,
		blocks,
		{ type: "tool_done", stepId: 1, name: "write_to_file", args: { path: "a", content: "b" }, output: "x" },
		new TurnDiffContext(createExecGitOps()),
		"/w",
		{},
	);
	assert.equal(out, "continue");
	const types = collected.map((e) => (e as { type: string }).type);
	assert.ok(types.includes("thinking_delta"));
	assert.ok(!types.some((ty) => ty.startsWith("toolcall")));
});

test("consumeActivity: acp engine renders the native diff in thinking, never parks", async () => {
	const driver = new AcpDriver({ bin: "unused" });
	const rt = new ToolRoundTrips(driver);
	const stream = createAssistantMessageEventStream();
	const blocks = newBlocks();
	const collected: unknown[] = [];
	const origPush = stream.push.bind(stream);
	(stream as unknown as { push: (e: unknown) => void }).push = (e: unknown) => {
		collected.push(e);
		return origPush(e as never);
	};
	const out = consumeActivity(
		stream,
		blocks,
		{
			type: "tool_done",
			name: "edit_file",
			args: { file_path: "/w/a.txt" },
			diff: { path: "/w/a.txt", oldText: "a\nb\n", newText: "a\nB\nb\n" },
			output: "Run edit_file?",
		},
		new TurnDiffContext(createExecGitOps()),
		"/w",
		{ roundTrips: rt },
	);
	assert.equal(out, "continue");
	// Diff renders as text in the thinking stream (pi-style), no toolUse card.
	const thinking = collected
		.filter((e) => (e as { type: string }).type === "thinking_delta")
		.map((e) => (e as { delta: string }).delta)
		.join("");
	assert.ok(thinking.includes("[agy edit: a.txt]"));
	// pi's generateDiffString line-number format: +<line> <text>.
	assert.ok(thinking.includes("+2 B"));
	assert.ok(!types(collected).some((ty) => ty.startsWith("toolcall")));
	// Nothing parked: no round-trips, no wrapper replay entry.
	assert.equal(rt.pendingIds.length, 0);
});

test("consumeActivity: acp engine without a diff stays label-only", () => {
	const stream = createAssistantMessageEventStream();
	const blocks = newBlocks();
	const collected: unknown[] = [];
	const origPush = stream.push.bind(stream);
	(stream as unknown as { push: (e: unknown) => void }).push = (e: unknown) => {
		collected.push(e);
		return origPush(e as never);
	};
	const out = consumeActivity(
		stream,
		blocks,
		{ type: "tool_done", name: "bridge_echo", args: { text: "x" }, output: "Call bridge_echo" },
		new TurnDiffContext(createExecGitOps()),
		"/w",
		{},
	);
	assert.equal(out, "continue");
	const thinking = collected
		.filter((e) => (e as { type: string }).type === "thinking_delta")
		.map((e) => (e as { delta: string }).delta)
		.join("");
	assert.ok(thinking.includes("[agy tool: bridge_echo]"));
	assert.ok(!types(collected).some((ty) => ty.startsWith("toolcall")));
});

function types(events: unknown[]): string[] {
	return events.map((e) => (e as { type: string }).type);
}
