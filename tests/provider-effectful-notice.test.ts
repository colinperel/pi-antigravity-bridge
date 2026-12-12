// Quota and backend notices after effectful agy tools (fork policy, review
// R1): pi's automatic retry, an account failover feeding it, or the bridge's
// own steer recovery would re-send work agy already did, repeating its side
// effects. These scenarios drive real park/reentry, late-delivery and steer
// paths through createStreamSimple and check the NEXT deliberate prompt, not
// just the error text: nothing already executed may ride it again, while
// genuinely unsent work and read-only failures keep their recovery.
//
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import { isRetryableAssistantError } from "@earendil-works/pi-ai/utils/retry";
import { normalizeContext, type Api, type AssistantMessage, type Message, type Model, type SimpleStreamOptions } from "@earendil-works/pi-ai";
import { ToolRoundTrips, UNCONFIRMED_TOOL_STOP_MESSAGE, createStreamSimple } from "../src/provider.js";
import { SessionStore } from "../src/sessions.js";
import { preemptParkedTurnForCompaction } from "../src/compaction-preempt.js";
import type { DriverActivity, DriverTurnRequest, TurnOutcome } from "../src/driver-types.js";
import type { TurnDriver, TurnHandle } from "../src/driver-types.js";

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

const QUOTA = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 3h41m42s.";
const WRITE: DriverActivity[] = [
	{ type: "tool_start", name: "write_to_file", args: { TargetFile: "/w/out.txt" } },
	{ type: "tool_done", name: "write_to_file", args: { TargetFile: "/w/out.txt" }, output: "written" },
];
const RUN: DriverActivity[] = [
	{ type: "tool_start", name: "run_command", args: { CommandLine: "make deploy" } },
	{ type: "tool_done", name: "run_command", args: { CommandLine: "make deploy" }, output: "deployed" },
];
const READ: DriverActivity[] = [
	{ type: "tool_start", name: "view_file", args: { AbsolutePath: "/w/notes.txt" } },
	{ type: "tool_done", name: "view_file", args: { AbsolutePath: "/w/notes.txt" }, output: "notes" },
];
const say = (text: string): DriverActivity => ({ type: "text", delta: text });

interface Script {
	activities?: DriverActivity[];
	response?: string;
	conversationId?: string;
	/** Settle fields for a normal finish (e.g. a deadline-recovered OK). */
	outcome?: Partial<TurnOutcome>;
}

/** A driver whose turns survive park/reentry: run() starts a scripted turn,
 *  reentry() hands back the same live handle until its activities drain,
 *  and the outcome resolves only then (a park must not end the turn).
 *  Settling follows the ACP driver:
 *  the active handle clears, the outcome resolves, then onTurnEnd fires,
 *  which the harness wires like extensions/index.ts (failAll + stamp).
 *  finishInBackground() settles the live turn while pi still runs the tool
 *  it parked on: agy kept going on its own, reentry() finds nothing, and
 *  the handle keeps the activities nobody drained, as the real drivers'
 *  buffers do (next() returns them, then null). */
class ScriptedDriver {
	runs: DriverTurnRequest[] = [];
	scripts: Script[] = [];
	onTurnEnd?: (outcome: TurnOutcome) => void;
	/** agy's MCP request for a scripted bridge_call (wired by the harness to
	 *  the real ToolRoundTrips.onToolCall): production only ever buffers a
	 *  bridge_call after its request parked. */
	register?: (callId: string, name: string, args: Record<string, unknown>) => void;
	#live: TurnHandle | null = null;
	#finishLive: ((how?: "ok" | "crash") => void) | null = null;
	finishInBackground(): void {
		assert.ok(this.#finishLive, "a live turn to finish");
		this.#finishLive();
	}
	/** The live turn's agy process exits unexpectedly (ACP connection exit:
	 *  ERROR, promptTerminal false) while pi still runs the tool. */
	crashInBackground(): void {
		assert.ok(this.#finishLive, "a live turn to crash");
		this.#finishLive("crash");
	}
	/** The driver loses the live turn without settling it: an owner the
	 *  pass can neither see running nor confirm. */
	detachLive(): void {
		this.#live = null;
		this.#finishLive = null;
		this.#closeLive = null;
	}
	#conv = "conv-a";
	get activeHandle(): TurnHandle | null {
		return this.#live;
	}
	kickIdle(): void {}
	snapshot() {
		return { state: "ready", conversationId: this.#conv, stats: {}, lifecycle: [] };
	}
	reentry(): TurnHandle | null {
		return this.#live;
	}
	closes: string[] = [];
	/** Like the ACP driver: close settles the active turn ERROR (then
	 *  onTurnEnd runs) and the driver stays usable. */
	async close(_reason: string, cause?: string): Promise<void> {
		this.closes.push(cause ?? "");
		this.#closeLive?.();
	}
	#closeLive: (() => void) | null = null;
	parkAfterNative = false;
	async run(opts: DriverTurnRequest): Promise<TurnHandle> {
		this.runs.push(opts);
		const script = this.scripts.shift() ?? {};
		const conv = script.conversationId ?? opts.conversationId ?? this.#conv;
		this.#conv = conv;
		// Exercise the same reentry orders using a real, read-only Pi
		// bridge park after the native event. ACP itself never parks for display.
		const queue: DriverActivity[] = [];
		for (const activity of script.activities ?? []) {
			queue.push(activity);
			if (this.parkAfterNative && activity.type === "tool_done") {
				queue.push({ type: "bridge_call", callId: "follow-" + this.runs.length + "-" + queue.length, name: "read", args: { path: "notes" } });
			}
		}
		let settle!: (o: TurnOutcome) => void;
		const outcome = new Promise<TurnOutcome>((resolve) => {
			settle = resolve;
		});
		let done = false;
		const finish = (closed = false, crashed = false): void => {
			if (done) return;
			done = true;
			if (this.#live === handle) {
				this.#live = null;
				this.#finishLive = null;
				this.#closeLive = null;
			}
			// agy requested every call still queued while it was live; the
			// settle (onTurnEnd failAll) then tombstones them.
			if (!closed && !crashed) for (const a of queue) if (a.type === "bridge_call") this.register?.(a.callId, a.name, a.args);
			if (closed) queue.length = 0;
			const out: TurnOutcome = {
				status: closed || crashed ? "ERROR" : "OK",
				...(closed ? { error: "driver recycled mid-turn" } : {}),
				...(crashed ? { error: "Antigravity session exited unexpectedly (code 1); it restarts on the next turn" } : {}),
				response: crashed ? "" : (script.response ?? "ok"),
				finished: true,
				aborted: false,
				conversationId: conv,

				promptAttempted: true,
				promptTerminal: !crashed,
				...(closed || crashed ? {} : script.outcome),
			} as TurnOutcome;
			settle(out);
			this.onTurnEnd?.(out);
		};
		const handle: TurnHandle = {
			id: `turn-${this.runs.length}`,
			outcome,
			next: async () => {
				const a = queue.shift();
				if (a?.type === "bridge_call" && !done) this.register?.(a.callId, a.name, a.args);
				if (a) return a;
				finish();
				return null;
			},
			pushExternal: () => {},
		} as unknown as TurnHandle;
		this.#live = handle;
		this.#finishLive = (how) => (how === "crash" ? finish(false, true) : finish());
		this.#closeLive = () => finish(true);
		return handle;
	}
}

interface Pass {
	terminal?: AssistantMessage;
	toolCalls: Array<{ id: string; name: string }>;
}

function harness(scenario: "follow-up park" | "acp" = "follow-up park", escalateAfterMs: number | ((name: string) => number) = 5_000) {
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-effectful-"));
	const d = new ScriptedDriver();
	d.parkAfterNative = scenario === "follow-up park";
	const rt = new ToolRoundTrips(d as unknown as TurnDriver, undefined, { escalateAfterMs });
	d.onTurnEnd = (outcome) => {
		rt.failAll("antigravity turn ended with an unresolved pi tool call");
		if (outcome.conversationId) rt.stampConversation(outcome.conversationId);
	};
	// One park per (turn, call id), as agy's one MCP request: the harness
	// registers a scripted call when agy would have requested it, and a test's
	// own onToolCall for it gets that park (its signal aborts the request).
	const realOnToolCall = rt.onToolCall;
	const parks = new Map<string, { p: ReturnType<typeof realOnToolCall>; ctrl: AbortController }>();
	rt.onToolCall = (id, name, args, signal) => {
		const k = `${d.activeHandle?.id ?? "-"}\0${id}`;
		let park = parks.get(k);
		if (!park) {
			const ctrl = new AbortController();
			park = { p: realOnToolCall(id, name, args, ctrl.signal), ctrl };
			park.p.catch(() => {});
			parks.set(k, park);
		}
		const { ctrl } = park;
		if (signal.aborted) ctrl.abort();
		else signal.addEventListener("abort", () => ctrl.abort(), { once: true });
		return park.p;
	};
	d.register = (id, name, args) => void rt.onToolCall(id, name, args, new AbortController().signal);
	const store = new SessionStore(path.join(cwd, "sessions.json"));
	const streamSimple = createStreamSimple({
		entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
		store,
		driver: d as unknown as TurnDriver,
		roundTrips: rt,
	});
	const pass = async (messages: Message[], signal?: AbortSignal, systemPrompt?: string): Promise<Pass> => {
		const out: Pass = { toolCalls: [] };
		for await (const ev of streamSimple(model, normalizeContext({ systemPrompt, messages }), { cwd, signal } as unknown as SimpleStreamOptions)) {
			if (ev.type === "done") out.terminal = ev.message;
			if (ev.type === "error") out.terminal = ev.error;
		}
		for (const b of out.terminal?.content ?? []) {
			if (b.type === "toolCall") out.toolCalls.push({ id: b.id, name: b.name });
		}
		return out;
	};
	return { d, rt, store, cwd, pass, cleanup: () => fs.rmSync(cwd, { recursive: true, force: true }) };
}

const user = (text: string): Message => ({ role: "user", content: [{ type: "text", text }], timestamp: Date.now() }) as unknown as Message;
const toolResult = (id: string, text: string): Message =>
	({ role: "toolResult", toolCallId: id, toolName: "antigravity", content: [{ type: "text", text }], isError: false, timestamp: Date.now() }) as unknown as Message;

/** The error turn as pi persists it, so the next pass sees it in context. */
function asTranscript(terminal: AssistantMessage | undefined): Message {
	assert.ok(terminal);
	return terminal as unknown as Message;
}

/** The dotfiles account-failover triggers (account-failover-policy.ts):
 *  rate/usage limits, quota exhaustion, 429, and the signed-out marker. An
 *  explicit stop must carry none, or a failover would replay the turn on
 *  another (possibly paid) account. */
const FAILOVER_MARKERS = [
	/(?:^|\berror )\(429\)(?=:|$)|(?:^\s*|\b(?:http(?:\/\d(?:\.\d)?)?|status(?:[ _-]?code)?|code)(?:\s+|"?\s*[:=]\s*"?))429(?=$|[\s,:;"})])/i,
	/(?<![a-z0-9])429(?![a-z0-9])/,
	/rate[ _-]?limit|too many requests/i,
	/usage[ _-]?limit|(?<!rate[ _-]?)limit[ _-](?:has been )?reached|hit your (?:.* )?limit|allowance[ _-](?:has been )?(?:exceeded|exhausted|reached)|reached (?:your monthly|today's) .*?(?:allowance|limit)/i,
	/^\s*quota\s*$|(?:insufficient|exceeded_billing)_quota|quota[ _-](?:has been )?(?:exceeded|exhausted|reached)|(?:exceeded|exhausted|insufficient|out of)(?: [a-z]+){0,4} quota/i,
	/is not available on the google ai ultra plan/i,
	/ACP authentication required/,
];
function noFailoverMarkers(message: string | undefined): boolean {
	return message !== undefined && FAILOVER_MARKERS.every((re) => !re.test(message));
}

function isExplicitFailure(terminal: AssistantMessage | undefined): boolean {
	return terminal?.stopReason === "error" && !isRetryableAssistantError(terminal);
}

/** Everything the next deliberate dispatch sent agy. */
function sent(req: DriverTurnRequest | undefined): string {
	return `${req?.prompt ?? ""}\n${req?.contextBlock?.text ?? ""}`;
}

test("finding 1: a follow-up park bridge park keeps the dispatch's effectful evidence across reentry", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ activities: [...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("deploy it");
		const p1 = await h.pass([ask]);
		assert.equal(p1.terminal?.stopReason, "toolUse", "the native step parks on the follow-up Pi call");
		const wrap = p1.toolCalls[0];
		assert.ok(wrap);
		const before = [ask, asTranscript(p1.terminal), toolResult(wrap.id, "deployed")];
		const p2 = await h.pass(before);
		assert.ok(isExplicitFailure(p2.terminal), `post-command quota must not auto-retry: ${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("STATUS?")]);
		assert.equal(h.d.runs.length, 2);
		assert.doesNotMatch(sent(h.d.runs[1]), /deploy it/, "the executed request must not ride the next prompt");
		assert.match(h.d.runs[1]?.prompt ?? "", /STATUS\?/);
	} finally {
		h.cleanup();
	}
});

test("finding 1 control: a native ACP read stays retryable without a park", async () => {
	const h = harness("acp");
	try {
		h.d.scripts.push({ activities: [...READ, say(QUOTA)], response: QUOTA });
		const ask = user("read the notes");
		const p1 = await h.pass([ask]);
		assert.equal(p1.toolCalls.length, 0);
		assert.equal(p1.terminal?.stopReason, "error");
		assert.equal(isRetryableAssistantError(p1.terminal!), true);
	} finally {
		h.cleanup();
	}
});

const BACKEND = "⚠ NOT_FOUND (code 404): Requested entity was not found.";
const AUTH = "⚠ UNAUTHENTICATED (code 401): Requested entity requires an authenticated session.";

for (const [family, notice] of [["quota", QUOTA], ["backend", BACKEND], ["auth", AUTH]] as const)
test(`finding 3: an unsteered late redelivery that writes then hits a ${family} notice fails explicitly, nothing replays`, async () => {
	const QUOTA = notice;
	const h = harness("acp", 30);
	try {
		// Bound conversation, main turn running.
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }] });
		const ask = user("ask me, then write");
		const p1 = await h.pass([ask]);
		assert.equal(p1.terminal?.stopReason, "toolUse");
		const escalated = await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		assert.deepEqual(escalated, { escalated: true, callId: "c1", name: "ask_user_question" });
		// The late run that carries the stranded answer writes, then quota.
		h.d.scripts.push({ activities: [...WRITE, say(QUOTA)], response: QUOTA });
		const before = [ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before);
		assert.equal(h.d.runs.length, 2, "the stranded answer rode a late run");
		assert.ok(isExplicitFailure(p2.terminal), `late ${family} after a write must fail explicitly: ${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		// Next deliberate prompt: the answer agy already acted on is not sent again.
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("DO NOT WRITE MORE")]);
		assert.equal(h.d.runs.length, 3);
		assert.doesNotMatch(sent(h.d.runs[2]), /USER ANSWER/);
		assert.match(h.d.runs[2]?.prompt ?? "", /DO NOT WRITE MORE/);
	} finally {
		h.cleanup();
	}
});

const STEER = "WRITE STEER";

/** A bound turn parked on a pi tool with a steer typed during the park: the
 *  continuation settles the parked turn, then the late run carries the steer. */
async function steerAfterPark(h: ReturnType<typeof harness>, late: Script) {
	h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }] });
	const ask = user("build it");
	const p1 = await h.pass([ask]);
	assert.equal(p1.terminal?.stopReason, "toolUse");
	const parked = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
	h.d.scripts.push(late);
	const before = [ask, asTranscript(p1.terminal), toolResult("c1", "built"), user(STEER)];
	const p2 = await h.pass(before);
	await parked;
	return { before, p2 };
}

test("finding 2: an attached steer that wrote before quota is not requeued into the next prompt", async () => {
	const h = harness("acp");
	try {
		const { before, p2 } = await steerAfterPark(h, { activities: [...WRITE, say(QUOTA)], response: QUOTA });
		assert.equal(h.d.runs.length, 2);
		assert.match(h.d.runs[1]?.prompt ?? "", /WRITE STEER/, "the late run delivered the steer");
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("DO NOT WRITE MORE")]);
		assert.equal(h.d.runs.length, 3);
		assert.doesNotMatch(sent(h.d.runs[2]), /WRITE STEER/, "the executed steer must not ride the next prompt");
		assert.match(h.d.runs[2]?.prompt ?? "", /DO NOT WRITE MORE/);
	} finally {
		h.cleanup();
	}
});

test("finding 2 control: a steer whose late run only read keeps its retry recovery", async () => {
	const h = harness("acp");
	try {
		const { before, p2 } = await steerAfterPark(h, { activities: [...READ, say(QUOTA)], response: QUOTA });
		assert.equal(p2.terminal?.stopReason, "error");
		assert.equal(isRetryableAssistantError(p2.terminal!), true);
		// pi's retry drops the failed turn and re-sends the same context.
		h.d.scripts.push({ response: "ok" });
		await h.pass(before);
		assert.equal(h.d.runs.length, 3);
		assert.match(h.d.runs[2]?.prompt ?? "", /WRITE STEER/, "nothing ran: the steer is re-delivered");
	} finally {
		h.cleanup();
	}
});

test("main turn: a request that wrote before quota is not re-sent with the next prompt", async () => {
	// ACP only: follow-up park native writes park on the follow-up Pi call, the
	// reentry case finding 1 covers on that scenario.
	for (const scenario of ["acp"] as const) {
		const h = harness(scenario);
		try {
			h.d.scripts.push({ response: "bound" });
			const first = user("hello");
			const p0 = await h.pass([first]);
			h.d.scripts.push({ activities: [...WRITE, say(QUOTA)], response: QUOTA });
			const ask = user("WRITE THE FILE");
			const transcript = [first, asTranscript(p0.terminal), ask];
			const p1 = await h.pass(transcript);
			assert.ok(isExplicitFailure(p1.terminal), `${scenario}: ${p1.terminal?.errorMessage}`);
			h.d.scripts.push({ response: "ok" });
			await h.pass([...transcript, asTranscript(p1.terminal), user("DO NOT WRITE MORE")]);
			assert.equal(h.d.runs.length, 3);
			assert.doesNotMatch(sent(h.d.runs[2]), /WRITE THE FILE/, `${scenario}: the executed request must not ride the next prompt`);
		} finally {
			h.cleanup();
		}
	}
});

test("finding 4: steers after two stranded results ship once, in order, in one dead-turn dispatch", async () => {
	const h = harness("acp", 30);
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }] });
		const ask = user("ask twice");
		const p1 = await h.pass([ask]);
		const e1 = await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		assert.deepEqual(e1, { escalated: true, callId: "c1", name: "ask_user_question" });
		const e2 = await h.rt.onToolCall("c2", "ask_user_question", {}, new AbortController().signal);
		assert.deepEqual(e2, { escalated: true, callId: "c2", name: "ask_user_question" });
		// The parked turn dies (its activities drained): no live handle remains.
		await h.d.activeHandle?.next();
		assert.equal(h.d.activeHandle, null);
		h.d.scripts.push({ response: "ok" });
		h.d.scripts.push({ response: "ok" });
		await h.pass([
			ask,
			asTranscript(p1.terminal),
			toolResult("c1", "ANSWER ONE"),
			user("early steer"),
			({ role: "assistant", content: [{ type: "toolCall", id: "c2", name: "ask_user_question", arguments: {} }], api: "agy-bridge", provider: "antigravity", model: "gemini-flash", usage: p1.terminal!.usage, stopReason: "toolUse", timestamp: Date.now() }) as unknown as Message,
			toolResult("c2", "ANSWER TWO"),
			user("trailing steer"),
		]);
		const prompts = h.d.runs.slice(1).map((r) => r.prompt ?? "");
		const all = prompts.join("\n=====\n");
		assert.equal((all.match(/trailing steer/g) ?? []).length, 1, all);
		assert.equal((all.match(/early steer/g) ?? []).length, 1, all);
		assert.ok(all.indexOf("early steer") < all.indexOf("trailing steer"), all);
	} finally {
		h.cleanup();
	}
});

test("finding 3 control: an unsteered late redelivery that only read keeps its retry recovery", async () => {
	const h = harness("acp", 30);
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }] });
		const ask = user("ask me, then read");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.scripts.push({ activities: [...READ, say(QUOTA)], response: QUOTA });
		const before = [ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before);
		assert.equal(p2.terminal?.stopReason, "error", "the late quota is no longer swallowed as done");
		assert.equal(isRetryableAssistantError(p2.terminal!), true);
		// pi's retry re-sends the same context: agy resumes the bound conversation.
		h.d.scripts.push({ response: "ok" });
		const p3 = await h.pass(before);
		assert.equal(h.d.runs.length, 3);
		assert.equal(h.d.runs[2]?.conversationId, "conv-a");
		assert.equal(p3.terminal?.stopReason, "stop");
	} finally {
		h.cleanup();
	}
});

test("a new dispatch after an effectful parked turn starts clean: a read-only quota stays retryable", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ activities: [...RUN], response: "deployed" });
		const ask = user("deploy it");
		const p1 = await h.pass([ask]);
		const wrap = p1.toolCalls[0];
		assert.ok(wrap);
		const before = [ask, asTranscript(p1.terminal), toolResult(wrap.id, "deployed")];
		const p2 = await h.pass(before);
		assert.equal(p2.terminal?.stopReason, "stop");
		h.d.scripts.push({ response: QUOTA });
		const p3 = await h.pass([...before, asTranscript(p2.terminal), user("summarize")]);
		assert.equal(h.d.runs.length, 2);
		assert.equal(p3.terminal?.stopReason, "error");
		assert.equal(isRetryableAssistantError(p3.terminal!), true, "the earlier dispatch's command must not leak into this one");
	} finally {
		h.cleanup();
	}
});

for (const [label, late, executed] of [
	["wrote", [...WRITE, say(QUOTA)], true],
	["only read", [...READ, say(QUOTA)], false],
] as const)
test(`detached steer that ${label} before quota: ${executed ? "settles delivered, never requeued" : "stays queued for the retry"}`, async () => {
	const h = harness("acp");
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }] });
		const ask = user("build it");
		const p1 = await h.pass([ask]);
		const parked = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		// A peer rebinds the session while the turn is parked: the steer must
		// route to the current destination instead of the old conversation.
		const key = `cwd:${h.cwd}@acp`;
		await h.store.clearNow();
		h.store.set(key, { conversationId: "conv-b", lastStepIdx: 0, lastMessageCount: 0 });
		await h.store.flush();
		h.d.scripts.push({ activities: [...late], response: QUOTA });
		const before = [ask, asTranscript(p1.terminal), toolResult("c1", "built"), user(STEER)];
		const p2 = await h.pass(before);
		await parked;
		assert.equal(h.d.runs.length, 2);
		assert.equal(h.d.runs[1]?.conversationId, "conv-b");
		assert.match(h.d.runs[1]?.prompt ?? "", /WRITE STEER/);
		assert.equal(p2.terminal?.stopReason, "error");
		assert.equal(isRetryableAssistantError(p2.terminal!), !executed);
		h.d.scripts.push({ response: "ok" });
		if (executed) {
			await h.pass([...before, asTranscript(p2.terminal), user("DO NOT WRITE MORE")]);
			assert.doesNotMatch(sent(h.d.runs[2]), /WRITE STEER/, "the executed steer must not ride the next prompt");
		} else {
			await h.pass(before);
			assert.match(h.d.runs[2]?.prompt ?? "", /WRITE STEER/, "nothing ran: the retry re-delivers the steer");
		}
	} finally {
		h.cleanup();
	}
});

test("a steer leading a dead-turn dispatch that wrote before quota is not requeued", async () => {
	const h = harness("acp", 30);
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }] });
		const ask = user("ask, then write");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		await h.d.activeHandle?.next();
		assert.equal(h.d.activeHandle, null);
		h.d.scripts.push({ activities: [...WRITE, say(QUOTA)], response: QUOTA });
		const before = [ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER"), user(STEER)];
		const p2 = await h.pass(before);
		assert.equal(h.d.runs.length, 2);
		assert.match(h.d.runs[1]?.prompt ?? "", /WRITE STEER/);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("DO NOT WRITE MORE")]);
		assert.equal(h.d.runs.length, 3);
		assert.doesNotMatch(sent(h.d.runs[2]), /WRITE STEER|USER ANSWER/, "the executed dispatch must not ride the next prompt");
		assert.match(h.d.runs[2]?.prompt ?? "", /DO NOT WRITE MORE/);
	} finally {
		h.cleanup();
	}
});

test("sync handoff: a request that wrote before quota checkpoints as delivered; the next turn ships no history", async () => {
	const prev = process.env.AGY_HANDOFF;
	process.env.AGY_HANDOFF = "sync";
	const h = harness("acp");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [...WRITE, say(QUOTA)], response: QUOTA });
		const ask = user("WRITE THE FILE");
		const transcript = [first, asTranscript(p0.terminal), ask];
		const p1 = await h.pass(transcript);
		assert.ok(isExplicitFailure(p1.terminal), `${p1.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...transcript, asTranscript(p1.terminal), user("DO NOT WRITE MORE")]);
		assert.equal(h.d.runs.length, 3);
		assert.equal(h.d.runs[2]?.conversationId, h.d.runs[1]?.conversationId, "the checkpoint continues the same conversation");
		assert.doesNotMatch(sent(h.d.runs[2]), /WRITE THE FILE/, "the executed request must not ride the history block");
		// The checkpoint absorbed the error turn exactly as pi persists it, so
		// nothing is owed: no history block at all.
		assert.equal(h.d.runs[2]?.contextBlock, undefined, sent(h.d.runs[2]));
	} finally {
		if (prev === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prev;
		h.cleanup();
	}
});

// Review R2: each request is tracked separately. A pass can run up to three
// dispatches (the original turn A, a late run into A's conversation, a
// detached steer run to the rebound destination B). Every collected steer is
// either served by the dispatch that carried it or held for exactly one
// redelivery, the delivery boundary never claims a held steer, and an
// effectful failure anywhere in the pass is the pass's result.

const UNSENT = "NEW UNSENT STEER";
const count = (text: string, needle: string) => text.split(needle).length - 1;

/** A parks on a bridge call (bash: live; ask_user_question: escalated, its
 *  answer strands), then a steer joins the context. `aTail` runs on A after
 *  the park. */
async function parkWithSteer(
	h: ReturnType<typeof harness>,
	opts: { rebind?: boolean; strand?: boolean; aTail?: DriverActivity[]; aResponse?: string },
) {
	const name = opts.strand ? "ask_user_question" : "bash";
	h.d.scripts.push({
		activities: [{ type: "bridge_call", callId: "c1", name, args: {} }, ...(opts.aTail ?? [])],
		response: opts.aResponse ?? "A done",
	});
	const ask = user("RUN BUILD");
	const p1 = await h.pass([ask]);
	assert.equal(p1.terminal?.stopReason, "toolUse");
	const parked = h.rt.onToolCall("c1", name, {}, new AbortController().signal);
	if (opts.strand) assert.deepEqual(await parked, { escalated: true, callId: "c1", name });
	if (opts.rebind) {
		await h.store.clearNow();
		h.store.set(`cwd:${h.cwd}@acp`, { conversationId: "conv-b", lastStepIdx: 0, lastMessageCount: 0 });
		await h.store.flush();
	}
	const before = [ask, asTranscript(p1.terminal), toolResult("c1", opts.strand ? "USER ANSWER" : "built"), user(UNSENT)];
	return { before, parked };
}

for (const mode of ["digest", "sync"] as const)
test(`R2 same destination (${mode}): A's effectful notice holds the unsent steer for exactly one redelivery`, async () => {
	const prev = process.env.AGY_HANDOFF;
	if (mode === "sync") process.env.AGY_HANDOFF = "sync";
	const h = harness("acp");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		assert.equal(p1.terminal?.stopReason, "toolUse");
		const parked = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "built"), user(UNSENT)];
		const p2 = await h.pass(before);
		await parked;
		assert.equal(h.d.runs.length, 2, "A failed: no late run carried the steer");
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(h.d.runs.length, 3);
		const next = sent(h.d.runs[2]);
		assert.equal(count(next, UNSENT), 1, `the unsent steer ships exactly once:\n${next}`);
		assert.ok(next.indexOf(UNSENT) < next.indexOf("what now?"), next);
		assert.equal(count(next, "RUN BUILD"), 0, `the executed request is neither live input nor re-shipped history:\n${next}`);
		assert.equal(h.d.runs[2]?.conversationId, h.d.runs[1]?.conversationId, "the same conversation continues");
		// Served now: the turn after carries neither.
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		const last = h.d.runs[3];
		assert.equal(count(last?.prompt ?? "", UNSENT) + count(last?.prompt ?? "", "RUN BUILD"), 0, "no live replay");
		if (mode === "digest") {
			assert.equal(last?.conversationId, "conv-a");
			assert.equal(sent(last).trim(), "and then?");
		}
		// sync: a steer-led dispatch settles digest-shaped (pre-existing), so
		// this turn rebuilds a fresh conversation with labeled reference history.
	} finally {
		if (prev === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prev;
		h.cleanup();
	}
});

for (const [label, bResult, bRetryable] of [
	["succeeds", { response: "B answered" }, false],
	["hits a retryable notice", { response: QUOTA }, true],
	["hits an auth notice", { response: AUTH }, true],
] as const)
for (const origin of ["main", "late"] as const)
test(`R2 rebound: an effectful ${origin} A failure stays the result when B ${label}`, async () => {
	const h = harness("acp", 30);
	try {
		// main: A runs a command after the park, then hits quota. late: A
		// settles clean; the late run with A's stranded answer writes, then quota.
		const { before, parked } =
			origin === "main"
				? await parkWithSteer(h, { rebind: true, aTail: [...RUN, say(QUOTA)], aResponse: QUOTA })
				: await parkWithSteer(h, { rebind: true, strand: true });
		if (origin === "late") h.d.scripts.push({ activities: [...WRITE, say(QUOTA)], response: QUOTA });
		h.d.scripts.push(bResult);
		const p2 = await h.pass(before);
		if (origin === "main") await parked;
		else void parked;
		const b = h.d.runs.find((r) => r.conversationId === "conv-b");
		assert.ok(b, "the steer routed to the rebound destination");
		assert.match(b.prompt ?? "", new RegExp(UNSENT));
		assert.ok(isExplicitFailure(p2.terminal), `A's effectful failure must stay visible: ${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		const runs = h.d.runs.length;
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?")]);
		assert.equal(h.d.runs.length, runs + 1);
		const next = sent(h.d.runs[runs]);
		assert.equal(h.d.runs[runs]?.conversationId, "conv-b");
		assert.equal(count(next, UNSENT), bRetryable ? 1 : 0, `B ${label}: the steer ships ${bRetryable ? "exactly once more" : "never again"}:\n${next}`);
		assert.equal(count(h.d.runs[runs]?.prompt ?? "", "RUN BUILD"), 0);
		assert.equal(count(h.d.runs[runs]?.prompt ?? "", "USER ANSWER"), 0);
	} finally {
		h.cleanup();
	}
});
for (const replaced of [false, true])
test(`held steer image ${replaced ? "replaced under the same timestamp is not recovered" : "is recovered once"}`, async () => {
	const h = harness("acp");
	try {
		const { before, parked } = await parkWithSteer(h, { aTail: [...RUN, say(QUOTA)], aResponse: QUOTA });
		const steer = before.at(-1)!;
		const withImage = (data: string): Message => ({
			...steer, role: "user",
			content: [{ type: "text", text: UNSENT }, { type: "image", data, mimeType: "image/png" }],
		});
		const imageIndex = before.length - 1;
		before[imageIndex] = withImage("YQ==");
		before.push(user("same tail"));
		const failed = await h.pass(before);
		await parked;
		assert.ok(isExplicitFailure(failed.terminal));
		before[imageIndex] = withImage(replaced ? "Yg==" : "YQ==");
		h.d.scripts.push({ response: "checked" });
		await h.pass([...before, asTranscript(failed.terminal), user("check only")]);
		const request = h.d.runs.at(-1)!;
		assert.equal(count(request.prompt, UNSENT), replaced ? 0 : 1);
		assert.deepEqual(request.images ?? [], replaced ? [] : [{ data: "YQ==", mimeType: "image/png" }]);
	} finally {
		h.cleanup();
	}
});


test("R2 rebound: A's effectful failure survives a detached run that parks, and the continuation surfaces it", async () => {
	const h = harness("acp");
	try {
		const { before, parked } = await parkWithSteer(h, { rebind: true, aTail: [...RUN, say(QUOTA)], aResponse: QUOTA });
		// B takes the steer and parks on its own bridge call.
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c2", name: "bash", args: {} }], response: "B answered" });
		const p2 = await h.pass(before);
		await parked;
		assert.equal(p2.terminal?.stopReason, "toolUse", "B's park ends this pass");
		const bParked = h.rt.onToolCall("c2", "bash", {}, new AbortController().signal);
		const p3 = await h.pass([...before, asTranscript(p2.terminal), toolResult("c2", "B built")]);
		await bParked;
		assert.ok(isExplicitFailure(p3.terminal), `A's failure must not vanish behind B's park: ${p3.terminal?.stopReason} ${p3.terminal?.errorMessage}`);
		// Once surfaced it is spent: the next deliberate turn starts clean.
		h.d.scripts.push({ response: "fine" });
		const p4 = await h.pass([...before, asTranscript(p2.terminal), toolResult("c2", "B built"), asTranscript(p3.terminal), user("what now?")]);
		assert.equal(p4.terminal?.stopReason, "stop");
	} finally {
		h.cleanup();
	}
});

test("R2 same destination: a post-bridge quota holds the steer for deliberate recovery", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [...READ, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const wrap = p1.toolCalls[0];
		assert.ok(wrap, "the read parks on a follow-up Pi call");
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(wrap.id, "notes"), user(UNSENT)];
		const p2 = await h.pass(before);
		assert.equal(p2.terminal?.stopReason, "error");
		assert.ok(isExplicitFailure(p2.terminal));
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("continue")]);
		const next = sent(h.d.runs[h.d.runs.length - 1]);
		assert.equal(count(next, UNSENT), 1, next);
	} finally {
		h.cleanup();
	}
});

for (const mode of ["digest", "sync"] as const)
test(`R2 same destination (${mode}): the delivery boundary stops before the held steer, so agy still learns it once after another provider answered`, async () => {
	const prev = process.env.AGY_HANDOFF;
	if (mode === "sync") process.env.AGY_HANDOFF = "sync";
	const h = harness("acp");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const parked = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "built"), user(UNSENT)];
		const p2 = await h.pass(before);
		await parked;
		assert.ok(isExplicitFailure(p2.terminal));
		// Another provider answers next (it saw the steer), so the queued
		// redelivery is dropped; only the persisted boundary keeps agy whole.
		const foreign = {
			...(asTranscript(p0.terminal) as unknown as AssistantMessage),
			provider: "other",
			model: "other-model",
			content: [{ type: "text", text: "FOREIGN ANSWER" }],
			stopReason: "stop",
			timestamp: Date.now(),
		} as unknown as Message;
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?"), foreign, user("back to agy")]);
		const next = sent(h.d.runs[h.d.runs.length - 1]);
		assert.equal(h.d.runs[h.d.runs.length - 1]?.conversationId, "conv-a");
		assert.equal(count(next, UNSENT), 1, `the held steer reaches agy exactly once, as context:\n${next}`);
		assert.equal(count(next, "RUN BUILD"), 0, next);
	} finally {
		if (prev === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prev;
		h.cleanup();
	}
});

// Review R3: a parked dispatch's outcome and failure ride the tool call that
// parked it, not the live handle. Both real drivers clear the active handle
// when agy settles (failAll runs at turn end), and agy can settle while pi
// still runs the tool (an escalated question, a follow-up park display
// follow-up call). The tool result must still reach that dispatch's outcome, once,
// in its own session.

test("R3 rebound: B settles before the escalated answer returns; A's effectful failure still surfaces and nothing resumes", async () => {
	// Only the question escalates: A's command resolves on its continuation
	// however slow the run is, so the strand under test is B's alone.
	const h = harness("acp", (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		const { before, parked } = await parkWithSteer(h, { rebind: true, aTail: [...RUN, say(QUOTA)], aResponse: QUOTA });
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c2", name: "ask_user_question", args: {} }, say("B moves on")], response: "B moves on" });
		const p2 = await h.pass(before);
		await parked;
		assert.equal(p2.terminal?.stopReason, "toolUse", "B's question ends this pass");
		assert.deepEqual(await h.rt.onToolCall("c2", "ask_user_question", {}, new AbortController().signal), {
			escalated: true,
			callId: "c2",
			name: "ask_user_question",
		});
		h.d.finishInBackground();
		assert.equal(h.d.activeHandle, null, "B settled: reentry finds nothing");
		const runs = h.d.runs.length;
		h.d.scripts.push({ response: "B got the answer" });
		const after = [...before, asTranscript(p2.terminal), toolResult("c2", "B ANSWER")];
		const p3 = await h.pass(after);
		assert.ok(isExplicitFailure(p3.terminal), `A's failure must not vanish behind B's settle: ${p3.terminal?.stopReason} ${p3.terminal?.errorMessage}`);
		const late = h.d.runs.slice(runs);
		assert.equal(late.length, 1, "the answer is delivered to B once");
		assert.equal(late[0]?.conversationId, "conv-b");
		assert.equal(count(late[0]?.prompt ?? "", "B ANSWER"), 1);
		assert.equal(count(sent(late[0]), "RUN BUILD"), 0);
		// Consumed once: the next deliberate turns are clean.
		h.d.scripts.push({ response: "fine" });
		const p4 = await h.pass([...after, asTranscript(p3.terminal), user("what now?")]);
		assert.equal(p4.terminal?.stopReason, "stop");
		const next = h.d.runs[h.d.runs.length - 1];
		assert.equal(next?.conversationId, "conv-b");
		for (const s of ["RUN BUILD", UNSENT, "B ANSWER"]) assert.equal(count(next?.prompt ?? "", s), 0, `${s}: ${next?.prompt}`);
	} finally {
		h.cleanup();
	}
});

for (const steer of [false, true])
for (const digest of [true, false])
test(`R3 follow-up park: a command's bridge result after agy settled with quota fails explicitly without RESUME${steer ? ", the steer ships once" : ""} (digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const wrap = p1.toolCalls[0];
		assert.ok(wrap, "the command parks on its follow-up Pi call");
		h.d.finishInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(wrap.id, "deployed"), ...(steer ? [user(UNSENT)] : [])];
		const p2 = await h.pass(before);
		assert.equal(h.d.runs.length, 2, `no automatic resume after an executed failure: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(h.d.runs.length, 3);
		const next = sent(h.d.runs[2]);
		assert.equal(h.d.runs[2]?.conversationId, "conv-a");
		assert.equal(count(next, "RUN BUILD"), 0, next);
		assert.doesNotMatch(next, /continue|resume/i, next);
		assert.equal(count(next, UNSENT), steer ? 1 : 0, next);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(sent(h.d.runs[3]).trim(), "and then?");
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

test("R3: a Pi bridge call after a native read makes a quota settle non-retryable", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [...READ, say(QUOTA)], response: QUOTA });
		const ask = user("read the notes");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const wrap = p1.toolCalls[0];
		assert.ok(wrap);
		h.d.finishInBackground();
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(wrap.id, "notes")]);
		assert.equal(p2.terminal?.stopReason, "error");
		assert.ok(isExplicitFailure(p2.terminal));
	} finally {
		h.cleanup();
	}
});

for (const mode of ["digest", "sync"] as const)
test(`R3 ACP (${mode}): A's own escalated question, then a command and quota while pi waits; the answer surfaces the failure and is not auto-resumed`, async () => {
	const prev = process.env.AGY_HANDOFF;
	if (mode === "sync") process.env.AGY_HANDOFF = "sync";
	const h = harness("acp", 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		assert.equal(p1.terminal?.stopReason, "toolUse");
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before);
		assert.equal(h.d.runs.length, 2, `nothing dispatches into the failed conversation: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		// The unsent answer rides the next deliberate prompt once, with it,
		// into the same conversation; the executed request never does.
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		const next = sent(h.d.runs[2]);
		assert.equal(h.d.runs[2]?.conversationId, "conv-a");
		assert.equal(count(next, "RUN BUILD"), 0, next);
		assert.equal(count(next, "USER ANSWER"), 1, next);
		assert.match(h.d.runs[2]?.prompt ?? "", /what now\?/);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		const last = h.d.runs[3];
		assert.equal(count(last?.prompt ?? "", "USER ANSWER") + count(last?.prompt ?? "", "RUN BUILD"), 0, "no live replay");
		if (mode === "digest") assert.equal(sent(last).trim(), "and then?");
		// sync: the late delivery settles digest-shaped (pre-existing), so this
		// turn rebuilds a fresh conversation with labeled reference history.
	} finally {
		if (prev === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prev;
		h.cleanup();
	}
});

test("R3 isolation: another session's same call id neither consumes nor inherits the parked failure", async () => {
	const x = harness("acp", 30);
	const y = harness("acp", 30);
	try {
		x.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, say(QUOTA)], response: QUOTA });
		const xAsk = user("X RUN");
		const xp1 = await x.pass([xAsk]);
		await x.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		x.d.finishInBackground();
		// Session Y parks on its own c1 and answers it live.
		y.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }], response: "Y done" });
		const yAsk = user("Y RUN");
		const yp1 = await y.pass([yAsk]);
		const yParked = y.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		const yp2 = await y.pass([yAsk, asTranscript(yp1.terminal), toolResult("c1", "Y built")]);
		await yParked;
		assert.equal(yp2.terminal?.stopReason, "stop", `${yp2.terminal?.errorMessage}`);
		const xp2 = await x.pass([xAsk, asTranscript(xp1.terminal), toolResult("c1", "X ANSWER")]);
		assert.ok(isExplicitFailure(xp2.terminal), `${xp2.terminal?.stopReason} ${xp2.terminal?.errorMessage}`);
	} finally {
		x.cleanup();
		y.cleanup();
	}
});

for (const digest of [true, false])
test(`R3 rebound: a stranded answer's late A run hits an auth notice; the detached steer still reaches B once (digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness("acp", 30);
	try {
		const { before } = await parkWithSteer(h, { rebind: true, strand: true });
		h.d.scripts.push({ response: AUTH });
		const p2 = await h.pass(before);
		assert.equal(p2.terminal?.stopReason, "error", `${p2.terminal?.errorMessage}`);
		const runs = h.d.runs.length;
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?")]);
		assert.equal(h.d.runs.length, runs + 1);
		const next = h.d.runs[runs];
		assert.equal(next?.conversationId, "conv-b");
		assert.equal(count(next?.prompt ?? "", UNSENT), 1, `the steer is live input, once:\n${sent(next)}`);
		assert.ok((next?.prompt ?? "").indexOf(UNSENT) < (next?.prompt ?? "").indexOf("what now?"));
		assert.equal(count(sent(next), "USER ANSWER"), 0);
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

test("R3 follow-up park: prose streamed before the park does not hide the settled notice", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const PROSE = "Running the build now.\n";
		h.d.scripts.push({ activities: [say(PROSE), ...RUN, say(QUOTA)], response: PROSE + QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const wrap = p1.toolCalls[0];
		assert.ok(wrap);
		h.d.finishInBackground();
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(wrap.id, "deployed")]);
		assert.equal(h.d.runs.length, 2, `no automatic resume: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
	} finally {
		h.cleanup();
	}
});

// Review R4: (1) a tool result another provider already answered is
// history: it must neither resurrect the settled agy dispatch nor turn the
// user turns that provider answered into live steers. (2) The settled
// dispatch is classified from the activities agy actually emitted after the
// park (the last activity boundary), never from a text offset.

/** The live input of a dispatch: the prompt after any inline system
 *  prompt or digest block (follow-up park joins them with "---"). */
function liveInput(req: DriverTurnRequest | undefined): string {
	const parts = (req?.prompt ?? "").split("\n\n---\n\n");
	return (parts[parts.length - 1] ?? "").trim();
}
function foreignTurn(like: AssistantMessage | undefined, text: string): Message {
	return {
		...(asTranscript(like) as unknown as AssistantMessage),
		provider: "other",
		model: "other-model",
		api: "other-api",
		content: [{ type: "text", text }],
		stopReason: "stop",
		errorMessage: undefined,
		timestamp: Date.now(),
	} as unknown as Message;
}

for (const scenario of ["follow-up park", "acp"] as const)
for (const digest of [true, false])
for (const settle of ["notice", "clean"] as const)
test(`R4 [${scenario}] provider switch (digest ${digest ? "on" : "off"}, ${settle} settle): a result another provider answered stays history`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const tail = settle === "notice" ? [say(QUOTA)] : [say("all done")];
		const response = settle === "notice" ? QUOTA : "all done";
		if (scenario === "follow-up park") h.d.scripts.push({ activities: [...RUN, ...tail], response });
		else h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, ...tail], response });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const id = p1.toolCalls[0]?.id;
		assert.ok(id);
		if (scenario === "acp") await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		// Another provider takes the result, then answers a request of its own.
		const history = [
			first,
			asTranscript(p0.terminal),
			ask,
			asTranscript(p1.terminal),
			toolResult(id, "deployed"),
			foreignTurn(p0.terminal, "OTHER: build is out"),
			user("RELEASE NOW"),
			foreignTurn(p0.terminal, "OTHER: released"),
		];
		const runs = h.d.runs.length;
		h.d.scripts.push({ response: "status is fine" });
		const statusOnly = user("status only");
		const p2 = await h.pass([...history, statusOnly]);
		assert.equal(p2.terminal?.stopReason, "stop", `no resurrected failure: ${p2.terminal?.errorMessage}`);
		assert.equal(h.d.runs.length, runs + 1, "one dispatch, for the new prompt");
		assert.equal(liveInput(h.d.runs[runs]), "status only", sent(h.d.runs[runs]));
		if (!digest) assert.equal(count(sent(h.d.runs[runs]), "RELEASE NOW"), 0, sent(h.d.runs[runs]));
		h.d.scripts.push({ response: "ok" });
		await h.pass([...history, statusOnly, asTranscript(p2.terminal), user("what now?")]);
		assert.equal(liveInput(h.d.runs[runs + 1]), "what now?", sent(h.d.runs[runs + 1]));
		assert.equal(count(sent(h.d.runs[runs + 1]), "RELEASE NOW"), 0, `${sent(h.d.runs[runs])}\n=====\n${sent(h.d.runs[runs + 1])}`);
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R4 [${scenario}] prose and a command after the park, then quota, all before the result: explicit failure, nothing re-emitted or delivered`, async () => {
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const PROSE = "Now deploying.\n";
		const park: DriverActivity[] =
			scenario === "follow-up park" ? [...READ] : [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }];
		h.d.scripts.push({ activities: [...park, say(PROSE), ...RUN, say(QUOTA)], response: PROSE + QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const id = p1.toolCalls[0]?.id;
		assert.ok(id);
		if (scenario === "acp") await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(id, "USER ANSWER")]);
		// The settled turn's buffered command is evidence only: no card or
		// call is built from it (review R5), and nothing is dispatched.
		assert.deepEqual(p2.toolCalls, []);
		assert.equal(h.d.runs.length, 2, `no automatic delivery: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		assert.ok(noFailoverMarkers(p2.terminal?.errorMessage), p2.terminal?.errorMessage);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R4 [${scenario}] a prose-led notice after the park stays a reply (anchor kept)`, async () => {
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const PROSE = "Quota note for you: " + QUOTA;
		const park: DriverActivity[] =
			scenario === "follow-up park" ? [...RUN] : [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }];
		h.d.scripts.push({ activities: [...park, say(PROSE)], response: PROSE });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const id = p1.toolCalls[0]?.id;
		assert.ok(id);
		if (scenario === "acp") await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(id, "USER ANSWER")]);
		assert.notEqual(p2.terminal?.stopReason, "error", `${p2.terminal?.errorMessage}`);
	} finally {
		h.cleanup();
	}
});

for (const digest of [true, false])
test(`R4 [acp] an aborted MCP request (tombstone) before a quota settle: explicit failure, the result reaches agy once with the next deliberate prompt (digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness("acp", 5_000);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const ac = new AbortController();
		const parked = h.rt.onToolCall("c1", "bash", {}, ac.signal).catch(() => "rejected");
		ac.abort();
		assert.equal(await parked, "rejected");
		assert.ok(h.rt.peekDeadEntry("c1"), "the park is a tombstone");
		h.d.finishInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "BUILD OUTPUT")];
		const p2 = await h.pass(before);
		assert.equal(h.d.runs.length, 2, `no automatic late delivery: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		const next = h.d.runs[2];
		assert.equal(next?.conversationId, "conv-a");
		assert.equal(count(next?.prompt ?? "", "BUILD OUTPUT"), 1, sent(next));
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "RUN BUILD"), 0, sent(next));
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "BUILD OUTPUT"), 0, sent(h.d.runs[3]));
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R4 [${scenario}] a live agy turn still parked on a result another provider took is closed, not resumed`, async () => {
	const h = harness(scenario);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const park: DriverActivity[] =
			scenario === "follow-up park" ? [...RUN] : [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }];
		h.d.scripts.push({ activities: [...park, say("OLD WORK CONTINUES")], response: "OLD WORK CONTINUES" });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const id = p1.toolCalls[0]?.id;
		assert.ok(id);
		const parked = scenario === "acp" ? h.rt.onToolCall("c1", "bash", {}, new AbortController().signal).catch((e: Error) => e.message) : undefined;
		assert.ok(h.d.activeHandle, "agy is still parked");
		const history = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(id, "deployed"),
			foreignTurn(p0.terminal, "OTHER: build is out"), user("RELEASE NOW"), foreignTurn(p0.terminal, "OTHER: released")];
		h.d.scripts.push({ response: "status is fine" });
		const statusOnly = user("status only");
		const p2 = await h.pass([...history, statusOnly]);
		assert.deepEqual(h.d.closes, ["superseded"]);
		assert.equal(p2.terminal?.stopReason, "stop", `${p2.terminal?.errorMessage}`);
		assert.doesNotMatch(JSON.stringify(p2.terminal?.content ?? []), /OLD WORK/);
		assert.equal(h.d.runs.length, 3);
		assert.equal(liveInput(h.d.runs[2]), "status only", sent(h.d.runs[2]));
		if (parked) assert.equal(typeof (await parked), "string", "the superseded bridge request is answered, not left hanging");
		assert.equal(h.rt.pendingIds.length + h.rt.deadIds.length, 0, "nothing left to late-deliver");
		h.d.scripts.push({ response: "ok" });
		await h.pass([...history, statusOnly, asTranscript(p2.terminal), user("what now?")]);
		assert.equal(liveInput(h.d.runs[3]), "what now?", sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
});

test("R4 [follow-up park] multiple parks: the second park's result after a quota settle fails explicitly, and the next dispatch carries nothing", async () => {
	const h = harness("follow-up park");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [...READ, ...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const w1 = p1.toolCalls[0];
		assert.ok(w1);
		const t1 = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(w1.id, "notes")];
		const p2 = await h.pass(t1);
		const w2 = p2.toolCalls[0];
		assert.ok(w2, "the command parks its own follow-up call on the live turn");
		h.d.finishInBackground();
		const t2 = [...t1, asTranscript(p2.terminal), toolResult(w2.id, "deployed")];
		const p3 = await h.pass(t2);
		assert.equal(h.d.runs.length, 2, `no automatic resume: ${h.d.runs[2]?.prompt}`);
		assert.ok(isExplicitFailure(p3.terminal), `${p3.terminal?.stopReason} ${p3.terminal?.errorMessage}`);
		// No stale carry: a later dispatch that parks a read and ends cleanly
		// is its own turn.
		h.d.scripts.push({ activities: [...READ, say("fine")], response: "fine" });
		const next = user("look again");
		const t3 = [...t2, asTranscript(p3.terminal), next];
		const p4 = await h.pass(t3);
		assert.equal(count(sent(h.d.runs[2]), "look again"), 1);
		const w3 = p4.toolCalls[0];
		assert.ok(w3);
		const p5 = await h.pass([...t3, asTranscript(p4.terminal), toolResult(w3.id, "notes")]);
		assert.equal(p5.terminal?.stopReason, "stop", `${p5.terminal?.errorMessage}`);
		assert.equal(h.d.runs.length, 3);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R4 [${scenario}] a cancelled result pass neither resumes nor replays on the next deliberate prompt`, async () => {
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		if (scenario === "follow-up park") h.d.scripts.push({ activities: [...RUN, say(QUOTA)], response: QUOTA });
		else h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const id = p1.toolCalls[0]?.id;
		assert.ok(id);
		if (scenario === "acp") await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		const ac = new AbortController();
		ac.abort();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult(id, "ANSWER")];
		const p2 = await h.pass(before, ac.signal);
		assert.notEqual(p2.terminal?.stopReason, "stop");
		assert.equal(h.d.runs.length, 2, `nothing dispatched on a cancelled pass: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?")]);
		const next = h.d.runs[2];
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "RUN BUILD"), 0, sent(next));
		assert.doesNotMatch(next?.prompt ?? "", /previous attempt of this turn failed/);
	} finally {
		h.cleanup();
	}
});

test("R4 [acp] a new call reusing an answered id is not retired by its namesake", async () => {
	const h = harness("acp");
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }], response: "A done" });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([ask]);
		const parked1 = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		const t1 = [ask, asTranscript(p1.terminal), toolResult("c1", "first")];
		const p2 = await h.pass(t1);
		await parked1;
		assert.equal(p2.terminal?.stopReason, "stop");
		// agy's next dispatch reuses the id; its fresh result must continue it.
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say("second done")], response: "second done" });
		const again = user("again");
		const t2 = [...t1, asTranscript(p2.terminal), again];
		const p3 = await h.pass(t2);
		assert.equal(p3.terminal?.stopReason, "toolUse");
		const parked2 = h.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		const p4 = await h.pass([...t2, asTranscript(p3.terminal), toolResult("c1", "second")]);
		// Answered, not retired (which would reject it) or left hanging.
		assert.equal((await parked2 as { isError?: boolean }).isError, false);
		assert.equal(p4.terminal?.stopReason, "stop");
		assert.match(JSON.stringify(p4.terminal?.content ?? []), /second done/);
		assert.equal(h.d.runs.length, 2);
	} finally {
		h.cleanup();
	}
});

test("R4 sessions: a historical id in one session neither closes nor retires another session's live park of the same id", async () => {
	const x = harness("acp");
	const y = harness("acp");
	try {
		// X: agy parks c1 and pi is still running it.
		x.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say("X done")], response: "X done" });
		const xAsk = user("X RUN");
		const xp1 = await x.pass([xAsk]);
		const xParked = x.rt.onToolCall("c1", "bash", {}, new AbortController().signal);
		// Y: its own c1 was answered by another provider.
		y.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }], response: "Y" });
		const yAsk = user("Y RUN");
		const yp1 = await y.pass([yAsk]);
		const yParked = y.rt.onToolCall("c1", "bash", {}, new AbortController().signal).catch(() => "closed");
		y.d.scripts.push({ response: "y ok" });
		await y.pass([yAsk, asTranscript(yp1.terminal), toolResult("c1", "y"), foreignTurn(yp1.terminal, "OTHER"), user("y next")]);
		await yParked;
		assert.deepEqual(y.d.closes, ["superseded"]);
		assert.deepEqual(x.d.closes, []);
		assert.deepEqual(x.rt.pendingIds, ["c1"]);
		const xp2 = await x.pass([xAsk, asTranscript(xp1.terminal), toolResult("c1", "x")]);
		await xParked;
		assert.equal(xp2.terminal?.stopReason, "stop");
		assert.match(JSON.stringify(xp2.terminal?.content ?? []), /X done/);
	} finally {
		x.cleanup();
		y.cleanup();
	}
});

// Review R5: the narrower contract. A disconnected tool or a dispatch whose
// outcome cannot be judged stops with an explicit, non-retryable error; no
// buffered call of a settled turn is ever re-emitted, and an answer another
// turn completed never goes live again. Healthy owned continuations and the
// read-only quota failover are unchanged.

for (const digest of [true, false])
test(`R5 [acp] a call agy abandoned in the settled buffer is never emitted for pi to run (digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness("acp", (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({
			activities: [
				{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
				{ type: "bridge_call", callId: "c2", name: "bash", args: { command: "deploy" } },
				say(QUOTA),
			],
			response: QUOTA,
		});
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		assert.equal(p1.toolCalls[0]?.id, "c1");
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		// agy asks for B while pi is busy, then drops it and settles on quota.
		const ac = new AbortController();
		const b = h.rt.onToolCall("c2", "bash", { command: "deploy" }, ac.signal).catch((e: Error) => e.message);
		ac.abort();
		await b;
		h.d.finishInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before);
		assert.deepEqual(p2.toolCalls, [], "no executable call for the abandoned park");
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		assert.ok(noFailoverMarkers(p2.terminal?.errorMessage), p2.terminal?.errorMessage);
		assert.equal(h.d.runs.length, 2, `nothing dispatched: ${h.d.runs[2]?.prompt}`);
		// The next deliberate prompt: the unserved answer once, never B.
		h.d.scripts.push({ response: "ok" });
		const whatNow = user("what now?");
		const p3 = await h.pass([...before, asTranscript(p2.terminal), whatNow]);
		const next = h.d.runs[2];
		assert.equal(next?.conversationId, "conv-a");
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(next?.prompt ?? "", "USER ANSWER"), 1, next?.prompt);
		assert.equal(count(sent(next), "deploy"), 0, sent(next));
		assert.equal(count(sent(next), "RUN BUILD"), 0, sent(next));
		assert.equal(p3.terminal?.stopReason, "stop");
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

for (const digest of [true, false])
test(`R5 [acp] an escalated answer a failed continuation already resolved is retired once another provider completes the request (digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness("acp", 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		const answer = toolResult("c1", "START DEPLOYMENT NOW");
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), answer]);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		assert.equal(h.d.runs.length, 2);
		// Another provider completes the request, then the user returns.
		const history = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), answer, asTranscript(p2.terminal),
			user("finish it elsewhere"), foreignTurn(p0.terminal, "OTHER: deployment done")];
		h.d.scripts.push({ response: "fine" });
		const statusOnly = user("status only");
		const p3 = await h.pass([...history, statusOnly]);
		assert.equal(p3.terminal?.stopReason, "stop", `${p3.terminal?.errorMessage}`);
		assert.equal(h.d.runs.length, 3);
		const next = h.d.runs[2];
		assert.equal(next?.prompt?.trim(), "status only", next?.prompt);
		if (!digest) assert.equal(count(sent(next), "START DEPLOYMENT NOW"), 0, sent(next));
		h.d.scripts.push({ response: "ok" });
		await h.pass([...history, statusOnly, asTranscript(p3.terminal), user("what now?")]);
		assert.equal(h.d.runs[3]?.prompt?.trim(), "what now?", h.d.runs[3]?.prompt);
		assert.equal(count(sent(h.d.runs[3]), "START DEPLOYMENT NOW"), 0, sent(h.d.runs[3]));
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
for (const order of ["agy settles first", "pi returns first"] as const)
for (const digest of [true, false])
test(`R5 [${scenario}] a cut-off MCP request stops explicitly in either race order (${order}, digest ${digest ? "on" : "off"})`, async () => {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	const h = harness(scenario);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say(QUOTA)], response: QUOTA });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const ac = new AbortController();
		const parked = h.rt.onToolCall("c1", "bash", {}, ac.signal).catch(() => "rejected");
		ac.abort();
		assert.equal(await parked, "rejected");
		if (order === "agy settles first") h.d.finishInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "BUILD OUTPUT")];
		const p2 = await h.pass(before);
		// A still-running owner is closed by the stop (review R6), so nothing
		// keeps acting unseen and the next prompt does not queue behind it.
		assert.deepEqual(h.d.closes, order === "pi returns first" ? ["unconfirmed-tool-owner"] : []);
		if (order === "pi returns first") assert.equal(p2.terminal?.errorMessage, UNCONFIRMED_TOOL_STOP_MESSAGE);
		assert.equal(h.d.runs.length, 2, `no automatic late delivery: ${h.d.runs[2]?.prompt}`);
		assert.deepEqual(p2.toolCalls, []);
		assert.ok(isExplicitFailure(p2.terminal), `${p2.terminal?.stopReason} ${p2.terminal?.errorMessage}`);
		assert.ok(noFailoverMarkers(p2.terminal?.errorMessage), p2.terminal?.errorMessage);
		// The kept result rides the next deliberate prompt once, then is spent.
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		const next = h.d.runs[2];
		assert.equal(next?.conversationId, "conv-a");
		assert.equal(count(next?.prompt ?? "", "BUILD OUTPUT"), 1, sent(next));
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "RUN BUILD"), 0, sent(next));
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "BUILD OUTPUT"), 0, sent(h.d.runs[3]));
	} finally {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
		h.cleanup();
	}
});

test("R5 [acp] control: a cut-off MCP request whose turn settled cleanly still late-delivers", async () => {
	const h = harness("acp");
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say("moved on")], response: "moved on" });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const ac = new AbortController();
		const parked = h.rt.onToolCall("c1", "bash", {}, ac.signal).catch(() => "rejected");
		ac.abort();
		await parked;
		h.d.finishInBackground();
		h.d.scripts.push({ response: "got it" });
		const p2 = await h.pass([first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "BUILD OUTPUT")]);
		assert.equal(p2.terminal?.stopReason, "stop", `${p2.terminal?.errorMessage}`);
		assert.equal(h.d.runs.length, 3);
		assert.equal(count(h.d.runs[2]?.prompt ?? "", "BUILD OUTPUT"), 1);
	} finally {
		h.cleanup();
	}
});

// Review R6: one set of invariants. (1) pi gets an executable bridge call
// only while its request is still pending for that dispatch; (2) a result
// is redelivered without new user input only when its owning turn
// confirmed a clean completion; (3) the stop is one constant, non-retryable
// message that carries no model-controlled text. Each stop keeps the
// results for the next deliberate prompt and replays nothing stale.

function withDigest<T>(digest: boolean, fn: () => Promise<T>): Promise<T> {
	const prev = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = digest ? "1" : "0";
	return fn().finally(() => {
		if (prev === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prev;
	});
}

/** The stop the user sees: explicit, constant, not retried by pi, not an
 *  account-failover trigger, and free of the tool's name. */
function assertConstantStop(terminal: AssistantMessage | undefined, toolName?: string): void {
	assert.equal(terminal?.stopReason, "error");
	assert.equal(terminal?.errorMessage, UNCONFIRMED_TOOL_STOP_MESSAGE);
	assert.equal(isRetryableAssistantError(terminal!), false);
	assert.ok(noFailoverMarkers(terminal?.errorMessage), terminal?.errorMessage);
	if (toolName) assert.equal(terminal?.errorMessage?.includes(toolName), false);
}

test("R6 the stop message is constant and clear of pi-ai retry markers and account-failover triggers", () => {
	const msg = { stopReason: "error", errorMessage: UNCONFIRMED_TOOL_STOP_MESSAGE } as AssistantMessage;
	assert.equal(isRetryableAssistantError(msg), false);
	assert.ok(noFailoverMarkers(UNCONFIRMED_TOOL_STOP_MESSAGE));
});

// Names a model can give an authorized pi tool, chosen to trip pi-ai's retry
// classifier or the account-failover rules if they were interpolated.
const ADVERSARIAL = ["set_rate_limit", "update_timeout", "get_usage_limits", "fix_429_overloaded", "service_unavailable_retry"];

for (const scenario of ["follow-up park", "acp"] as const)
for (const digest of [true, false])
test(`R6 [${scenario}] live reentry never emits a call whose request agy dropped while pi was busy (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness(scenario, (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({
			activities: [
				{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
				{ type: "bridge_call", callId: "c2", name: "bash", args: { command: "deploy" } },
				say("deployed"),
			],
			response: "deployed",
		});
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		assert.deepEqual(p1.toolCalls.map((c) => c.id), ["c1"]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		// agy requests B while pi is busy, then drops it; agy is still live.
		const ac = new AbortController();
		const b = h.rt.onToolCall("c2", "bash", { command: "deploy" }, ac.signal).catch(() => "rejected");
		ac.abort();
		assert.equal(await b, "rejected");
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before);
		assert.deepEqual(p2.toolCalls, [], "the dropped request is never handed to pi");
		assertConstantStop(p2.terminal, "bash");
		assert.deepEqual(h.d.closes, ["unowned-tool-call"]);
		assert.equal(h.d.runs.length, 2, `nothing dispatched: ${h.d.runs[2]?.prompt}`);
		// Next deliberate prompt: A's answer once, never B, never the old ask.
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		const next = h.d.runs[2];
		assert.equal(next?.conversationId, "conv-a");
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "USER ANSWER"), 1, sent(next));
		assert.equal(count(sent(next), "deploy"), 0, sent(next));
		assert.equal(count(next?.prompt ?? "", "RUN BUILD"), 0, next?.prompt);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "USER ANSWER"), 0, sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
}));

for (const scenario of ["follow-up park", "acp"] as const)
test(`R6 [${scenario}] control: a second call still pending for the live dispatch is emitted on reentry`, async () => {
	const h = harness(scenario, (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({
			activities: [
				{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
				{ type: "bridge_call", callId: "c2", name: "bash", args: { command: "ls" } },
				say("listed"),
			],
			response: "listed",
		});
		const ask = user("look");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		const p2 = await h.pass([ask, asTranscript(p1.terminal), toolResult("c1", "yes")]);
		assert.deepEqual(p2.toolCalls.map((c) => c.id), ["c2"]);
		assert.equal(p2.terminal?.stopReason, "toolUse");
		const p3 = await h.pass([ask, asTranscript(p1.terminal), toolResult("c1", "yes"), asTranscript(p2.terminal), toolResult("c2", "a b")]);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		assert.deepEqual(h.d.closes, []);
	} finally {
		h.cleanup();
	}
});

for (const name of ADVERSARIAL)
for (const path of ["unowned call", "running owner"] as const)
test(`R6 [acp] an adversarial tool name ${name} (${path}) never reaches the error text, and pi's retry projection replays nothing`, async () => {
	const h = harness("acp", (n) => (n === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const ask = user("RUN BUILD");
		let before: Message[];
		if (path === "unowned call") {
			h.d.scripts.push({
				activities: [
					{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
					{ type: "bridge_call", callId: "c2", name, args: {} },
					say(QUOTA),
				],
				response: QUOTA,
			});
			const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
			await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
			const ac = new AbortController();
			const b = h.rt.onToolCall("c2", name, {}, ac.signal).catch(() => "rejected");
			ac.abort();
			await b;
			before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "HELD ANSWER")];
		} else {
			h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name, args: {} }, say(QUOTA)], response: QUOTA });
			const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
			const ac = new AbortController();
			const parked = h.rt.onToolCall("c1", name, {}, ac.signal).catch(() => "rejected");
			ac.abort();
			await parked;
			before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "HELD ANSWER")];
		}
		const p2 = await h.pass(before);
		assertConstantStop(p2.terminal, name);
		assert.equal(h.d.runs.length, 2);
		// pi's retry projection (same context, error turn dropped) after agy
		// is gone: still nothing automatic, nothing replayed.
		const replay = await h.pass(before);
		assertConstantStop(replay.terminal, name);
		assert.deepEqual(replay.toolCalls, []);
		assert.equal(h.d.runs.length, 2, `no Late tool delivery without a user prompt: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?")]);
		assert.equal(count(sent(h.d.runs[2]), "HELD ANSWER"), 1, sent(h.d.runs[2]));
		assert.match(h.d.runs[2]?.prompt ?? "", /what now\?/);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
for (const digest of [true, false])
for (const owner of ["crashed", "detached"] as const)
test(`R6 [${scenario}] a cut-off request whose owner ${owner === "crashed" ? "exited with ERROR" : "is unknown"} before pi returns stops; the next prompt recovers it once (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness(scenario);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "bash", args: {} }, say("more")], response: "more" });
		const ask = user("RUN BUILD");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		const ac = new AbortController();
		const parked = h.rt.onToolCall("c1", "bash", {}, ac.signal).catch(() => "rejected");
		ac.abort();
		assert.equal(await parked, "rejected");
		if (owner === "crashed") h.d.crashInBackground();
		else h.d.detachLive();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "BUILD OUTPUT")];
		const p2 = await h.pass(before);
		assertConstantStop(p2.terminal, "bash");
		assert.deepEqual(p2.toolCalls, []);
		assert.equal(h.d.runs.length, 2, `no automatic dispatch: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		const next = h.d.runs[2];
		assert.equal(count(sent(next), "BUILD OUTPUT"), 1, sent(next));
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(next?.prompt ?? "", "RUN BUILD"), 0, next?.prompt);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "BUILD OUTPUT"), 0, sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
}));

for (const scenario of ["follow-up park", "acp"] as const)
for (const digest of [true, false])
test(`R6 [${scenario}] an escalated answer whose owner crashed is not redelivered on its own (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, say("more")], response: "more" });
		const ask = user("ASK THEN ACT");
		const p1 = await h.pass([first, asTranscript(p0.terminal), ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.crashInBackground();
		const before = [first, asTranscript(p0.terminal), ask, asTranscript(p1.terminal), toolResult("c1", "THE ANSWER")];
		const p2 = await h.pass(before);
		assertConstantStop(p2.terminal);
		assert.equal(h.d.runs.length, 2, `no automatic dispatch: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		assert.equal(count(sent(h.d.runs[2]), "THE ANSWER"), 1, sent(h.d.runs[2]));
		assert.equal(count(h.d.runs[2]?.prompt ?? "", "ASK THEN ACT"), 0);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "THE ANSWER"), 0, sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
}));

for (const scenario of ["follow-up park", "acp"] as const)
test(`R6 [${scenario}] control: an escalated answer whose owner ended cleanly still redelivers on its own`, async () => {
	const h = harness(scenario, 30);
	try {
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, say("waiting")], response: "waiting" });
		const ask = user("ask me");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.finishInBackground();
		h.d.scripts.push({ response: "thanks" });
		const p2 = await h.pass([ask, asTranscript(p1.terminal), toolResult("c1", "THE ANSWER")]);
		assert.equal(p2.terminal?.stopReason, "stop", p2.terminal?.errorMessage);
		assert.equal(h.d.runs.length, 2);
		assert.equal(count(h.d.runs[1]?.prompt ?? "", "THE ANSWER"), 1);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R6 [${scenario}] a cancelled pass over a dropped request neither emits it nor replays it later`, async () => {
	const h = harness(scenario, (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({
			activities: [
				{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
				{ type: "bridge_call", callId: "c2", name: "bash", args: { command: "deploy" } },
				say("done"),
			],
			response: "done",
		});
		const ask = user("RUN BUILD");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		const ac = new AbortController();
		const b = h.rt.onToolCall("c2", "bash", { command: "deploy" }, ac.signal).catch(() => "rejected");
		ac.abort();
		await b;
		const cancel = new AbortController();
		cancel.abort();
		const before = [ask, asTranscript(p1.terminal), toolResult("c1", "USER ANSWER")];
		const p2 = await h.pass(before, cancel.signal);
		assert.deepEqual(p2.toolCalls, []);
		assert.notEqual(p2.terminal?.stopReason, "toolUse");
		h.d.scripts.push({ response: "ok" });
		await h.pass([...before, asTranscript(p2.terminal), user("what now?")]);
		const last = h.d.runs[h.d.runs.length - 1];
		assert.equal(count(sent(last), "deploy"), 0, sent(last));
		assert.equal(count(last?.prompt ?? "", "RUN BUILD"), 0, last?.prompt);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["acp", "follow-up park"] as const)
test(`[${scenario}] a second occurrence of identical input during a second park is a new steer`, async () => {
	const h = harness(scenario);
	try {
		const { before, p2 } = await steerAfterPark(h, {
			activities: [{ type: "bridge_call", callId: "c2", name: "bash", args: {} }, say("done")],
			response: "done",
		});
		assert.deepEqual(p2.toolCalls.map(c => c.id), ["c2"]);
		h.d.scripts.push({ response: "received" });
		const next = await h.pass([...before, asTranscript(p2.terminal), toolResult("c2", "built again"), user(STEER)]);
		assert.equal(next.terminal?.stopReason, "stop");
		assert.deepEqual(h.d.runs.slice(1).map(r => r.prompt), [STEER, STEER]);
	} finally {
		h.cleanup();
	}
});

const lostPrompt: Script = {
	outcome: { status: "ERROR", promptAttempted: true, promptTerminal: false, error: "HTTP 429: rate limit" },
};

for (const digest of [true, false])
for (const kind of ["main", "attached", "detached"] as const)
test(`uncertain ACP ${kind} submission blocks projected retry and never requeues attempted input (digest ${digest})`, () => withDigest(digest, async () => {
	const h = harness("acp");
	try {
		let transcript: Message[];
		let failed: Pass;
		if (kind === "detached") {
			const { before, parked } = await parkWithSteer(h, { rebind: true });
			h.d.scripts.push(lostPrompt);
			transcript = before;
			failed = await h.pass(before);
			await parked;
			assert.equal(h.d.runs.at(-1)?.conversationId, "conv-b");
		} else if (kind === "attached") {
			const { before, p2 } = await steerAfterPark(h, lostPrompt);
			transcript = before;
			failed = p2;
		} else {
			h.d.scripts.push(lostPrompt);
			transcript = [user(STEER)];
			failed = await h.pass(transcript);
		}
		const countBeforeRetry = h.d.runs.length;
		assert.ok(isExplicitFailure(failed.terminal));
		assert.ok(noFailoverMarkers(failed.terminal?.errorMessage));
		assert.match(failed.terminal?.errorMessage ?? "", /could not confirm/);
		const retry = await h.pass(transcript);
		assert.equal(h.d.runs.length, countBeforeRetry);
		assert.equal(retry.terminal?.errorMessage, failed.terminal?.errorMessage);
		await h.pass([...transcript, asTranscript(failed.terminal)]);
		assert.equal(h.d.runs.length, countBeforeRetry, "an error tail is not a resume instruction");
		h.d.scripts.push({ response: "checked" });
		const next = await h.pass([...transcript, user("inspect only")]);
		assert.equal(next.terminal?.stopReason, "stop");
		assert.equal(h.d.runs.length, countBeforeRetry + 1);
		assert.equal(h.d.runs.at(-1)?.prompt, "inspect only");
	} finally {
		h.cleanup();
	}
}));

test("an attached steer cancelled after submission is never replayed on the next prompt", async () => {
	const h = harness("acp");
	try {
		const { before, p2 } = await steerAfterPark(h, {
			activities: WRITE,
			outcome: { aborted: true, promptAttempted: true, promptTerminal: false },
		});
		assert.equal(p2.terminal?.stopReason, "aborted");
		h.d.scripts.push({ response: "ok" });
		const next = await h.pass([...before, asTranscript(p2.terminal), user("inspect only")]);
		assert.equal(next.terminal?.stopReason, "stop");
		assert.equal(h.d.runs.at(-1)?.prompt, "inspect only");
	} finally {
		h.cleanup();
	}
});

test("a setup failure before submission keeps the attached steer available for retry", async () => {
	const h = harness("acp");
	try {
		const { before, p2 } = await steerAfterPark(h, {
			outcome: { status: "ERROR", promptAttempted: false, promptTerminal: false, error: "model selection failed" },
		});
		assert.equal(p2.terminal?.stopReason, "error");
		h.d.scripts.push({ response: "ok" });
		const next = await h.pass(before);
		assert.equal(next.terminal?.stopReason, "stop");
		assert.equal(h.d.runs.at(-1)?.prompt, STEER);
	} finally {
		h.cleanup();
	}
});

// R8: the next deliberate prompt carries a held answer, then itself parks.
// Returning that tool result is not another user instruction.
for (const digest of [true, false])
for (const origin of ["ACP quota", "park crash", "deadline"] as const)
for (const second of ["bash", "ask_user_question"] as const)
test(`R8 ${origin}, digest ${digest}: recovery parking on ${second} neither repeats input nor authorizes an unconfirmed answer`, () => withDigest(digest, async () => {
	const h = harness(origin === "ACP quota" ? "acp" : "follow-up park", (name) => name === "ask_user_question" ? 30 : 5_000);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const bound = [first, asTranscript((await h.pass([first])).terminal)];
		const ask = user("ASK THEN ACT");
	const deadline: Partial<TurnOutcome> = { promptAttempted: true, promptTerminal: false };
		let before: Message[];
		if (origin === "park crash") {
			const { t1, p2, wrap } = await answerThenPark(h, ask, bound);
			h.d.crashInBackground();
			before = [...t1, asTranscript(p2.terminal), toolResult(wrap.id, "deployed")];
		} else {
			const question: DriverActivity = { type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} };
			h.d.scripts.push(origin === "ACP quota"
				? { activities: [question, ...RUN, say(QUOTA)], response: QUOTA }
				: { activities: [question, say("done")], response: "done", outcome: deadline });
			const parked = await h.pass([...bound, ask]);
			assert.deepEqual(parked.toolCalls.map(c => c.id), ["c1"]);
			await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
			if (origin === "ACP quota") h.d.finishInBackground();
			before = [...bound, ask, asTranscript(parked.terminal), toolResult("c1", "THE ANSWER")];
		}
		const stopped = await h.pass(before);
		assert.ok(isExplicitFailure(stopped.terminal));
		assert.equal(h.d.runs.length, 2);

		const uncertain = second === "ask_user_question";
		h.d.scripts.push({
			activities: [{ type: "bridge_call", callId: "c2", name: second, args: {} }, say("done")],
			response: "done",
			...(uncertain ? { outcome: deadline } : {}),
		});
		const recovery = [...before, asTranscript(stopped.terminal), user("DO THIS ONCE")];
		const again = await h.pass(recovery);
		assert.deepEqual(again.toolCalls.map(c => c.id), ["c2"]);
		const dispatch = h.d.runs[2];
		assert.equal(dispatch?.conversationId, "conv-a");
		assert.equal(count(sent(dispatch), "THE ANSWER"), 1);
		assert.equal(count(dispatch.prompt, "DO THIS ONCE"), 1);
		if (uncertain) await h.rt.onToolCall("c2", second, {}, new AbortController().signal);
		const result = await h.pass([...recovery, asTranscript(again.terminal), toolResult("c2", "SECOND RESULT")]);
		const prompts = h.d.runs.slice(2).map(r => r.prompt);
		assert.deepEqual(prompts, [dispatch.prompt], "returning c2 must not start another prompt");
		if (uncertain) assertConstantStop(result.terminal);
		else assert.equal(result.terminal?.stopReason, "stop");
	} finally {
		h.cleanup();
	}
}));

// Review R7: the ownership check covers the exact set each automatic strand
// sweep would claim, not a transcript subset. A queued answer whose owner
// failed or did not confirm a clean completion is held unclaimed (with
// anything else in the same sweep), the pass stops with the constant
// message, and the next deliberate prompt delivers it once.

const LATE = /Late tool delivery/i;

/** c1 (ask_user_question) escalates; pi answers it while agy is live, so
 *  the answer is resolved on the live turn and waits, undelivered, in the
 *  registry. The turn then parks a native command on its follow-up Pi call. */
async function answerThenPark(h: ReturnType<typeof harness>, ask: Message, before: Message[]) {
	h.d.scripts.push({
		activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, ...RUN, say("done")],
		response: "done",
	});
	const t0 = [...before, ask];
	const p1 = await h.pass(t0);
	assert.deepEqual(p1.toolCalls.map((c) => c.id), ["c1"]);
	await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
	const t1 = [...t0, asTranscript(p1.terminal), toolResult("c1", "THE ANSWER")];
	const p2 = await h.pass(t1);
	const wrap = p2.toolCalls[0];
	assert.ok(wrap, "the command parks on its follow-up Pi call on the live turn");
	assert.equal(h.d.runs.length, before.length > 0 ? 2 : 1, "no dispatch while agy is live");
	return { t1, p2, wrap };
}

for (const digest of [true, false])
test(`R7 [follow-up park] a queued answer whose owner crashed behind a bridge park is held, not swept (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness("follow-up park", (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const ask = user("ASK THEN ACT");
		const { t1, p2, wrap } = await answerThenPark(h, ask, [first, asTranscript(p0.terminal)]);
		h.d.crashInBackground();
		const before = [...t1, asTranscript(p2.terminal), toolResult(wrap.id, "deployed")];
		const p3 = await h.pass(before);
		assertConstantStop(p3.terminal);
		assert.equal(h.d.runs.length, 2, `no Late tool delivery: ${h.d.runs[2]?.prompt}`);
		// pi's retry projection holds too.
		const again = await h.pass(before);
		assertConstantStop(again.terminal);
		assert.equal(h.d.runs.length, 2, `no Late tool delivery on retry: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p3.terminal), user("what now?")];
		const p4 = await h.pass(whatNow);
		assert.equal(p4.terminal?.stopReason, "stop", p4.terminal?.errorMessage);
		const next = h.d.runs[2];
		assert.equal(next?.conversationId, "conv-a");
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "THE ANSWER"), 1, sent(next));
		assert.equal(count(next?.prompt ?? "", "ASK THEN ACT"), 0, next?.prompt);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p4.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "THE ANSWER"), 0, sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
}));

test("R7 [follow-up park] control: the same queued answer behind a follow-up call still late-delivers when its owner ended cleanly", async () => {
	const h = harness("follow-up park", (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		const { t1, p2, wrap } = await answerThenPark(h, user("ASK THEN ACT"), [first, asTranscript(p0.terminal)]);
		h.d.finishInBackground();
		h.d.scripts.push({ response: "thanks" });
		const p3 = await h.pass([...t1, asTranscript(p2.terminal), toolResult(wrap.id, "deployed")]);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		assert.equal(h.d.runs.length, 3);
		assert.match(h.d.runs[2]?.prompt ?? "", LATE);
		assert.equal(count(h.d.runs[2]?.prompt ?? "", "THE ANSWER"), 1);
	} finally {
		h.cleanup();
	}
});

for (const digest of [true, false])
for (const recovered of [true, false])
test(`R7 [follow-up park] live reentry ${recovered ? "after a deadline-recovered OK (no ACP terminal response) holds" : "after a clean settle still delivers"} the queued answer (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness("follow-up park", 30);
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		h.d.scripts.push({
			activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, say("done")],
			response: "done",
			...(recovered ? { outcome: { promptAttempted: true, promptTerminal: false } } : {}),
		});
		const ask = user("ASK THEN ACT");
		const t0 = [first, asTranscript(p0.terminal), ask];
		const p1 = await h.pass(t0);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.d.scripts.push({ response: "thanks" });
		const before = [...t0, asTranscript(p1.terminal), toolResult("c1", "THE ANSWER")];
		const p2 = await h.pass(before);
		if (!recovered) {
			assert.equal(p2.terminal?.stopReason, "stop", p2.terminal?.errorMessage);
			assert.equal(h.d.runs.length, 3);
			assert.match(h.d.runs[2]?.prompt ?? "", LATE);
			assert.equal(count(h.d.runs[2]?.prompt ?? "", "THE ANSWER"), 1);
			return;
		}
		assertConstantStop(p2.terminal);
		assert.equal(h.d.runs.length, 2, `no Late tool delivery: ${h.d.runs[2]?.prompt}`);
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		const next = h.d.runs[2];
		assert.match(next?.prompt ?? "", /what now\?/);
		assert.equal(count(sent(next), "THE ANSWER"), 1, sent(next));
		assert.equal(count(next?.prompt ?? "", "ASK THEN ACT"), 0, next?.prompt);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(sent(h.d.runs[3]), "THE ANSWER"), 0, sent(h.d.runs[3]));
	} finally {
		h.cleanup();
	}
}));

for (const digest of [true, false])
test(`R7 [follow-up park] a mixed queue (clean owner + crashed owner) is held whole and delivered once on the next prompt (digest ${digest ? "on" : "off"})`, () => withDigest(digest, async () => {
	const h = harness("follow-up park", (name) => (name.startsWith("ask") ? 30 : 5_000));
	try {
		// Turn Z escalates c2 and ends cleanly while its answer is still out.
		h.d.scripts.push({
			activities: [{ type: "bridge_call", callId: "c2", name: "ask_other", args: {} }, say("asked")],
			response: "asked",
		});
		const first = user("hello");
		const pZ = await h.pass([first]);
		await h.rt.onToolCall("c2", "ask_other", {}, new AbortController().signal);
		h.d.finishInBackground();
		const base = [first, asTranscript(pZ.terminal)];
		// Turn A queues c1's answer on the live turn; c2's answer lands
		// meanwhile (registry state: both done, undelivered, conv-a).
		const ask = user("ASK THEN ACT");
		const { t1, p2, wrap } = await answerThenPark(h, ask, base);
		h.rt.resolve("c2", "OTHER ANSWER", false);
		h.d.crashInBackground();
		const before = [...t1, asTranscript(p2.terminal), toolResult(wrap.id, "deployed")];
		const p3 = await h.pass(before);
		assertConstantStop(p3.terminal);
		assert.equal(h.d.runs.length, 2, `nothing swept: ${h.d.runs[2]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p3.terminal), user("what now?")];
		const p4 = await h.pass(whatNow);
		assert.equal(p4.terminal?.stopReason, "stop", p4.terminal?.errorMessage);
		const next = sent(h.d.runs[2]);
		assert.equal(count(next, "THE ANSWER"), 1, next);
		assert.equal(count(next, "OTHER ANSWER"), 1, next);
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p4.terminal), user("and then?")]);
		const after = sent(h.d.runs[3]);
		assert.equal(count(after, "THE ANSWER") + count(after, "OTHER ANSWER"), 0, after);
	} finally {
		h.cleanup();
	}
}));

for (const scenario of ["follow-up park", "acp"] as const)
test(`R7 [${scenario}] a held mixed queue gives back a clean tombstone it had claimed; the next prompt delivers both once`, async () => {
	const h = harness(scenario, (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({ response: "bound" });
		const first = user("hello");
		const p0 = await h.pass([first]);
		// Turn B: a bash park is cut off, B ends cleanly (clean tombstone).
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "b1", name: "bash", args: {} }, say("ok")], response: "ok" });
		const askB = user("BUILD B");
		const pB = await h.pass([first, asTranscript(p0.terminal), askB]);
		const ac = new AbortController();
		const parked = h.rt.onToolCall("b1", "bash", {}, ac.signal).catch(() => "rejected");
		ac.abort();
		await parked;
		h.d.finishInBackground();
		const tB = [first, asTranscript(p0.terminal), askB, asTranscript(pB.terminal)];
		// Turn A queues c1's answer and crashes before B's result reaches pi.
		h.d.scripts.push({ activities: [{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} }, say("more")], response: "more" });
		const askA = user("ASK A");
		const pA = await h.pass([...tB, askA]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		h.rt.resolve("c1", "THE ANSWER", false);
		h.d.crashInBackground();
		const before = [...tB, askA, asTranscript(pA.terminal), toolResult("b1", "B OUTPUT")];
		const p = await h.pass(before);
		assertConstantStop(p.terminal);
		assert.equal(h.d.runs.length, 3, `nothing swept: ${h.d.runs[3]?.prompt}`);
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p.terminal), user("what now?")];
		await h.pass(whatNow);
		const next = sent(h.d.runs[3]);
		assert.equal(count(next, "B OUTPUT"), 1, next);
		assert.equal(count(next, "THE ANSWER"), 1, next);
	} finally {
		h.cleanup();
	}
});

for (const scenario of ["follow-up park", "acp"] as const)
test(`R7 [${scenario}] control: a queued answer of a turn the compaction preempt closed still late-delivers`, async () => {
	const h = harness(scenario, (name) => (name === "ask_user_question" ? 30 : 5_000));
	try {
		h.d.scripts.push({
			activities: [
				{ type: "bridge_call", callId: "c1", name: "ask_user_question", args: {} },
				{ type: "bridge_call", callId: "c2", name: "bash", args: {} },
				say("done"),
			],
			response: "done",
		});
		const ask = user("ASK THEN ACT");
		const p1 = await h.pass([ask]);
		await h.rt.onToolCall("c1", "ask_user_question", {}, new AbortController().signal);
		const t1 = [ask, asTranscript(p1.terminal), toolResult("c1", "THE ANSWER")];
		const p2 = await h.pass(t1);
		assert.deepEqual(p2.toolCalls.map((c) => c.id), ["c2"]);
		assert.equal(await preemptParkedTurnForCompaction(h.d as unknown as TurnDriver, h.rt, { closeTimeoutMs: 200 }), true);
		h.d.scripts.push({ response: "thanks" });
		const p3 = await h.pass([...t1, asTranscript(p2.terminal), toolResult("c2", "C2 OUTPUT")]);
		assert.equal(p3.terminal?.stopReason, "stop", p3.terminal?.errorMessage);
		assert.equal(h.d.runs.length, 2);
		const late = h.d.runs[1]?.prompt ?? "";
		assert.match(late, LATE);
		assert.equal(count(late, "THE ANSWER"), 1, late);
		assert.equal(count(late, "C2 OUTPUT"), 1, late);
	} finally {
		h.cleanup();
	}
});

// Issue #56 on the R2 seam: a real outbound-frame refusal on the detached
// steer redelivery. The steer is small; the frame that cannot fit is the
// as-if-fresh load-failure fallback, which carries this pass's (oversized)
// system prompt. The refusal must neither mark the steer delivered nor
// replace A's effectful failure, and once the prompt is back to normal the
// next dispatch delivers the steer exactly once.
test("R2 rebound: an outbound-frame refusal on the steer redelivery holds the steer; A's effectful failure still wins", async () => {
	const h = harness("acp");
	try {
		const { before, parked } = await parkWithSteer(h, { rebind: true, aTail: [...RUN, say(QUOTA)], aResponse: QUOTA });
		const runsBefore = h.d.runs.length;
		const p2 = await h.pass(before, undefined, "S".repeat(3_200_000));
		await parked;
		assert.equal(h.d.runs.length, runsBefore, "the refused redelivery never reached the driver");
		assert.equal(h.d.runs.some((r) => r.conversationId === "conv-b"), false);
		assert.ok(isExplicitFailure(p2.terminal), `A's effectful failure must stay the result: ${p2.terminal?.errorMessage}`);
		assert.doesNotMatch(p2.terminal?.errorMessage ?? "", /outbound frame budget/, "the later budget refusal does not supersede A");
		h.d.scripts.push({ response: "ok" });
		const whatNow = [...before, asTranscript(p2.terminal), user("what now?")];
		const p3 = await h.pass(whatNow);
		assert.equal(h.d.runs.length, runsBefore + 1, "recovery dispatched once");
		const next = h.d.runs[runsBefore]!;
		assert.equal(next.conversationId, "conv-b", "the held steer goes to the current destination");
		assert.equal(count(sent(next), UNSENT), 1, `the held steer ships exactly once:\n${sent(next)}`);
		assert.equal(count(next.prompt ?? "", "RUN BUILD"), 0, "the executed request is not replayed");
		// Served now: the turn after carries it nowhere live.
		h.d.scripts.push({ response: "ok" });
		await h.pass([...whatNow, asTranscript(p3.terminal), user("and then?")]);
		assert.equal(count(h.d.runs[runsBefore + 1]?.prompt ?? "", UNSENT), 0, "no second delivery");
	} finally {
		h.cleanup();
	}
});
