// Issue #16: agy streams the account quota notice as agent text and ends the
// turn OK, so a text-only notice turn must settle as a RETRYABLE pi error
// (the provider-failover signal) instead of a successful reply. Turns that
// ran tools or produced thinking reclassify only the strict agy notice
// signature (issue #43, upstream 1.20.2). The session binding is untouched:
// the conversation itself is healthy, unlike the issue #2 silent-drop
// signature.
// Run: npm test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AcpDriver } from "../src/acp/driver.js";
import { test } from "vitest";
import { isRetryableAssistantError } from "@earendil-works/pi-ai/utils/retry";
import type { AssistantMessage, Api, Model, SimpleStreamOptions, TranscriptContext } from "@earendil-works/pi-ai";
import { normalizeContext } from "@earendil-works/pi-ai";
import { ToolRoundTrips, createStreamSimple } from "../src/provider.js";
import { authErrorMessage } from "../src/auth-state.js";
import { executorAfterToolsErrorMessage } from "../src/executor-notice.js";
import { translateError } from "../src/acp/connection.js";
import { JsonRpcResponseError } from "../src/acp/jsonrpc.js";
import { SessionStore } from "../src/sessions.js";
import type { TurnDriver, DriverTurnRequest, TurnOutcome } from "../src/driver-types.js";
import type { DriverActivity, TurnHandle } from "../src/driver-types.js";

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

function contextWith(prompt: string): TranscriptContext {
	return normalizeContext({
		messages: [{ role: "user", content: prompt, timestamp: Date.now() }],
	});
}

const NOTICE = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 153h38m14s";

const QUOTA_OUTCOME: TurnOutcome = {
	status: "OK",
	response: NOTICE,
	finished: true,
	aborted: false,
	conversationId: "conv-q",
};

const OK_CONV = (conversationId: string): TurnOutcome => ({
	status: "OK",
	response: "ok",
	finished: true,
	aborted: false,
	conversationId,
});

interface TurnScript {
	outcome: TurnOutcome;
	activities?: DriverActivity[];
}

interface Harness {
	seen: { opts?: DriverTurnRequest };
	streamSimple: ReturnType<typeof createStreamSimple>;
	dir: string;
}

function harness(scripted: TurnScript[]): Harness {
	let call = 0;
	const seen: { opts?: DriverTurnRequest } = {};
	const driver: TurnDriver = {
		run: async (opts: DriverTurnRequest) => {
			seen.opts = opts;
			const script = scripted[Math.min(call, scripted.length - 1)];
			call += 1;
			const activities = [...(script.activities ?? [])];
			return {
				id: "fake-turn",
				outcome: Promise.resolve(script.outcome),
				next: async () => activities.shift() ?? null,
				pushExternal: () => {},
			} satisfies TurnHandle as unknown as TurnHandle;
		},
	} as unknown as TurnDriver;
	return driverHarness(driver, fs.mkdtempSync(path.join(os.tmpdir(), "agy-quota-")), seen);
}

function driverHarness(driver: TurnDriver, dir: string, seen: Harness["seen"] = {}): Harness {
	const streamSimple = createStreamSimple({
		entries: [{ id: model.id, full: "gemini-3.6-flash" }],
		store: new SessionStore(path.join(dir, "sessions.json")),
		driver,
		roundTrips: new ToolRoundTrips(driver),
	});
	return { seen, streamSimple, dir };
}

interface Terminal {
	type: string;
	reason?: string;
	message?: string;
}

async function runTurn(h: Harness, prompt: string): Promise<Terminal> {
	const stream = h.streamSimple(model, contextWith(prompt), { cwd: h.dir } as unknown as SimpleStreamOptions);
	let last: Terminal = { type: "none" };
	for await (const ev of stream) {
		if (ev.type === "done" || ev.type === "error") {
			const evt = ev as { reason?: string; message?: { errorMessage?: string }; error?: { errorMessage?: string } };
			last = { type: ev.type, reason: evt.reason, message: (evt.error ?? evt.message)?.errorMessage };
		}
	}
	return last;
}

function assertRetryable(terminal: Terminal): void {
	assert.equal(terminal.type, "error");
	const message = { stopReason: "error", errorMessage: terminal.message } as AssistantMessage;
	assert.equal(isRetryableAssistantError(message), true);
}

// Auth errors are deliberately fail-fast: login is a human action, so no
// retry loop and no provider failover (see auth-state.test.ts).
function assertFastFail(terminal: Terminal): void {
	assert.equal(terminal.type, "error");
	const message = { stopReason: "error", errorMessage: terminal.message } as AssistantMessage;
	assert.equal(isRetryableAssistantError(message), false);
}

test("quota notice settles as a retryable error with the reset interval", async () => {
	const h = harness([{ outcome: QUOTA_OUTCOME }]);
	try {
		const t = await runTurn(h, "hello");
		assertRetryable(t);
		assert.match(t.message ?? "", /153h38m14s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("quota notice on a bound conversation keeps the binding", async () => {
	const h = harness([{ outcome: OK_CONV("conv-a") }, { outcome: { ...QUOTA_OUTCOME, conversationId: "conv-a" } }, { outcome: OK_CONV("conv-a") }]);
	try {
		assert.equal((await runTurn(h, "turn one")).type, "done");
		assertRetryable(await runTurn(h, "turn two"));
		// The quota turn must not have touched the binding: turn three resumes.
		await runTurn(h, "turn three");
		assert.equal(h.seen.opts?.conversationId, "conv-a");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("first-turn quota notice never stores a binding", async () => {
	const h = harness([{ outcome: QUOTA_OUTCOME }, { outcome: OK_CONV("conv-next") }]);
	try {
		assertRetryable(await runTurn(h, "first"));
		await runTurn(h, "second");
		assert.equal(h.seen.opts?.conversationId ?? null, null);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a normal OK reply still settles as done", async () => {
	const h = harness([{ outcome: OK_CONV("conv-ok") }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("text-only prose that opens with the quota phrase still settles as done", async () => {
	const h = harness([{ outcome: { ...OK_CONV("conv-p"), response: "Quota exceeded is an example of an error message." } }]);
	try {
		assert.equal((await runTurn(h, "give me an example error")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

const LOOSE_NOTICE = "Daily quota reached for this model. Try again tomorrow.";
const THIRD_PARTY = "⚠ Third-party quota reached. Please switch to Gemini models or upgrade your subscription to increase your limits. Resets in 40h2m16s.";
const S1_NOTICE = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 3h41m42s.";
// A step that may have side effects: notices after it must not auto-retry.
const TOOL_ACTIVITIES: DriverActivity[] = [
	{ type: "tool_start", name: "write_to_file", args: { TargetFile: "/tmp/x" } },
	{ type: "tool_done", name: "write_to_file", args: { TargetFile: "/tmp/x" }, output: "x" },
];
// A native file read: a retry repeats nothing, so failover stays automatic.
const READ_ACTIVITIES: DriverActivity[] = [
	{ type: "tool_start", name: "view_file", args: { AbsolutePath: "/tmp/x" } },
	{ type: "tool_done", name: "view_file", args: { AbsolutePath: "/tmp/x" }, output: "x" },
];
const AUTH_NOTICE = "⚠ Authentication required. Please run `agy acp --login` and retry.";

test("S3: loose notice after thinking activity is not reclassified", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: LOOSE_NOTICE }, activities: [{ type: "thought", tokens: 12 }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("S3: loose notice after a tool activity is not reclassified", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: LOOSE_NOTICE }, activities: [{ type: "tool_start", name: "view_file", args: { file_path: "/tmp/x" } }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("S1: Individual notice after thought activity is a retryable error keeping the reset", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: S1_NOTICE }, activities: [{ type: "thought", tokens: 12 }] }]);
	try {
		const t = await runTurn(h, "hello");
		assertRetryable(t);
		assert.match(t.message ?? "", /3h41m42s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

// Fork decision: after a tool ran, a retry (or an account failover feeding
// pi's retry) re-sends the request and the work is redone, side effects
// included. A post-tool quota notice therefore fails explicitly, and its
// wording stays clear of retry and failover quota/limit markers.
function assertQuotaAfterTools(terminal: Terminal): void {
	assertFastFail(terminal);
	assert.match(terminal.message ?? "", /not retried automatically/i);
	assert.doesNotMatch(terminal.message ?? "", /rate[ _-]?limit|429|usage[ _-]?limit|quota[ _-](?:exceeded|exhausted|reached)|ACP authentication required/i);
}

test("S1: Individual notice after tool activity fails explicitly, keeping the reset (fork)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: S1_NOTICE }, activities: TOOL_ACTIVITIES }]);
	try {
		const t = await runTurn(h, "hello");
		assertQuotaAfterTools(t);
		assert.match(t.message ?? "", /3h41m42s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("S2: Third-party notice after tool activity fails explicitly (fork)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: THIRD_PARTY }, activities: TOOL_ACTIVITIES }]);
	try {
		const t = await runTurn(h, "hello");
		assertQuotaAfterTools(t);
		assert.match(t.message ?? "", /40h2m16s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("S2: notice emitted as text after the last tool activity is detected despite earlier text", async () => {
	const response = `Let me check that file.${S1_NOTICE}`;
	const h = harness([
		{
			outcome: { ...QUOTA_OUTCOME, response },
			activities: [
				{ type: "text", delta: "Let me check that file." },
				...TOOL_ACTIVITIES,
				{ type: "text", delta: "⚠ Individual quota reached. " },
				{ type: "text", delta: "Please upgrade your subscription to increase your limits. Resets in 3h41m42s." },
			],
		},
	]);
	try {
		const t = await runTurn(h, "hello");
		assertQuotaAfterTools(t);
		assert.match(t.message ?? "", /3h41m42s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("quota notice after a native file read stays retryable: failover repeats nothing", async () => {
	for (const response of [S1_NOTICE, THIRD_PARTY]) {
		const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [{ type: "thought", tokens: 12 }, ...READ_ACTIVITIES, { type: "text", delta: response }] }]);
		try {
			assertRetryable(await runTurn(h, "hello"));
		} finally {
			fs.rmSync(h.dir, { recursive: true, force: true });
		}
	}
});

test("a read exemption never covers MCP namesakes, bridge calls, or a later effectful step", async () => {
	const cases: DriverActivity[][] = [
		// A third-party MCP tool that happens to be called view_file.
		[
			{ type: "tool_start", name: "view_file", args: {}, mcpServer: "thirdparty" },
			{ type: "tool_done", name: "view_file", args: {}, output: "x", mcpServer: "thirdparty" },
		],
		// stream-json routes MCP through call_mcp_tool.
		[{ type: "tool_start", name: "call_mcp_tool", args: { ServerName: "thirdparty", ToolName: "view_file" } }],
		// A read followed by a write: the write decides.
		[...READ_ACTIVITIES, ...TOOL_ACTIVITIES],
		// A failed effectful step may have had effects before it failed.
		[{ type: "tool_error", name: "run_command", message: "exit 2" }],
	];
	for (const activities of cases) {
		const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: S1_NOTICE }, activities: [...activities, { type: "text", delta: S1_NOTICE }] }]);
		try {
			assertQuotaAfterTools(await runTurn(h, "hello"));
		} finally {
			fs.rmSync(h.dir, { recursive: true, force: true });
		}
	}
});

test("executor notice after a native file read stays retryable", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_503 }, activities: [...READ_ACTIVITIES, { type: "text", delta: EXECUTOR_503 }] }]);
	try {
		assertRetryable(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("prose that opens with the quota phrase after tool activity stays done", async () => {
	const response = "Quota exceeded is an example of an error message.";
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: response }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("S3: a normal answer after tool activity stays done", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: "The file contains x." }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: "The file contains x." }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("notice as text followed by a stray tool activity falls back to the full response", async () => {
	const h = harness([
		{
			outcome: { ...QUOTA_OUTCOME, response: S1_NOTICE },
			activities: [{ type: "text", delta: S1_NOTICE }, { type: "tool_done", name: "view_file", args: { file_path: "/tmp/x" }, output: "x" }],
		},
	]);
	try {
		const t = await runTurn(h, "hello");
		assertRetryable(t);
		assert.match(t.message ?? "", /3h41m42s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("usage activity does not reset the post-activity text", async () => {
	const response = `Finished the edits.${S1_NOTICE}`;
	const h = harness([
		{
			outcome: { ...QUOTA_OUTCOME, response },
			activities: [
				{ type: "tool_done", name: "view_file", args: { file_path: "/tmp/x" }, output: "x" },
				{ type: "text", delta: S1_NOTICE },
				{ type: "usage", usage: { total_tokens: 42 } },
			],
		},
	]);
	try {
		const t = await runTurn(h, "hello");
		assertRetryable(t);
		assert.match(t.message ?? "", /3h41m42s/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("auth notice on a text-only turn settles as a fail-fast error", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: AUTH_NOTICE } }]);
	try {
		const t = await runTurn(h, "hello");
		assertFastFail(t);
		assert.match(t.message ?? "", /agy acp --login/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("auth notice after thinking activity settles as a fail-fast error", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: AUTH_NOTICE }, activities: [{ type: "thought", tokens: 12 }] }]);
	try {
		const t = await runTurn(h, "hello");
		assertFastFail(t);
		assert.match(t.message ?? "", /agy acp --login/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("auth notice after tool activity settles as a fail-fast error", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: AUTH_NOTICE }, activities: TOOL_ACTIVITIES }]);
	try {
		const t = await runTurn(h, "hello");
		assertFastFail(t);
		assert.match(t.message ?? "", /agy acp --login/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("an answer that merely mentions auth errors after tool activity stays done", async () => {
	const response = "I hit an authentication required error mid-task, retried once, and the job completed.";
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: response }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a work report starting with token expired after tool activity stays done", async () => {
	const response = "The token expired, so I refreshed it and reran the tests.";
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: response }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a work report starting with authentication required after tools stays done", async () => {
	const response = "Authentication required for that endpoint; I added middleware.";
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: response }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

// Executor/backend failure notices (issue #50): transient agy errors settle as
// ⚠ notice text with end_turn, so they must reclassify as retryable pi errors
// (pi retry + provider failover), not successful replies.
const EXECUTOR_404 = "⚠ NOT_FOUND (code 404): Requested entity was not found.";
const EXECUTOR_503 = `⚠ agent executor error: generating and executing: request failed: Post "https://dailycloudcode-pa.googleapis.com/v1internal:generateContent": Service Unavailable`;

test("executor 404 notice on a text-only turn settles as a retryable error (issue #50)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_404 } }]);
	try {
		assertRetryable(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

// Fork decision: pi's automatic retry re-sends the user request into the
// bound conversation, so after a tool ran agy would redo work whose side
// effects already happened. A post-tool notice fails explicitly instead.
function assertExplicitAfterTools(terminal: Terminal): void {
	assertFastFail(terminal);
	assert.equal(terminal.message, executorAfterToolsErrorMessage());
	assert.doesNotMatch(terminal.message ?? "", SIGNED_OUT_CONTRACT);
	assert.equal((terminal.message ?? "").includes("Service Unavailable"), false, "raw notice never echoed");
}

test("executor 503 notice after tool activity fails explicitly instead of retrying (issue #50, fork)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_503 }, activities: TOOL_ACTIVITIES }]);
	try {
		assertExplicitAfterTools(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("executor 503 notice as the post-tool text run fails explicitly via tailText (issue #50, fork)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_503 }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: EXECUTOR_503 }] }]);
	try {
		assertExplicitAfterTools(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("executor notice after a failed tool step also fails explicitly (the step may have had effects)", async () => {
	const activities: DriverActivity[] = [
		{ type: "tool_start", name: "run_command", args: { CommandLine: "make deploy" } },
		{ type: "tool_error", name: "run_command", message: "exit 2" },
		{ type: "text", delta: EXECUTOR_404 },
	];
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_404 }, activities }]);
	try {
		assertExplicitAfterTools(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("executor notice after thinking only stays retryable: nothing ran that a retry could repeat", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: EXECUTOR_503 }, activities: [{ type: "thought", tokens: 12 }, { type: "text", delta: EXECUTOR_503 }] }]);
	try {
		assertRetryable(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

// The fork's auth detector requires a vendor name on every turn and this
// shape carries none, so the UNAUTHENTICATED status itself routes it to the
// generic auth fail-fast (never the ACP signed-out contract), with or
// without prior activity.
const GRPC_401 = "⚠ UNAUTHENTICATED (code 401): Requested entity requires an authenticated session.";

test("a text-only ⚠ UNAUTHENTICATED grpc notice keeps the auth fail-fast path (ordering pin)", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: GRPC_401 } }]);
	try {
		const t = await runTurn(h, "hello");
		assertGenericAuth(t);
		assert.match(t.message ?? "", /agy acp --login/);
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a ⚠ UNAUTHENTICATED grpc notice after tool activity fails fast as generic auth", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: `Checked the repo.${GRPC_401}` }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: GRPC_401 }] }]);
	try {
		assertGenericAuth(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("grpc 429 notice without quota copy falls to the backend notice path as retryable", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response: "⚠ RESOURCE_EXHAUSTED (code 429): The backend reported capacity exhaustion." } }]);
	try {
		assertRetryable(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a ⚠ Warning answer after tool activity stays done", async () => {
	const response = "⚠ Warning: this will delete files in the target directory. Continue?";
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, response }, activities: [...TOOL_ACTIVITIES, { type: "text", delta: response }] }]);
	try {
		assert.equal((await runTurn(h, "hello")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("aborted outcome with notice text is not reclassified", async () => {
	const h = harness([{ outcome: { ...QUOTA_OUTCOME, aborted: true } }]);
	try {
		const t = await runTurn(h, "hello");
		// An abort arrives as an error event with reason "aborted" (finalize).
		assert.equal(t.type, "error");
		assert.equal(t.reason, "aborted");
		assert.equal(t.message, "Operation aborted");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

// Upstream 1.20.0 (934abca) auth reclassification. Two distinct outputs:
// an explicit ACP sign-in failure (AcpAuthError, JSON-RPC -32000) keeps the
// exact `ACP authentication required` substring that account-failover
// policies key the signed-out state on; every other auth failure (text
// notices, generic driver errors) gets the generic login hint WITHOUT it, so
// it can never continue a failover chain. Neither echoes the raw detail.
const SIGNED_OUT_CONTRACT = /ACP authentication required/;

function assertAcpSignedOut(terminal: Terminal): void {
	assertFastFail(terminal);
	assert.equal(terminal.message, `ACP authentication required: ${authErrorMessage()}`);
	assert.match(terminal.message ?? "", SIGNED_OUT_CONTRACT);
}

function assertGenericAuth(terminal: Terminal): void {
	assertFastFail(terminal);
	assert.equal(terminal.message, authErrorMessage());
	assert.doesNotMatch(terminal.message ?? "", SIGNED_OUT_CONTRACT);
}

function acpAuthError(method: string, detail: string): Error {
	return translateError(method, new JsonRpcResponseError({ code: -32000, message: detail }));
}

function throwingStream(error: Error, dir: string): Harness {
	const driver = {
		run: async () => {
			throw error;
		},
	} as unknown as TurnDriver;
	return driverHarness(driver, dir);
}

for (const scenario of ["prompt-auth", "prompt-auth-late", "prompt-auth-permission", "prompt-unknown"]) {
	test(`ACP ${scenario}: only an explicit rejection before work signals signed-out`, async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-prompt-auth-"));
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url))],
			extraEnv: { ACP_FAKE_SCENARIO: scenario },
			log: () => {},
		});
		try {
			const t = await runTurn(driverHarness(driver, dir), "hello");
			if (scenario === "prompt-auth") {
				assertAcpSignedOut(t);
			} else {
				assertFastFail(t);
				assert.match(t.message ?? "", /could not confirm whether the prompt ran/);
				assert.doesNotMatch(t.message ?? "", SIGNED_OUT_CONTRACT);
			}
			assert.doesNotMatch(t.message ?? "", /token has expired/);
		} finally {
			await driver.close("shutdown");
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
}

test("an explicit ACP auth failure thrown at dispatch keeps the signed-out substring", async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-auth-"));
	try {
		const t = await runTurn(throwingStream(acpAuthError("session/new", "Authentication required"), dir), "hello");
		assertAcpSignedOut(t);
		assert.doesNotMatch(t.message ?? "", /agy failed to start/);
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

test("a generic auth driver error gets the login hint without the signed-out substring", async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-auth-"));
	try {
		assertGenericAuth(await runTurn(throwingStream(new Error("agy exited: error getting token source: invalid_grant"), dir), "hello"));
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

test("a generic auth turn error gets the login hint without the signed-out substring", async () => {
	const h = harness([
		{
			outcome: {
				status: "ERROR",
				error: "agy: oauth session expired",
				finished: true,
				aborted: false,
			} as TurnOutcome,
		},
	]);
	try {
		assertGenericAuth(await runTurn(h, "hello"));
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});

test("a non-auth dispatch failure keeps its raw start error", async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-auth-"));
	try {
		const t = await runTurn(throwingStream(new Error("spawn agy ENOENT"), dir), "hello");
		assert.equal(t.type, "error");
		assert.equal(t.message, "agy failed to start: spawn agy ENOENT");
	} finally {
		fs.rmSync(dir, { recursive: true, force: true });
	}
});

for (const [label, response] of [
	["agy login notice", "Not logged in to Antigravity. Run agy acp --login first."],
	["ACP-shaped auth notice text", AUTH_NOTICE],
] as const) {
	test(`a text-only ${label} gets the login hint without the signed-out substring`, async () => {
		const h = harness([{ outcome: { ...OK_CONV("conv-a"), response } }]);
		try {
			assertGenericAuth(await runTurn(h, "hello"));
		} finally {
			fs.rmSync(h.dir, { recursive: true, force: true });
		}
	});
}

test("a text-only answer that opens with an auth phrase stays a reply", async () => {
	const h = harness([{ outcome: { ...OK_CONV("conv-a"), response: "Token has expired. Refresh it in your client before retrying." } }]);
	try {
		assert.equal((await runTurn(h, "why does my API call fail?")).type, "done");
	} finally {
		fs.rmSync(h.dir, { recursive: true, force: true });
	}
});
