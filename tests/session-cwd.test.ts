// Resumed-session cwd: pi recreates the runtime for a resumed session in that
// session's cwd without chdir-ing the process, and passes no cwd in stream
// options. Provider turns and the per-session approval gate must follow the
// session's cwd (ctx.cwd), not process.cwd(), or a cross-directory resume
// runs agy and the gate's shell in the launch directory.

import { test } from "vitest";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { normalizeContext } from "@earendil-works/pi-ai";
import { probeModel, startSession } from "./helpers/gate-session.js";
import type { AnyToolDefinition } from "../src/approval-gate.js";
import { buildGateGroup, gateGroupKey } from "../src/approval-hook.js";

const FAKE_SERVER = fileURLToPath(new URL("./helpers/fake-acp-server.mjs", import.meta.url));

async function runBash(tool: AnyToolDefinition, command: string): Promise<string> {
	const result = await tool.execute("call-1", { command }, undefined, undefined, undefined as never);
	return result.content.map((c: { type: string; text?: string }) => (c.type === "text" ? c.text : "")).join("");
}

test("resumed session: ACP turns open the agy session in the session cwd", { timeout: 30000 }, async () => {
	const logDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-session-cwd-"));
	const logPath = path.join(logDir, "acp.log");
	const prev = { scenario: process.env.ACP_FAKE_SCENARIO, log: process.env.ACP_FAKE_LOG };
	process.env.ACP_FAKE_SCENARIO = "happy";
	process.env.ACP_FAKE_LOG = logPath;
	const agyScript = `#!/bin/sh\nif [ "$1" = "acp" ]; then exec "${process.execPath}" "${FAKE_SERVER}"; fi\nexit 1\n`;
	try {
		const session = await startSession({ engine: "acp", bridgeTools: "none" }, {}, { agyScript, resumedElsewhere: true });
		try {
			assert.notEqual(session.sessionCwd, process.cwd(), "the session cwd must differ from the process cwd");
			assert.ok(session.providerDef?.streamSimple, "session_start must register the provider");
			// No cwd in the options, as pi calls it.
			const stream = session.providerDef.streamSimple(
				{ ...probeModel },
				normalizeContext({
					systemPrompt: undefined,
					messages: [{ role: "user", content: "where am I", timestamp: Date.now() }],
				}),
			);
			const events: Array<{ type: string; reason?: string; error?: { errorMessage?: string } }> = [];
			for await (const ev of stream) events.push(ev as (typeof events)[number]);
			const done = events.at(-1);
			assert.equal(done?.type, "done", `turn must settle cleanly: ${JSON.stringify(done)}`);
			const requests = fs
				.readFileSync(logPath, "utf8")
				.split("\n")
				.filter(Boolean)
				.map((l) => JSON.parse(l) as { method?: string; params?: { cwd?: string } });
			const opened = requests.find((r) => r.method === "session/new");
			assert.ok(opened, "the turn must open an agy session");
			assert.equal(opened.params?.cwd, session.sessionCwd);
		} finally {
			await session.shutdown();
		}
	} finally {
		if (prev.scenario === undefined) delete process.env.ACP_FAKE_SCENARIO;
		else process.env.ACP_FAKE_SCENARIO = prev.scenario;
		if (prev.log === undefined) delete process.env.ACP_FAKE_LOG;
		else process.env.ACP_FAKE_LOG = prev.log;
		fs.rmSync(logDir, { recursive: true, force: true });
	}
});

test("resumed session: the approval gate detects project markers and runs shadow bash in the session cwd", { timeout: 30000 }, async () => {
	// gateMode auto turns the gate on only when a permission extension is
	// detected; this one is known only from the session project's marker.
	const session = await startSession(
		{ engine: "stream-json", approvals: { gateMode: "auto", mode: "allow" } },
		{},
		{
			resumedElsewhere: true,
			seedSessionCwd: (dir) => {
				fs.mkdirSync(path.join(dir, ".pi", "agent"), { recursive: true });
				fs.writeFileSync(path.join(dir, ".pi", "agent", "pi-permissions.jsonc"), "{}");
			},
		},
	);
	try {
		const bash = session.tools.get("bash");
		assert.ok(bash, "the session project's permission marker must turn the gate on");
		assert.equal(fs.realpathSync((await runBash(bash, "pwd")).trim()), fs.realpathSync(session.sessionCwd));
	} finally {
		await session.shutdown();
	}
});

test("resumed session: the legacy gate sweep cleans the session workspace", { timeout: 30000 }, async () => {
	// A 1.6.x session (pid long dead) left its gate group in the workspace
	// hooks.json agy loads; the bridge start must sweep that workspace even
	// when it is not the process cwd.
	const deadKey = gateGroupKey(4194000);
	const session = await startSession(
		{ engine: "stream-json", approvals: { gateMode: "off" } },
		{},
		{
			resumedElsewhere: true,
			seedSessionCwd: (dir) => {
				fs.mkdirSync(path.join(dir, ".agents"), { recursive: true });
				const group = buildGateGroup({
					port: 1,
					token: "t",
					scriptPath: "/data/dir/approval-hook-4194000.js",
					parkBudgetMs: 60_000,
				});
				fs.writeFileSync(path.join(dir, ".agents", "hooks.json"), JSON.stringify({ [deadKey]: group, "user-linter": {} }));
			},
		},
	);
	try {
		const hooks = JSON.parse(fs.readFileSync(path.join(session.sessionCwd, ".agents", "hooks.json"), "utf8")) as object;
		assert.equal(deadKey in hooks, false, "the dead gate group must be swept");
		assert.ok("user-linter" in hooks, "foreign groups stay");
	} finally {
		await session.shutdown();
	}
});
