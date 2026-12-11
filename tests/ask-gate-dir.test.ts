// AskAntigravity gate parity, argv half: a staged gate must ride the consult
// spawn (--add-dir of the session's gate dir, same as driver.ts), and the
// gate-off path must stay clean of it. AGY_BIN is an argv recorder.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "vitest";
import assert from "node:assert/strict";
import { startSession } from "./helpers/gate-session.js";
import { bridgeMcpConfigDir } from "../src/mcp-server.js";

const gateOn = { engine: "stream-json", askTool: true, approvals: { gateMode: "shadow", mode: "allow" } };
const gateOff = { engine: "stream-json", askTool: true, bridgeTools: "none", approvals: { gateMode: "off" } };

/** agy stub that dumps its argv and exits 0 (empty stdout fails the consult
 *  result; only the argv matters here). */
function recorderStub(dir: string): string {
	const sh = path.join(dir, "agy");
	fs.writeFileSync(sh, `#!/bin/sh\nprintf '%s\\n' "$@" > "$AGY_ARGV_OUT"\nexit 0\n`, { mode: 0o755 });
	return sh;
}

/** --add-dir values that hold a staged gate hooks file. */
function gateAddDirs(argv: string[]): string[] {
	return argv
		.filter((_, i) => i > 0 && argv[i - 1] === "--add-dir")
		.filter((dir) => fs.existsSync(path.join(dir, ".agents", "hooks.json")));
}

async function consultArgv(
	session: Awaited<ReturnType<typeof startSession>>,
	argvFile: string,
): Promise<string[]> {
	const ask = session.tools.get("AskAntigravity");
	assert.ok(ask, "askTool on must register AskAntigravity");
	await ask.execute("t1", { prompt: "gate probe" }, undefined, undefined, {
		cwd: session.sessionCwd,
		model: undefined,
	} as never);
	return fs.readFileSync(argvFile, "utf8").split("\n").filter(Boolean);
}

test("ask gate: a staged gate rides the consult spawn", { timeout: 30000 }, async () => {
	const out = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ask-"));
	const argvFile = path.join(out, "argv");
	const prevOut = process.env.AGY_ARGV_OUT;
	const prevBin = process.env.AGY_BIN;
	const session = await startSession(gateOn, {});
	try {
		process.env.AGY_ARGV_OUT = argvFile;
		process.env.AGY_BIN = recorderStub(out);
		const argv = await consultArgv(session, argvFile);
		const gateDirs = gateAddDirs(argv);
		assert.equal(gateDirs.length, 1, `consult argv must add the staged gate dir, got: ${argv.join(" ")}`);
		assert.ok(gateDirs[0].startsWith(bridgeMcpConfigDir()), "the gate dir lives in this process's bridge dir");
	} finally {
		await session.shutdown();
		if (prevOut === undefined) delete process.env.AGY_ARGV_OUT;
		else process.env.AGY_ARGV_OUT = prevOut;
		if (prevBin === undefined) delete process.env.AGY_BIN;
		else process.env.AGY_BIN = prevBin;
		fs.rmSync(out, { recursive: true, force: true });
	}
});

test("ask gate: gate off leaves the consult spawn clean", { timeout: 30000 }, async () => {
	const out = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ask-"));
	const argvFile = path.join(out, "argv");
	const prevOut = process.env.AGY_ARGV_OUT;
	const prevBin = process.env.AGY_BIN;
	const session = await startSession(gateOff, {});
	try {
		process.env.AGY_ARGV_OUT = argvFile;
		process.env.AGY_BIN = recorderStub(out);
		const argv = await consultArgv(session, argvFile);
		assert.equal(
			argv.some((a) => a.startsWith(bridgeMcpConfigDir())),
			false,
			"gate off must not add the gate dir to the consult",
		);
	} finally {
		await session.shutdown();
		if (prevOut === undefined) delete process.env.AGY_ARGV_OUT;
		else process.env.AGY_ARGV_OUT = prevOut;
		if (prevBin === undefined) delete process.env.AGY_BIN;
		else process.env.AGY_BIN = prevBin;
		fs.rmSync(out, { recursive: true, force: true });
	}
});

test("ask gate: a resumed session's project-detected gate rides the consult spawn", { timeout: 30000 }, async () => {
	// gateMode auto: the permission marker lives only in the resumed
	// session's project, not the process cwd. The consult must reach the
	// same verdict as session_start, which staged the gate from ctx.cwd.
	const out = fs.mkdtempSync(path.join(os.tmpdir(), "agy-ask-"));
	const argvFile = path.join(out, "argv");
	const prevOut = process.env.AGY_ARGV_OUT;
	const prevBin = process.env.AGY_BIN;
	const session = await startSession(
		{ engine: "stream-json", askTool: true, approvals: { gateMode: "auto", mode: "allow" } },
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
		process.env.AGY_ARGV_OUT = argvFile;
		process.env.AGY_BIN = recorderStub(out);
		const argv = await consultArgv(session, argvFile);
		assert.equal(gateAddDirs(argv).length, 1, `consult argv must add the staged gate dir, got: ${argv.join(" ")}`);
	} finally {
		await session.shutdown();
		if (prevOut === undefined) delete process.env.AGY_ARGV_OUT;
		else process.env.AGY_ARGV_OUT = prevOut;
		if (prevBin === undefined) delete process.env.AGY_BIN;
		else process.env.AGY_BIN = prevBin;
		fs.rmSync(out, { recursive: true, force: true });
	}
});
