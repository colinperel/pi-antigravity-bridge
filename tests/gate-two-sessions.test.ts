// Two pi sessions in one process can resolve different approval-gate
// verdicts (gate detection follows each session's workspace). Each session's
// hook delivery must stay its own: an ungated sibling starting later must not
// remove a gated session's hooks, and one starting earlier must not inherit
// them. Checked on the stream-json spawn argv after both sessions started.

import { test } from "vitest";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { normalizeContext } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import factory from "../extensions/index.js";
import { gateGroupKey } from "../src/approval-hook.js";
import { probeModel } from "./helpers/gate-session.js";
import type { BridgeStreamSimple } from "../src/runtime.js";

type Handler = (event: unknown, ctx: unknown) => void | Promise<void>;

const ENV_KEYS = [
	"PI_CODING_AGENT_DIR",
	"HOME",
	"AGY_BIN",
	"AGY_ARGV_DIR",
	"AGY_ENGINE",
	"AGY_APPROVALS",
	"AGY_APPROVALS_MODE",
	"AGY_BRIDGE_TOOLS",
] as const;

function nooped<T extends object>(base: T): T {
	return new Proxy(base, {
		get(target, prop, receiver) {
			if (prop in target) return Reflect.get(target, prop, receiver);
			return () => {};
		},
	}) as T;
}

interface Session {
	id: string;
	streamSimple: BridgeStreamSimple;
	shutdown: () => Promise<void>;
}

async function startSession(id: string, cwd: string): Promise<Session> {
	const handlers: Record<string, Handler[]> = {};
	let streamSimple: BridgeStreamSimple | undefined;
	const pi = nooped({
		registerTool: () => {},
		registerProvider: (_name: string, def: { streamSimple?: BridgeStreamSimple }) => {
			streamSimple = def.streamSimple;
		},
		getSettings: () => ({}),
		getAllTools: () => [],
		getActiveTools: () => [],
		on: (name: string, handler: Handler) => {
			(handlers[name] ??= []).push(handler);
		},
	}) as unknown as ExtensionAPI;
	const ctx = nooped({
		hasUI: false,
		mode: "print",
		cwd,
		isProjectTrusted: () => false,
		sessionManager: { getEntries: () => [], getSessionId: () => id },
	});
	await factory(pi);
	for (const h of handlers["session_start"] ?? []) await h({ reason: "startup" }, ctx);
	assert.ok(streamSimple, "session_start must register the provider");
	return {
		id,
		streamSimple,
		shutdown: async () => {
			for (const h of handlers["session_shutdown"] ?? []) await h({ reason: "quit" }, ctx);
		},
	};
}

/** The argv of the stream-json spawn of one provider turn. */
async function turnArgv(session: Session, argvDir: string): Promise<string[]> {
	fs.rmSync(argvDir, { recursive: true, force: true });
	fs.mkdirSync(argvDir);
	const stream = session.streamSimple(
		{ ...probeModel },
		normalizeContext({
			systemPrompt: undefined,
			messages: [{ role: "user", content: "gate probe", timestamp: Date.now() }],
		}),
		{ sessionId: session.id } as never,
	);
	for await (const _ of stream) {
		/* drain: the stub agy exits, failing the turn */
	}
	const spawns = fs
		.readdirSync(argvDir)
		.map((f) => fs.readFileSync(path.join(argvDir, f), "utf8").split("\n").filter(Boolean))
		.filter((argv) => argv.includes("--input-format"));
	assert.equal(spawns.length, 1, "the turn must spawn the stream-json agy once");
	return spawns[0];
}

/** --add-dir values that carry this process's staged gate group. */
function gateAddDirs(argv: string[]): string[] {
	return argv
		.filter((_, i) => i > 0 && argv[i - 1] === "--add-dir")
		.filter((dir) => {
			try {
				const hooks = JSON.parse(fs.readFileSync(path.join(dir, ".agents", "hooks.json"), "utf8")) as object;
				return gateGroupKey() in hooks;
			} catch {
				return false;
			}
		});
}

for (const order of ["gated first", "ungated first"] as const) {
	test(`two sessions, ${order}: only the gated session's spawn carries the gate`, { timeout: 30000 }, async () => {
		const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-two-gates-"));
		const agentDir = path.join(dir, "agent");
		const gated = path.join(dir, "gated-project");
		const ungated = path.join(dir, "plain-project");
		const launch = path.join(dir, "launch");
		const argvDir = path.join(dir, "argv");
		for (const d of [path.join(agentDir, "antigravity-bridge"), path.join(dir, "home"), ungated, launch]) {
			fs.mkdirSync(d, { recursive: true });
		}
		// gateMode auto: only the gated project's permission marker turns the gate on.
		fs.mkdirSync(path.join(gated, ".pi", "agent"), { recursive: true });
		fs.writeFileSync(path.join(gated, ".pi", "agent", "pi-permissions.jsonc"), "{}");
		fs.writeFileSync(
			path.join(agentDir, "antigravity-bridge", "config.json"),
			JSON.stringify({ engine: "stream-json", approvals: { gateMode: "auto", mode: "allow" } }),
		);
		const agy = path.join(dir, "agy");
		fs.writeFileSync(
			agy,
			'#!/bin/sh\nif [ -n "$AGY_ARGV_DIR" ] && [ -d "$AGY_ARGV_DIR" ]; then printf \'%s\\n\' "$@" > "$AGY_ARGV_DIR/argv.$$"; fi\nexit 1\n',
			{ mode: 0o755 },
		);
		const prevEnvs = ENV_KEYS.map((k) => [k, process.env[k]] as const);
		const prevCwd = process.cwd();
		for (const k of ENV_KEYS) delete process.env[k];
		process.env.PI_CODING_AGENT_DIR = agentDir;
		process.env.HOME = path.join(dir, "home");
		process.env.AGY_BIN = agy;
		process.env.AGY_ARGV_DIR = argvDir;
		process.chdir(launch);
		const sessions: Session[] = [];
		try {
			const specs =
				order === "gated first"
					? [["sess-gated", gated], ["sess-plain", ungated]]
					: [["sess-plain", ungated], ["sess-gated", gated]];
			for (const [id, cwd] of specs) sessions.push(await startSession(id, cwd));
			const byId = (id: string) => sessions.find((s) => s.id === id)!;
			assert.equal(gateAddDirs(await turnArgv(byId("sess-gated"), argvDir)).length, 1, "the gated session's spawn must load its gate");
			assert.equal(gateAddDirs(await turnArgv(byId("sess-plain"), argvDir)).length, 0, "the ungated session's spawn must not load a gate");
		} finally {
			for (const s of sessions.reverse()) await s.shutdown();
			process.chdir(prevCwd);
			for (const [k, prev] of prevEnvs) {
				if (prev === undefined) delete process.env[k];
				else process.env[k] = prev;
			}
			fs.rmSync(dir, { recursive: true, force: true });
		}
	});
}
