// Two pi sessions in one process can resolve different approval-gate
// verdicts (gate detection follows each session's workspace). Each session's
// hook delivery must stay its own: an ungated sibling starting later must not
// remove a gated session's hooks, and one starting earlier must not inherit
// them. Inspect the staged ACP home at spawn, before its cleanup.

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
	summarySignal: (name: "session_before_tree" | "session_before_compact") => Promise<AbortSignal>;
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
		summarySignal: async (name) => {
			const { signal } = new AbortController();
			const preparation = { fileOps: { read: new Set(), written: new Set(), edited: new Set() } };
			for (const h of handlers[name] ?? []) await h({ signal, preparation, branchEntries: [] }, ctx);
			return signal;
		},
		shutdown: async () => {
			for (const h of handlers["session_shutdown"] ?? []) await h({ reason: "quit" }, ctx);
		},
	};
}

/** The fake ACP process reports only whether it received the gate. */
async function turnHasGate(session: Session, argvDir: string, signal?: AbortSignal): Promise<boolean> {
	fs.rmSync(argvDir, { recursive: true, force: true });
	fs.mkdirSync(argvDir);
	const stream = session.streamSimple(
		{ ...probeModel },
		normalizeContext({
			systemPrompt: undefined,
			messages: [{ role: "user", content: "gate probe", timestamp: Date.now() }],
		}),
		signal ? { sessionId: "generated-summary-id", signal } : { sessionId: session.id },
	);
	for await (const _ of stream) {
		/* drain: the stub agy exits, failing the turn */
	}
	const reports = fs.readdirSync(argvDir).map(f => fs.readFileSync(path.join(argvDir, f), "utf8"));
	assert.equal(reports.length, 1, "the turn must spawn agy acp once");
	return reports[0] === "gated";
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
			JSON.stringify({ engine: "acp", approvals: { gateMode: "auto", mode: "allow" } }),
		);
		const agy = path.join(dir, "agy");
		fs.writeFileSync(
			agy,
			`#!${process.execPath}
const fs = require("node:fs");
if (process.argv[2] !== "acp") process.exit(1);
const i = process.argv.indexOf("--gemini-dir");
if (i < 0) process.exit(1);
const file = process.argv[i + 1] + "/config/hooks.json";
const gated = fs.existsSync(file) && Object.hasOwn(JSON.parse(fs.readFileSync(file, "utf8")), ${JSON.stringify(gateGroupKey())});
fs.writeFileSync(process.env.AGY_ARGV_DIR + "/" + process.pid, gated ? "gated" : "plain");
process.exit(1);
`,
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
			assert.equal(await turnHasGate(byId("sess-gated"), argvDir), true);
			assert.equal(await turnHasGate(byId("sess-plain"), argvDir), false);
			// Both helpers receive throwaway IDs. Each must use its own project's gate.
			const tree = await byId("sess-gated").summarySignal("session_before_tree");
			const compact = await byId("sess-plain").summarySignal("session_before_compact");
			assert.equal(await turnHasGate(byId("sess-plain"), argvDir, tree), true);
			assert.equal(await turnHasGate(byId("sess-gated"), argvDir, compact), false);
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
