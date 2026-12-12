// /agy command surface: completion through Pi's real autocomplete provider,
// help text generated from the subcommand table, and dispatch behavior.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { CombinedAutocompleteProvider } from "@earendil-works/pi-tui";
import type { ExtensionAPI, ExtensionCommandContext, RegisteredCommand } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AGY_SUBCOMMANDS, registerAgyCommand, subcommandUsage, type AgyCommandCtx } from "../src/commands.js";
import { configPath, loadConfig, saveConfig } from "../src/config.js";

type Notify = ReturnType<typeof vi.fn>;

function setup() {
	let command: Omit<RegisteredCommand, "name" | "sourceInfo"> | undefined;
	const pi = {
		registerCommand: (name: string, options: typeof command) => {
			expect(name).toBe("agy");
			command = options;
		},
		getActiveTools: () => ["read"],
		getAllTools: () => [{ name: "read" }, { name: "grep" }],
	} as unknown as ExtensionAPI;
	const hiddenBridgeTools = new Set<string>();
	const ctx = {
		entries: [],
		store: { size: 0 },
		usingFallback: false,
		getMcpPort: () => null,
		checkAgySetup: async () => {},
		bridgeTools: () => [],
		hiddenBridgeTools,
		fileLog: { log: () => {} },
		roster: { snapshot: () => [] },
		pendingCompactionHandoff: new Set<string>(),
		currentHandoffSeq: () => 0,
		setActiveUi: () => {},
	} as unknown as AgyCommandCtx;
	registerAgyCommand(pi, ctx);
	if (!command) throw new Error("agy command not registered");
	const registered = command;
	const run = async (args: string, mode: "tui" | "print" = "print") => {
		const notify: Notify = vi.fn();
		const custom = vi.fn(async () => undefined);
		const cmdCtx = { ui: { notify, custom, setStatus: () => {} }, hasUI: true, mode, cwd: os.tmpdir() };
		await registered.handler(args, cmdCtx as unknown as ExtensionCommandContext);
		return { notify, custom, texts: notify.mock.calls.map((c) => String(c[0])) };
	};
	return { command: registered, run, ctx, hiddenBridgeTools };
}

/** Type `typed` after `/agy ` in Pi's editor autocomplete and return the
 *  suggestions plus the line each one produces when applied. */
async function complete(command: ReturnType<typeof setup>["command"], typed: string) {
	const provider = new CombinedAutocompleteProvider([{ name: "agy", ...command }], os.tmpdir());
	const line = `/agy ${typed}`;
	const suggestions = await provider.getSuggestions([line], 0, line.length, { signal: new AbortController().signal });
	if (!suggestions) return { labels: [], applied: (_: string) => undefined };
	return {
		labels: suggestions.items.map((i) => i.label),
		applied: (label: string) => {
			const item = suggestions.items.find((i) => i.label === label);
			return item && provider.applyCompletion([line], 0, line.length, item, suggestions.prefix).lines[0];
		},
	};
}

let agentDir: string;
let prevAgentDir: string | undefined;
beforeEach(() => {
	prevAgentDir = process.env.PI_CODING_AGENT_DIR;
	agentDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-cmd-"));
	process.env.PI_CODING_AGENT_DIR = agentDir;
});
afterEach(() => {
	process.env.PI_CODING_AGENT_DIR = prevAgentDir;
	fs.rmSync(agentDir, { recursive: true, force: true });
});

describe("/agy completion through Pi's autocomplete", () => {
	it("offers every subcommand on an empty argument and filters by prefix", async () => {
		const { command } = setup();
		expect((await complete(command, "")).labels).toEqual(AGY_SUBCOMMANDS.map((s) => s.name));
		const mo = await complete(command, "mo");
		expect(mo.labels).toEqual(["mode", "model"]);
		expect(mo.applied("mode")).toBe("/agy mode");
	});

	it("completes a subcommand's values without dropping the subcommand", async () => {
		const { command } = setup();
		const mode = await complete(command, "mode p");
		expect(mode.labels).toEqual(["plan"]);
		expect(mode.applied("plan")).toBe("/agy mode plan");
		const bridge = await complete(command, "bridge ");
		expect(bridge.labels).toEqual(["all", "mcp", "codemode", "none"]);
		expect(bridge.applied("codemode")).toBe("/agy bridge codemode");
	});

	it("offers nothing for unknown subcommands, value-less subcommands, or later words", async () => {
		const { command } = setup();
		expect((await complete(command, "nope ")).labels).toEqual([]);
		expect((await complete(command, "doctor ")).labels).toEqual([]);
		expect((await complete(command, "tools hide ")).labels).toEqual([]);
	});
});

describe("/agy help and dispatch", () => {
	it("advertises every table usage in the description and the status help", async () => {
		const { command, run } = setup();
		const { texts } = await run("");
		for (const sub of AGY_SUBCOMMANDS) {
			expect(command.description).toContain(subcommandUsage(sub));
			expect(texts[0]).toContain(`/agy ${subcommandUsage(sub)}`);
		}
	});

	it("answers an unknown subcommand with the status help and points retired status at doctor", async () => {
		const { run } = setup();
		const unknown = await run("bogus");
		expect(unknown.texts[0]).toMatch(/^unknown subcommand: bogus\n/);
		expect(unknown.texts[0]).toContain("/agy doctor");
		const status = await run("status");
		expect(status.texts[0]).toMatch(/^\/agy status was removed; use \/agy doctor\.\nunknown subcommand: status/);
		for (const inherited of ["constructor", "__proto__", "tostring"]) {
			const { texts } = await run(inherited);
			expect(texts[0]).toMatch(new RegExp(`^unknown subcommand: ${inherited}\n`));
		}
	});

	it("shows usage from the table when a value is missing", async () => {
		const { run } = setup();
		const { texts } = await run("thinking");
		expect(texts[0]).toContain("usage: /agy thinking low|medium|high|xhigh");
	});

	it("persists toggles and keeps case-insensitive subcommands", async () => {
		const { run } = setup();
		await run("DIGEST OFF");
		expect(loadConfig().digest).toBe(false);
		await run("thinking xhigh");
		expect(loadConfig().defaultThinking).toBe("xhigh");
		await run("timeout 15");
		expect(loadConfig().turnTimeoutMin).toBe(15);
	});

	it("clears legacy agent aliases without allowing new provider agents", async () => {
		const { run } = setup();
		const persisted = () => JSON.parse(fs.readFileSync(configPath(), "utf8"));
		saveConfig({ engine: "acp" });
		for (const alias of ["off", "none", "default"]) {
			fs.writeFileSync(configPath(), JSON.stringify({ engine: "acp", agent: "reviewer" }));
			await run("timeout 15");
			expect(persisted().agent).toBe("reviewer");
			await run(`agent ${alias}`);
			expect(persisted()).not.toHaveProperty("agent");
		}
		expect((await run("agent reviewer")).texts[0]).toContain("no per-turn agent selection");
		expect(persisted()).not.toHaveProperty("agent");
	});

	it("offers only ACP and requires explicit migration of a CLI selection", async () => {
		const { command, run } = setup();
		saveConfig({ engine: "stream-json" });
		expect((await complete(command, "engine ")).labels).toEqual(["acp"]);
		expect((await run("engine stream-json")).texts[0]).toContain("/agy engine acp");
		expect(loadConfig().engine).toBe("stream-json");
		await run("engine acp");
		expect(loadConfig().engine).toBe("acp");
		await run("engine stream-json");
		expect(loadConfig().engine).toBe("acp");
	});

	it("hides and shows tools by their exact Pi name", async () => {
		const { run, hiddenBridgeTools } = setup();
		await run("tools hide grep");
		expect([...hiddenBridgeTools]).toEqual(["grep"]);
		const unknown = await run("tools hide nope");
		expect(unknown.texts[0]).toBe("Unknown Pi tool: nope");
		await run("tools show grep");
		expect(hiddenBridgeTools.size).toBe(0);
	});

	it("tails one task log with /agy tasks tail <id>", async () => {
		const { run, ctx } = setup();
		(ctx as { acpDriver: unknown }).acpDriver = { snapshot: () => ({ conversationId: "conv-tail" }) };
		const tasksDir = path.join(os.homedir(), ".gemini", "antigravity-cli", "brain", "conv-tail", ".system_generated", "tasks");
		fs.mkdirSync(tasksDir, { recursive: true });
		fs.writeFileSync(
			path.join(tasksDir, "task-3.log"),
			"\x1b]0;pwned\x07\x1b[31mbuild\x1b[0m ok\r\nnext\x1bPq#0\x1b\\ line\x9b2J\x08\n",
		);
		try {
			const { texts } = await run("tasks tail 3");
			expect(texts[0]).toMatch(/^task #3 tail:\nbuild ok\nnext/);
			expect(texts[0]).not.toMatch(/[\u0000-\u0009\u000b-\u001f\u007f-\u009f]/);
			expect(texts[0]).not.toContain("pwned");
		} finally {
			fs.rmSync(path.dirname(path.dirname(tasksDir)), { recursive: true, force: true });
		}
	});

	it("opens the settings menu with no arguments in the TUI", async () => {
		const { run } = setup();
		const { custom, notify } = await run("", "tui");
		expect(custom).toHaveBeenCalledTimes(1);
		expect(notify).not.toHaveBeenCalled();
	});
});
