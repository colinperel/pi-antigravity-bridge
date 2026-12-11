// The display-only `antigravity` wrapper through a real pi session: the
// provider's replay calls must still execute, but no model may see the tool,
// neither as a declaration nor in codemode's catalog of callable tools.
// Runs the factory in a scratch HOME and agent dir with a stub agy (AGY_BIN),
// driving turns through a faux provider instead of the CLI.
//
// Where codemode's catalog lives is a pi version detail (1.6.x: the codemode
// tool description; 1.9.x: the system prompt's `codemode` section), so the
// catalog checks read every model-visible text and the codemode script proves
// which tools are callable.

import { test } from "vitest";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createFauxCore, fauxAssistantMessage, fauxToolCall, type Tool } from "@earendil-works/pi-ai";
import { getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai/utils/transcript";
import {
	createAgentSession,
	createCodemodeExtension,
	DefaultResourceLoader,
	type ExtensionAPI,
	SessionManager,
	SettingsManager,
} from "@earendil-works/pi-coding-agent";
import factory from "../extensions/index.js";

// Every path startup touches resolves into the fixture: the agent dir, HOME
// (USERPROFILE on Windows), agy agent dirs, and the cwd that hosts the gate's
// workspace hooks.
const SCRATCH_ENV_KEYS = [
	"PI_CODING_AGENT_DIR",
	"HOME",
	"USERPROFILE",
	"AGY_AGENTS_ROOT",
	"AGY_BIN",
	"AGY_ENGINE",
] as const;

type Extension = (pi: ExtensionAPI) => void;
type ToolCall = ReturnType<typeof fauxToolCall>;
type Execution = { name: string; isError: boolean; text: string };

const PROBE_FILE = "probe.txt";
const PROBE_CONTENT = "probe-content-7f3a";

/** Run one prompt whose first turn emits a wrapper call the way the provider
 *  does for a mutating agy step, plus any extra calls; return the tools and
 *  system prompt each request carried and the tool executions. */
async function runReplayTurn(
	extensions: Extension[],
	activate: string[] = [],
	extraCalls: ToolCall[] = [],
): Promise<{ declared: Tool[][]; prompts: string[]; results: Execution[] }> {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-wrapper-"));
	const agentDir = path.join(dir, "agent");
	const home = path.join(dir, "home");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.mkdirSync(home);
	fs.writeFileSync(path.join(agentDir, "antigravity-bridge", "config.json"), JSON.stringify({ engine: "stream-json" }));
	const agy = path.join(dir, "agy");
	fs.writeFileSync(agy, "#!/bin/sh\nexit 1\n", { mode: 0o755 });
	fs.writeFileSync(path.join(dir, PROBE_FILE), PROBE_CONTENT);
	const prevEnvs = SCRATCH_ENV_KEYS.map((k) => [k, process.env[k]] as const);
	delete process.env.AGY_ENGINE;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.HOME = home;
	process.env.USERPROFILE = home;
	process.env.AGY_AGENTS_ROOT = path.join(dir, "agents");
	process.env.AGY_BIN = agy;
	const prevCwd = process.cwd();
	process.chdir(dir);

	const declared: Tool[][] = [];
	const prompts: string[] = [];
	const faux = createFauxCore({ provider: "faux", api: "faux-api", models: [{ id: "m" }] });
	faux.setResponses([
		(ctx) => {
			declared.push(getCurrentTools(ctx.messages));
			prompts.push(getCurrentSystemPrompt(ctx.messages));
			return fauxAssistantMessage(
				[fauxToolCall("antigravity", { tool: "write_to_file", key: "k1" }), ...extraCalls],
				{ stopReason: "toolUse" },
			);
		},
		(ctx) => {
			declared.push(getCurrentTools(ctx.messages));
			prompts.push(getCurrentSystemPrompt(ctx.messages));
			return fauxAssistantMessage("done");
		},
	]);
	const fauxExtension = (pi: ExtensionAPI) => {
		pi.registerProvider("faux", {
			name: "faux",
			baseUrl: "faux://",
			apiKey: "not-used",
			api: "faux-api",
			models: [
				{
					id: "m",
					name: "m",
					api: "faux-api",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 100000,
					maxTokens: 1000,
				},
			],
			streamSimple: faux.streamSimple,
		});
		if (activate.length) {
			pi.on("session_start", () => pi.setActiveTools([...pi.getActiveTools(), ...activate]));
		}
	};

	const results: Execution[] = [];
	try {
		const resourceLoader = new DefaultResourceLoader({
			cwd: dir,
			agentDir,
			extensionFactories: [factory, ...extensions, fauxExtension],
			noExtensions: true,
		});
		await resourceLoader.reload();
		const { session } = await createAgentSession({
			cwd: dir,
			agentDir,
			resourceLoader,
			sessionManager: SessionManager.inMemory(),
			settingsManager: SettingsManager.inMemory(),
		});
		session.subscribe((event) => {
			if (event.type !== "tool_execution_end") return;
			const content: Array<{ type: string; text?: string }> = event.result?.content ?? [];
			const text = content.map((c) => (c.type === "text" ? (c.text ?? "") : "")).join("");
			results.push({ name: event.toolName, isError: event.isError, text });
		});
		try {
			await session.bindExtensions({});
			const model = session.modelRuntime.getModel("faux", "m");
			assert.ok(model, "faux model registered");
			await session.setModel(model);
			await session.prompt("go");
		} finally {
			// Mirror AgentSessionRuntime.dispose(): the bridge releases its realm
			// member, route, and listener on session_shutdown.
			await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			session.dispose();
		}
	} finally {
		process.chdir(prevCwd);
		for (const [k, prev] of prevEnvs) {
			if (prev === undefined) delete process.env[k];
			else process.env[k] = prev;
		}
		fs.rmSync(dir, { recursive: true, force: true });
	}
	return { declared, prompts, results };
}

function assertWrapperUnseen(declared: Tool[][]): void {
	assert.equal(declared.length, 2);
	for (const tools of declared) {
		const names = tools.map((t) => t.name);
		assert.ok(!names.includes("antigravity"), `wrapper declared: ${names.join(", ")}`);
		for (const tool of tools) {
			assert.ok(!tool.description.includes("Do not fabricate"), `${tool.name} describes the wrapper`);
		}
	}
}

test("replay wrapper: executes provider calls without being declared to the model", { timeout: 30000 }, async () => {
	const { declared, results } = await runReplayTurn([]);
	assertWrapperUnseen(declared);
	assert.ok(declared[0].some((t) => t.name === "read"), "other tools stay declared");
	assert.deepEqual(
		results.map(({ name, isError }) => ({ name, isError })),
		[{ name: "antigravity", isError: false }],
	);
});

test("replay wrapper: stays out of codemode's catalog in only mode", { timeout: 30000 }, async () => {
	// The script reports instead of throwing, so the wrapper and read outcomes
	// both surface in one result.
	const script = [
		"const out = {};",
		`try { out.read = await tools.read({ path: ${JSON.stringify(PROBE_FILE)} }); } catch (e) { out.read = "ERR " + e.message; }`,
		'try { await tools.antigravity({ tool: "write_to_file", key: "script" }); out.wrapper = "called"; } catch (e) { out.wrapper = "ERR " + e.message; }',
		"return out;",
	].join("\n");
	const { declared, prompts, results } = await runReplayTurn(
		[createCodemodeExtension({ mode: "only" })],
		["codemode"],
		[fauxToolCall("codemode", { code: script })],
	);
	assertWrapperUnseen(declared);
	assert.ok(declared[0].some((t) => t.name === "codemode"), "codemode declared");

	// The catalog the model reads lists real tools and never the wrapper.
	const visible = [prompts[0], ...declared[0].map((t) => t.description)].join("\n");
	assert.ok(visible.includes("### `read`"), "codemode catalog lists other callable tools");
	assert.ok(!visible.includes("### `antigravity`"), "codemode catalog lists the wrapper");
	assert.ok(!visible.includes("tools.antigravity"), "codemode catalog names the wrapper");
	assert.ok(!visible.includes("Do not fabricate"), "codemode catalog describes the wrapper");

	// The provider's replay still executes, once; scripts reach real tools
	// only. Whether a script's nested calls emit their own executions varies
	// by pi version, so only the wrapper and codemode runs are pinned.
	assert.deepEqual(
		results.filter((r) => r.name !== "read").map(({ name, isError }) => ({ name, isError })).sort((a, b) => a.name.localeCompare(b.name)),
		[
			{ name: "antigravity", isError: false },
			{ name: "codemode", isError: false },
		],
	);
	assert.ok(results.every((r) => !r.isError), `no execution failed: ${JSON.stringify(results)}`);
	const scriptRun = results.find((r) => r.name === "codemode");
	assert.ok(scriptRun, "codemode script ran");
	assert.ok(scriptRun.text.includes(PROBE_CONTENT), `script read the probe file: ${scriptRun.text}`);
	assert.match(scriptRun.text, /"wrapper":\s*"ERR /, `script reached the wrapper: ${scriptRun.text}`);
});
