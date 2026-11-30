// Skills catalog tests: verify loaded-skill projection, deferred pre-turn
// exposure, single-read activation validation, and content-free error handling.

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, test, vi } from "vitest";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import factory from "../extensions/index.js";
import { AcpDriver } from "../src/acp/driver.js";
import { bridgeServerName, mcpConfigPath, type BridgeServerEntry } from "../src/mcp-registration.js";
import { CATALOG_SCOPE_HEADER, startMcpServer, TOKEN_HEADER } from "../src/mcp-server.js";
import { bridgeRealm } from "../src/runtime.js";
import {
	ACTIVATE_SKILL_TOOL_NAME,
	activateSkillSchema,
	catalogSummary,
	findSkillByName,
	readModelInvocableSkill,
	skillsFromLoaded,
	type PiSkillLike,
} from "../src/skills.js";

function isolateBridgeEnv(overrides: Record<string, string | undefined>, extraKeys: readonly string[] = []): () => void {
	const keys = new Set<string>([
		"PI_CODING_AGENT_DIR",
		"HOME",
		"USERPROFILE",
		...Object.keys(process.env).filter((k) => k.startsWith("AGY_")),
		...Object.keys(overrides),
		...extraKeys,
	]);
	const prev = [...keys].map((k) => [k, process.env[k]] as const);
	for (const k of keys) delete process.env[k];
	for (const [k, v] of Object.entries(overrides)) {
		if (v !== undefined) process.env[k] = v;
	}
	return () => {
		for (const [k, v] of prev) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	};
}

const dirs: string[] = [];
function tmp(): string {
	const d = fs.mkdtempSync(path.join(os.tmpdir(), "agy-skills-"));
	dirs.push(d);
	return d;
}
afterEach(() => {
	vi.restoreAllMocks();
	while (dirs.length) fs.rmSync(dirs.pop()!, { recursive: true, force: true });
});

const SKILL_MD = (name: string, desc = `Use ${name}.`) =>
	`---\nname: ${name}\ndescription: ${desc}\n---\n\n# ${name}\n\nbody\n`;

test("skills: skillsFromLoaded mirrors loaded model-invocable metadata without reading disk and skips disabled entries before dedupe", () => {
	const result = skillsFromLoaded([
		{
			name: "manual-only",
			description: "Manual slash command only",
			filePath: "/nonexistent/manual-only/SKILL.md",
			baseDir: "/nonexistent/manual-only",
			disableModelInvocation: true,
		},
		{
			name: "replaced",
			description: "Manual version before handler override",
			filePath: "/nonexistent/replaced-manual/SKILL.md",
			baseDir: "/nonexistent/replaced-manual",
			disableModelInvocation: true,
		},
		{
			name: "replaced",
			description: "Model-invocable replacement",
			filePath: "/nonexistent/replaced-public/SKILL.md",
			baseDir: "/nonexistent/replaced-public",
			disableModelInvocation: false,
		},
		{
			name: "merge",
			description: "Merge\n  branch",
			filePath: "/nonexistent/merge/SKILL.md",
			baseDir: "/nonexistent/merge",
			disableModelInvocation: false,
		},
		{
			name: "merge",
			description: "Duplicate merge",
			filePath: "/nonexistent/merge-dup/SKILL.md",
			disableModelInvocation: false,
		},
	]);

	assert.deepEqual(result, [
		{
			name: "replaced",
			description: "Model-invocable replacement",
			filePath: "/nonexistent/replaced-public/SKILL.md",
			dir: "/nonexistent/replaced-public",
		},
		{
			name: "merge",
			description: "Merge branch",
			filePath: "/nonexistent/merge/SKILL.md",
			dir: "/nonexistent/merge",
		},
	]);
	assert.deepEqual(skillsFromLoaded([]), []);
	assert.equal(findSkillByName(result, "replaced")?.filePath, "/nonexistent/replaced-public/SKILL.md");
	assert.equal(findSkillByName(result, "merge")?.filePath, "/nonexistent/merge/SKILL.md");
	assert.equal(findSkillByName(result, "manual-only"), undefined);
	assert.equal(catalogSummary(result), "- replaced: Model-invocable replacement\n- merge: Merge branch");
	assert.deepEqual((activateSkillSchema(result) as { properties: { name: { enum: string[] } } }).properties.name.enum, [
		"replaced",
		"merge",
	]);
});

test("skills: readModelInvocableSkill validates exact bytes on activation read and returns content-free YAML errors", () => {
	const dir = tmp();
	const normalPath = path.join(dir, "merge", "SKILL.md");
	fs.mkdirSync(path.dirname(normalPath), { recursive: true });
	const body = SKILL_MD("merge", "Merge branch");
	fs.writeFileSync(normalPath, body);

	const unclosedPath = path.join(dir, "unclosed", "SKILL.md");
	fs.mkdirSync(path.dirname(unclosedPath), { recursive: true });
	fs.writeFileSync(unclosedPath, "---\nname: unclosed\ndescription: missing closing fence\n\nbody\n");

	const malformedPath = path.join(dir, "malformed", "SKILL.md");
	fs.mkdirSync(path.dirname(malformedPath), { recursive: true });
	fs.writeFileSync(
		malformedPath,
		"---\nname: malformed\ndescription: [SECRET_SENTINEL_DO_NOT_LEAK\n---\n\nbody\n",
	);

	const okRead = readModelInvocableSkill(normalPath);
	assert.deepEqual(okRead, { ok: true, body });
	assert.equal(readModelInvocableSkill(unclosedPath).ok, false);
	assert.equal(readModelInvocableSkill(path.join(dir, "missing", "SKILL.md")).ok, false);

	const malformedRead = readModelInvocableSkill(malformedPath);
	assert.deepEqual(malformedRead, { ok: false, error: "invalid skill frontmatter" });
	assert.ok(!malformedRead.error.includes("SECRET_SENTINEL_DO_NOT_LEAK"));

	// Malformed frontmatter with an unresolved tag must not emit YAMLWarning or console.warn quoting source text.
	const taggedMalformedPath = path.join(dir, "tagged-malformed", "SKILL.md");
	fs.mkdirSync(path.dirname(taggedMalformedPath), { recursive: true });
	fs.writeFileSync(
		taggedMalformedPath,
		"---\nname: tagged-malformed\ndescription: !unresolved_tag SECRET_WARNING_SENTINEL\n  broken: [unclosed\n---\n\nbody\n",
	);
	const warnings: unknown[] = [];
	const emitWarningSpy = vi.spyOn(process, "emitWarning").mockImplementation(((w: unknown) => {
		warnings.push(w);
	}) as typeof process.emitWarning);
	const consoleWarnSpy = vi.spyOn(console, "warn").mockImplementation((...args: unknown[]) => {
		warnings.push(args.join(" "));
	});
	try {
		const taggedRead = readModelInvocableSkill(taggedMalformedPath);
		assert.deepEqual(taggedRead, { ok: false, error: "invalid skill frontmatter" });
		assert.ok(!taggedRead.error.includes("SECRET_WARNING_SENTINEL"));
		assert.deepEqual(warnings, []);
	} finally {
		emitWarningSpy.mockRestore();
		consoleWarnSpy.mockRestore();
	}

	// Multi-document YAML frontmatter (terminated with `...` followed by a second mapping) must fail closed.
	const multiDocPath = path.join(dir, "multi-doc", "SKILL.md");
	fs.mkdirSync(path.dirname(multiDocPath), { recursive: true });
	fs.writeFileSync(
		multiDocPath,
		"---\ndescription: example\n...\nsecond: mapping\n---\n\nbody\n",
	);
	assert.deepEqual(readModelInvocableSkill(multiDocPath), { ok: false, error: "invalid skill frontmatter" });

	// Flipping a visible skill to manual-only rejects on activation read.
	fs.writeFileSync(
		normalPath,
		"---\nname: merge\ndisable-model-invocation: true\ndescription: now manual only\n---\n\nbody\n",
	);
	assert.equal(readModelInvocableSkill(normalPath).ok, false);

	// Valid complete delimiters succeed.
	fs.writeFileSync(
		normalPath,
		"---\nname: normal\ndescription: Normal skill\n---\n\nbody\n",
	);
	assert.equal(readModelInvocableSkill(normalPath).ok, true);

	// Malformed opening/closing fences (e.g. `----`) must fail closed.
	fs.writeFileSync(
		normalPath,
		"---\nname: normal\ndescription: Normal skill\n----\n\nbody\n",
	);
	assert.equal(readModelInvocableSkill(normalPath).ok, false);

	fs.writeFileSync(
		normalPath,
		"----\nname: normal\ndescription: Normal skill\n---\n\nbody\n",
	);
	assert.equal(readModelInvocableSkill(normalPath).ok, false);

	// Unresolved YAML tags (emitted in doc.warnings as TAG_RESOLVE_FAILED) must fail closed.
	fs.writeFileSync(
		normalPath,
		"---\nname: normal\ndescription: Normal skill\ndisable-model-invocation: !!bool not-a-boolean\n---\n\nbody\n",
	);
	assert.equal(readModelInvocableSkill(normalPath).ok, false);

	// Unicode line separators (U+2028, U+2029) inside YAML scalars must NOT act as
	// frontmatter closing fences; a subsequent disable-model-invocation: true must
	// still be parsed and enforced.
	for (const sep of ["\u2028", "\u2029"]) {
		fs.writeFileSync(
			normalPath,
			`---\nname: normal\ndescription: "before${sep}---${sep}after"\ndisable-model-invocation: true\n---\n\nbody\n`,
		);
		const res = readModelInvocableSkill(normalPath);
		assert.equal(res.ok, false, `U+${sep.charCodeAt(0).toString(16).toUpperCase()} before --- must not bypass disable-model-invocation`);
		if (!res.ok) assert.equal(res.error, "skill disables model invocation");
	}
});

type Handler = (event: unknown, ctx: unknown) => void | Promise<void>;

function nooped<T extends object>(base: T): T {
	return new Proxy(base, {
		get(target, prop, receiver) {
			if (prop in target) return Reflect.get(target, prop, receiver);
			return () => {};
		},
	}) as T;
}

async function mcpPost(
	entry: BridgeServerEntry,
	body: Record<string, unknown>,
): Promise<{ result?: { tools?: Array<{ name: string; inputSchema?: { properties?: { name?: { enum?: string[] } } } }>; content?: Array<{ text?: string }>; isError?: boolean } }> {
	const res = await fetch(entry.serverUrl, {
		method: "POST",
		headers: {
			"content-type": "application/json",
			accept: "application/json, text/event-stream",
			...entry.headers,
		},
		body: JSON.stringify(body),
	});
	assert.equal(res.status, 200);
	const raw = await res.text();
	const jsonLine = raw.split("\n").find((l) => l.startsWith("data: "))?.slice(6) ?? raw;
	return JSON.parse(jsonLine);
}

test("skills handler: loaded eligibility bounds manual-to-public edits until reload, single-read activation, and content-free errors", { timeout: 30000 }, async () => {
	const dir = tmp();
	const agentDir = path.join(dir, "agent");
	const home = path.join(dir, "home");
	const workspace = path.join(dir, "workspace");
	const skillsDir = path.join(dir, "skills");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.mkdirSync(home, { recursive: true });
	fs.mkdirSync(workspace, { recursive: true });
	fs.mkdirSync(skillsDir, { recursive: true });
	fs.writeFileSync(
		path.join(agentDir, "antigravity-bridge", "config.json"),
		JSON.stringify({ engine: "stream-json", bridgeTools: "all", approvals: { gateMode: "off" } }),
	);
	const agy = path.join(dir, "agy");
	fs.writeFileSync(agy, "#!/bin/sh\nexit 1\n", { mode: 0o755 });

	const mergePath = path.join(skillsDir, "merge", "SKILL.md");
	const otherPath = path.join(skillsDir, "other", "SKILL.md");
	const manualPath = path.join(skillsDir, "manual-only", "SKILL.md");
	for (const p of [mergePath, otherPath, manualPath]) fs.mkdirSync(path.dirname(p), { recursive: true });
	fs.writeFileSync(mergePath, SKILL_MD("merge", "Merge branch"));
	fs.writeFileSync(otherPath, SKILL_MD("other", "Other skill"));
	fs.writeFileSync(
		manualPath,
		"---\nname: manual-only\ndisable-model-invocation: true\ndescription: Manual only\n---\n\nbody\n",
	);

	const prevCwd = process.cwd();
	const restoreEnv = isolateBridgeEnv({
		PI_CODING_AGENT_DIR: agentDir,
		HOME: home,
		USERPROFILE: home,
		AGY_BIN: agy,
		AGY_AGENTS_ROOT: path.join(home, ".gemini", "config", "agents"),
	});
	process.chdir(workspace);

	const commands = [
		{ name: "skill:merge", description: "Merge branch", source: "skill", sourceInfo: { path: mergePath } },
		{ name: "skill:other", description: "Other skill", source: "skill", sourceInfo: { path: otherPath } },
		{ name: "skill:manual-only", description: "Manual only", source: "skill", sourceInfo: { path: manualPath } },
	];
	let loadedSkillsSnapshot: PiSkillLike[] = [
		{ name: "merge", description: "Merge branch", filePath: mergePath, baseDir: path.dirname(mergePath), disableModelInvocation: false },
		{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false },
		{ name: "manual-only", description: "Manual only", filePath: manualPath, baseDir: path.dirname(manualPath), disableModelInvocation: true },
	];

	const handlers: Record<string, Handler[]> = {};
	const pi = nooped({
		getAllTools: () => [],
		getActiveTools: () => [],
		getCommands: () => commands,
		on: (name: string, handler: Handler) => {
			(handlers[name] ??= []).push(handler);
		},
	}) as unknown as ExtensionAPI;
	const ctx = nooped({
		hasUI: false,
		mode: "print",
		cwd: workspace,
		isProjectTrusted: () => false,
		sessionManager: { getEntries: () => [] },
	});

	const emit = async (name: string, event: unknown) => {
		for (const h of handlers[name] ?? []) await h(event, ctx);
	};

	try {
		const realm = bridgeRealm();
		const origJoin = realm.join.bind(realm);
		let routeToken: string | undefined;
		vi.spyOn(realm, "join").mockImplementation((port) => {
			const session = origJoin(port);
			const origAttach = session.attachBridge.bind(session);
			return {
				...session,
				attachBridge: async (...args) => {
					const r = await origAttach(...args);
					if (r.ok && r.handle) routeToken = r.handle.token;
					return r;
				},
			};
		});

		await factory(pi);
		// Flip manual-only to public on disk BEFORE session_start finishes to prove
		// pre-turn tools/list cannot expose skills from pi.getCommands() before
		// before_agent_start delivers Pi's authoritative loaded metadata, and that
		// session_start itself performs zero skill-file reads.
		fs.writeFileSync(manualPath, SKILL_MD("manual-only", "Now public on disk"));
		const origStartupRead = fs.readFileSync.bind(fs);
		const startupReads: string[] = [];
		const startupSpy = vi.spyOn(fs, "readFileSync").mockImplementation(((p: fs.PathOrFileDescriptor, ...rest: unknown[]) => {
			if (typeof p === "string") startupReads.push(p);
			return (origStartupRead as (...a: unknown[]) => unknown)(p, ...rest);
		}) as typeof fs.readFileSync);
		try {
			await emit("session_start", { reason: "startup" });
		} finally {
			startupSpy.mockRestore();
		}
		assert.deepEqual(
			startupReads.filter((p) => p.startsWith(skillsDir)),
			[],
			"session_start must not read skill files before before_agent_start",
		);

		const mcpCfg = JSON.parse(fs.readFileSync(mcpConfigPath(home), "utf8")) as {
			mcpServers: Record<string, BridgeServerEntry>;
		};
		const rawEntry = mcpCfg.mcpServers[bridgeServerName(process.pid)];
		assert.ok(rawEntry && routeToken, "bridge MCP entry and session route token must be registered");
		const entry: BridgeServerEntry = {
			...rawEntry,
			headers: { ...rawEntry.headers, [TOKEN_HEADER]: routeToken },
		};

		const listedSkillNames = async (): Promise<string[]> => {
			const listed = await mcpPost(entry, { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} });
			const tool = listed.result?.tools?.find((t) => t.name === ACTIVATE_SKILL_TOOL_NAME);
			return tool?.inputSchema?.properties?.name?.enum ?? [];
		};
		const activate = (name: string) =>
			mcpPost(entry, {
				jsonrpc: "2.0",
				id: 2,
				method: "tools/call",
				params: { name: ACTIVATE_SKILL_TOOL_NAME, arguments: { name } },
			});

		// 0) Pre-turn window (after session_start, before before_agent_start):
		// nothing is exposed even though pi.getCommands() lists all three and
		// manual-only was already flipped public on disk.
		assert.deepEqual(await listedSkillNames(), []);
		const preTurn = await activate("manual-only");
		assert.equal(preTurn.result?.isError, true);
		assert.match(preTurn.result?.content?.[0]?.text ?? "", /unknown skill: manual-only/);

		// 1) After before_agent_start + agent_start complete, loaded manual-only
		// still stays excluded despite already being public on disk before reload.
		// Before agent_start completes (while before_agent_start handlers may still
		// be awaiting), pending options are NOT exposed yet.
		await emit("before_agent_start", { systemPromptOptions: { skills: loadedSkillsSnapshot } });
		assert.deepEqual(await listedSkillNames(), []);
		const beforeAgentStart = await activate("merge");
		assert.equal(beforeAgentStart.result?.isError, true);
		assert.match(beforeAgentStart.result?.content?.[0]?.text ?? "", /unknown skill: merge/);

		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["merge", "other"]);
		const beforeReload = await activate("manual-only");
		assert.equal(beforeReload.result?.isError, true);
		assert.match(beforeReload.result?.content?.[0]?.text ?? "", /unknown skill: manual-only/);

		// Retry/continuation fires agent_start without a new before_agent_start and must
		// keep the published turn skills intact.
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["merge", "other"]);

		// 2) Single-read activation: requested skill read once, unrelated skills read 0 times, unknown read 0 times.
		const origReadFileSync = fs.readFileSync.bind(fs);
		const readPaths: string[] = [];
		const spy = vi.spyOn(fs, "readFileSync").mockImplementation(((p: fs.PathOrFileDescriptor, ...rest: unknown[]) => {
			if (typeof p === "string") readPaths.push(p);
			return (origReadFileSync as (...a: unknown[]) => unknown)(p, ...rest);
		}) as typeof fs.readFileSync);

		const activated = await activate("merge");
		assert.equal(activated.result?.isError, false);
		assert.ok((activated.result?.content?.[0]?.text ?? "").includes("# merge"));
		assert.deepEqual(
			readPaths.filter((p) => p.startsWith(skillsDir)),
			[mergePath],
		);

		readPaths.length = 0;
		const unknown = await activate("nonexistent");
		assert.equal(unknown.result?.isError, true);
		assert.deepEqual(
			readPaths.filter((p) => p.startsWith(skillsDir)),
			[],
		);
		spy.mockRestore();

		// 3) Malformed YAML (including unresolved tag) on disk after load fails closed with a
		// content-free error and emits no YAMLWarning on either activation or tools/list.
		fs.writeFileSync(
			mergePath,
			"---\nname: merge\ndescription: !unresolved_tag LEAKED_YAML_LINE_42\n  broken: [unclosed\n---\n\nbody\n",
		);
		const warnings: unknown[] = [];
		const emitWarningSpy = vi.spyOn(process, "emitWarning").mockImplementation(((w: unknown) => {
			warnings.push(w);
		}) as typeof process.emitWarning);
		const consoleWarnSpy = vi.spyOn(console, "warn").mockImplementation((...args: unknown[]) => {
			warnings.push(args.join(" "));
		});
		try {
			const malformed = await activate("merge");
			assert.equal(malformed.result?.isError, true);
			assert.equal(malformed.result?.content?.[0]?.text, "Error: invalid skill frontmatter");
			assert.ok(!(malformed.result?.content?.[0]?.text ?? "").includes("LEAKED_YAML_LINE_42"));
			// Also dropped from tools/list when revoked/malformed on disk, without emitting warnings.
			assert.deepEqual(await listedSkillNames(), ["other"]);
			assert.deepEqual(warnings, []);
		} finally {
			emitWarningSpy.mockRestore();
			consoleWarnSpy.mockRestore();
		}

		// 3b) Multi-document YAML frontmatter on disk after load fails closed on both
		// tools/list and activate_skill (matching Pi's single-document YAML parser).
		fs.writeFileSync(
			mergePath,
			"---\ndescription: example\n...\nsecond: mapping\n---\n\nbody\n",
		);
		assert.deepEqual(await listedSkillNames(), ["other"]);
		const multiDoc = await activate("merge");
		assert.equal(multiDoc.result?.isError, true);
		assert.equal(multiDoc.result?.content?.[0]?.text, "Error: invalid skill frontmatter");

		// 4) A paused later before_agent_start handler awaiting before removing a skill
		// must not expose either the prior turn's skills or the pending turn's skills
		// during the wait, and after it removes the skill and agent_start fires, the
		// removed skill stays unavailable.
		const sharedTurnOptions: { skills?: PiSkillLike[] } = {
			skills: [
				{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false },
			],
		};
		let releaseLaterHandler!: () => void;
		const laterHandlerStarted = new Promise<void>((resolve) => {
			(handlers["before_agent_start"] ??= []).push(async (event: unknown) => {
				resolve();
				await new Promise<void>((done) => {
					releaseLaterHandler = done;
				});
				const opts = (event as { systemPromptOptions?: { skills?: PiSkillLike[] } }).systemPromptOptions;
				if (opts) opts.skills = [];
			});
		});
		const pendingBeforeStart = emit("before_agent_start", { systemPromptOptions: sharedTurnOptions });
		await laterHandlerStarted;
		// While the later handler is paused, MCP requests cannot see or activate "other".
		assert.deepEqual(await listedSkillNames(), []);
		const duringWait = await activate("other");
		assert.equal(duringWait.result?.isError, true);
		assert.match(duringWait.result?.content?.[0]?.text ?? "", /unknown skill: other/);
		// Release the later handler (which removes "other") and finish the chain.
		releaseLaterHandler();
		await pendingBeforeStart;
		// Remove the one-shot test handler so subsequent test steps don't block on it.
		handlers["before_agent_start"]!.pop();
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), []);
		const removedByLaterHandler = await activate("other");
		assert.equal(removedByLaterHandler.result?.isError, true);
		assert.match(removedByLaterHandler.result?.content?.[0]?.text ?? "", /unknown skill: other/);

		// 4b) An earlier before_agent_start handler awaiting on a new turn after agent_end
		// cannot expose prior-turn skills before the bridge's before_agent_start runs, while
		// an in-run retry (agent_end -> agent_start without before_agent_start) still reuses
		// the finalized snapshot from that run.
		await emit("before_agent_start", { systemPromptOptions: { skills: [{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false }] } });
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["other"]);
		await emit("agent_end", { messages: [] });
		// Idle / earlier-handler window after agent_end must not serve previous turn's skills.
		assert.deepEqual(await listedSkillNames(), []);
		const afterAgentEnd = await activate("other");
		assert.equal(afterAgentEnd.result?.isError, true);
		assert.match(afterAgentEnd.result?.content?.[0]?.text ?? "", /unknown skill: other/);
		// In-run retry / continuation (agent_start without before_agent_start) restores the snapshot.
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["other"]);
		await emit("agent_end", { messages: [] });
		// Now simulate an earlier before_agent_start handler awaiting before removing "other":
		// even before the bridge's before_agent_start handler runs, prior-turn skills are already cleared.
		let releaseEarlierHandler!: () => void;
		const earlierHandlerStarted = new Promise<void>((resolve) => {
			(handlers["before_agent_start"] ??= []).unshift(async (event: unknown) => {
				resolve();
				await new Promise<void>((done) => {
					releaseEarlierHandler = done;
				});
				const opts = (event as { systemPromptOptions?: { skills?: PiSkillLike[] } }).systemPromptOptions;
				if (opts) opts.skills = [];
			});
		});
		const pendingEarlier = emit("before_agent_start", {
			systemPromptOptions: {
				skills: [{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false }],
			},
		});
		await earlierHandlerStarted;
		assert.deepEqual(await listedSkillNames(), []);
		const duringEarlierWait = await activate("other");
		assert.equal(duringEarlierWait.result?.isError, true);
		releaseEarlierHandler();
		await pendingEarlier;
		handlers["before_agent_start"]!.shift();
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), []);

		// 4c) Pre-publication edits (before agent_start) apply, while post-publication edits
		// to the old systemPromptOptions object after agent_start do NOT mutate the snapshot.
		const preAndPostOptions: { skills?: PiSkillLike[] } = {};
		await emit("before_agent_start", { systemPromptOptions: preAndPostOptions });
		preAndPostOptions.skills = [
			{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false },
		];
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["other"]);
		// Mutating the old options object after agent_start must not expose newly added skills.
		preAndPostOptions.skills = [
			{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false },
			{ name: "merge", description: "Merge branch", filePath: mergePath, baseDir: path.dirname(mergePath), disableModelInvocation: false },
		];
		assert.deepEqual(await listedSkillNames(), ["other"]);
		const postPublishAdded = await activate("merge");
		assert.equal(postPublishAdded.result?.isError, true);
		assert.match(postPublishAdded.result?.content?.[0]?.text ?? "", /unknown skill: merge/);

		// 5) After Pi reloads with manual-only now model-invocable, it becomes listable and activatable.
		loadedSkillsSnapshot = [
			{ name: "other", description: "Other skill", filePath: otherPath, baseDir: path.dirname(otherPath), disableModelInvocation: false },
			{ name: "manual-only", description: "Now public on disk", filePath: manualPath, baseDir: path.dirname(manualPath), disableModelInvocation: false },
		];
		await emit("session_start", { reason: "reload" });
		assert.deepEqual(await listedSkillNames(), []);
		await emit("before_agent_start", { systemPromptOptions: { skills: loadedSkillsSnapshot } });
		assert.deepEqual(await listedSkillNames(), []);
		await emit("agent_start", {});
		assert.deepEqual(await listedSkillNames(), ["other", "manual-only"]);
		const afterReload = await activate("manual-only");
		assert.equal(afterReload.result?.isError, false);
		assert.ok((afterReload.result?.content?.[0]?.text ?? "").includes("# manual-only"));
	} finally {
		await emit("session_shutdown", { reason: "quit" });
		process.chdir(prevCwd);
		restoreEnv();
	}
});

test("ACP held session refreshes activate_skill on empty-to-nonempty transition while preserving per-call revocation", { timeout: 30000, skip: process.platform === "win32" }, async () => {
	const dir = tmp();
	const agentDir = path.join(dir, "agent");
	const home = path.join(dir, "home");
	const workspace = path.join(dir, "workspace");
	const skillsDir = path.join(dir, "skills");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.mkdirSync(home, { recursive: true });
	fs.mkdirSync(workspace, { recursive: true });
	fs.mkdirSync(skillsDir, { recursive: true });
	fs.writeFileSync(
		path.join(agentDir, "antigravity-bridge", "config.json"),
		JSON.stringify({ engine: "acp", bridgeTools: "all", approvals: { gateMode: "off" } }),
	);

	const mergePath = path.join(skillsDir, "merge", "SKILL.md");
	fs.mkdirSync(path.dirname(mergePath), { recursive: true });
	fs.writeFileSync(mergePath, SKILL_MD("merge", "Merge branch locally"));

	const rpcLog = path.join(dir, "acp-rpc.jsonl");
	const fakeAcpJs = path.join(dir, "fake-acp-skills.mjs");
	// Minimal ACP server that caches MCP tools/list ONLY on session/new and
	// session/load (modeling agy's held-session tool cache) and executes
	// activate_skill via the cached MCP server when prompted.
	fs.writeFileSync(
		fakeAcpJs,
		`import fs from "node:fs";
import readline from "node:readline";
const logPath = process.env.FAKE_ACP_LOG;
const sessions = new Map();
function send(msg) { process.stdout.write(JSON.stringify(msg) + "\\n"); }
async function mcpPost(srv, body) {
	const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
	for (const h of srv.headers ?? []) headers[h.name] = h.value;
	const res = await fetch(srv.url, { method: "POST", headers, body: JSON.stringify(body) });
	const raw = await res.text();
	const line = raw.split("\\n").find((l) => l.startsWith("data: "))?.slice(6) ?? raw;
	return JSON.parse(line);
}
async function fetchCatalog(mcpServers) {
	const srv = (mcpServers ?? [])[0];
	if (!srv) return { srv: null, tools: [] };
	const hidePath = process.env.FAKE_ACP_HIDE_ONCE_PATH;
	const hideMarker = process.env.FAKE_ACP_HIDE_ONCE_MARKER;
	let hidden = false;
	if (hidePath && hideMarker && fs.existsSync(hideMarker) && fs.existsSync(hidePath)) {
		fs.unlinkSync(hideMarker);
		fs.renameSync(hidePath, hidePath + ".hidden");
		hidden = true;
	}
	try {
		const listed = await mcpPost(srv, { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} });
		return { srv, tools: listed.result?.tools ?? [] };
	} finally {
		if (hidden && fs.existsSync(hidePath + ".hidden")) {
			fs.renameSync(hidePath + ".hidden", hidePath);
		}
	}
}
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
	if (!line.trim()) continue;
	const req = JSON.parse(line);
	fs.appendFileSync(logPath, JSON.stringify({ method: req.method, pid: process.pid }) + "\\n");
	if (req.method === "initialize") {
		send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true }, agentInfo: { name: "fake-acp", version: "1.0.0" } } });
	} else if (req.method === "session/new") {
		const sid = "held-sess-1";
		sessions.set(sid, await fetchCatalog(req.params?.mcpServers));
		send({ jsonrpc: "2.0", id: req.id, result: { sessionId: sid, configOptions: [] } });
	} else if (req.method === "session/load") {
		const sid = req.params?.sessionId;
		sessions.set(sid, await fetchCatalog(req.params?.mcpServers));
		send({ jsonrpc: "2.0", id: req.id, result: { configOptions: [] } });
	} else if (req.method === "session/set_config_option") {
		send({ jsonrpc: "2.0", id: req.id, result: { configOptions: [] } });
	} else if (req.method === "session/prompt") {
		const sid = req.params?.sessionId;
		const cached = sessions.get(sid) ?? { srv: null, tools: [] };
		const hasSkillTool = cached.tools.some((t) => t.name === "activate_skill");
		let text = hasSkillTool ? "has:activate_skill" : "missing:activate_skill";
		if (hasSkillTool && cached.srv) {
			const call = await mcpPost(cached.srv, {
				jsonrpc: "2.0",
				id: 2,
				method: "tools/call",
				params: { name: "activate_skill", arguments: { name: "merge" } },
			});
			text += "|" + (call.result?.isError ? "ERR:" : "OK:") + (call.result?.content?.[0]?.text ?? "");
		}
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } } } });
		send({ jsonrpc: "2.0", id: req.id, result: { stopReason: "end_turn" } });
	} else if (req.id !== undefined) {
		send({ jsonrpc: "2.0", id: req.id, result: {} });
	}
}
`,
	);
	const shQuote = (value: string): string => `'${value.replace(/'/g, "'\\''")}'`;
	const agy = path.join(dir, "agy");
	fs.writeFileSync(
		agy,
		`#!/bin/sh
if [ "$1" = "acp" ]; then
  exec ${shQuote(process.execPath)} ${shQuote(fakeAcpJs)}
fi
exit 1
`,
		{ mode: 0o755 },
	);

	const prevCwd = process.cwd();
	const restoreEnv = isolateBridgeEnv(
		{
			PI_CODING_AGENT_DIR: agentDir,
			HOME: home,
			USERPROFILE: home,
			AGY_BIN: agy,
			AGY_ENGINE: "acp",
			AGY_ASK_TOOL: "off",
			AGY_AGENTS_ROOT: path.join(home, ".gemini", "config", "agents"),
			FAKE_ACP_LOG: rpcLog,
		},
		["FAKE_ACP_HIDE_ONCE_PATH", "FAKE_ACP_HIDE_ONCE_MARKER"],
	);
	process.chdir(workspace);

	const handlers: Record<string, Handler[]> = {};
	let registeredProvider: { models: Array<Record<string, unknown>>; streamSimple: (...a: unknown[]) => AsyncIterable<unknown> } | undefined;
	const pi = nooped({
		getAllTools: () => [],
		getActiveTools: () => [],
		getCommands: () => [],
		registerProvider: (_id: string, def: typeof registeredProvider) => {
			registeredProvider = def;
		},
		on: (name: string, handler: Handler) => {
			(handlers[name] ??= []).push(handler);
		},
	}) as unknown as ExtensionAPI;
	const ctx = nooped({
		hasUI: false,
		mode: "print",
		cwd: workspace,
		isProjectTrusted: () => false,
		sessionManager: { getEntries: () => [], getSessionId: () => "acp-skills-sid" },
	});
	const emit = async (name: string, event: unknown) => {
		for (const h of handlers[name] ?? []) await h(event, ctx);
	};
	const runTurn = async (text: string, skills: PiSkillLike[], prevMessages: unknown[] = []): Promise<string> => {
		await emit("before_agent_start", { systemPromptOptions: { skills } });
		await emit("agent_start", {});
		const messages = [...prevMessages, { role: "user", content: text, timestamp: Date.now() }];
		const model = registeredProvider!.models[0];
		const stream = registeredProvider!.streamSimple(model, { messages }, { sessionId: "acp-skills-sid" });
		let reply = "";
		for await (const ev of stream as AsyncIterable<{ type?: string; delta?: string }>) {
			if (ev.type === "text_delta" && typeof ev.delta === "string") reply += ev.delta;
		}
		await emit("agent_end", {});
		return reply;
	};

	try {
		await factory(pi);
		await emit("session_start", { reason: "startup" });
		assert.ok(registeredProvider, "provider must be registered");

		// Turn 1: no eligible skills -> ACP caches catalog without activate_skill.
		const r1 = await runTurn("turn 1", []);
		assert.equal(r1, "missing:activate_skill");

		// Turn 2: before_agent_start exposes merge -> held ACP session reloads and discovers activate_skill.
		const loadedMerge: PiSkillLike[] = [
			{ name: "merge", description: "Merge branch locally", filePath: mergePath, baseDir: path.dirname(mergePath), disableModelInvocation: false },
		];
		const r2 = await runTurn("turn 2", loadedMerge, [
			{ role: "user", content: "turn 1", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: r1 }], timestamp: 2 },
		]);
		assert.ok(r2.startsWith("has:activate_skill|OK:"), `expected activate_skill discovery after empty->nonempty transition, got: ${r2}`);
		assert.ok(r2.includes("# merge"));

		// Turn 3: same eligible skill -> held ACP session is reused (no second session/load).
		const r3 = await runTurn("turn 3", loadedMerge, [
			{ role: "user", content: "turn 1", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: r1 }], timestamp: 2 },
			{ role: "user", content: "turn 2", timestamp: 3 },
			{ role: "assistant", content: [{ type: "text", text: r2 }], timestamp: 4 },
		]);
		assert.ok(r3.startsWith("has:activate_skill|OK:"));

		// Verify exact ACP session RPC sequence: 1 session/new on PID A, 1 session/load on a
		// fresh connection PID B (avoiding issue #21), and Turn 3 reused on PID B.
		const rpcEvents = fs
			.readFileSync(rpcLog, "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { method: string; pid: number });
		const newEvents = rpcEvents.filter((e) => e.method === "session/new");
		const loadEvents = rpcEvents.filter((e) => e.method === "session/load");
		const promptEvents = rpcEvents.filter((e) => e.method === "session/prompt");
		assert.equal(newEvents.length, 1);
		assert.equal(loadEvents.length, 1);
		assert.equal(promptEvents.length, 3);
		assert.notEqual(loadEvents[0]!.pid, newEvents[0]!.pid, "catalog refresh must spawn a fresh ACP connection");
		assert.equal(promptEvents[1]!.pid, loadEvents[0]!.pid);
		assert.equal(promptEvents[2]!.pid, loadEvents[0]!.pid, "steady-state turn must reuse the refreshed connection");

		// Turn 4: revoking merge on disk after load drops activate_skill via a fresh connection AND keeps per-call checks closed.
		fs.writeFileSync(
			mergePath,
			"---\nname: merge\ndescription: Merge branch locally\ndisable-model-invocation: true\n---\n\n# merge\n\nbody\n",
		);
		const r4 = await runTurn("turn 4", loadedMerge, [
			{ role: "user", content: "turn 1", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: r1 }], timestamp: 2 },
			{ role: "user", content: "turn 2", timestamp: 3 },
			{ role: "assistant", content: [{ type: "text", text: r2 }], timestamp: 4 },
			{ role: "user", content: "turn 3", timestamp: 5 },
			{ role: "assistant", content: [{ type: "text", text: r3 }], timestamp: 6 },
		]);
		assert.equal(r4, "missing:activate_skill");

		// Turn 5 + 6: restore merge, then simulate merge being temporarily unreadable during
		// Turn 5's tools/list (even though it was readable at pre-setup desired() time).
		// Turn 5 serves empty; Turn 6 must still detect the served-vs-desired mismatch and refresh.
		fs.writeFileSync(mergePath, SKILL_MD("merge", "Merge branch locally"));
		const hideMarker = path.join(dir, "hide-once");
		fs.writeFileSync(hideMarker, "1");
		process.env.FAKE_ACP_HIDE_ONCE_PATH = mergePath;
		process.env.FAKE_ACP_HIDE_ONCE_MARKER = hideMarker;
		const r5 = await runTurn("turn 5", loadedMerge, [
			{ role: "user", content: "turn 1", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: r1 }], timestamp: 2 },
			{ role: "user", content: "turn 2", timestamp: 3 },
			{ role: "assistant", content: [{ type: "text", text: r2 }], timestamp: 4 },
			{ role: "user", content: "turn 3", timestamp: 5 },
			{ role: "assistant", content: [{ type: "text", text: r3 }], timestamp: 6 },
			{ role: "user", content: "turn 4", timestamp: 7 },
			{ role: "assistant", content: [{ type: "text", text: r4 }], timestamp: 8 },
		]);
		assert.equal(r5, "missing:activate_skill");
		const r6 = await runTurn("turn 6", loadedMerge, [
			{ role: "user", content: "turn 1", timestamp: 1 },
			{ role: "assistant", content: [{ type: "text", text: r1 }], timestamp: 2 },
			{ role: "user", content: "turn 2", timestamp: 3 },
			{ role: "assistant", content: [{ type: "text", text: r2 }], timestamp: 4 },
			{ role: "user", content: "turn 3", timestamp: 5 },
			{ role: "assistant", content: [{ type: "text", text: r3 }], timestamp: 6 },
			{ role: "user", content: "turn 4", timestamp: 7 },
			{ role: "assistant", content: [{ type: "text", text: r4 }], timestamp: 8 },
			{ role: "user", content: "turn 5", timestamp: 9 },
			{ role: "assistant", content: [{ type: "text", text: r5 }], timestamp: 10 },
		]);
		assert.ok(r6.startsWith("has:activate_skill|OK:"), `expected recovery refresh after transient tools/list miss, got: ${r6}`);
		assert.ok(r6.includes("# merge"));
	} finally {
		await emit("session_shutdown", { reason: "quit" });
		process.chdir(prevCwd);
		restoreEnv();
	}
});

test("AcpDriver: per-attempt catalog tracking handles session/new retry timeout and config-failure reload", async () => {
	const dir = tmp();
	const workspace = path.join(dir, "work");
	fs.mkdirSync(workspace, { recursive: true });
	const logPath = path.join(dir, "rpc.log");
	const statePath = path.join(dir, "state.json");
	const fakeAcpJs = path.join(dir, "fake-acp-retry.mjs");
	fs.writeFileSync(
		fakeAcpJs,
		`import fs from "node:fs";
import readline from "node:readline";
const mode = process.env.FAKE_ACP_RETRY_MODE;
const logPath = process.env.FAKE_ACP_RETRY_LOG;
const statePath = process.env.FAKE_ACP_RETRY_STATE;
const readState = () => (fs.existsSync(statePath) ? JSON.parse(fs.readFileSync(statePath, "utf8")) : { spawns: 0, newAttempts: 0, configCalls: 0, loads: 0 });
const writeState = (s) => fs.writeFileSync(statePath, JSON.stringify(s));
const st = readState();
st.spawns += 1;
const spawnId = st.spawns;
writeState(st);
const log = (event) => fs.appendFileSync(logPath, JSON.stringify({ spawnId, ...event }) + "\\n");
const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
	if (!line.trim()) return;
	const msg = JSON.parse(line);
	if (!msg.method) return;
	log({ method: msg.method });
	if (msg.method === "initialize") {
		send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true } } });
		return;
	}
	if (msg.method === "session/new") {
		const cur = readState();
		cur.newAttempts += 1;
		writeState(cur);
		if (mode === "new-timeout-retry" && cur.newAttempts === 1) {
			// Signal attempt 1 served catalog, then hang past sessionOpTimeoutMs so attempt 2 retries.
			fs.writeFileSync(statePath + ".attempt1-served", "1");
			return;
		}
		if (mode === "new-timeout-delayed-fetch" && cur.newAttempts === 1) {
			// Hang attempt 1 without fetching yet; its delayed fetch arrives during attempt 2.
			return;
		}
		if (mode === "new-timeout-delayed-fetch" && cur.newAttempts === 2) {
			// Attempt 1's late fetch arrives AFTER attempt 2 started, before attempt 2 resolves.
			fs.writeFileSync(statePath + ".delayed-served", "1");
		}
		if (mode === "load-timeout-delayed-fetch" && cur.newAttempts === 1) {
			// Timed-out session/load's late fetch arrives AFTER fallback session/new started.
			fs.writeFileSync(statePath + ".delayed-served", "1");
		}
		send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-" + cur.newAttempts } });
		return;
	}
	if (msg.method === "session/load") {
		const cur = readState();
		cur.loads += 1;
		writeState(cur);
		if (mode === "load-timeout-delayed-fetch" && cur.loads === 1) {
			// Hang initial load past sessionOpTimeoutMs so driver falls back to session/new.
			return;
		}
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
		return;
	}
	if (msg.method === "session/set_config_option") {
		const cur = readState();
		cur.configCalls += 1;
		writeState(cur);
		// Fail first config option on turn 2 (reused session) to trigger #sessionStep reload.
		if (mode === "config-reload-lazy-prompt" && cur.configCalls === 3) {
			send({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: "session dropped" } });
			return;
		}
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
		return;
	}
	if (msg.method === "session/prompt") {
		const sid = msg.params.sessionId;
		if (mode === "config-reload-lazy-prompt") {
			fs.writeFileSync(statePath + ".prompt-served-" + readState().loads, "1");
		}
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok:" + sid } } } });
		send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
		return;
	}
	send({ jsonrpc: "2.0", id: msg.id, result: {} });
});
`,
	);
	// Case 1: session/new attempt 1 receives tools/list then times out; attempt 2
	// creates sess-2 WITHOUT receiving tools/list. Turn 2 must NOT credit attempt 1's
	// catalog to sess-2 — it must recycle and load sess-2 to refresh the catalog.
	{
		let servedSeq = 0;
		let servedKey: string | undefined;
		const pollMarker = () => {
			const marker = statePath + ".attempt1-served";
			if (fs.existsSync(marker)) {
				fs.unlinkSync(marker);
				servedSeq += 1;
				servedKey = '["merge"]';
			}
		};
		const restore = isolateBridgeEnv(
			{
				HOME: dir,
				USERPROFILE: dir,
				FAKE_ACP_RETRY_MODE: "new-timeout-retry",
				FAKE_ACP_RETRY_LOG: logPath,
				FAKE_ACP_RETRY_STATE: statePath,
			},
		);
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			sessionOpTimeoutMs: 250,
			sessionRetryOnTimeout: true,
			mcpCatalog: {
				desired: () => '["merge"]',
				beginSetup: () => {
					pollMarker();
					const start = servedSeq;
					return () => {
						pollMarker();
						return servedSeq > start ? servedKey : undefined;
					};
				},
			},
		});
		try {
			const h1 = await driver.run({ prompt: "t1", model: "m", mode: "default", cwd: workspace, skipPermissions: true });
			const o1 = await h1.outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-2");

			const h2 = await driver.run({
				conversationId: "sess-2",
				prompt: "t2",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o2 = await h2.outcome;
			assert.equal(o2.status, "OK", o2.error);

			const events = fs.readFileSync(logPath, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { spawnId: number; method: string });
			assert.ok(events.some((e) => e.spawnId === 2 && e.method === "session/load"), "attempt 2 must not inherit attempt 1's served catalog");
		} finally {
			await driver.close("shutdown");
			restore();
		}
	}

	// Case 1b: session/new attempt 1 times out, then its delayed tools/list fetch arrives
	// AFTER attempt 2 starts (before attempt 2 resolves). Attempt 2 must still leave the
	// catalog unknown so turn 2 refreshes onto a clean connection.
	{
		const logPath1b = path.join(dir, "rpc1b.log");
		const statePath1b = path.join(dir, "state1b.json");
		let servedSeq = 0;
		let servedKey: string | undefined;
		const pollMarker = () => {
			const marker = statePath1b + ".delayed-served";
			if (fs.existsSync(marker)) {
				fs.unlinkSync(marker);
				servedSeq += 1;
				servedKey = '["merge"]';
			}
		};
		const restore = isolateBridgeEnv({
			HOME: dir,
			USERPROFILE: dir,
			FAKE_ACP_RETRY_MODE: "new-timeout-delayed-fetch",
			FAKE_ACP_RETRY_LOG: logPath1b,
			FAKE_ACP_RETRY_STATE: statePath1b,
		});
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			sessionOpTimeoutMs: 250,
			sessionRetryOnTimeout: true,
			mcpCatalog: {
				desired: () => '["merge"]',
				beginSetup: () => {
					pollMarker();
					const start = servedSeq;
					return () => {
						pollMarker();
						return servedSeq > start ? servedKey : undefined;
					};
				},
			},
		});
		try {
			const h1 = await driver.run({ prompt: "t1", model: "m", mode: "default", cwd: workspace, skipPermissions: true });
			const o1 = await h1.outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-2");

			const h2 = await driver.run({
				conversationId: "sess-2",
				prompt: "t2",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o2 = await h2.outcome;
			assert.equal(o2.status, "OK", o2.error);

			const events = fs.readFileSync(logPath1b, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { spawnId: number; method: string });
			assert.ok(events.some((e) => e.spawnId === 2 && e.method === "session/load"), "delayed fetch from timed-out attempt 1 must not credit attempt 2");
		} finally {
			await driver.close("shutdown");
			restore();
		}
	}

	// Case 1c: session/load times out, then its delayed tools/list fetch arrives AFTER
	// fallback session/new starts. The fallback session must leave its catalog unknown
	// so turn 2 refreshes onto a clean connection.
	{
		const logPath1c = path.join(dir, "rpc1c.log");
		const statePath1c = path.join(dir, "state1c.json");
		let servedSeq = 0;
		let servedKey: string | undefined;
		const pollMarker = () => {
			const marker = statePath1c + ".delayed-served";
			if (fs.existsSync(marker)) {
				fs.unlinkSync(marker);
				servedSeq += 1;
				servedKey = '["merge"]';
			}
		};
		const restore = isolateBridgeEnv({
			HOME: dir,
			USERPROFILE: dir,
			FAKE_ACP_RETRY_MODE: "load-timeout-delayed-fetch",
			FAKE_ACP_RETRY_LOG: logPath1c,
			FAKE_ACP_RETRY_STATE: statePath1c,
		});
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			sessionOpTimeoutMs: 250,
			mcpCatalog: {
				desired: () => '["merge"]',
				beginSetup: () => {
					pollMarker();
					const start = servedSeq;
					return () => {
						pollMarker();
						return servedSeq > start ? servedKey : undefined;
					};
				},
			},
		});
		try {
			const h1 = await driver.run({
				conversationId: "stale-conv",
				prompt: "t1",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o1 = await h1.outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-1");

			const h2 = await driver.run({
				conversationId: "sess-1",
				prompt: "t2",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o2 = await h2.outcome;
			assert.equal(o2.status, "OK", o2.error);

			const events = fs.readFileSync(logPath1c, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { spawnId: number; method: string });
			assert.ok(events.some((e) => e.spawnId === 2 && e.method === "session/load"), "delayed fetch from timed-out session/load must not credit fallback session/new");
		} finally {
			await driver.close("shutdown");
			restore();
		}
	}

	// Case 2: reused session fails set_config_option -> #sessionStep reloads it,
	// and tools/list is served lazily during session/prompt (not during session/load).
	// Turn 3 must see that served catalog and reuse the session without respawning.
	{
		const logPath2 = path.join(dir, "rpc2.log");
		const statePath2 = path.join(dir, "state2.json");
		let servedSeq = 1;
		let servedKey: string | undefined = '["merge"]';
		const pollPromptServed = () => {
			for (const n of [0, 1, 2]) {
				const marker = statePath2 + ".prompt-served-" + n;
				if (fs.existsSync(marker)) {
					fs.unlinkSync(marker);
					servedSeq += 1;
					servedKey = '["merge"]';
				}
			}
		};
		const restore = isolateBridgeEnv(
			{
				HOME: dir,
				USERPROFILE: dir,
				FAKE_ACP_RETRY_MODE: "config-reload-lazy-prompt",
				FAKE_ACP_RETRY_LOG: logPath2,
				FAKE_ACP_RETRY_STATE: statePath2,
			},
		);
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			mcpCatalog: {
				desired: () => '["merge"]',
				beginSetup: () => {
					pollPromptServed();
					const start = servedSeq;
					return () => {
						pollPromptServed();
						return servedSeq > start ? servedKey : undefined;
					};
				},
			},
		});
		try {
			// Turn 1: creates sess-1 and serves catalog lazily during prompt.
			const h1 = await driver.run({ prompt: "t1", model: "m", mode: "default", cwd: workspace, skipPermissions: true });
			const o1 = await h1.outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-1");

			// Turn 2: reuses sess-1 -> set_config_option fails -> #sessionStep reloads -> prompt serves catalog lazily.
			const h2 = await driver.run({
				conversationId: "sess-1",
				prompt: "t2",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o2 = await h2.outcome;
			assert.equal(o2.status, "OK", o2.error);

			// Turn 3: must reuse sess-1 on the same spawn (no unnecessary respawn/reload).
			const h3 = await driver.run({
				conversationId: "sess-1",
				prompt: "t3",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
			});
			const o3 = await h3.outcome;
			assert.equal(o3.status, "OK", o3.error);

			const events = fs.readFileSync(logPath2, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { spawnId: number; method: string });
			const spawns = new Set(events.map((e) => e.spawnId));
			assert.equal(spawns.size, 1, "lazy tools/list during prompt after config-failure reload must not cause respawn on next turn");
			assert.equal(events.filter((e) => e.method === "session/load").length, 1);
		} finally {
			await driver.close("shutdown");
			restore();
		}
	}
});

test("ACP catalog tracking isolates processes, invalidates pre-taint sessions, tracks reused-prompt fetches, and counts recycles", { timeout: 30000 }, async () => {
	const dir = tmp();
	const workspace = path.join(dir, "workspace");
	fs.mkdirSync(workspace, { recursive: true });

	// 1. Cross-process attribution via real MCP server + CATALOG_SCOPE_HEADER:
	//    spawn 1 times out on session/new, gets recycled/killed, and fires a late
	//    tools/list during spawn 2's prompt; spawn 2 never fetches. Turn 3 must
	//    NOT reuse spawn 2's empty catalog — it must recycle onto spawn 3.
	//    POSIX-only: relies on the child trapping SIGTERM before exit (Windows
	//    terminates unconditionally).
	if (process.platform !== "win32") {
		const logPath = path.join(dir, "cross-proc.jsonl");
		const statePath = path.join(dir, "cross-proc-state.json");
		const fakeAcpJs = path.join(dir, "fake-acp-cross-proc.mjs");
		fs.writeFileSync(
			fakeAcpJs,
			`import fs from "node:fs";
import readline from "node:readline";
const logPath = process.env.FAKE_ACP_LOG;
const statePath = process.env.FAKE_ACP_STATE;
function bumpSpawn() {
	let st = { spawns: 0 };
	try { st = JSON.parse(fs.readFileSync(statePath, "utf8")); } catch {}
	st.spawns += 1;
	fs.writeFileSync(statePath, JSON.stringify(st));
	return st.spawns;
}
const spawnId = bumpSpawn();
function log(method, extra = {}) {
	fs.appendFileSync(logPath, JSON.stringify({ spawnId, method, ...extra }) + "\\n");
}
function send(msg) { process.stdout.write(JSON.stringify(msg) + "\\n"); }
async function fetchList(srv) {
	const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
	for (const h of srv.headers ?? []) headers[h.name] = h.value;
	await fetch(srv.url, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) }).catch(() => {});
}
// Ignore SIGTERM briefly on spawn 1 so we can simulate a dying old process whose
// in-flight HTTP tools/list lands during spawn 2's first prompt.
if (spawnId === 1) {
	process.on("SIGTERM", () => {
		setTimeout(() => process.exit(0), 600);
	});
}
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
	if (!line.trim()) continue;
	const msg = JSON.parse(line);
	log(msg.method);
	if (msg.method === "initialize") {
		send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true }, agentInfo: { name: "fake", version: "1.0.0" } } });
	} else if (msg.method === "session/new") {
		const srv = (msg.params?.mcpServers ?? [])[0];
		if (spawnId === 1) {
			// Hold this connection open via a valid session, then on the second turn
			// (when catalog changes) spawn 1 will be recycled and send a late tools/list.
			if (srv) await fetchList(srv);
			send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-main", configOptions: [] } });
			// Fire a late tools/list once spawn 2 writes its prompt marker.
			const poll = setInterval(async () => {
				if (fs.existsSync(statePath + ".spawn2-prompt")) {
					clearInterval(poll);
					if (srv) await fetchList(srv);
					fs.writeFileSync(statePath + ".spawn1-late-done", "1");
				}
			}, 15);
			poll.unref();
		} else {
			send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-new-" + spawnId, configOptions: [] } });
		}
	} else if (msg.method === "session/load") {
		const sid = msg.params?.sessionId;
		// Spawn 2 intentionally skips tools/list to verify spawn 1's late fetch
		// cannot credit spawn 2. Spawn 3 fetches normally.
		if (spawnId >= 3) {
			const srv = (msg.params?.mcpServers ?? [])[0];
			if (srv) await fetchList(srv);
		}
		send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
	} else if (msg.method === "session/prompt") {
		const sid = msg.params?.sessionId;
		if (spawnId === 2) {
			fs.writeFileSync(statePath + ".spawn2-prompt", "1");
			const deadline = Date.now() + 2000;
			while (!fs.existsSync(statePath + ".spawn1-late-done") && Date.now() < deadline) {
				await new Promise((r) => setTimeout(r, 15));
			}
		}
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok:" + spawnId } } } });
		send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
	} else if (msg.id !== undefined) {
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
	}
}
`,
		);
		let desiredKey = '["A"]';
		let firstScope: string | undefined;
		let lateFirstScopeObservedDuringSpawn2 = false;
		const servedByScope = new Map<string, { seq: number; key: string }>();
		const started = await startMcpServer(
			{
				listTools: (ctx) => {
					if (ctx?.scope) {
						if (!firstScope) firstScope = ctx.scope;
						const prev = servedByScope.get(ctx.scope);
						const nextSeq = (prev?.seq ?? 0) + 1;
						servedByScope.set(ctx.scope, { seq: nextSeq, key: desiredKey });
						if (ctx.scope === firstScope && nextSeq === 2 && fs.existsSync(statePath + ".spawn2-prompt")) {
							lateFirstScopeObservedDuringSpawn2 = true;
						}
					}
					return [];
				},
				onToolCall: async () => ({ content: [{ type: "text", text: "ok" }], isError: false }),
			},
			{ addDirConfig: false },
		);
		assert.equal(started.ok, true);
		const mcp = started.handle!;
		const restore = isolateBridgeEnv({
			HOME: dir,
			USERPROFILE: dir,
			FAKE_ACP_LOG: logPath,
			FAKE_ACP_STATE: statePath,
		});
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			mcpServers: (scope) => [
				{
					name: "pi-bridge",
					type: "http",
					url: `http://127.0.0.1:${mcp.port}/mcp`,
					headers: [
						{ name: TOKEN_HEADER, value: mcp.token },
						...(scope ? [{ name: CATALOG_SCOPE_HEADER, value: scope }] : []),
					],
				},
			],
			mcpCatalog: {
				desired: () => desiredKey,
				beginSetup: (scope) => {
					if (!scope) return () => undefined;
					const startSeq = servedByScope.get(scope)?.seq ?? 0;
					return () => {
						const cur = servedByScope.get(scope);
						return cur && cur.seq > startSeq ? cur.key : undefined;
					};
				},
			},
		});
		try {
			// Turn 1 (spawn 1): establishes sess-main with catalog A.
			const o1 = await (await driver.run({ prompt: "t1", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-main");

			// Turn 2: catalog changes A -> B, forcing recycle to spawn 2.
			// Spawn 1 sends a late tools/list during spawn 2's prompt; spawn 2 does not fetch.
			desiredKey = '["B"]';
			const o2 = await (await driver.run({ conversationId: "sess-main", prompt: "t2", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o2.status, "OK", o2.error);
			assert.equal(driver.snapshot().stats.spawns, 2);
			assert.equal(driver.snapshot().stats.recycles, 1, "catalog refresh must increment recycles");
			assert.equal(driver.snapshot().acp?.kills, 1, "catalog refresh must increment kills");
			assert.ok(firstScope, "spawn 1 must have registered a scope");
			assert.equal(
				fs.existsSync(statePath + ".spawn1-late-done"),
				true,
				"spawn 1 late tools/list must complete before turn 2 finishes",
			);
			assert.equal(
				servedByScope.get(firstScope!)?.seq,
				2,
				"server must have observed spawn 1's second tools/list",
			);
			assert.equal(
				lateFirstScopeObservedDuringSpawn2,
				true,
				"spawn 1's second tools/list must have landed during spawn 2's prompt",
			);

			// Turn 3: still wants B. Because spawn 2 never fetched (only spawn 1 did),
			// turn 3 must NOT reuse spawn 2 — it must recycle onto spawn 3.
			const o3 = await (await driver.run({ conversationId: "sess-main", prompt: "t3", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o3.status, "OK", o3.error);
			assert.equal(driver.snapshot().stats.spawns, 3, "old process late tools/list must not credit replacement process");
			assert.equal(driver.snapshot().stats.recycles, 2);
		} finally {
			await driver.close("shutdown");
			await mcp.close();
			restore();
		}
	}

	// 2. Pre-taint held session reuse & reused-prompt lazy tools/list tracking.
	{
		const logPath = path.join(dir, "taint-and-reuse.jsonl");
		const statePath = path.join(dir, "taint-and-reuse-state.json");
		const fakeAcpJs = path.join(dir, "fake-acp-taint-reuse.mjs");
		fs.writeFileSync(
			fakeAcpJs,
			`import fs from "node:fs";
import readline from "node:readline";
const logPath = process.env.FAKE_ACP_LOG;
const statePath = process.env.FAKE_ACP_STATE;
function readState() {
	try { return JSON.parse(fs.readFileSync(statePath, "utf8")); } catch { return { spawns: 0, newCount: 0, prompts: 0 }; }
}
function writeState(st) { fs.writeFileSync(statePath, JSON.stringify(st)); }
const st0 = readState();
st0.spawns += 1;
writeState(st0);
const spawnId = st0.spawns;
const sessions = new Map();
function log(method) { fs.appendFileSync(logPath, JSON.stringify({ spawnId, method }) + "\\n"); }
function send(msg) { process.stdout.write(JSON.stringify(msg) + "\\n"); }
async function fetchList(srv) {
	if (!srv) return;
	const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
	for (const h of srv.headers ?? []) headers[h.name] = h.value;
	await fetch(srv.url, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) }).catch(() => {});
}
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
	if (!line.trim()) continue;
	const msg = JSON.parse(line);
	log(msg.method);
	if (msg.method === "initialize") {
		send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true }, agentInfo: { name: "fake", version: "1.0.0" } } });
	} else if (msg.method === "session/new") {
		const st = readState();
		st.newCount += 1;
		writeState(st);
		const srv = (msg.params?.mcpServers ?? [])[0];
		if (st.newCount === 1) {
			await fetchList(srv);
			sessions.set("sess-main", srv);
			send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-main", configOptions: [] } });
		} else {
			// Second session/new (e.g. ephemeral helper) times out on spawn 1!
		}
	} else if (msg.method === "session/load") {
		const srv = (msg.params?.mcpServers ?? [])[0];
		await fetchList(srv);
		sessions.set(msg.params?.sessionId, srv);
		send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
	} else if (msg.method === "session/prompt") {
		const sid = msg.params?.sessionId;
		const st = readState();
		st.prompts += 1;
		writeState(st);
		// On prompt containing "lazy-drift", fetch tools/list lazily during the reused prompt.
		const promptText = (msg.params?.prompt ?? []).map((p) => p.text ?? "").join("");
		if (promptText.includes("lazy-drift")) {
			await fetchList(sessions.get(sid));
		}
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok:" + spawnId } } } });
		send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
	} else if (msg.id !== undefined) {
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
	}
}
`,
		);
		let desiredKey = '["A"]';
		let servedKeyOverride: string | undefined;
		const servedByScope = new Map<string, { seq: number; key: string }>();
		const started = await startMcpServer(
			{
				listTools: (ctx) => {
					if (ctx?.scope) {
						const prev = servedByScope.get(ctx.scope);
						servedByScope.set(ctx.scope, { seq: (prev?.seq ?? 0) + 1, key: servedKeyOverride ?? desiredKey });
					}
					return [];
				},
				onToolCall: async () => ({ content: [{ type: "text", text: "ok" }], isError: false }),
			},
			{ addDirConfig: false },
		);
		assert.equal(started.ok, true);
		const mcp = started.handle!;
		const restore = isolateBridgeEnv({
			HOME: dir,
			USERPROFILE: dir,
			FAKE_ACP_LOG: logPath,
			FAKE_ACP_STATE: statePath,
		});
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			sessionOpTimeoutMs: 800,
			mcpServers: (scope) => [
				{
					name: "pi-bridge",
					type: "http",
					url: `http://127.0.0.1:${mcp.port}/mcp`,
					headers: [
						{ name: TOKEN_HEADER, value: mcp.token },
						...(scope ? [{ name: CATALOG_SCOPE_HEADER, value: scope }] : []),
					],
				},
			],
			mcpCatalog: {
				desired: () => desiredKey,
				beginSetup: (scope) => {
					if (!scope) return () => undefined;
					const startSeq = servedByScope.get(scope)?.seq ?? 0;
					return () => {
						const cur = servedByScope.get(scope);
						return cur && cur.seq > startSeq ? cur.key : undefined;
					};
				},
			},
		});
		try {
			// Turn 1: create sess-main on spawn 1 with catalog A.
			const o1 = await (await driver.run({ prompt: "t1", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o1.status, "OK", o1.error);
			assert.equal(o1.conversationId, "sess-main");

			// Turn 2: separate session/new times out on spawn 1, tainting spawn 1.
			const o2 = await (await driver.run({ prompt: "ephemeral", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o2.status, "ERROR");

			// Turn 3: resume pre-taint sess-main — must NOT reuse tainted spawn 1!
			const o3 = await (await driver.run({ conversationId: "sess-main", prompt: "t3", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o3.status, "OK", o3.error);
			assert.equal(driver.snapshot().stats.spawns, 2, "pre-taint session must not be reused on a tainted connection");

			// Turn 4: ordinary reused prompt with NO tools/list preserves key A (no recycle).
			const o4 = await (await driver.run({ conversationId: "sess-main", prompt: "t4-steady", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o4.status, "OK", o4.error);
			assert.equal(driver.snapshot().stats.spawns, 2, "reused prompt without tools/list must preserve cached catalog key");

			// Turn 5: reused prompt lazily fetches transient catalog B while desired is A.
			servedKeyOverride = '["B"]';
			const o5 = await (await driver.run({ conversationId: "sess-main", prompt: "t5-lazy-drift", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o5.status, "OK", o5.error);
			servedKeyOverride = undefined;

			// Turn 6: still wants A, but turn 5 lazily fetched B -> must detect drift and recycle to spawn 3!
			const o6 = await (await driver.run({ conversationId: "sess-main", prompt: "t6-after-drift", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(o6.status, "OK", o6.error);
			assert.equal(driver.snapshot().stats.spawns, 3, "lazy tools/list during reused prompt must update served catalog and force refresh");
		} finally {
			await driver.close("shutdown");
			await mcp.close();
			restore();
		}
	}

	// 3. Per-registration scope isolation on one process, between-turn & failed-turn
	//    observations, and unknown vs known-empty catalog preservation.
	{
		const fakeAcpJs = path.join(dir, "fake-acp-reg-scope.mjs");
		const triggerPath = path.join(dir, "reg-scope-trigger");
		fs.writeFileSync(
			fakeAcpJs,
			`import fs from "node:fs";
import readline from "node:readline";
const triggerPath = process.env.FAKE_ACP_TRIGGER;
const rl = readline.createInterface({ input: process.stdin });
function send(o) { process.stdout.write(JSON.stringify(o) + "\\n"); }
async function fetchList(srv) {
	const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
	for (const h of srv.headers ?? []) headers[h.name] = h.value;
	await fetch(srv.url, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) }).catch(() => {});
}
const srvBySession = new Map();
let newCount = 0;
for await (const line of rl) {
	if (!line.trim()) continue;
	const msg = JSON.parse(line);
	if (msg.method === "initialize") {
		send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "fake-acp", version: "1.0.0" } } });
	} else if (msg.method === "session/new") {
		newCount += 1;
		const sid = "sess-" + newCount;
		const srv = (msg.params?.mcpServers ?? [])[0];
		if (srv) srvBySession.set(sid, srv);
		// Only sess-1 fetches during setup; sess-2 does not fetch on its own.
		if (sid === "sess-1" && srv && !fs.existsSync(triggerPath + ".skip-fetch")) {
			await fetchList(srv);
		}
		send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: sid, configOptions: [] } });
	} else if (msg.method === "session/load") {
		const sid = msg.params?.sessionId;
		const srv = (msg.params?.mcpServers ?? [])[0];
		if (srv) srvBySession.set(sid, srv);
		if (srv && !fs.existsSync(triggerPath + ".skip-fetch")) {
			await fetchList(srv);
		}
		send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
	} else if (msg.method === "session/prompt") {
		const sid = msg.params?.sessionId;
		const prompt = msg.params?.prompt?.[0]?.text ?? "";
		if (prompt === "s2-with-s1-late-list") {
			// Late tools/list from sess-1's scope during sess-2's prompt must NOT credit sess-2.
			const s1Srv = srvBySession.get("sess-1");
			if (s1Srv) await fetchList(s1Srv);
		}
		if (prompt === "trigger-between-turns") {
			const s1Srv = srvBySession.get(sid);
			setTimeout(() => {
				if (s1Srv) void fetchList(s1Srv).then(() => fs.writeFileSync(triggerPath + ".between-done", "1"));
			}, 30);
		}
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } } } });
		send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
	} else if (msg.id !== undefined) {
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
	}
}
`,
		);
		let desiredKey = '["A"]';
		let servedOverride: string | undefined;
		const servedByScope = new Map<string, { seq: number; key: string }>();
		const scopeOrder: string[] = [];
		const started = await startMcpServer(
			{
				listTools: (ctx) => {
					if (ctx?.scope) {
						if (!scopeOrder.includes(ctx.scope)) scopeOrder.push(ctx.scope);
						const prev = servedByScope.get(ctx.scope);
						servedByScope.set(ctx.scope, { seq: (prev?.seq ?? 0) + 1, key: servedOverride ?? desiredKey });
					}
					return [];
				},
				onToolCall: async () => ({ content: [{ type: "text", text: "ok" }], isError: false }),
			},
			{ addDirConfig: false },
		);
		assert.equal(started.ok, true);
		const mcp = started.handle!;
		const restore = isolateBridgeEnv({ HOME: dir, USERPROFILE: dir, FAKE_ACP_TRIGGER: triggerPath });
		let noMcpMode = false;
		const driver = new AcpDriver({
			bin: process.execPath,
			binArgs: [fakeAcpJs],
			mcpServers: (scope) =>
				noMcpMode
					? []
					: [
							{
								name: "pi-bridge",
								type: "http",
								url: `http://127.0.0.1:${mcp.port}/mcp`,
								headers: [
									{ name: TOKEN_HEADER, value: mcp.token },
									...(scope ? [{ name: CATALOG_SCOPE_HEADER, value: scope }] : []),
								],
							},
						],
			mcpCatalog: {
				desired: () => desiredKey,
				beginSetup: (scope) => {
					if (noMcpMode) return () => "[]";
					if (!scope) return () => undefined;
					const startSeq = servedByScope.get(scope)?.seq ?? 0;
					return () => {
						const cur = servedByScope.get(scope);
						return cur && cur.seq > startSeq ? cur.key : undefined;
					};
				},
			},
		});
		try {
			// A) Same-process multi-session isolation: sess-1 fetches A, sess-2 never fetches,
			//    sess-1 sends late tools/list during sess-2's prompt -> sess-2 must still recycle.
			const a1 = await (await driver.run({ prompt: "s1", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(a1.status, "OK", a1.error);
			assert.equal(a1.conversationId, "sess-1");
			const s1Scope = scopeOrder[0];
			assert.ok(s1Scope);

			const a2 = await (await driver.run({ prompt: "s2-with-s1-late-list", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(a2.status, "OK", a2.error);
			assert.equal(a2.conversationId, "sess-2");
			assert.equal(servedByScope.get(s1Scope)?.seq, 2, "sess-1 late list must have hit server during sess-2 prompt");
			assert.equal(driver.snapshot().stats.spawns, 1);

			const a3 = await (await driver.run({ conversationId: "sess-2", prompt: "s2-resume", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(a3.status, "OK", a3.error);
			assert.equal(driver.snapshot().stats.spawns, 2, "sess-1 late list must not credit sess-2 on the same process");

			// B) Between-turn tools/list drift (after agent_end): sess-2 served A, then between turns
			//    fetches [] -> next turn wanting A must recycle!
			servedOverride = "[]";
			const b1 = await (await driver.run({ conversationId: "sess-2", prompt: "trigger-between-turns", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(b1.status, "OK", b1.error);
			const deadline = Date.now() + 2000;
			while (!fs.existsSync(triggerPath + ".between-done") && Date.now() < deadline) {
				await new Promise((r) => setTimeout(r, 15));
			}
			assert.equal(fs.existsSync(triggerPath + ".between-done"), true, "between-turns fetch must complete");
			servedOverride = undefined;
			const b2 = await (await driver.run({ conversationId: "sess-2", prompt: "after-between", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(b2.status, "OK", b2.error);
			assert.equal(driver.snapshot().stats.spawns, 3, "between-turns tools/list drift must invalidate reuse");

			// C) Failed reused turn (onBeforePrompt throws after a tools/list updates served catalog to B):
			//    next turn wanting A must still observe B and recycle.
			const latestScope = scopeOrder[scopeOrder.length - 1]!;
			const c1 = await (await driver.run({
				conversationId: "sess-2",
				prompt: "fail-before-prompt",
				model: "m",
				mode: "default",
				cwd: workspace,
				skipPermissions: true,
				onBeforePrompt: async () => {
					const prev = servedByScope.get(latestScope);
					servedByScope.set(latestScope, { seq: (prev?.seq ?? 0) + 1, key: '["B"]' });
					throw new Error("boom before prompt");
				},
			})).outcome;
			assert.equal(c1.status, "ERROR");
			assert.equal(driver.snapshot().stats.spawns, 3);
			const c2 = await (await driver.run({ conversationId: "sess-2", prompt: "after-failed-reuse", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(c2.status, "OK", c2.error);
			assert.equal(driver.snapshot().stats.spawns, 4, "tools/list before onBeforePrompt failure must invalidate reuse");

			// D) MCP registered with desiredKey === "[]" and NO tools/list observed stays unknown -> recycles!
			desiredKey = "[]";
			fs.writeFileSync(triggerPath + ".skip-fetch", "1");
			const d1 = await (await driver.run({ conversationId: "sess-2", prompt: "empty-unfetched", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(d1.status, "OK", d1.error);
			const spawnsAfterD1 = driver.snapshot().stats.spawns;
			const d2 = await (await driver.run({ conversationId: "sess-2", prompt: "empty-retry", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(d2.status, "OK", d2.error);
			assert.equal(
				driver.snapshot().stats.spawns,
				spawnsAfterD1 + 1,
				"unknown catalog with registered MCP must not be coerced to known-empty []",
			);

			// E) True no-MCP mode (beginSetup returns () => "[]") reuses cleanly with zero recycles.
			noMcpMode = true;
			const e1 = await (await driver.run({ prompt: "no-mcp-1", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(e1.status, "OK", e1.error);
			const spawnsAfterE1 = driver.snapshot().stats.spawns;
			const e2 = await (await driver.run({ conversationId: e1.conversationId!, prompt: "no-mcp-2", model: "m", mode: "default", cwd: workspace, skipPermissions: true })).outcome;
			assert.equal(e2.status, "OK", e2.error);
			assert.equal(driver.snapshot().stats.spawns, spawnsAfterE1, "known-empty no-MCP session must reuse with zero recycles");
		} finally {
			await driver.close("shutdown");
			await mcp.close();
			restore();
		}
	}
});

test("extension wiring: bridgeTools none with active approval gate tracks registered MCP catalog by scope", { timeout: 30000, skip: process.platform === "win32" }, async () => {
	const dir = tmp();
	const agentDir = path.join(dir, "agent");
	const home = path.join(dir, "home");
	const workspace = path.join(dir, "workspace");
	const skillsDir = path.join(dir, "skills");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.mkdirSync(home, { recursive: true });
	fs.mkdirSync(workspace, { recursive: true });
	fs.mkdirSync(skillsDir, { recursive: true });
	const cfgPath = path.join(agentDir, "antigravity-bridge", "config.json");
	fs.writeFileSync(
		cfgPath,
		JSON.stringify({ engine: "acp", bridgeTools: "none", approvals: { gateMode: "dedicated", mode: "allow" } }),
	);
	const mergePath = path.join(skillsDir, "merge", "SKILL.md");
	fs.mkdirSync(path.dirname(mergePath), { recursive: true });
	fs.writeFileSync(mergePath, SKILL_MD("merge", "Merge branch"));

	const rpcLog = path.join(dir, "gate-none-rpc.jsonl");
	const statePath = path.join(dir, "gate-none-state.json");
	const fakeAcpJs = path.join(dir, "fake-acp-gate-none.mjs");
	fs.writeFileSync(
		fakeAcpJs,
		`import fs from "node:fs";
import readline from "node:readline";
const logPath = process.env.FAKE_ACP_LOG;
const statePath = process.env.FAKE_ACP_STATE;
function bumpSpawn() {
	let st = { spawns: 0 };
	try { st = JSON.parse(fs.readFileSync(statePath, "utf8")); } catch {}
	st.spawns += 1;
	fs.writeFileSync(statePath, JSON.stringify(st));
	return st.spawns;
}
const spawnId = bumpSpawn();
function log(entry) { fs.appendFileSync(logPath, JSON.stringify({ spawnId, ...entry }) + "\\n"); }
function send(msg) { process.stdout.write(JSON.stringify(msg) + "\\n"); }
async function fetchTools(srv) {
	const headers = { "content-type": "application/json", accept: "application/json, text/event-stream" };
	for (const h of srv.headers ?? []) headers[h.name] = h.value;
	const res = await fetch(srv.url, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }) });
	const raw = await res.text();
	const line = raw.split("\\n").find((l) => l.startsWith("data:"))?.slice(5).trim() ?? raw.trim();
	const parsed = JSON.parse(line);
	return (parsed.result?.tools ?? []).map((t) => t.name);
}
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let lastTools = [];
for await (const line of rl) {
	if (!line.trim()) continue;
	const msg = JSON.parse(line);
	if (msg.method === "initialize") {
		send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: true }, agentInfo: { name: "fake", version: "1.0.0" } } });
	} else if (msg.method === "session/new") {
		const srvs = msg.params?.mcpServers ?? [];
		// Spawn 1 intentionally skips tools/list to verify registered MCP stays unknown even with bridgeTools=none.
		log({ method: "session/new", mcpCount: srvs.length });
		send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess-gate-none", configOptions: [] } });
	} else if (msg.method === "session/load") {
		const srvs = msg.params?.mcpServers ?? [];
		if (srvs[0]) lastTools = await fetchTools(srvs[0]);
		log({ method: "session/load", mcpCount: srvs.length, tools: lastTools });
		send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
	} else if (msg.method === "session/prompt") {
		const sid = msg.params?.sessionId;
		log({ method: "session/prompt", sid });
		send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "tools:" + lastTools.join(",") } } } });
		send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
	} else if (msg.id !== undefined) {
		send({ jsonrpc: "2.0", id: msg.id, result: {} });
	}
}
`,
	);
	const shQuote = (value: string): string => `'${value.replace(/'/g, "'\\''")}'`;
	const agy = path.join(dir, "agy");
	fs.writeFileSync(
		agy,
		`#!/bin/sh
if [ "$1" = "acp" ]; then
  exec ${shQuote(process.execPath)} ${shQuote(fakeAcpJs)}
fi
exit 1
`,
		{ mode: 0o755 },
	);

	const prevCwd = process.cwd();
	const restoreEnv = isolateBridgeEnv({
		PI_CODING_AGENT_DIR: agentDir,
		HOME: home,
		USERPROFILE: home,
		AGY_BIN: agy,
		AGY_ENGINE: "acp",
		AGY_ASK_TOOL: "off",
		AGY_AGENTS_ROOT: path.join(home, ".gemini", "config", "agents"),
		FAKE_ACP_LOG: rpcLog,
		FAKE_ACP_STATE: statePath,
	});
	process.chdir(workspace);

	const handlers: Record<string, Handler[]> = {};
	let registeredProvider: { models: Array<Record<string, unknown>>; streamSimple: (...a: unknown[]) => AsyncIterable<unknown> } | undefined;
	const pi = nooped({
		getAllTools: () => [],
		getActiveTools: () => [],
		getCommands: () => [],
		registerProvider: (_id: string, def: typeof registeredProvider) => {
			registeredProvider = def;
		},
		on: (name: string, handler: Handler) => {
			(handlers[name] ??= []).push(handler);
		},
	}) as unknown as ExtensionAPI;
	const ctx = nooped({
		hasUI: false,
		mode: "print",
		cwd: workspace,
		isProjectTrusted: () => false,
		sessionManager: { getSessionId: () => "sess-gate-none", getEntries: () => [] },
	});
	const emit = async (name: string, event: unknown) => {
		for (const h of handlers[name] ?? []) await h(event, ctx);
	};
	const runTurn = async (prompt: string) => {
		const model = registeredProvider!.models[0]!;
		const stream = registeredProvider!.streamSimple(
			model,
			{ messages: [{ role: "user", content: prompt, timestamp: Date.now() }] },
			{ sessionId: "sess-gate-none" },
		);
		let text = "";
		for await (const ev of stream as AsyncIterable<{ type?: string; delta?: string; error?: { errorMessage?: string } }>) {
			if (ev.type === "text_delta" && ev.delta) text += ev.delta;
			if (ev.type === "error") throw new Error(ev.error?.errorMessage ?? "turn error");
		}
		return text;
	};

	try {
		await factory(pi);
		await emit("session_start", { reason: "startup" });
		await emit("before_agent_start", {
			systemPromptOptions: {
				skills: [{ name: "merge", description: "Merge branch", filePath: mergePath, baseDir: path.dirname(mergePath), disableModelInvocation: false }],
			},
		});
		await emit("agent_start", {});

		// Turn 1: gate active + bridgeTools=none registers 1 MCP server, does NOT fetch tools/list.
		await runTurn("turn 1");
		// Turn 2: registered MCP had no observed tools/list -> must NOT assume "[]" -> must recycle to spawn 2 and fetch.
		await runTurn("turn 2");
		// Turn 3: spawn 2 observed tools/list ("[]") matching bridgeTools=none -> must reuse spawn 2 with zero recycle.
		await runTurn("turn 3");
		// Turn 4: flip bridgeTools to "all" -> desired catalog now includes merge -> must recycle to spawn 3 and expose activate_skill.
		fs.writeFileSync(
			cfgPath,
			JSON.stringify({ engine: "acp", bridgeTools: "all", approvals: { gateMode: "dedicated", mode: "allow" } }),
		);
		const t4 = await runTurn("turn 4");

		const events = fs
			.readFileSync(rpcLog, "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { spawnId: number; method: string; mcpCount?: number; tools?: string[] });
		const newEv = events.find((e) => e.method === "session/new");
		assert.equal(newEv?.mcpCount, 1, "gate-on + bridgeTools=none must register pi-bridge MCP server");
		const prompts = events.filter((e) => e.method === "session/prompt");
		assert.deepEqual(
			prompts.map((p) => p.spawnId),
			[1, 2, 2, 3],
			"turn 2 must recycle (unknown catalog), turn 3 must reuse (observed []), turn 4 must recycle (bridgeTools flipped to all)",
		);
		assert.ok(t4.includes("activate_skill"), `expected activate_skill after flipping bridgeTools=all, got ${t4}`);
	} finally {
		await emit("session_shutdown", {});
		process.chdir(prevCwd);
		restoreEnv();
	}
});
