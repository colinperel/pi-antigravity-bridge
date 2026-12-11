// Issue #32 wiring pin: the factory's session_before_compact handler must
// fold agy-native-event entries into preparation.fileOps so a REAL
// session.compact() renders them in the summary's file lists. Deleting the
// handler, or the preparation.fileOps argument, fails this test. Only the
// span being summarized counts: entries before the previous compaction
// belong to earlier summaries.

import { test } from "vitest";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createFauxCore, fauxAssistantMessage, type Message } from "@earendil-works/pi-ai";
import {
	createAgentSession,
	DefaultResourceLoader,
	type ExtensionAPI,
	SessionManager,
	SettingsManager,
} from "@earendil-works/pi-coding-agent";
import factory from "../extensions/index.js";

const SCRATCH_ENV_KEYS = ["PI_CODING_AGENT_DIR", "HOME", "USERPROFILE", "AGY_AGENTS_ROOT", "AGY_BIN", "AGY_ENGINE"] as const;

type Extension = (pi: ExtensionAPI) => void;

type Seed = { customType: string; data: unknown };

const userMessage = (text: string): Message => ({ role: "user", content: [{ type: "text", text }], timestamp: Date.now() });

async function compactSeeded(seed: (sm: SessionManager) => void): Promise<string> {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-compact-e2e-"));
	const agentDir = path.join(dir, "agent");
	const home = path.join(dir, "home");
	fs.mkdirSync(path.join(agentDir, "antigravity-bridge"), { recursive: true });
	fs.mkdirSync(home);
	fs.writeFileSync(path.join(agentDir, "antigravity-bridge", "config.json"), JSON.stringify({ engine: "acp" }));
	const agy = path.join(dir, "agy");
	fs.writeFileSync(agy, "#!/bin/sh\nexit 1\n", { mode: 0o755 });
	const prevEnvs = SCRATCH_ENV_KEYS.map((k) => [k, process.env[k]] as const);
	delete process.env.AGY_ENGINE;
	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.HOME = home;
	process.env.USERPROFILE = home;
	process.env.AGY_AGENTS_ROOT = path.join(dir, "agents");
	process.env.AGY_BIN = agy;
	const prevCwd = process.cwd();
	process.chdir(dir);

	const faux = createFauxCore({ provider: "faux", api: "faux-api", models: [{ id: "m" }] });
	faux.setResponses([() => fauxAssistantMessage("seeded summary body")]);
	const fauxExtension: Extension = (pi) => {
		pi.registerProvider("faux", {
			name: "faux",
			baseUrl: "faux://",
			apiKey: "k",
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
	};

	try {
		const resourceLoader = new DefaultResourceLoader({
			cwd: dir,
			agentDir,
			extensionFactories: [factory, fauxExtension],
			noExtensions: true,
		});
		await resourceLoader.reload();
		const { session } = await createAgentSession({
			cwd: dir,
			agentDir,
			resourceLoader,
			sessionManager: SessionManager.inMemory(),
			// Tiny keep-recent budget so the seeded one-message session has
			// something to summarize (pi refuses to compact below it).
			settingsManager: SettingsManager.inMemory({ compaction: { keepRecentTokens: 1, reserveTokens: 1 } }),
		});
		try {
			await session.bindExtensions({});
			const model = session.modelRuntime.getModel("faux", "m");
			assert.ok(model, "faux model registered");
			await session.setModel(model);

			seed(session.sessionManager);

			const result = await session.compact();
			return result.summary;
		} finally {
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
}

const read: Seed = { customType: "agy-native-event", data: { name: "read_file", status: "completed", path: "/w/src/only-read.ts" } };
const edit: Seed = { customType: "agy-native-event", data: { name: "replace_file_content", status: "completed", path: "/w/src/replaced.ts" } };
const noise: Seed = { customType: "agy-native-event", data: { name: "view_file", status: "completed", path: "/home/x/.gemini/antigravity-acp/brain/0b/.system_generated/steps/4/content.md" } };

const nativeEdit = (p: string): Seed => ({ customType: "agy-native-event", data: { name: "edit_file", status: "completed", path: p } });

const section = (summary: string, tag: string): string =>
	(summary.split(`<${tag}>`)[1]?.split(`</${tag}>`)[0] ?? "").trim();

test("session.compact() lists native reads and edits (#32)", { timeout: 30000 }, async () => {
	const summary = await compactSeeded((sm) => {
		sm.appendMessage(userMessage("summarize this"));
		for (const e of [read, edit, noise]) sm.appendCustomEntry(e.customType, e.data);
		// pi's keep-recent budget holds the tail, and a cut pulls the
		// message-less entries right before it into the kept range; the
		// middle message keeps the native entries in the summarized span.
		sm.appendMessage(userMessage("more work"));
		sm.appendMessage(userMessage("tail"));
	});
	assert.equal(section(summary, "read-files"), "/w/src/only-read.ts");
	assert.equal(section(summary, "modified-files"), "/w/src/replaced.ts");
});

test("session.compact() lists only the summarized span's native edits after a hook compaction", { timeout: 30000 }, async () => {
	const summary = await compactSeeded((sm) => {
		sm.appendMessage(userMessage("old work"));
		const old = nativeEdit("/w/src/before-previous-compaction.ts");
		sm.appendCustomEntry(old.customType, old.data);
		const keptId = sm.appendMessage(userMessage("kept by the trim"));
		const retained = nativeEdit("/w/src/retained-tail.ts");
		sm.appendCustomEntry(retained.customType, retained.data);
		// A downstream trim: hook compactions carry no file-list details, so
		// pi itself forgets the earlier lists.
		sm.appendCompaction("trimmed", keptId, 10, undefined, true);
		sm.appendMessage(userMessage("new work"));
		const current = nativeEdit("/w/src/current-span.ts");
		sm.appendCustomEntry(current.customType, current.data);
		sm.appendMessage(userMessage("more work"));
		sm.appendMessage(userMessage("tail"));
		const kept = nativeEdit("/w/src/kept-after-cut.ts");
		sm.appendCustomEntry(kept.customType, kept.data);
	});
	assert.equal(section(summary, "modified-files"), "/w/src/current-span.ts\n/w/src/retained-tail.ts");
});
