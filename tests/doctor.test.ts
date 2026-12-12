import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "vitest";
import { loadConfig, saveConfig } from "../src/config.js";
import { startSession } from "./helpers/gate-session.js";

for (const gateMode of ["off", "shadow"]) {
	test("doctor separates native permissions from the " + gateMode + " gate", async () => {
		const session = await startSession({
			engine: "acp", approvals: { gateMode }, skipPermissions: true, handoff: "sync",
		}, {});
		try {
			const text = await session.doctor();
			assert.match(text, /native prompts:\s+auto-approved/i);
			assert.match(text, gateMode === "off" ? /Pi gate:\s+off/ : /Pi gate:\s+shadow .*staged/);
			assert.match(text, /handoff:\s+sync/);
			assert.match(text, /conversation:\s+unbound/);
			assert.match(text, /last takeover:\s+none observed/);
			assert.doesNotMatch(text, /signed in|delivery confirmed/i);

			// Settings edited after startup must not masquerade as live state.
			const config = loadConfig();
			saveConfig({ ...config, engine: "stream-json", approvals: { ...config.approvals, gateMode: gateMode === "off" ? "shadow" : "off" } });
			const pending = await session.doctor();
			assert.match(pending, /engine:\s+acp \(blocked: .*\/agy engine acp/);
			assert.match(pending, gateMode === "off" ? /Pi gate:\s+off/ : /Pi gate:\s+shadow .*staged/);
		} finally {
			await session.shutdown();
		}
	});
}

test("doctor reports the login marker as an uncertain hint without paths or content", async () => {
	const session = await startSession({ engine: "acp" }, {});
	const prevXdg = process.env.XDG_CONFIG_HOME;
	process.env.XDG_CONFIG_HOME = path.join(session.home, ".config");
	try {
		const absent = await session.doctor();
		assert.match(absent, /auth:.*sign-in not checked.*no login marker file \(hint only: keyring-only logins leave none\)/);

		const marker = path.join(session.home, ".gemini", "oauth_creds.json");
		fs.mkdirSync(path.dirname(marker), { recursive: true });
		fs.writeFileSync(marker, "MARKER_CONTENT_MUST_NOT_SURFACE");
		const present = await session.doctor();
		assert.match(present, /auth:.*login marker file present \(hint only, not proof of a valid login\)/);
		assert.doesNotMatch(present, /signed in|MARKER_CONTENT_MUST_NOT_SURFACE|oauth_creds|\.gemini/i);
		assert.ok(!present.includes(session.home), "no home path in the doctor text");
	} finally {
		if (prevXdg === undefined) delete process.env.XDG_CONFIG_HOME;
		else process.env.XDG_CONFIG_HOME = prevXdg;
		await session.shutdown();
	}
});
