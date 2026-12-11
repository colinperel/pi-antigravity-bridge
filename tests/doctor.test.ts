import assert from "node:assert/strict";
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
			assert.match(pending, /engine:\s+acp \(pending reload: stream-json\)/);
			assert.match(pending, gateMode === "off" ? /Pi gate:\s+off/ : /Pi gate:\s+shadow .*staged/);
		} finally {
			await session.shutdown();
		}
	});
}
