import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "vitest";
import { startSession } from "./helpers/gate-session.js";

interface PickerModel {
	id: string;
	label: string;
	thinkingLevelMap?: Record<string, string | null>;
}

test("Pi catalog refresh replaces models and effort levels, preserving the last usable list on failure", async () => {
	const session = await startSession({ engine: "acp", bridgeTools: "none" }, {}, {
		agyScript: `#!/bin/sh
[ "$1" = models ] || exit 1
echo called >> "$HOME/calls"
if [ -f "$HOME/list" ]; then while IFS= read -r line || [ -n "$line" ]; do echo "$line"; done < "$HOME/list"; exit 0; fi
echo gemini-old
`,
	});
	try {
		const provider = session.providerDef as unknown as {
			models: PickerModel[];
			refreshModels(ctx: { signal: AbortSignal; allowNetwork: boolean; force?: boolean }): Promise<PickerModel[]>;
		};
		const refresh = (signal = new AbortController().signal, allowNetwork = true, force = true) =>
			provider.refreshModels({ signal, allowNetwork, force });
		assert.deepEqual(provider.models.map(m => m.id), ["gemini-old"]);
		const file = path.join(session.home, "list");
		fs.writeFileSync(file, "gemini-4-neon-low\ngemini-4-neon-high\n");
		const calls = () => fs.readFileSync(path.join(session.home, "calls"), "utf8");
		const before = calls();
		assert.deepEqual(await refresh(undefined, false, true), provider.models);
		assert.equal(calls(), before, "offline initialization must never spawn agy, even if forced");
		assert.deepEqual(await refresh(undefined, true, false), provider.models);
		assert.equal(calls(), before, "fresh cache satisfies a non-forced refresh");
		const models = await refresh();
		assert.equal(calls(), before + "called\n");
		assert.deepEqual(models.map(m => m.id), ["gemini-4-neon"]);
		assert.match(models[0].label, /ACP/);
		assert.equal(models[0].thinkingLevelMap?.medium, null);
		fs.writeFileSync(file, "gemini-unwanted");
		assert.deepEqual(await refresh(AbortSignal.abort()), models);
		fs.writeFileSync(file, "Failed to fetch models");
		assert.deepEqual(await refresh(), models);
		fs.writeFileSync(file, "gemini-4-neon-low\ngemini-4-neon-high\ngemini-4-neon-medium\n");
		assert.notEqual((await refresh())[0].thinkingLevelMap?.medium, null);
	} finally {
		await session.shutdown();
	}
});
