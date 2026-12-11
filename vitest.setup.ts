import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll } from "vitest";

// Pi prefers PI_CODING_AGENT_DIR over HOME; keep Pi, agy, and git state out
// of the developer's real configuration directories. XDG_* would otherwise
// leak the real git config (e.g. commit signing) into fixture repos.
const home = mkdtempSync(join(tmpdir(), "vitest-bridge-"));
for (const key of Object.keys(process.env)) {
	if (key.startsWith("AGY_") || key.startsWith("XDG_") || key.startsWith("GIT_")) delete process.env[key];
}
process.env.HOME = home;
process.env.USERPROFILE = home;
process.env.PI_CODING_AGENT_DIR = join(home, "agent");
process.env.GIT_CONFIG_NOSYSTEM = "1";

afterAll(() => rmSync(home, { recursive: true, force: true }));
