// Official CLI discovery for provider setup and delegation.
import fs from "node:fs";
import path from "node:path";
/** Bare-name suffix candidates per platform. Windows pins the probe to
 *  agy.exe: that is the only artifact Google ships there, and .bat/.cmd
 *  cannot spawn anyway (shell:false + EINVAL since CVE-2024-27980). */
function executableSuffixes(platform: NodeJS.Platform): string[] {
	return platform === "win32" ? [".EXE"] : [""];
}

/** The agy binary to spawn: the AGY_BIN override, else `agy` on PATH. */
export function resolveAgyBinary(): string {
	return process.env.AGY_BIN || "agy";
}

/** True when the `agy` CLI binary can be found. A binRef carrying a path
 *  separator must exist as a file - backslashes count as separators on
 *  win32, where path.join would mangle a bare "C:\..." AGY_BIN into a PATH
 *  segment. Otherwise the bare name is searched on PATH, appending the
 *  Windows candidate (agy.exe only: Google ships nothing else there, and
 *  an extensionless or .cmd file cannot be spawned anyway). A bare
 *  AGY_BIN that already ends in .exe probes the raw name too. Only a
 *  regular file counts; races fail closed. */
export function isAgyInstalled(
	binRef: string,
	env: NodeJS.ProcessEnv = process.env,
	platform: NodeJS.Platform = process.platform,
): boolean {
	if (binRef.includes("/") || (platform === "win32" && binRef.includes("\\"))) {
		try {
			return fs.statSync(binRef).isFile();
		} catch {
			return false;
		}
	}
	let suffixes = executableSuffixes(platform);
	// A bare AGY_BIN=agy.exe already carries the extension; name+suffix
	// would stat agy.exe.EXE and miss the real file (issue #11 class).
	if (platform === "win32" && path.extname(binRef).toLowerCase() === ".exe") {
		suffixes = ["", ...suffixes];
	}
	return (env.PATH ?? "")
		.split(path.delimiter)
		.filter(Boolean)
		.some((dir) =>
			suffixes.some((suffix) => {
				try {
					return fs.statSync(path.join(dir, binRef) + suffix).isFile();
				} catch {
					return false;
				}
			}),
		);
}

export function agyMissingMessage(): string {
	return "The `agy` CLI is not installed. Install it from https://antigravity.google/product/antigravity-cli and log in on it to use Antigravity models.";
}
