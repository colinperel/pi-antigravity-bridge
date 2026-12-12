// Native web tool availability on ACP. Requires AGY_ACP_LIVE=1 (spends quota).
//   PASS  = a web-ish native tool step was observed AND the answer is not the
//           NO-WEB-TOOL escape hatch.
//   HALLUCINATION = answer looks like a version but NO tool step was observed.
//   FAIL  = NO-WEB-TOOL answer or no web tool and no plausible answer.

import { mkdirSync, appendFileSync } from "node:fs";
import { AcpDriver } from "../src/acp/driver.js";

const MODEL_ACP = process.env.AGY_SMOKE_MODEL_ACP ?? "gemini-3.8-flash";

const PROMPT =
	"Search the web for the current latest stable version of Node.js, then reply with ONLY the version number. " +
	"If you have no way to search the web, reply exactly: NO-WEB-TOOL";

const WEB_TOOL_RE = /search|web|url|fetch|browse/i;

mkdirSync("probe-logs", { recursive: true });
const logFor = (name) => {
	const file = `probe-logs/native-web-${name}.log`;
	return (obj) => appendFileSync(file, JSON.stringify(obj) + "\n");
};

function verdict(toolNames, answer) {
	const webCall = toolNames.filter((n) => WEB_TOOL_RE.test(n));
	const norm = answer.toUpperCase();
	if (webCall.length > 0 && !norm.includes("NO-WEB-TOOL")) {
		return { verdict: "PASS", detail: `native web tools fired: ${webCall.join(", ")}` };
	}
	if (webCall.length === 0 && norm.includes("NO-WEB-TOOL")) {
		return { verdict: "FAIL", detail: "model reports no web capability and used none" };
	}
	if (webCall.length === 0 && /\d+\.\d+\.\d+/.test(answer)) {
		return { verdict: "HALLUCINATION", detail: "version answered with NO web tool step observed" };
	}
	return { verdict: "FAIL", detail: `no web tool observed; tools seen: [${toolNames.join(", ")}]` };
}


async function probeAcp() {
	const log = logFor("acp");
	const bin = process.env.AGY_BIN || "agy";
	const driver = new AcpDriver({ bin, binArgs: ["acp"], isolateHome: true, log: (msg, data) => log({ t: "acp", msg, data }) });
	const toolNames = [];
	let answer = "";
	try {
		// No mcpServers: session/new carries no bridge. Every tool is native.
		const handle = await driver.run({
			cwd: process.cwd(),
			model: MODEL_ACP,
			effort: "low",
			mode: "accept-edits",
			skipPermissions: true,
			prompt: PROMPT,
			timeoutMin: 3,
		});
		for (;;) {
			const a = await handle.next();
			if (!a) break;
			log({ t: "activity", activity: a });
			if (a.type === "tool_start") {
				toolNames.push(a.name);
				console.log(`[acp] tool_start: ${a.name}`);
			}
			if (a.type === "tool_error") console.log(`[acp] tool_error: ${JSON.stringify(a).slice(0, 300)}`);
			if (a.type === "text") answer += a.delta;
		}
		const outcome = await handle.outcome;
		log({ t: "outcome", status: outcome.status, error: outcome.error ?? null });
		console.log(`[acp] outcome: ${outcome.status} answer: ${answer.trim() || "(none)"}`);
	} finally {
		await driver.close("shutdown");
	}
	return verdict(toolNames, answer);
}

if (process.env.AGY_ACP_LIVE !== "1" || (process.argv[2] && process.argv[2] !== "acp")) {
	console.error("Requires AGY_ACP_LIVE=1 and the ACP provider.");
	process.exit(1);
}
const result = await probeAcp();
console.log(`acp: ${result.verdict} - ${result.detail}`);
process.exit(result.verdict === "PASS" ? 0 : 2);
