// The /agy command: the subcommand table (names, usage, summaries, argument
// values), Pi argument completion, help text, and the subcommand handlers.
//
// AGY_SUBCOMMANDS is the one source: the registered description, the status
// help line, per-subcommand usage notices, Tab completion, and the dispatcher
// (a handler record keyed by the table's names) all read it, so a subcommand
// cannot be documented without being dispatched or the other way round.

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { replaceControlCharacters, stripTerminalSequences, type AutocompleteItem } from "@earendil-works/pi-tui";
import type { AcpDriver } from "./acp/driver.js";
import { agyAuthenticationMessage } from "./agy-install.js";
import { agyConversationDir } from "./agy-paths.js";
import { agyVersionVerdict, checkAgyCliVersion, describeAgyVersionCheck, MIN_AGY_ACP_VERSION, MIN_AGY_VERSION } from "./agy-version.js";
import { isValidAgyAgentName, listAgyAgents } from "./agents.js";
import { sessionKey, type HistoryDelivery } from "./provider.js";
import { liveSessionId } from "./runtime.js";
import { artifactOpenCommand, listAgyArtifacts } from "./artifacts.js";
import { showArtifactsBrowser } from "./artifacts-ui.js";
import {
	configPath,
	loadConfig,
	logsDir,
	MAX_TURN_CAP_MIN,
	parseCapMinutes,
	saveConfig,
	AGY_MODES,
	BRIDGE_TOOLS,
	ENGINES,
	THINKING_TIERS,
	type Engine,
} from "./config.js";
import type { DailyLogger } from "./daily-log.js";
import type { TurnDriver } from "./driver-types.js";
import {
	isAgyInstalled,
	resolveAgyBinary,
	shouldWarnStreamJson,
	showStreamJsonWarning,
	streamJsonKeptMessage,
	streamJsonSavePatch,
} from "./engine-picker.js";
import type { AgyModelEntry } from "./models.js";
import { patchStatus, restorePatch } from "./patch-cleanup.js";
import type { SessionStore } from "./sessions.js";
import { openSettingsMenu, runEngineModal, type CheckAgySetup } from "./settings-menu.js";
import { formatSubagentRoster, type SubagentRoster } from "./subagent-roster.js";
import { listAgyTasks, tailAgyTaskLog } from "./tasks.js";
import { showTasksBrowser } from "./tasks-ui.js";
import { fetchAgyQuota, formatAgyQuotaReport } from "./usage.js";

// --- subcommand table -------------------------------------------------------

interface AgySubcommandSpec {
	/** Word typed after `/agy`. */
	readonly name: string;
	/** One-line summary shown next to the name in completions. */
	readonly summary: string;
	/** First-argument values offered on Tab. */
	readonly values?: readonly string[];
	/** Argument usage when the argument is free-form; otherwise the usage is
	 *  the closed `values` set, or no argument. */
	readonly args?: string;
}

const ON_OFF = ["on", "off"] as const;

export const AGY_SUBCOMMANDS = [
	{ name: "doctor", summary: "health check and settings (no tokens spent)" },
	{ name: "auth", summary: "how to sign in with the agy CLI" },
	{ name: "auth-manual", summary: "install and sign-in steps" },
	{ name: "engine", summary: "turn engine (restart applies)", values: ENGINES },
	{ name: "mode", summary: "execution mode (plan refuses provider turns)", values: AGY_MODES },
	{ name: "readonly", summary: "refuse provider turns", values: ON_OFF },
	{ name: "permissions", summary: "auto-approve agy tool permissions", values: ON_OFF },
	{ name: "ask", summary: "AskAntigravity delegation tool", values: ON_OFF },
	{ name: "model", summary: "AskAntigravity default model", values: ["flash", "pro", "gemini"], args: "flash|pro|gemini|<exact>" },
	{ name: "thinking", summary: "AskAntigravity default thinking", values: THINKING_TIERS },
	{ name: "agent", summary: "custom agent for stream-json turns", values: ["off"], args: "<name|off>" },
	{ name: "subagents", summary: "subagents tracked this session" },
	{ name: "quota", summary: "subscription quota from the agy CLI" },
	{ name: "artifacts", summary: "files of this conversation", values: ["open"], args: "[open <n|name>]" },
	{ name: "tasks", summary: "background tasks of this conversation", values: ["tail"], args: "[tail <id>]" },
	{ name: "bridge", summary: "which Pi tools the bridge exposes", values: BRIDGE_TOOLS },
	{ name: "tools", summary: "hide or show Pi tools this session", values: ["hide", "show", "reset"], args: "[hide|show <name>|reset]" },
	{ name: "web", summary: "web tools for any provider", values: ON_OFF },
	{ name: "digest", summary: "ship Pi-side context to agy", values: ON_OFF },
	{ name: "system-prompt", summary: "carry Pi's system prompt", values: ON_OFF },
	{ name: "timeout", summary: "turn time cap in minutes", values: ["off"], args: `<1-${MAX_TURN_CAP_MIN}|off>` },
	{ name: "patch-cleanup", summary: "restore a Pi patched for invokeTool" },
	{ name: "clear", summary: "drop all session bindings" },
] as const satisfies readonly AgySubcommandSpec[];

type AgySubcommandName = (typeof AGY_SUBCOMMANDS)[number]["name"];

/** Usage fragment after `/agy`, placeholders included. */
export function subcommandUsage(sub: AgySubcommandSpec): string {
	const args = sub.args ?? sub.values?.join("|");
	return args ? `${sub.name} ${args}` : sub.name;
}

/** Narrow a typed argument to one of a closed value set. */
function oneOf<T extends string>(values: readonly T[], value: string | undefined): value is T {
	return (values as readonly string[]).includes(value ?? "");
}

/** Retired subcommands answer with a pointer instead of a bare "unknown". */
const RETIRED_SUBCOMMANDS: Readonly<Record<string, string>> = {
	status: "/agy status was removed; use /agy doctor.",
};

function findSubcommand(name: string): AgySubcommandSpec | undefined {
	return (AGY_SUBCOMMANDS as readonly AgySubcommandSpec[]).find((sub) => sub.name === name);
}

/** `usage: /agy <fragment>` for one subcommand. */
function usageLine(name: AgySubcommandName): string {
	const sub = findSubcommand(name);
	return `usage: /agy ${sub ? subcommandUsage(sub) : name}`;
}

/** The registered command description. */
function agyCommandDescription(): string {
	return `Antigravity provider: doctor (health + settings), settings picker, clear sessions. Usage: /agy [${AGY_SUBCOMMANDS.map(subcommandUsage).join("|")}]`;
}

/** The help line closing the status text. */
function agySubcommandHelp(): string {
	return `Subcommands: ${AGY_SUBCOMMANDS.map((sub) => `/agy ${subcommandUsage(sub)}`).join(", ")}`;
}

/** Pi argument completion for `/agy`. Pi replaces the whole argument text
 *  with the chosen item's value, so second-word items carry the subcommand
 *  too ("mode plan"); the label shows only the completed word. */
function agyArgumentCompletions(argumentPrefix: string): AutocompleteItem[] | null {
	const text = argumentPrefix.trimStart();
	const words = text.split(/\s+/);
	let items: AutocompleteItem[] = [];
	if (words.length === 1) {
		const head = words[0].toLowerCase();
		items = AGY_SUBCOMMANDS.filter((sub) => sub.name.startsWith(head)).map((sub) => ({
			value: sub.name,
			label: sub.name,
			description: sub.summary,
		}));
	} else if (words.length === 2) {
		const sub = findSubcommand(words[0].toLowerCase());
		const partial = words[1].toLowerCase();
		items = (sub?.values ?? [])
			.filter((value) => value.startsWith(partial))
			.map((value) => ({ value: `${sub?.name} ${value}`, label: value, description: sub && subcommandUsage(sub) }));
	}
	return items.length > 0 ? items : null;
}

// --- command context --------------------------------------------------------

export interface AgyCommandCtx {
	entries: AgyModelEntry[];
	store: SessionStore;
	usingFallback: boolean;
	driver: TurnDriver;
	acpDriver: AcpDriver;
	/** Engine latched at extension load (see the provider wiring note). */
	engine: Engine;
	getMcpPort: () => number | null;
	gateStatus: () => string;
	lastDelivery: () => HistoryDelivery | undefined;
	/** stream-json MCP-home isolation state (issue #14): false when the CLI
	 *  refused --gemini_dir or a sandbox override kept the legacy path. */
	streamIsolated: boolean;
	bridgeTools: () => Array<{ name: string }>;
	hiddenBridgeTools: Set<string>;
	/** Daily file logger (src/daily-log.ts); command + doctor surfacing. */
	fileLog: DailyLogger;
	/** Live subagent roster (folded in the provider); /agy subagents. */
	roster: SubagentRoster;
	pendingCompactionHandoff: Set<string>;
	clearHandoffsThrough: (snapshot: ReadonlySet<string>, cutoff: number) => void;
	currentHandoffSeq: () => number;
	checkAgySetup: CheckAgySetup;
	setActiveUi: (ui: ExtensionUIContext) => void;
}

function settingsRows(): string[] {
	const config = loadConfig();
	const perm = config.skipPermissions ? "auto-approved (DANGEROUS)" : "prompt (hangs in -p)";
	// padEnd keyed to the longest label ("AskAntigravity thinking:") so the
	// value column stays aligned as labels grow. Doctor-only state (engine,
	// models, sessions, config path) lives in /agy doctor, not here: one
	// surface per concern — this is the config surface, doctor is health.
	const row = (label: string, value: string) => `  ${label.padEnd(24)} ${value}`;
	return [
		row("mode:", config.mode),
		row(
			"readOnly:",
			config.readOnly ? "on (provider turns are refused)" : "off",
		),
		row("native prompts:", perm),
		row("AskAntigravity tool:", config.askTool ? "on" : "off"),
		row("Web tools:", config.webTools ? "on" : "off"),
		row("AskAntigravity model:", config.defaultModel),
		row("AskAntigravity thinking:", config.defaultThinking),
		row("bridge tools:", config.bridgeTools),
		row("digest:", config.digest ? "on" : "off"),
		row("system prompt:", config.systemPrompt ? "on" : "off"),
		// issue #23: unparseable hand-edited values must not fail silently.
		...(config.parseWarnings ?? []).map((w, i) => row(i === 0 ? "config warnings:" : "", w)),
	];
}

function engineLabel(engine: Engine, configured: Engine): string {
	return engine === configured ? engine : engine + " (pending reload: " + configured + ")";
}

function statusText(ctx: AgyCommandCtx): string {
	const source = ctx.usingFallback ? "fallback (agy models failed)" : "discovered";
	return [
		"Antigravity bridge",
		`  engine:        ${engineLabel(ctx.engine, loadConfig().engine)}`,
		`  models:        ${ctx.entries.length} ${source}`,
		...settingsRows(),
		`  sessions:      ${ctx.store.size} bound`,
		`  config:        ${configPath()}`,
		"",
		agySubcommandHelp(),
	].join("\n");
}

// --- handlers ---------------------------------------------------------------

interface AgyInvocation {
	pi: ExtensionAPI;
	ctx: AgyCommandCtx;
	cmdCtx: ExtensionCommandContext;
	ui: ExtensionUIContext | undefined;
	mode: ExtensionCommandContext["mode"];
	/** Raw argument text as typed. */
	args: string;
	/** Second word, lowercased. */
	val: string | undefined;
}

type AgyHandler = (inv: AgyInvocation) => Promise<void> | void;

function boundConversationDir({ ctx, ui }: AgyInvocation): string | undefined {
	const engine = ctx.engine;
	const snap = (engine === "acp" ? ctx.acpDriver : ctx.driver).snapshot();
	const conversationId = snap.conversationId ?? undefined;
	if (!conversationId) {
		ui?.notify("no Antigravity conversation bound yet; run a turn first.", "warning");
		return undefined;
	}
	return agyConversationDir(engine, conversationId);
}

const HANDLERS: Record<AgySubcommandName, AgyHandler> = {
	clear: async ({ ctx, cmdCtx, ui }) => {
		const handoffSnapshot = new Set(ctx.pendingCompactionHandoff);
		const handoffCutoff = ctx.currentHandoffSeq();
		try {
			await ctx.store.clearNow();
			ctx.clearHandoffsThrough(handoffSnapshot, handoffCutoff);
			if (cmdCtx.hasUI && ui) ui.notify("Cleared all antigravity session bindings.", "info");
		} catch (err) {
			const message = err instanceof Error ? err.message : String(err);
			const text = `Failed to clear antigravity session bindings: ${message}`;
			if (cmdCtx.hasUI && ui) ui.notify(text, "error");
			else console.error(`[antigravity-bridge] ${text}`);
		}
	},
	"patch-cleanup": ({ ui }) => {
		const st = patchStatus();
		if (!st.present) {
			ui?.notify(
				st.root
					? `No invokeTool patch detected on pi ${st.version}. Nothing to clean.`
					: "Could not locate the installed pi package. Nothing cleaned.",
				"info",
			);
			return;
		}
		const r = restorePatch();
		ui?.notify(
			r.ok
				? `Restored ${r.restoredFiles.length} file(s) from ${r.backupDir}. The running session is unaffected; the files on disk are clean again.`
				: `patch-cleanup failed: ${r.reason}`,
			r.ok ? "info" : "error",
		);
	},
	timeout: ({ ui, val }) => {
		// Free-type entry point for the turn cap (the TUI picker only offers
		// presets). Same sanity rules as loadConfig: 1..MAX valid, off/0
		// disables, anything else rejected with the valid range.
		const live = loadConfig();
		const cur = live.turnTimeoutMin;
		if (!val) {
			ui?.notify(
				`Turn time cap: ${cur === 0 ? "off (no cap)" : `${cur}m`}. ${usageLine("timeout")}. Default: off on an interactive pi, 20m headless.`,
				"info",
			);
			return;
		}
		const parsed = val === "off" ? 0 : parseCapMinutes(val, Number.NaN);
		if (Number.isNaN(parsed)) {
			ui?.notify(`Invalid turn cap "${val}". Use 1-${MAX_TURN_CAP_MIN} minutes, or off/0 to disable.`, "error");
			return;
		}
		saveConfig({ turnTimeoutMin: parsed });
		ui?.notify(
			parsed === 0
				? `Turn time cap disabled. The inactivity stall guard (${live.inactivityTimeoutMin}m silence) still applies.`
				: `Turn time cap set to ${parsed}m. Takes effect next turn.`,
			"info",
		);
	},
	engine: async ({ ctx, cmdCtx, ui, mode, val }) => {
		if (oneOf(ENGINES, val)) {
			if (val === "acp" && loadConfig().mode === "plan") {
				ui?.notify("mode is plan; provider plan turns are disabled on ACP. /agy mode accept-edits first.", "warning");
				return;
			}
			// Consent gate (google-antigravity/antigravity-cli#1890): the
			// TUI warning modal runs once, before stream-json ever takes
			// effect. Headless has no modal surface: apply with the
			// one-line notice instead.
			let engineChoice: Engine = val;
			let warned = false;
			if (engineChoice === "stream-json" && shouldWarnStreamJson("stream-json", loadConfig().streamJsonAcknowledged)) {
				if (!ui || mode !== "tui") {
					ui?.notify(streamJsonKeptMessage(), "warning");
				} else {
					const verdict = await showStreamJsonWarning(ui);
					if (verdict === undefined) {
						ui.notify(`engine unchanged: ${loadConfig().engine}.`, "info");
						return;
					}
					if (verdict === "acp" && loadConfig().mode === "plan") {
						ui.notify("mode is plan; provider plan turns are disabled on ACP. /agy mode accept-edits first.", "warning");
						return;
					}
					engineChoice = verdict === "acp" ? "acp" : "stream-json";
					warned = true;
				}
			}
			const next = saveConfig(streamJsonSavePatch(engineChoice, warned));
			if (next.engine !== "acp") {
				ui?.notify("engine set to stream-json. Takes effect on the next pi start (or /reload).", "info");
				return;
			}
			ui?.notify("engine set to acp. Turns will use `agy acp` and the CLI's existing authentication. Takes effect on the next pi start (or /reload).", "info");
			void ctx.checkAgySetup(cmdCtx, "acp", true);
		} else if (!val && mode === "tui" && ui) {
			// Same modal as the first-run wizard: switching engines deserves
			// the explanations, not a bare usage line. Semantics match the
			// direct path above: plan blocks acp and restart applies the switch.
			await runEngineModal(ui, ctx);
		} else {
			ui?.notify(`current engine: ${loadConfig().engine}\n${usageLine("engine")}`, "info");
		}
	},
	auth: ({ ui }) => {
		ui?.notify(agyAuthenticationMessage(), "info");
	},
	"auth-manual": ({ ui }) => {
		ui?.notify(
			[
				"Both engines use the agy CLI and its cached Google credentials.",
				"",
				"Install on Linux or macOS:",
				"  curl -fsSL https://antigravity.google/cli/install.sh | bash",
				"Install on Windows PowerShell:",
				"  irm https://antigravity.google/cli/install.ps1 | iex",
				"",
				agyAuthenticationMessage(),
			].join("\n"),
			"info",
		);
	},
	doctor: async ({ pi, ctx, cmdCtx, ui }) => {
		const config = loadConfig();
		const engine = ctx.engine;
		const snap = (engine === "acp" ? ctx.acpDriver : ctx.driver).snapshot();
		const port = ctx.getMcpPort();
		const sid = liveSessionId(cmdCtx.sessionManager);
		const lookup = ctx.store.getChecked(sessionKey(sid ? { sessionId: sid } : undefined, cmdCtx.cwd, engine));
		const handoff = config.handoff !== "sync" ? "digest" : engine !== "acp" ? "digest (sync requires ACP)"
			: !lookup.ok ? "sync configured; binding unknown" : lookup.session?.sync?.digestFallback ? "digest (sync fallback)" : "sync";
		const gate = ctx.gateStatus();
		const delivery = ctx.lastDelivery();
		const rawCliCheck = await checkAgyCliVersion(resolveAgyBinary());
		const cliFloor = engine === "acp" ? MIN_AGY_ACP_VERSION : MIN_AGY_VERSION;
		const cliCheck = rawCliCheck.status === "ok" || rawCliCheck.status === "unsupported"
			? agyVersionVerdict(rawCliCheck.raw, cliFloor)
			: rawCliCheck;
		const lines = [
			"Antigravity doctor (no tokens spent)",
			`  engine:        ${engineLabel(engine, config.engine)}`,
			`  Pi gate:       ${gate}`,
			`  handoff:       ${handoff}`,
			`  conversation:  ${!lookup.ok ? "store unavailable" : lookup.session ? "bound" : "unbound"}`,
			`  last takeover: ${delivery ? delivery.mode + (delivery.trimmed ? " (trimmed)" : "") : "none observed"}`,
			"  auth:          shared agy CLI; sign-in not checked (use /agy quota)",
			`  bridge:        ${config.bridgeTools}${port ? ` (port ${port})` : " (not running)"}`,
			...(config.bridgeTools === "codemode" && !pi.getActiveTools().includes("codemode")
				? ["  bridge:        codemode tool INACTIVE in pi; the engine sees an all-mode catalog without the codemode note. Activate with --tools codemode or the defaultTools setting."]
				: []),
			`  driver:        ${snap.state}${snap.pid ? ` pid=${snap.pid}` : ""}`,
			`  driver stats:  spawns=${snap.stats.spawns} turns=${snap.stats.turns} reused=${snap.stats.reused} recycles=${snap.stats.recycles}`,
			`  sessions:      ${ctx.store.size} bound`,
			`  models:        ${ctx.entries.length} ${ctx.usingFallback ? "FALLBACK (agy models failed)" : "discovered"}`,
			`  agy cli:       ${describeAgyVersionCheck(cliCheck)} (min ${cliFloor})`,
			`  config:        ${configPath()}`,
			`  logs:          ${logsDir()} (attach recent days' files when reporting issues; set AGY_DEBUG=1 to capture details)`,
		];
		if (snap.engine === "acp" && snap.acp) {
			lines.push(
				`  acp session:   ${snap.acp.sessionId ? "held" : "none"}`,
				`  acp server:    ${snap.acp.serverVersion ?? "unknown"}${snap.acp.agentTitle ? ` (${snap.acp.agentTitle})` : ""}`,
				`  acp stats:     prompts=${snap.acp.prompts} created=${snap.acp.sessionsCreated} loaded=${snap.acp.sessionsLoaded} kills=${snap.acp.kills} reconnects=${snap.acp.reconnects}`,
			);
			// Gate B watch: silent while the server offers no token counts; one
			// line the day it starts (then real usage mapping is worth wiring).
			if (snap.acp.usageSeen) {
				lines.push("  acp tokens:    NATIVE exact usage in PromptResponse");
			} else if (config.acp.usageEstimate !== "off") {
				lines.push(`  acp tokens:    ESTIMATED client-side (mode: ${config.acp.usageEstimate}; auto-off once the server sends real usage)`);
			}
		}
		if (snap.lifecycle.length > 0) {
			lines.push("  lifecycle (last 5):");
			// Keep only the timestamp and event name, not colon-delimited
			// turn identifiers, close reasons or the driver's JSON payload.
			for (const entry of snap.lifecycle.slice(-5)) {
				const [time, event] = entry.split(" ", 2);
				if (event) lines.push("    " + time + " " + event.split(":", 1)[0]);
			}
		}
		if (engine === "acp") lines.push("  acp transport: agy acp (shared CLI authentication, isolated MCP home)");
		if (engine === "acp" && gate !== "off"
			&& rawCliCheck.status === "ok" && agyVersionVerdict(rawCliCheck.raw, "1.5.12").status === "unsupported") {
			// Same condition as the session_start wiring warn, surfaced here
			// because a daily-log-only signal is easy to miss (review S2).
			lines.push(`  approval gate: hook delivery is verified only on agy >= 1.5.12 (this: ${rawCliCheck.raw}; issue #18)`);
		}
		if (engine === "stream-json" && ctx.streamIsolated) lines.push("  stream transport: agy stream-json (shared CLI authentication, isolated MCP home)");
		if (engine === "stream-json" && !ctx.streamIsolated) lines.push("  stream transport: agy stream-json (shared CLI authentication, GLOBAL MCP registration: isolation unavailable)");
		const retiredAuth = path.join(os.homedir(), ".gemini", "antigravity-acp");
		if (fs.existsSync(retiredAuth)) lines.push(`  retired auth:  ${retiredAuth} is unused; remove it manually when no longer needed`);
		// The config surface lives here too, so doctor is the ONE status
		// surface (former /agy status is gone).
		lines.push("", "settings:", ...settingsRows());
		ui?.notify(lines.join("\n"), "info");
	},
	mode: ({ ctx, ui, val }) => {
		if (oneOf(AGY_MODES, val)) {
			if (val === "plan" && ctx.engine === "acp") {
				ui?.notify("plan cannot be enforced on provider turns: the CLI does not gate writes under plan (google-antigravity/antigravity-cli#1181), and provider plan turns are disabled on ACP. /agy mode accept-edits.", "warning");
				return;
			}
			const next = saveConfig({ mode: val });
			// readOnly fail-closes provider turns regardless of this knob;
			// never let the confirmation imply turns will run. loadConfig, not
			// next: saveConfig merges the raw file, so an env-only readOnly
			// would otherwise read as off here.
			const effectiveReadonly = loadConfig().readOnly;
			if (effectiveReadonly) {
				ui?.notify(`mode set to ${next.mode}, but readOnly is on: provider turns are refused. /agy readonly off to lift.`, "info");
			} else if (val === "plan") {
				ui?.notify(`mode set to plan: provider turns are REFUSED (the CLI does not gate writes under plan, google-antigravity/antigravity-cli#1181). Only the AskAntigravity tool uses this mode.`, "info");
			} else {
				ui?.notify(`mode set to ${next.mode}`, "info");
			}
		} else {
			const cfg = loadConfig();
			ui?.notify(
				`current mode: ${cfg.mode}${cfg.readOnly ? " (readOnly on: provider turns are refused)" : ""}\n${usageLine("mode")}`,
				"info",
			);
		}
	},
	readonly: ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ readOnly: val === "on" });
			ui?.notify(
				next.readOnly
					? "readOnly is on: provider turns and AskAntigravity are REFUSED (the agy CLI has no review-only enforcement on any path; probed 2026-10-07). Enforce read-only in the host, then /agy readonly off."
					: "readOnly off: provider turns follow /agy mode again.",
				"info",
			);
			// Compare effective vs saved: the env can force either direction
			// (AGY_READONLY=1 keeps refusals on after /agy readonly off;
			// AGY_READONLY=0 silently keeps readOnly off after /agy readonly on).
			if (loadConfig().readOnly !== next.readOnly) {
				ui?.notify(`AGY_READONLY is set in this environment and overrides the config: readOnly stays ${loadConfig().readOnly ? "on (refusing)" : "off"} until you unset it.`, "warning");
			}
		} else {
			const cfg = loadConfig();
			ui?.notify(
				`readOnly is ${cfg.readOnly ? "on (provider turns and AskAntigravity are refused)" : "off"}\n${usageLine("readonly")}. Fail-closed: the CLI has no review-only enforcement on any path (probed 2026-10-07), so on = refuse.`,
				"info",
			);
		}
	},
	tasks: async (inv) => {
		const { ui, args } = inv;
		const dir = boundConversationDir(inv);
		if (!dir) return;
		const rest = args.trim().split(/\s+/).slice(1);

		// /agy tasks tail <id>: last bytes of one task log into chat.
		// Resolved against the scanned list, not a rebuilt filename:
		// the id->filename convention must not live in two places.
		if (rest[0]?.toLowerCase() === "tail") {
			const id = Number(rest[1]);
			if (!Number.isInteger(id) || id < 0) {
				ui?.notify(`${usageLine("tasks")}. /agy tasks lists them.`, "warning");
				return;
			}
			const tasks = await listAgyTasks(dir);
			const task = tasks.find((t) => t.id === id);
			if (!task) {
				ui?.notify(`no task #${id} in this conversation. /agy tasks lists them.`, "warning");
				return;
			}
			const tail = await tailAgyTaskLog(task.logPath);
			if (tail === "") {
				ui?.notify(`task #${id} has no readable log.`, "warning");
				return;
			}
			// The log is arbitrary process output and notify renders terminal
			// controls as-is: drop escape sequences and blank other controls,
			// keeping the line breaks.
			const lines = tail.split(/\r?\n/).map((line) => replaceControlCharacters(stripTerminalSequences(line)));
			const body = `${lines.length > 40 ? "…\n" : ""}${lines.slice(-40).join("\n")}`;
			ui?.notify(`task #${id} tail:\n${body}`, "info");
			return;
		}

		// Dashboard form; r rescans by re-listing fresh.
		let tasks = await listAgyTasks(dir);
		if (tasks.length === 0) {
			ui?.notify("no background tasks recorded for this conversation.", "info");
			return;
		}
		if (!ui) {
			const lines = tasks.map((t) => {
				const state = t.livenessKnown ? (t.active ? "ACTIVE" : "idle") : "liveness?";
				return `#${t.id}  ${state}  ${t.bytes}B`;
			});
			console.log([`antigravity tasks (${tasks.length}):`, ...lines].join("\n"));
			return;
		}
		for (;;) {
			const action = await showTasksBrowser(ui, tasks, tasks[0]?.livenessKnown ?? false);
			if (action.type === "rescan") {
				tasks = await listAgyTasks(dir);
				if (tasks.length === 0) {
					ui?.notify("no background tasks recorded for this conversation.", "info");
				}
				continue;
			}
			break;
		}
	},
	artifacts: async (inv) => {
		const { ui, args } = inv;
		const dir = boundConversationDir(inv);
		if (!dir) return;
		const rest = args.trim().split(/\s+/).slice(1);
		const openWord = rest[0]?.toLowerCase();

		// /agy artifacts open <name|index>: direct open, no overlay.
		if (openWord === "open") {
			const artifacts = await listAgyArtifacts(dir);
			if (artifacts.length === 0) {
				ui?.notify("no artifacts in this conversation.", "info");
				return;
			}
			const target = rest.slice(1).join(" ").trim();
			if (target === "") {
				ui?.notify(`${usageLine("artifacts")}. /agy artifacts lists them.`, "warning");
				return;
			}
			const byIndex = /^\d+$/.test(target) ? Number(target) : undefined;
			const artifact =
				byIndex !== undefined
					? artifacts[byIndex]
					: artifacts.find((a) => a.name.toLowerCase() === target.toLowerCase()) ??
						(artifacts.filter((a) => a.name.toLowerCase().includes(target.toLowerCase())).length === 1
							? artifacts.find((a) => a.name.toLowerCase().includes(target.toLowerCase()))
							: undefined); // ambiguous or no match
			if (!artifact) {
				ui?.notify(`no unique artifact matches ${JSON.stringify(target)}. /agy artifacts lists them.`, "warning");
				return;
			}
			const openCmd = artifactOpenCommand();
			if (!openCmd) {
				ui?.notify(`no file-open handler for ${process.platform}; the file is at ${artifact.absolutePath}`, "warning");
				return;
			}
			spawn(openCmd.cmd, [artifact.absolutePath], { detached: true, stdio: "ignore", shell: false }).unref();
			ui?.notify(`opened ${artifact.name}`, "info");
			return;
		}

		// Browser loop; r rescans by re-listing fresh. The first scan is
		// reused so the emptiness gate does not cost a second readdir pass.
		let artifacts = await listAgyArtifacts(dir);
		if (artifacts.length === 0) {
			ui?.notify("no artifacts in this conversation (media dirs appear once agy generates or receives files).", "info");
			return;
		}
		if (!ui) {
			// Headless: no overlay is possible; print the indexed list.
			const lines = artifacts.map((a, i) => `${i}  ${a.name} (${a.kind}, ${a.bytes}B)`);
			console.log([`antigravity artifacts (${artifacts.length}):`, ...lines].join("\n"));
			return;
		}
		for (;;) {
			const action = await showArtifactsBrowser(ui, artifacts);
			if (action.type === "rescan") {
				artifacts = await listAgyArtifacts(dir);
				continue;
			}
			if (action.type === "open") {
				const openCmd = artifactOpenCommand();
				if (!openCmd) {
					ui.notify(`no file-open handler for ${process.platform}.`, "warning");
					continue;
				}
				spawn(openCmd.cmd, [action.artifact.absolutePath], { detached: true, stdio: "ignore", shell: false }).unref();
			}
			break;
		}
	},
	quota: async ({ ui }) => {
		// Quota lives in the CLI's Google identity. A pure-ACP install
		// without the CLI is a supported shape; say what is missing instead
		// of rendering a fetch failure.
		const bin = resolveAgyBinary();
		if (!isAgyInstalled(bin)) {
			ui?.notify(
				"quota comes from the agy CLI, which is not installed. ACP-only setups can install the CLI separately (same Google account) to see subscription quota (/agy doctor shows what IS available).",
				"warning",
			);
			return;
		}
		// /usage answers in ~10s live; surface the wait instead of a dead
		// command line.
		ui?.setStatus("agy-quota", "checking agy quota…");
		try {
			const report = await fetchAgyQuota(bin);
			if (report === undefined) {
				ui?.notify("quota unavailable: agy did not return a /usage payload (see /agy doctor for binary health).", "warning");
				return;
			}
			ui?.notify(formatAgyQuotaReport(report), "info");
		} finally {
			ui?.setStatus("agy-quota", undefined);
		}
	},
	subagents: ({ ctx, ui }) => {
		const entries = ctx.roster.snapshot();
		if (entries.length === 0) {
			ui?.notify("antigravity subagents: none tracked this session\n\nagy spawns subagents as ordinary tool steps; they appear here once a turn uses them.", "info");
			return;
		}
		ui?.notify(formatSubagentRoster(entries), "info");
	},
	agent: async ({ ctx, ui, args }) => {
		// ACP has no per-turn agent slot in the protocol: refuse instead of
		// silently ignoring a configured agent.
		if (ctx.engine === "acp") {
			ui?.notify("the ACP engine has no per-turn agent selection. /agy engine stream-json first.", "warning");
			return;
		}
		const name = args.trim().split(/\s+/).slice(1).join(" ").trim();
		if (!name) {
			const agents = await listAgyAgents(resolveAgyBinary());
			const current = loadConfig().agent;
			const agentList =
				agents.length > 0
					? agents.map((a) => `${a === current ? ">" : " "} ${a}`).join("\n")
					: "(no custom agents defined)";
			ui?.notify(`current agent: ${current ?? "(agy default)"}\n\n${agentList}\n\n${usageLine("agent")}`, "info");
			return;
		}
		if (name === "off" || name === "none" || name === "default") {
			saveConfig({ agent: undefined });
			ui?.notify("agent cleared: agy default", "info");
			return;
		}
		if (!isValidAgyAgentName(name)) {
			ui?.notify(`invalid agent name: ${name} (use letters, digits, dot, dash, underscore)`, "warning");
			return;
		}
		saveConfig({ agent: name });
		ui?.notify(`agent set: ${name} (takes effect on the next stream-json turn)`, "info");
	},
	permissions: ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ skipPermissions: val === "on" });
			const warn = next.skipPermissions ? "\nWARNING: agy can now run arbitrary commands without review." : "";
			ui?.notify(`permissions: ${next.skipPermissions ? "auto-approved (DANGEROUS)" : "prompt"}${warn}`, next.skipPermissions ? "warning" : "info");
		} else {
			ui?.notify(`permissions: ${loadConfig().skipPermissions ? "auto-approved (DANGEROUS)" : "prompt"}\n${usageLine("permissions")}\n(off hangs any run_command in non-interactive mode)`, "info");
		}
	},
	bridge: ({ pi, ctx, ui, val }) => {
		if (oneOf(BRIDGE_TOOLS, val)) {
			const next = saveConfig({ bridgeTools: val });
			ui?.notify(
				ctx.getMcpPort() === null
					? `bridge ${next.bridgeTools}. The bridge server is not running; /reload to apply.`
					: `bridge ${next.bridgeTools}. The active catalog and call guard update now; ACP may keep cached tool schemas until a session reloads or an agy process restarts (/reload applies it).`,
				"info",
			);
			if (val === "codemode" && !pi.getActiveTools().includes("codemode")) {
				ui?.notify(
					"pi's codemode tool is inactive, so the engine sees an all-mode catalog and no codemode note. Activate it first: --tools codemode, the defaultTools setting, or /tools.",
					"warning",
				);
			}
		} else {
			ui?.notify(`bridge: ${loadConfig().bridgeTools}\n${usageLine("bridge")}\n  all: active pi tools except the core builtins (ACP declares the seven defaults directly; pi 1.x builtin MCP and tool_search tools bridge on both engines). mcp: active pi-mcp-adapter tools, pi 1.x builtin MCP and tool_search tools + skills. codemode: the codemode tool + info/call pair only (pi's codemode tool must be active; without it this behaves like all, minus ACP's direct builtins). none: no pi tools (an active approval gate still runs the listener gate-only).`, "info");
		}
	},
	tools: ({ pi, ctx, ui, args, val }) => {
		const name = args.trim().split(/\s+/).slice(2).join(" ");
		if (val === "reset") {
			ctx.hiddenBridgeTools.clear();
			ui?.notify("Antigravity tool visibility reset for this Pi session. Pi's active tools are unchanged.", "info");
		} else if ((val === "hide" || val === "show") && name) {
			if (!pi.getAllTools().some((tool) => tool.name === name)) {
				ui?.notify(`Unknown Pi tool: ${name}`, "error");
				return;
			}
			if (val === "hide") ctx.hiddenBridgeTools.add(name);
			else ctx.hiddenBridgeTools.delete(name);
			ui?.notify(`${name}: ${val === "hide" ? "hidden from Antigravity" : "visible if active in Pi"}. No MCP config changed.`, "info");
		} else {
			ui?.notify(`Exposed active Pi tools: ${ctx.bridgeTools().map((tool) => tool.name).join(", ") || "(none)"}\nHidden in this session: ${[...ctx.hiddenBridgeTools].join(", ") || "(none)"}\n${usageLine("tools")}\nUse Pi's /mcp or pi.setActiveTools() to change the underlying active tools.`, "info");
		}
	},
	model: ({ ui, val }) => {
		if (val && val.length > 0) {
			const next = saveConfig({ defaultModel: val });
			ui?.notify(`AskAntigravity default model set to ${next.defaultModel}`, "info");
		} else {
			ui?.notify(`AskAntigravity model: ${loadConfig().defaultModel} (fallback; callers may override per call)\n${usageLine("model")}`, "info");
		}
	},
	ask: ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ askTool: val === "on" });
			ui?.notify(
				next.askTool
					? "AskAntigravity tool on. Registered on the next pi start (or /reload)."
					: "AskAntigravity tool off. It is removed from the model's tool list on the next pi start (or /reload). Provider and models stay.",
				"info",
			);
		} else {
			ui?.notify(`AskAntigravity tool: ${loadConfig().askTool ? "on" : "off"}\n${usageLine("ask")}`, "info");
		}
	},
	web: ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ webTools: val === "on" });
			ui?.notify(
				next.webTools
					? "Web tools on: agy_web_search and agy_read_url register on the next pi start (or /reload). Each call spends Antigravity quota."
					: "Web tools off: agy_web_search and agy_read_url will not register on the next pi start (or /reload).",
				"info",
			);
		} else {
			ui?.notify(`Web tools: ${loadConfig().webTools ? "on" : "off"}\n${usageLine("web")}\nExposes agy_web_search + agy_read_url as Pi tools for ANY provider (Antigravity sessions already have native web tools). Default off; each call spends Antigravity quota.`, "info");
		}
	},
	digest: ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ digest: val === "on" });
			ui?.notify(
				next.digest
					? "digest on. pi-side context ships when the delta is non-empty (fresh-conversation handoff, other-provider turns, pi-side tool runs, compaction summaries), each piece once. Pure antigravity sessions keep byte-stable prompts."
					: "digest off. agy prompts contain only your message; a conversation opened mid-session starts without prior pi-side context.",
				"info",
			);
		} else {
			ui?.notify(`digest: ${loadConfig().digest ? "on" : "off"}\n${usageLine("digest")}`, "info");
		}
	},
	"system-prompt": ({ ui, val }) => {
		if (oneOf(ON_OFF, val)) {
			const next = saveConfig({ systemPrompt: val === "on" });
			ui?.notify(
				next.systemPrompt
					? "system-prompt on. pi's system prompt (incl. global and project AGENTS.md) is prepended to the first prompt of each new agy conversation. Existing conversations keep the version they started with."
					: "system-prompt off. agy runs on its own system prompt; pi instructions and AGENTS.md files are not sent.",
				"info",
			);
		} else {
			ui?.notify(`system-prompt: ${loadConfig().systemPrompt ? "on" : "off"}\n${usageLine("system-prompt")}`, "info");
		}
	},
	thinking: ({ ui, val }) => {
		if (oneOf(THINKING_TIERS, val)) {
			const next = saveConfig({ defaultThinking: val });
			ui?.notify(`AskAntigravity default thinking set to ${next.defaultThinking}`, "info");
		} else {
			ui?.notify(`AskAntigravity thinking: ${loadConfig().defaultThinking} (fallback; callers may override per call)\n${usageLine("thinking")}`, "info");
		}
	},
};

function isSubcommandName(name: string): name is AgySubcommandName {
	return Object.hasOwn(HANDLERS, name);
}

export function registerAgyCommand(pi: ExtensionAPI, ctx: AgyCommandCtx): void {
	pi.registerCommand("agy", {
		description: agyCommandDescription(),
		getArgumentCompletions: agyArgumentCompletions,
		handler: async (rawArgs, cmdCtx: ExtensionCommandContext) => {
			const args = rawArgs ?? "";
			const ui = cmdCtx.ui;
			if (cmdCtx.hasUI && ui) ctx.setActiveUi(ui);
			const mode = cmdCtx.mode;
			const words = args.trim().split(/\s+/);
			const sub = words[0]?.toLowerCase();
			const val = words[1]?.toLowerCase();
			ctx.fileLog.log("agy-command", { args: rawArgs }, "info");

			// Direct subcommands work everywhere (headless + TUI).
			if (sub && isSubcommandName(sub)) {
				await HANDLERS[sub]({ pi, ctx, cmdCtx, ui, mode, args, val });
				return;
			}

			// No subcommand: print status, or open the picker in TUI. The old
			// "status" alias is retired; /agy doctor is the one status surface.
			if (sub) {
				const pointer = Object.hasOwn(RETIRED_SUBCOMMANDS, sub) ? `${RETIRED_SUBCOMMANDS[sub]}\n` : "";
				ui?.notify(`${pointer}unknown subcommand: ${sub}\n${statusText(ctx)}`, "warning");
				return;
			}

			if (mode !== "tui" || !ui) {
				ui?.notify(statusText(ctx), "info");
				return;
			}

			await openSettingsMenu(ui, ctx);
		},
	});
}
