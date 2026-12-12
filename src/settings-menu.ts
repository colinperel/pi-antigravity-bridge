// The /agy settings menu (TUI only).

import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { DIALOG_OPTIONS, DialogMenu, dialogBlocked, type DialogRow } from "@estebanforge/pi-tui-dialogs";
import {
	AGY_MODES,
	BRIDGE_TOOLS,
	configPath,
	loadConfig,
	saveConfig,
	THINKING_TIERS,
	type AcpConfig,
	type AgyMode,
	type BridgeTools,
	type ThinkingTier,
} from "./config.js";
export type CheckAgySetup = (
	ctx: { ui: ExtensionUIContext; mode: string },
	explicit?: boolean,
) => Promise<void>;

interface PendingConfig {
	mode?: AgyMode;
	readOnly?: boolean;
	skipPermissions?: boolean;
	defaultModel?: string;
	defaultThinking?: ThinkingTier;
	turnTimeoutMin?: number;
	askTool?: boolean;
	webTools?: boolean;
	bridgeTools?: BridgeTools;
	digest?: boolean;
	systemPrompt?: boolean;
	acp?: Partial<AcpConfig>;
}

export async function openSettingsMenu(ui: ExtensionUIContext): Promise<void> {
	const config = loadConfig();
	const pending: PendingConfig = {};

	const rows: DialogRow[] = [
		{
			id: "mode",
			label: "Execution mode",
			description:
				"accept-edits: agy applies edits directly. plan: provider turns are REFUSED (the CLI cannot enforce review-only, upstream #1181); AskAntigravity plan runs add a restricted agent as a damper. Takes effect next turn.",
			currentValue: config.mode,
			values: [...AGY_MODES],
		},
		{
			id: "readonly",
			label: "Read-only provider turns",
			description:
				"on: provider turns are REFUSED (fail-closed; the CLI has no review-only enforcement on any path). Enforce read-only in the host instead.",
			currentValue: config.readOnly ? "on" : "off",
			values: ["off", "on"],
		},
		{
			id: "permissions",
			label: "Permissions",
			description:
				"auto-approved: --dangerously-skip-permissions (required so commands don't hang in -p mode). prompt: agy asks y/n (hangs non-interactively).",
			currentValue: config.skipPermissions ? "auto-approved" : "prompt",
			values: ["auto-approved", "prompt"],
		},
		{
			id: "ask",
			label: "AskAntigravity tool",
			description:
				"Register the AskAntigravity one-shot delegation tool. off removes it from the model's tool list (provider and models stay, even with the separate pi-ask-antigravity package installed). Takes effect on the next pi start (or /reload).",
			currentValue: config.askTool ? "on" : "off",
			values: ["on", "off"],
		},
		{
			id: "web",
			label: "Web tools",
			description:
				"Register agy_web_search + agy_read_url as Pi tools for ANY provider. Default off: Antigravity sessions already have native web tools, and each call spends Antigravity quota. Takes effect on the next pi start (or /reload).",
			currentValue: config.webTools ? "on" : "off",
			values: ["on", "off"],
		},
		{
			id: "model",
			label: "AskAntigravity model",
			description:
				"AskAntigravity one-shot delegation tool: model used when its caller omits the model param. Callers may override per call; this is only the fallback. flash/pro/gemini, or an exact id. Does not affect the provider model you pick in /model.",
			currentValue: config.defaultModel,
			values: ["flash", "pro", "gemini", "gemini-4-hydrogen"],
		},
		{
			id: "thinking",
			label: "AskAntigravity thinking",
			description:
				"AskAntigravity one-shot delegation tool: thinking tier used when the call names none. Callers may override per call; this is only the fallback. Pro has no Medium; it falls back to nearest.",
			currentValue: config.defaultThinking,
			values: [...THINKING_TIERS],
		},
		{
			id: "bridge",
			label: "Bridge tools",
			description:
				"Which pi tools the MCP bridge exposes to agy. all (default): every pi tool except the core builtins, plus codemode when pi has it active; pi 1.x builtin MCP and tool_search tools and codemode ride the proxied pair, and the builtins (read, ls, grep, find, edit, write, bash) are declared directly so long commands ride the poll machinery. mcp: pi-mcp-adapter tools, pi 1.x builtin MCP and tool_search tools + skills. codemode: the codemode tool + info/call pair only (pi's codemode tool must be active, e.g. --tools codemode). none: no pi tools (an active approval gate still runs the listener gate-only).",
			currentValue: config.bridgeTools,
			values: [...BRIDGE_TOOLS],
		},
		{
			id: "turn-cap",
			label: "Turn time cap",
			description:
				"Max minutes for ONE agy turn before the bridge kills it. Default: no cap on an interactive pi (abort with Esc), 20 headless. 0 disables; 1-1440 enables the gate. Free type via /agy timeout <minutes|off> or config.json. Takes effect next turn.",
			currentValue: String(config.turnTimeoutMin),
			values: ["0", "1", "5", "10", "15", "30", "60", "120", "360", "720", "1440"],
		},
		{
			id: "digest",
			label: "Context digest",
			description:
				"Ship pi-side context (handoffs, other-provider turns, compactions) to agy when the delta is non-empty. Pure antigravity sessions keep byte-stable prompts.",
			currentValue: config.digest ? "on" : "off",
			values: ["on", "off"],
		},
		{
			id: "system-prompt",
			label: "System prompt",
			description:
				"Prepend pi's system prompt (incl. AGENTS.md files) to new agy conversations; on ACP, mid-session changes ship as update blocks.",
			currentValue: config.systemPrompt ? "on" : "off",
			values: ["on", "off"],
		},
		{
			id: "acp-session-timeout",
			label: "ACP session timeout (ms)",
			description:
				"Timeout in ms for ACP session/new, session/load, and session/close. Default 20000 (20s). Raise only on slow/proxied networks; custom values (1000-300000) can be set in config.json or AGY_ACP_SESSION_TIMEOUT_MS.",
			currentValue: String(config.acp.sessionTimeoutMs),
			values: ["20000", "30000", "45000", "60000", "90000"],
		},
		{
			id: "acp-session-retry",
			label: "ACP session/new retry (advanced)",
			description:
				"WARNING: disabled by default. Retries session/new once on silent timeout while agy acp is alive. Doubles total wait time on dead networks and may not recover if agy's internal socket is wedged.",
			currentValue: config.acp.sessionRetryOnTimeout ? "on" : "off",
			values: ["off", "on"],
		},
	];

	await ui.custom<string | undefined>(
		(host, theme, _kb, done) => {
			const menu = new DialogMenu(
				host,
				theme,
				{
					title: "Antigravity provider",
					subtitle: `Config file: ${configPath()} — changes save when the dialog closes`,
					rows,
					footer: "↑↓ navigate · Enter/Space cycle · Type to search · Esc close",
					onChange: (id, newValue) => {
						if (id === "mode") {
							pending.mode = newValue as AgyMode;
						} else if (id === "readonly") {
							pending.readOnly = newValue === "on";
						} else if (id === "permissions") {
							pending.skipPermissions = newValue === "auto-approved";
						} else if (id === "model") {
							pending.defaultModel = newValue;
						} else if (id === "thinking") {
							pending.defaultThinking = newValue as ThinkingTier;
						} else if (id === "ask") {
							pending.askTool = newValue === "on";
						} else if (id === "web") {
							pending.webTools = newValue === "on";
						} else if (id === "bridge") {
							pending.bridgeTools = newValue as BridgeTools;
						} else if (id === "turn-cap") {
							pending.turnTimeoutMin = Number(newValue);
						} else if (id === "digest") {
							pending.digest = newValue === "on";
						} else if (id === "system-prompt") {
							pending.systemPrompt = newValue === "on";
						} else if (id === "acp-session-timeout") {
							pending.acp = {
								...pending.acp,
								sessionTimeoutMs: Number(newValue),
							};
						} else if (id === "acp-session-retry") {
							pending.acp = {
								...pending.acp,
								sessionRetryOnTimeout: newValue === "on",
							};
						}
					},
				},
				(rowId) => done(rowId),
			);
			return {
				render: (w: number) => menu.render(w),
				invalidate: () => menu.invalidate(),
				handleInput: (data: string) => {
					menu.handleInput(data);
					host.requestRender();
				},
			};
		},
		{ ...DIALOG_OPTIONS, blocked: dialogBlocked("Antigravity provider") },
	);

	if (Object.keys(pending).length === 0) return;
	const nextMode = pending.mode ?? config.mode;
	if (nextMode === "plan") {
		ui.notify(
			"plan cannot be enforced on provider turns (google-antigravity/antigravity-cli#1181); provider plan turns are disabled on ACP too. /agy mode accept-edits.",
			"warning",
		);
		return;
	}

	try {
		const next = saveConfig(pending);
		const changed = [
			pending.mode ? `mode=${next.mode}` : null,
			pending.readOnly !== undefined ? `readOnly=${next.readOnly ? "on" : "off"}` : null,
			pending.skipPermissions !== undefined
				? `permissions=${next.skipPermissions ? "auto-approved" : "prompt"}`
				: null,
			pending.askTool !== undefined ? `AskAntigravity tool=${next.askTool ? "on" : "off"}` : null,
			pending.webTools !== undefined ? `webTools=${next.webTools ? "on" : "off"}` : null,
			pending.defaultModel !== undefined ? `AskAntigravity model=${next.defaultModel}` : null,
			pending.defaultThinking !== undefined ? `AskAntigravity thinking=${next.defaultThinking}` : null,
			pending.bridgeTools !== undefined ? `bridge=${next.bridgeTools}` : null,
			pending.digest !== undefined ? `digest=${next.digest ? "on" : "off"}` : null,
			pending.systemPrompt !== undefined ? `system-prompt=${next.systemPrompt ? "on" : "off"}` : null,
			pending.turnTimeoutMin !== undefined ? `turn cap=${next.turnTimeoutMin === 0 ? "off" : `${next.turnTimeoutMin}m`}` : null,
			pending.acp?.sessionTimeoutMs !== undefined ? `ACP session timeout=${next.acp.sessionTimeoutMs}ms` : null,
			pending.acp?.sessionRetryOnTimeout !== undefined
				? `ACP session/new retry=${next.acp.sessionRetryOnTimeout ? "on" : "off"}`
				: null,
		]
			.filter(Boolean)
			.join(", ");
		ui.notify(`Saved: ${changed}`, "info");
	} catch (err) {
		ui.notify(
			`Failed to save config: ${err instanceof Error ? err.message : String(err)}`,
			"error",
		);
	}
}
