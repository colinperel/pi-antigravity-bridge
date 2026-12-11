// pi-antigravity-bridge - extension entry point.
//
// Registers Gemini (via the agy CLI) as a pi model provider so it shows up in
// the /model picker as antigravity/gemini-*. When selected, pi routes each turn
// through streamSimple, which feeds the persistent stream-json driver process
// and streams the agent text back into pi's TUI.
//
// Architectural wall (cannot be worked around - see PLAN.md):
//   agy runs its OWN closed tool loop against --add-dir. pi's read/write/edit/
//   bash tools never fire. Tool activity is surfaced as thinking events
//   ("[agy tool: editing foo.ts]") for visibility, but the edits already landed
//   on disk and pi's inline diff review does not engage.
//
// /agy command: full runtime config surface (engine, mode, permissions,
// bridge tools, model, thinking, digest, system prompt) plus doctor,
// authentication instructions, patch-cleanup, and session clear; registered
// from src/commands.ts, settings menu in src/settings-menu.ts. Config persists to
// <agentDir>/antigravity-bridge/config.json so toggles survive restarts.

import { randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import {
	type ExtensionAPI,
	type ExtensionUIContext,
	createBashToolDefinition,
	createEditToolDefinition,
	createWriteToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import {
	entriesFromRaw,
	FALLBACK_MODELS,
	loadModelCatalogRaw,
	refreshModelCatalog,
	toPiModel,
	type AgyModelEntry,
} from "../src/models.js";
import {
	APPROVAL_PARK_MS,
	POLL_TOOL_NAME,
	ToolRoundTrips,
	WrapperReplay,
	createStreamSimple,
	defaultEscalateAfterMs,
	formatEscalatedAck,
	answerPoll,
	rotateSessionOnCompaction,
	sessionKey,
	type HistoryDelivery,
	type NativeDisplayEvent,
} from "../src/provider.js";
import { handoffToast } from "../src/handoff-toast.js";
import { collectNativeFileOps, compactionSpanEntries } from "../src/native-fileops.js";
import { preemptParkedTurnForCompaction } from "../src/compaction-preempt.js";
import { PollRunFolder, type PollRunData } from "../src/poll-fold.js";
import {
	createShadowTool,
	stripMarkerFields,
	bashSettingsOptions,
	type AnyToolDefinition,
	type GatePolicy,
} from "../src/approval-gate.js";
import { detectPermissionGateExtensions, resolveGateMode } from "../src/approval-detect.js";
import {
	hookScriptSource,
	removeGateHooks,
	gateHooksStaged,
	sessionGateDir,
	stageGateHooks,
	sweepWorkspaceGateGroups,
} from "../src/approval-hook.js";
import { StreamDriver } from "../src/driver.js";
import { AcpDriver } from "../src/acp/driver.js";
import { removeStagedAgyHome, stageAgyHome, sweepStagedAgyHomes, writeOwnBridgeEntry } from "../src/acp/home.js";
import { cleanupManagedAcpInstall } from "../src/acp/setup.js";
import { createAgySetupOffer } from "../src/agy-setup.js";
import { ensureQueuedMessagesDefaults } from "../src/queued-messages.js";
import type { TurnDriver, TurnOutcome } from "../src/driver-types.js";
import { configPath, configWarningsMessage, loadConfig, logsDir, migrateStaleDigestDefault, removeLegacyAcpBin, saveConfig, type BridgeTools, type Engine } from "../src/config.js";
import { agyMissingMessage, isAgyInstalled, resolveAgyBinary, savedEngineMessage, shouldOfferEnginePicker, shouldWarnStreamJson, showEnginePicker, showStreamJsonWarning, streamJsonKeptMessage, streamJsonSavePatch } from "../src/engine-picker.js";
import { agyVersionVerdict, agyUpdateMessage, checkAgyCliVersion, MIN_AGY_ACP_VERSION, MIN_AGY_VERSION, MIN_GEMINI_DIR_VERSION, probeGeminiDirFlag, resolveStreamHomeMode } from "../src/agy-version.js";
import { SubagentRoster } from "../src/subagent-roster.js";
import { listAgyTasks, tailAgyTaskLog } from "../src/tasks.js";
import { agyConversationDir } from "../src/agy-paths.js";
import { armBackgroundWatch, rearmPlansFromEntries, type BackgroundWatchEntry, type BackgroundWatchHandle } from "../src/background-watch.js";
import { redactText } from "../src/redact.js";
import { createDailyLogger } from "../src/daily-log.js";
import { registerAskAntigravityTool, toolModelsFromRaw } from "../src/ask-tool.js";
import { registerWebTools } from "../src/web-tools.js";
import { CATALOG_SCOPE_HEADER, sweepStaleBridgeDirs, TOKEN_HEADER } from "../src/mcp-server.js";
import {
	registerBridgeServer,
	healBridgeSuppression,
	sweepStaleBridgeServers,
} from "../src/mcp-registration.js";
import {
	approvalHookScriptPath,
	bridgeRealm,
	liveSessionId,
	type BridgeEndpoint,
	type RealmSession,
} from "../src/runtime.js";
import {
	ACTIVATE_SKILL_TOOL_NAME,
	activateSkillSchema,
	catalogSummary,
	findSkillByName,
	readModelInvocableSkill,
	skillsFromLoaded,
	type PiSkillLike,
	type SkillLite,
} from "../src/skills.js";
import { mapAgyToolToNative } from "../src/native-tools.js";
import {
	CALL_TOOL_NAME,
	TOOL_INFO_TOOL_NAME,
	bridgeCallToolDef,
	bridgeToolInfoDef,
	bridgedPiTools,
	formatBridgeToolInfo,
	parseBridgeCallRequest,
	partitionBridgeTools,
	proxiedBridgeTools,
	codemodeCatalog,
	serializeToolSchema,
} from "../src/bridge-catalog.js";
import { Type } from "typebox";
import { patchStatus } from "../src/patch-cleanup.js";
import { registerAgyCommand } from "../src/commands.js";
import { withDialogLock } from "../src/dialog-lock.js";

export default async function (pi: ExtensionAPI): Promise<void> {
	// Acquire (or validate) the process realm before any side effects so an
	// in-place /reload over an incompatible pre-upgrade runtime fails closed
	// with a restart-required error instead of spawning a second store writer.
	const realm = bridgeRealm();
	const store = realm.store;
	// Per-factory UI reference so child session_shutdown never clears the
	// parent's UI context.
	let activeUi: ExtensionUIContext | null = null;
	ensureQueuedMessagesDefaults({ onlyIfDirExists: true });

	// Claim the AskAntigravity tool for this process. pi-ask-antigravity (if also
	// installed) checks this in-process flag OR the bridge's package.json on disk
	// and defers. See that extension's isBridgeInstalled().
	(globalThis as Record<symbol, unknown>)[Symbol.for("pi-antigravity-bridge:active")] = true;

	const binary = resolveAgyBinary();

	// Seed the picker before startup selection. Hosts without refreshModels
	// still discover on load; a missing CLI never empties the picker.
	// loadModelCatalogRaw serves a short-TTL cache (<agentDir>/antigravity-bridge/
	// models-cache.json) so reloads are instant and only re-spawn in the
	// background when stale. Derive both catalogs from the same raw text
	// (provider's slugified Gemini entries + the tool's family/version/tier
	// entries).
	const raw = await loadModelCatalogRaw(binary);
	const discovered = entriesFromRaw(raw);
	const toolModels = toolModelsFromRaw(raw);
	let usingFallback = discovered.length === 0;
	const entries = usingFallback ? [...FALLBACK_MODELS] : discovered;
	// Engine latched at load: /agy engine takes effect on the next pi start
	// (documented). Everything below resolves from THIS value - per-call
	// config reads would let a mid-session flip leave ToolRoundTrips,
	// kickIdle, and reentry pointing at the other engine (round-7 finding).
	const engine: Engine = loadConfig().engine;
	// Engine switching requires a restart, so the catalog-time engine read is
	// authoritative for input advertising. Both engines accept images: ACP
	// rides native content blocks; stream-json stages user attachments to
	// temp files and the prompt points the model at them (prompt-images.ts).
	const modelInput: Array<"text" | "image"> = ["text", "image"];
	const registrationModels = () => entries.map((e) => ({
		...toPiModel(e, modelInput),
		label: engine === "acp" ? "Antigravity · ACP" : "Antigravity · CLI",
	}));

	// failAll reasons the bridge treats as routine (turn end / shutdown
	// sweep), not faults. Shared by the emitters below and the mcpLog
	// classifier so the substring match cannot drift from the text.
	const FAIL_REASON_TURN_END = "antigravity turn ended with an unresolved pi tool call";
	const FAIL_REASON_SHUTDOWN = "antigravity session shut down";

	// Daily file log: every sink below feeds <configRoot>/extensions-data/
	// estebanforge/pi-antigravity-bridge/logs/<YYYY-MM-DD>.ndjson, where
	// configRoot is dirname(getAgentDir()) (see
	// src/daily-log.ts). Fire-and-forget, secrets redacted, old days pruned.
	// Support flow: "attach the last days' files from that dir".
	const fileLog = createDailyLogger({ dir: logsDir() });
	// Warn tier = user-facing: the default file log keeps ONLY errors (zero
	// routine disk traffic), so a warn that never reaches the UI is lost.
	// Every warn toasts here instead; AGY_DEBUG=1 restores the full file
	// trail. Silent exceptions: deliberate aborts (pi already shows
	// "Operation aborted") and connection exits (the turn's own error block
	// carries real crashes). call-tool-fail needs no exclusion here: its tier
	// is debug or error, never warn. No UI (headless): warn text falls back
	// to stderr.
	const rawFileLog = fileLog.log.bind(fileLog);
	fileLog.log = (event, data, level) => {
		rawFileLog(event, data, level);
		if (level !== "warn") return;
		if (event.startsWith("abort:") || event === "connection-exited") return;
		const d = (data ?? {}) as Record<string, unknown>;
		let text: string;
		if (event === "round-trip-fail") {
			text = `Bridge tool call failed: ${String(d.name ?? "tool")} (${String(d.reason ?? "unknown")})`;
		} else if (event.startsWith("stall:")) {
			text = "Antigravity stalled with no output; the turn was stopped";
		} else if (event.startsWith("timeout:")) {
			text = "Antigravity turn timed out";
		} else if (event.startsWith("exit:") && event !== "exit:0") {
			text = "Antigravity process exited unexpectedly";
		} else if (event === "turn-error") {
			text = `Antigravity turn issue: ${String(d.reason ?? "unknown")}`;
		} else if (event === "session-store-flush-error") {
			text = `Failed to persist Antigravity session bindings: ${String(d.error ?? "unknown")}`;
		} else {
			text = `Antigravity warning: ${event}`;
		}
		if (activeUi) activeUi.notify(text, "warning");
		else console.error(`[antigravity-bridge] ${text}`);
	};
	fileLog.log(
		"extension-load",
		{ engine, models: entries.length, fallback: usingFallback, bridge: loadConfig().bridgeTools, askTool: loadConfig().askTool, webTools: loadConfig().webTools },
		"info",
	);

	// MCP bridge handle, declared early: the ACP engine reads the bridge port
	// at session/new / session/load time.
	let mcpHandle: BridgeEndpoint | null = null;
	let currentSessionManager: unknown;
	// The owning session's cwd (ctx.cwd). pi recreates the runtime for a
	// resumed session in that session's cwd without chdir-ing the process, so
	// process.cwd() can name a different checkout than the session's.
	let sessionCwd: string | undefined;
	// This session's private approval-gate staging dir: sessions sharing the
	// process may resolve different gate verdicts (per-workspace detection),
	// so none may stage into, remove, or load another's hooks file.
	const gateDir = sessionGateDir(randomBytes(8).toString("hex"));
	let lastConversationId: string | undefined;
	let lastDelivery: HistoryDelivery | undefined;
	let realmSession: RealmSession | null = null;
	// Loaded model-invocable skill upper bound: Pi's before_agent_start supplies
	// the mutable systemPromptOptions shared across all before_agent_start handlers.
	// Hold options pending until all before_agent_start handlers finish, snapshot
	// them on agent_start (awaited by Pi before the first model request), and clear
	// published eligibility on agent_end so idle windows and earlier
	// before_agent_start handlers on the next turn cannot see prior-turn skills.
	// Retries/continuations within the same run fire agent_start without a new
	// before_agent_start and re-publish the finalized snapshot from that run.
	// Before the first completed turn setup, no skills are exposed
	// (pi.getCommands() drops disableModelInvocation and cannot prove loaded
	// eligibility). Disk checks may revoke eligibility, never grant it.
	let pendingSystemPromptOptions: { skills?: unknown } | null = null;
	let hasPendingSystemPromptOptions = false;
	let activeTurnSkills: SkillLite[] | null = null;
	let lastRunSkills: SkillLite[] | null = null;
	const clearEligibleSkills = (): void => {
		pendingSystemPromptOptions = null;
		hasPendingSystemPromptOptions = false;
		activeTurnSkills = null;
		lastRunSkills = null;
	};
	const getEligibleSkills = (): SkillLite[] => (activeTurnSkills ? activeTurnSkills.slice() : []);
	pi.on("before_agent_start", (event) => {
		activeTurnSkills = null;
		lastRunSkills = null;
		const opts = (event as { systemPromptOptions?: { skills?: unknown } }).systemPromptOptions;
		pendingSystemPromptOptions = opts && typeof opts === "object" ? opts : null;
		hasPendingSystemPromptOptions = true;
	});
	pi.on("agent_start", () => {
		if (hasPendingSystemPromptOptions) {
			const snapshot = Array.isArray(pendingSystemPromptOptions?.skills)
				? skillsFromLoaded(pendingSystemPromptOptions.skills as PiSkillLike[])
				: [];
			activeTurnSkills = snapshot;
			lastRunSkills = snapshot;
			pendingSystemPromptOptions = null;
			hasPendingSystemPromptOptions = false;
			return;
		}
		activeTurnSkills = lastRunSkills;
	});
	pi.on("agent_end", () => {
		activeTurnSkills = null;
	});
	// Session-only visibility overrides; never change either application's MCP config.
	const hiddenBridgeTools = new Set<string>();
	const getBridgeTools = () => bridgedPiTools(pi.getAllTools(), pi.getActiveTools(), loadConfig().bridgeTools, hiddenBridgeTools, engine);
	// Staged gate hooks do not stop agy's own request_permission path, so when
	// true the ACP driver stops letting skipPermissions auto-allow it.
	let stagedMode: ReturnType<typeof resolveGateMode> = "off";
	// Set while a required approval gate is not staged; provider turns are
	// refused until the shadows are registered (fail closed).
	let gateUnavailable: string | undefined;
	let managedAcpCleanupRan = false;
	let legacyConfigCleanupRan = false;
	let digestMigrationRan = false;
	let legacyConfigCleanupFailed = false;
	let legacyEnvAcpWarningShown = false;
	let legacyFileAcpWarningShown = false;
	let agySetupOffer: (() => Promise<void>) | null = null;
	let agyMissingWarned = false;
	let agyVersionWarned = false;
	let agyVersionMessage = "";
	// Two turn engines behind one contract: `agy acp` (default for new
	// installs) and the stream-json `agy` CLI
	// (fallback). Neither spawns anything until its first turn.
	// ACP log routing: only genuine failures reach stderr. Routine lifecycle
	// (driver-created, spawn, session-new, ...) stays in the driver's
	// #lifecycle ring buffer, visible via /agy doctor. An unfiltered sink fired
	// console.error at extension load ("driver-created"), before any UI exists,
	// and leaked raw driver lines into the terminal on every startup.
	const acpFailures = new Set([
		"start-failed", "spawn-error", "parse-error", "write-failed",
		"mode-apply-failed", "timeout", "stall", "auth-required",
		"session-load-failed-creating-fresh", "connection-exited", "cancel-failed",
		"unsupported-server-request", "session-op-timeout", "session-new-retry",
	]);
	const streamDriver = new StreamDriver();
	streamDriver.gateDir = gateDir;
	// Mirror the stream driver's lifecycle ring into the daily file log
	// (spawn/exit/abort/stall/recycle). The ACP driver reaches the same file
	// through acpLog below.
	streamDriver.log = (msg, data) => {
		// Level classification mirrors acpLog's failure set: stalls, aborts,
		// timeouts and nonzero exits are the "what broke" greps (warn);
		// turn-start is the per-turn skeleton (info); everything else is
		// verbose-only (debug, needs AGY_DEBUG).
		const failed =
			msg.startsWith("timeout:") ||
			msg.startsWith("stall:") ||
			msg.startsWith("abort:") ||
			(msg.startsWith("exit:") && msg !== "exit:0");
		const level = failed ? "warn" : msg === "turn-start" ? "info" : "debug";
		fileLog.log(msg, data, level);
	};
	// --- Isolated stream-json MCP home (issue #14) ----------------------------
	// ACP has isolated its MCP view since the private-home work. stream-json
	// spawned against the GLOBAL config, where every session's pi-bridge-<pid>
	// entry is visible to every agy on the machine - and agy hot-reloads the
	// watched config, so the ask-tool suppression dances cannot protect
	// long-lived provider sessions. When the CLI parses --gemini_dir, each
	// stream-json child gets a staged home instead: the global servers minus
	// every foreign bridge, plus this session's own entry (enabled - the
	// suppression marker never applies to our own home, a private-home agy
	// does not read the global file at all).
	const agentsRootOverride = Boolean(process.env.AGY_AGENTS_ROOT);
	// The override must gate the PROBE too, not just staging: carriers stage
	// under AGY_AGENTS_ROOT, outside the home's live agents view.
	const streamHomeProbe = engine === "stream-json" && !agentsRootOverride ? await probeGeminiDirFlag(binary) : undefined;
	const homeMode = resolveStreamHomeMode({ engine, agentsRootOverride, probe: streamHomeProbe });
	const streamHome: { isolated: boolean; path: string | undefined; fallbackReason?: string } = {
		isolated: homeMode === "isolated",
		path: undefined,
	};
	if (homeMode === "isolated") {
		if (streamHomeProbe?.unverifiedVersion) {
			fileLog.log("gemini-dir-unverified", { version: streamHomeProbe.version, verifiedFloor: MIN_GEMINI_DIR_VERSION }, "info");
		}
		streamDriver.stagedHome = () => {
			if (streamHome.path) return streamHome.path;
			try {
				streamHome.path = stageAgyHome({
					prefix: "agy-home",
					ownBridge: mcpHandle
						? { pid: process.pid, port: mcpHandle.port, token: mcpHandle.token, tokenHeader: TOKEN_HEADER }
						: undefined,
				});
			} catch (err) {
				fileLog.log("stream-home-stage-failed", { error: String(err) }, "warn");
				// The per-pid --add-dir config is not the stream-json delivery
				// path; restore the global registration so the bridge stays
				// reachable when the staged home is unusable. "none" still skips:
				// no pi tools exposed means nothing to reach.
				if (mcpHandle && loadConfig().bridgeTools !== "none") {
					registerBridgeServer({ pid: process.pid, port: mcpHandle.port, token: mcpHandle.realmToken, tokenHeader: TOKEN_HEADER });
				}
				return undefined;
			}
			return streamHome.path;
		};
		streamDriver.releaseStagedHome = (home) => {
			if (streamHome.path === home) streamHome.path = undefined;
			removeStagedAgyHome(home);
		};
	} else if (homeMode === "override-skip") {
		fileLog.log("stream-home-skipped", { reason: "AGY_AGENTS_ROOT override" }, "info");
	} else if (engine === "stream-json") {
		const version = streamHomeProbe?.version ?? "unknown";
		const why =
			streamHomeProbe?.detail === "timeout"
				? `the agy --gemini_dir probe timed out (agy ${version})`
				: streamHomeProbe?.detail === "spawn-failure"
					? `the agy --gemini_dir probe failed to run (agy ${version})`
					: `agy ${version} refused --gemini_dir`;
		streamHome.fallbackReason = why;
		fileLog.log("gemini-dir-refused", { version, detail: streamHomeProbe?.detail ?? "refused" }, "warn");
	}
	const acpLog = (msg: string, data?: unknown): void => {
		const expectedExit =
			msg === "connection-exited" &&
			(data as { expected?: boolean } | undefined)?.expected === true;
		const level = expectedExit ? "debug" : acpFailures.has(msg) ? "warn" : msg === "turn-start" ? "info" : "debug";
		fileLog.log(msg, data, level);
	};
	const skillCatalogFingerprint = (skills: readonly { name: string; description: string }[]): string =>
		JSON.stringify(skills.map((s) => [s.name, s.description]));
	let servedSkillCatalogSeq = 0;
	let servedSkillCatalogKey: string | undefined;
	const servedSkillCatalogByScope = new Map<string, { seq: number; key: string }>();
	const acpDriver = new AcpDriver({
		bin: binary,
		binArgs: ["acp"],
		isolateHome: true,
		gateDir,
		// Resolved per turn: /agy and AGY_USAGE_ESTIMATE changes apply without
		// a restart. Without this the driver defaults to "estimate" and the
		// config knob (incl. "off") is dead.
		usageEstimate: () => loadConfig().acp.usageEstimate,
		sessionOpTimeoutMs: () => loadConfig().acp.sessionTimeoutMs,
		sessionRetryOnTimeout: () => loadConfig().acp.sessionRetryOnTimeout,
		// ACP request_permission parity with the approval gate: with the gate
		// off, skipPermissions turns auto-allow in the driver. With the gate
		// staged (gateActive) skipPermissions never applies, because the hook
		// does not stop agy's own permission path: approvals.mode allow
		// answers allow, deny answers deny, everything else opens a dialog
		// (esc and headless deny fail-closed) under the shared dialog lock.
		permissionPolicy: () => (loadConfig().approvals.mode === "allow" ? "auto" : "deny"),
		gateActive: () => stagedMode !== "off",
		onPermissionRequest: async (req) => {
			const ui = activeUi;
			if (loadConfig().approvals.mode === "deny" || !ui) return undefined;
			return await withDialogLock(async () => {
				const labels = req.options.map((o) => o.name ?? o.kind ?? o.optionId ?? "?");
				const title = req.toolCall?.title ? `agy requests: ${req.toolCall.title}` : "agy requests permission";
				const picked = await ui.select(title, labels);
				if (picked === undefined) return undefined;
				const idx = labels.indexOf(picked);
				return idx >= 0 ? (req.options[idx]?.optionId ?? undefined) : undefined;
			});
		},
		log: acpLog,
		mcpServers: (scope) => {
			const handle = mcpHandle;
			if (!handle) return [];
			// The bridge 403s any request without the shared-secret header; the
			// stream engine carries it via mcp_config.json, ACP via headers[].
			return [
				{
					name: "pi-bridge",
					type: "http",
					url: `http://127.0.0.1:${handle.port}/mcp`,
					headers: [
						{ name: TOKEN_HEADER, value: handle.token },
						...(scope ? [{ name: CATALOG_SCOPE_HEADER, value: scope }] : []),
					],
				},
			];
		},
		mcpCatalog: {
			desired: () => {
				if (!mcpHandle || loadConfig().bridgeTools === "none") return "[]";
				const skills = getEligibleSkills().filter((s) => readModelInvocableSkill(s.filePath).ok);
				return skillCatalogFingerprint(skills);
			},
			beginSetup: (scope) => {
				// Match mcpServers(scope): whenever the MCP listener is registered
				// (including bridgeTools "none" with an active approval gate), track
				// tools/list by registration scope instead of assuming "[]".
				const hadMcp = Boolean(mcpHandle);
				if (!hadMcp) return () => "[]";
				if (scope) {
					const startSeq = servedSkillCatalogByScope.get(scope)?.seq ?? 0;
					return () => {
						const cur = servedSkillCatalogByScope.get(scope);
						return cur && cur.seq > startSeq ? cur.key : undefined;
					};
				}
				const startSeq = servedSkillCatalogSeq;
				return () => (servedSkillCatalogSeq > startSeq ? servedSkillCatalogKey : undefined);
			},
		},
	});
	// The active engine is resolved from the latched load-time value.
	const activeDriver = (): TurnDriver => (engine === "acp" ? acpDriver : streamDriver);
	// The provider's stream-json slot gets the STREAM driver explicitly - never
	// activeDriver(), or a load-time acp engine would make deps.driver and
	// deps.acpDriver the same object and break the engine identity check.
	const driver = streamDriver;
	// The no-patch pi-tool round-trip store: the MCP bridge parks calls here;
	// the provider emits them as real pi toolUse turns and completes them from
	// the next call's toolResult.
	const roundTrips = new ToolRoundTrips(
		activeDriver,
		(s, d, level) =>
			fileLog.log(
				s,
				d,
				level ?? (s === "round-trip-fail" ? "warn" : "debug"),
			),
		// Delegation tools hold the sync window 120s (issue #6); config adds
		// extra long-running names, re-read per call so edits apply live.
		{
			escalateAfterMs: (name) => defaultEscalateAfterMs(name, loadConfig().escalateLongTools),
			getFence: () => store.currentFence(),
		},
	);
	const replay = new WrapperReplay();
	// Subagent roster: folded from every driver activity (both engines) via
	// the provider; /agy subagents renders it. In-memory, process-lifetime.
	const roster = new SubagentRoster();
	// ACP tool activity is display-only: durable Pi entries with native-looking
	// titles and optional diffs. Unlike a synthetic Pi toolCall this does not
	// re-execute edits, park the turn, or add tool results to model context.
	if (engine === "acp") {
		pi.registerEntryRenderer<NativeDisplayEvent>("agy-native-event", (entry, { expanded }, theme) => {
			const event = entry.data;
			// Collapsed detail: most-specific signal wins (path, command, agy's own
			// display text). The name is NOT a fallback here - it rendered "ls ls"
			// duplication whenever the event carried neither path nor command.
			const firstLine = (value: string | undefined): string | undefined => value?.split(/\r?\n/, 1)[0].trim() || undefined;
			const detail = event?.path ? path.basename(event.path) : firstLine(event?.query) ?? firstLine(event?.command) ?? firstLine(event?.output);
			const status = event?.status === "failed" ? theme.fg("error", "✗") : theme.fg("success", "✓");
			const lines = [`${status} ${theme.fg("toolTitle", event?.name ?? "Antigravity")}${detail ? ` ${theme.fg("muted", detail.slice(0, 160))}` : ""}`];
			if (expanded) {
				if (event?.path) lines.push(theme.fg("dim", event.path));
				if (event?.diff) {
					for (const line of event.diff.split("\n")) {
						const color = line.startsWith("+") ? "toolDiffAdded" : line.startsWith("-") ? "toolDiffRemoved" : "toolDiffContext";
						lines.push(theme.fg(color, line));
					}
				}
				if (event?.output && (!event.diff || event.status === "failed")) lines.push(theme.fg("toolOutput", event.output));
			}
			return new Text(lines.join("\n"), 0, 0);
		});
		// Collapsed poll runs: one ♊︎-marked counted line per consecutive poll
		// burst instead of one entry per poll.
		pi.registerEntryRenderer<PollRunData>("agy-poll-run", (entry, { expanded }, theme) => {
			const run = entry.data;
			const count = run?.count ?? 0;
			const label = `Poll ${run?.target ?? "bridge call"} (x${count}${run?.state === "failed" ? ", failed" : ""})`;
			const lines = [`♊︎ ${theme.fg("toolTitle", POLL_TOOL_NAME)} ${theme.fg("muted", label)}`];
			if (expanded && run) {
				const time = (iso: string): string => new Date(iso).toLocaleTimeString();
				lines.push(theme.fg("dim", `${count} ${count === 1 ? "poll" : "polls"}, ${time(run.firstAt)} → ${time(run.lastAt)}`));
			}
			return new Text(lines.join("\n"), 0, 0);
		});
	}
	let pendingNativeTools = 0;
	const pollRuns = new PollRunFolder();
	const closePollRun = (): void => {
		const settled = pollRuns.flush();
		if (settled) pi.appendEntry<PollRunData>("agy-poll-run", settled);
		setDimStatus("agy-poll", undefined);
	};
	// Footer statuses render muted, matching pi-hostname's dim treatment.
	const setDimStatus = (key: string, text: string | undefined): void => {
		const ui = activeUi;
		if (!ui) return;
		ui.setStatus(key, text === undefined ? undefined : ui.theme.fg("dim", text));
	};
	const onNativeEvent = (event: NativeDisplayEvent): void => {
		if (engine !== "acp") return;
		// Polls are bridge-local (never get a genuine Pi card); the mcpServer
		// tag is unreliable on these frames, so the tool name discriminates.
		if (event.name === POLL_TOOL_NAME) {
			const view = event.callId ? roundTrips.poll(event.callId) : undefined;
			const switched = pollRuns.add(view?.name ?? "unknown call", view?.state ?? "running", new Date());
			if (switched) pi.appendEntry<PollRunData>("agy-poll-run", switched);
			const open = pollRuns.open;
			setDimStatus("agy-poll", open ? `♊︎ bridge_poll_result → ${open.target} (x${open.count})` : undefined);
			return;
		}
		closePollRun();
		if (/^pi-bridge(?:-\d+)?$/.test(event.mcpServer ?? "")) return;
		// MCP calls through our own pi-bridge already have genuine Pi tool cards;
		// only native Antigravity / other MCP events need display-only entries.
		if (event.status === "started") {
			pendingNativeTools++;
			setDimStatus("agy-native", `agy ${event.name}… (${pendingNativeTools})`);
			return;
		}
		pendingNativeTools = Math.max(0, pendingNativeTools - 1);
		if (pendingNativeTools === 0) activeUi?.setStatus("agy-native", undefined);
		// Bound persisted session size; the ACP result and diff may be megabytes.
		// path stays whole: the compaction fileOps (#32) fold it verbatim.
		pi.appendEntry<NativeDisplayEvent>("agy-native-event", {
			...event,
			output: event.output?.slice(0, 4000),
			diff: event.diff?.slice(0, 12000),
			command: event.command?.slice(0, 500),
			query: event.query?.slice(0, 500),
		});
	};
	// Native re-exec only emits for builtins actually active in the session;
	// anything else (or an unknown name) falls back to the wrapper card.
	const nativeActive = (name: string): boolean => {
		try {
			return pi.getActiveTools().includes(name);
		} catch {
			return false;
		}
	};
	// A settled turn cannot answer its parked calls; the driver never sees
	// ToolRoundTrips, so the provider bridges the two here (both engines).
	// The file log records the outcome first: ERROR/aborted turns are the
	// single most useful support signal.
	const onTurnEnd = (outcome: TurnOutcome) => {
		fileLog.log(
			"turn-end",
			// Error text can embed the child's stderr tail; cap it in line with
			// the ACP driver's 200-char stderr slices.
			{ status: outcome.status, error: outcome.error?.slice(0, 500), aborted: outcome.aborted },
			outcome.status === "OK" ? "info" : "warn",
		);
		roundTrips.failAll(FAIL_REASON_TURN_END);
		// Closes a poll run that no display event flushed.
		closePollRun();
		// Stamp live escalations with the ended turn's conversation: the park
		// pass returns before the provider's store.set, so a first-turn park
		// has no other record of where its result must be re-delivered.
		if (outcome.conversationId) {
			lastConversationId = outcome.conversationId;
			roundTrips.stampConversation(outcome.conversationId);
		}
	};
	streamDriver.onTurnEnd = onTurnEnd;
	acpDriver.onTurnEnd = onTurnEnd;
	// Pi's normal footer receives the incremental usage above. Mark the
	// numbers as estimates in the status area too; ACP currently drops the
	// SDK's exact usage metadata before it reaches the client.
	if (engine === "acp") {
		let lastUsageStatus = "";
		// Per-session usage accumulator. Replace-per-message, never sum-per-event:
		// message_update refires with growing totals while an assistant message
		// streams, so adding on every event would double-count.
		const usageByMessage = new Map<number, { input: number; output: number; cacheRead: number }>();
		let usageTurnStart = { calls: 0, input: 0, output: 0, cacheRead: 0 };
		const usageSums = () => {
			let input = 0;
			let output = 0;
			let cacheRead = 0;
			for (const u of usageByMessage.values()) {
				input += u.input;
				output += u.output;
				cacheRead += u.cacheRead;
			}
			return { input, output, cacheRead, calls: usageByMessage.size };
		};
		pi.on("agent_start", () => {
			usageTurnStart = usageSums();
		});
		pi.on("message_update", (event, ctx) => {
			if (!ctx.hasUI || event.message.role !== "assistant" || event.message.provider !== "antigravity" || loadConfig().acp.usageEstimate === "off") return;
			const { input, output, cacheRead } = event.message.usage;
			// AssistantMessage carries no id; the request-start timestamp is the
			// per-inference key and is stable across streaming updates.
			usageByMessage.set(event.message.timestamp, { input, output, cacheRead });
			const sums = usageSums();
			const cacheBase = sums.input + sums.cacheRead;
			const cachePct = cacheBase > 0 ? Math.round((sums.cacheRead / cacheBase) * 100) : 0;
			const status = ctx.ui.theme.fg("dim", `ACP ≈ ${input} in / ${output} out · cache ${cachePct}% · ${sums.calls} calls`);
			if (status !== lastUsageStatus) {
				lastUsageStatus = status;
				ctx.ui.setStatus("agy-usage", status);
			}
		});
		const clearUsageStatus = (_event: unknown, ctx: { hasUI: boolean; ui: ExtensionUIContext }) => {
			const sums = usageSums();
			const turn = {
				calls: sums.calls - usageTurnStart.calls,
				input: sums.input - usageTurnStart.input,
				output: sums.output - usageTurnStart.output,
				cacheRead: sums.cacheRead - usageTurnStart.cacheRead,
			};
			if (turn.calls > 0) {
				const base = turn.input + turn.cacheRead;
				fileLog.log("turn-usage", { ...turn, cachePct: base > 0 ? Math.round((turn.cacheRead / base) * 100) : 0 });
			}
			lastUsageStatus = "";
			if (ctx.hasUI) ctx.ui.setStatus("agy-usage", undefined);
		};
		pi.on("agent_end", (event, ctx) => {
			clearUsageStatus(event, ctx);
			usageByMessage.clear();
			pendingNativeTools = 0;
			closePollRun();
			if (ctx.hasUI) ctx.ui.setStatus("agy-native", undefined);
		});
		pi.on("session_shutdown", (event, ctx) => {
			clearUsageStatus(event, ctx);
			pendingNativeTools = 0;
			if (ctx.hasUI) ctx.ui.setStatus("agy-native", undefined);
		});
	}
	// agy-native background-task watcher (src/background-watch.ts). The
	// provider flags turns that used the WaitMsBeforeAsync shape; at the
	// settled turn end this arms a filesystem watcher over the conversation's
	// task logs and wakes the model when they go quiet. One watcher per
	// conversation; armed/settled pi entries survive /resume so a reload
	// mid-watch re-arms instead of losing the completion notice.
	const backgroundWatchers = new Map<string, BackgroundWatchHandle>();
	let backgroundWatchDisposed = false;
	const sendTaskWake = (content: string): void => {
		if (backgroundWatchDisposed) return;
		try {
			// Custom message at user-role authority: redact secrets, banner and
			// liveness-only wording come from buildTaskWakeContent.
			pi.sendMessage({ customType: "agy-background-task", content: redactText(content), display: true }, { triggerTurn: true, deliverAs: "followUp" });
		} catch {
			// Stale runtime after shutdown won the race; the notice is lost, stay quiet.
		}
	};
	const armConversationWatcher = (conversationId: string, turnStartMs: number, opts?: { armedAt?: number; recordArmed?: boolean }): void => {
		const conversationDir = agyConversationDir(engine, conversationId);
		backgroundWatchers.get(conversationId)?.stop();
		const armedAt = opts?.armedAt ?? Date.now();
		if (opts?.recordArmed !== false) {
			try {
				pi.appendEntry<BackgroundWatchEntry>("agy-background-watch", { kind: "armed", conversationId, turnStartMs, armedAt });
			} catch { /* persistence is best-effort; the in-memory watch still works */ }
		}
		const handle = armBackgroundWatch({
			conversationId,
			conversationDir,
			turnStartMs,
			listTasks: listAgyTasks,
			tail: tailAgyTaskLog,
			onSettle: (result) => {
				try {
					pi.appendEntry<BackgroundWatchEntry>("agy-background-watch", { kind: "settled", conversationId, armedAt, settledAt: Date.now(), taskIds: result.taskIds });
				} catch { /* best-effort */ }
			},
			sendWake: sendTaskWake,
			log: fileLog.log.bind(fileLog),
		});
		backgroundWatchers.set(conversationId, handle);
	};
	// Reload resume: pi wipes extension module state on /new, /resume, /fork
	// and /reload while the agy-side task keeps running. Armed records without
	// a settled twin re-arm; the settled record prevents any double wake.
	pi.on("session_start", (event, ctx) => {
		try {
			const records: Array<{ customType: string; data: unknown }> = [];
			for (const e of ctx.sessionManager.getEntries()) {
				if ("customType" in e && e.customType === "agy-background-watch") {
					records.push({ customType: e.customType, data: (e as { data?: unknown }).data });
				}
			}
			for (const plan of rearmPlansFromEntries(records)) {
				if (!backgroundWatchers.has(plan.conversationId)) {
					armConversationWatcher(plan.conversationId, plan.turnStartMs, { armedAt: plan.armedAt, recordArmed: false });
					fileLog.log("background-watch-rearm", { conversation: plan.conversationId, armedAt: plan.armedAt }, "info");
				}
			}
		} catch (err) {
			fileLog.log("background-watch-sweep-error", { error: err instanceof Error ? err.message : String(err) }, "warn");
		}
	});
	// Bindings must reach disk before the host exits (headless/print modes
	// exit right after session_shutdown).
	pi.on("session_shutdown", (_event, ctx) =>
		store.flush().catch((err) => {
			if (!ctx.hasUI) activeUi = null;
			fileLog.log("session-store-flush-error", { error: err instanceof Error ? err.message : String(err) }, "warn");
		}),
	);
	// Session keys whose bound agy conversation was rotated on session_compact
	// so the next turn starts a fresh backend conversation and ships the
	// compaction summary once (even when config.digest is disabled).
	const pendingCompactionHandoff = new Set<string>();
	const handoffGeneration = new Map<string, number>();
	let handoffSeq = 0;
	pi.on("session_shutdown", () => {
		backgroundWatchDisposed = true;
		for (const handle of backgroundWatchers.values()) handle.stop();
		backgroundWatchers.clear();
		pendingCompactionHandoff.clear();
		handoffGeneration.clear();
	});
	pi.on("session_before_compact", async (event) => {
		try {
			// Native ACP activity lives only in display entries the summarizer
			// never sees; fileOps is what carries it into the summary (#32).
			// Only this compaction's span: older entries belong to earlier
			// summaries. Older peer builds may omit branchEntries despite the type (#32).
			collectNativeFileOps(
				compactionSpanEntries(event.branchEntries ?? [], event.preparation.firstKeptEntryId),
				event.preparation.fileOps,
			);
		} catch (err) {
			fileLog.log("native-fileops-error", { error: err instanceof Error ? err.message : String(err) }, "warn");
		}
		try {
			// A parked turn can only be unparked by the continuation the
			// summarizer itself blocks, so close it before the summary runs (#33).
			const preempted = await preemptParkedTurnForCompaction(activeDriver(), roundTrips, {
				log: (msg, data, level) => fileLog.log(msg, data, level ?? "info"),
			});
			if (preempted && activeUi) {
				activeUi.notify(
					"Compaction interrupted a parked agy turn; its tool results will be re-sent to the next agy conversation.",
					"warning",
				);
			}
		} catch (err) {
			fileLog.log(
				"compaction-preempt-error",
				{ error: err instanceof Error ? err.message : String(err) },
				"warn",
			);
		}
	});
	pi.on("session_compact", (_event, ctx) => {
		try {
			// Shape-cast as in model_select below: tolerate pi builds whose dts
			// omits getSessionId.
			const sm = ctx.sessionManager as { getSessionId?: () => string };
			const sid = sm.getSessionId?.();
			const key = sessionKey(sid ? { sessionId: sid } : undefined, ctx.cwd, engine);
			const rotated = rotateSessionOnCompaction(store, key, pendingCompactionHandoff);
			if (rotated) {
				handoffGeneration.set(key, ++handoffSeq);
				fileLog.log("session-compact-rotate", { key, previousConversation: rotated }, "info");
			}
		} catch (err) {
			fileLog.log("session-compact-rotate-error", { error: err instanceof Error ? err.message : String(err) }, "warn");
		}
	});
	// Model-switch handoff toast: entering an unbound antigravity model
	// mid-session opens a fresh agy conversation on the next turn; the
	// digest re-delivers pi-side context into it. UI only.
	pi.on("model_select", (event, ctx) => {
		try {
			const msg = handoffToast({
				api: event.model?.api,
				digestEnabled: loadConfig().digest,
				source: event.source,
				bound: (() => {
					// Shape-cast as in the session_compact handler above: tolerate pi
					// builds whose dts omits getSessionId.
					const sm = ctx.sessionManager as { getSessionId?: () => string };
					const sid = sm.getSessionId?.();
					const key = sessionKey(sid ? { sessionId: sid } : undefined, ctx.cwd, engine);
					return store.get(key) !== null;
				})(),
				hasContext: ctx.sessionManager
					.getEntries()
					.some((e) => (e as { type?: string }).type === "message"),
			});
			if (msg && ctx.hasUI) ctx.ui.notify(msg, "info");
		} catch (err) {
			fileLog.log("handoff-toast-error", { error: err instanceof Error ? err.message : String(err) }, "warn");
		}
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		acpDriver,
		roundTrips,
		replay,
		nativeActive,
		onNativeEvent,
		onHistoryDelivered(delivery, key) {
			const sid = liveSessionId(currentSessionManager);
			if (!delivery.takeover || !sessionCwd || key !== sessionKey(sid ? { sessionId: sid } : undefined, sessionCwd, engine)) return;
			lastDelivery = delivery;
			if (delivery.trimmed) {
				activeUi?.notify("Antigravity resumed with recent context. Some history was trimmed to fit.", "info");
			}
		},
		onNativeBackground: (info) => armConversationWatcher(info.conversationId, info.turnStartMs),
		roster,
		gateUnavailable: () => gateUnavailable,
		pendingCompactionHandoff,
		hasActiveTool: (name) => pi.getActiveTools().includes(name),
		engine,
		cwd: () => sessionCwd,
		log: fileLog.log.bind(fileLog),
	});

	const joinRealm = () =>
		realm.join({
			sessionId: () => liveSessionId(currentSessionManager),
			streamSimple,
			hasActiveTurn: () => (engine === "acp" ? acpDriver.activeHandle !== null : streamDriver.activeHandle !== null),
			conversationId: () =>
				(engine === "acp" ? acpDriver.snapshot().conversationId : streamDriver.snapshot().conversationId)
				?? lastConversationId,
		});

	pi.registerProvider("antigravity", {
		name: "Antigravity (agy)",
		baseUrl: "agy-bridge://antigravity",
		apiKey: "not-used",
		api: "agy-bridge",
		models: registrationModels(),
		async refreshModels({ signal, allowNetwork, force }: { signal: AbortSignal; allowNetwork: boolean; force?: boolean }) {
			// Pi also invokes this hook for cache-only startup and registration.
			if (!allowNetwork) return registrationModels();
			const catalog = await refreshModelCatalog(binary, { signal, force });
			if (catalog && !signal.aborted) {
				// The driver, /agy and AskAntigravity retain these array references.
				entries.splice(0, entries.length, ...catalog.entries);
				toolModels.splice(0, toolModels.length, ...toolModelsFromRaw(catalog.raw));
				usingFallback = false;
			}
			return registrationModels();
		},
		// pi-ai's provider registry is process-global and every session's factory
		// call registers again: register the realm's stable dispatcher so each
		// call routes to its own session's streamSimple.
		streamSimple: realm.streamSimple,
	});

	registerAgyCommand(pi, {
		entries,
		store,
		get usingFallback() { return usingFallback; },
		driver,
		acpDriver,
		engine,
		getMcpPort: () => mcpHandle?.port ?? null,
		gateStatus: () => {
			if (gateUnavailable) return "unavailable (provider blocked)";
			if (stagedMode === "off") return "off";
			return mcpHandle && gateHooksStaged(gateDir) ? stagedMode + " (hooks staged)" : "unavailable (hooks or listener missing)";
		},
		lastDelivery: () => lastDelivery,
		streamIsolated: streamHome.isolated,
		bridgeTools: getBridgeTools,
		hiddenBridgeTools,
		fileLog,
		roster,
		pendingCompactionHandoff,
		clearHandoffsThrough: (snapshot, cutoff) => {
			for (const key of snapshot) {
				if ((handoffGeneration.get(key) ?? 0) <= cutoff) {
					pendingCompactionHandoff.delete(key);
					handoffGeneration.delete(key);
				}
			}
		},
		currentHandoffSeq: () => handoffSeq,
		checkAgySetup,
		setActiveUi: (ui) => {
			activeUi = ui;
		},
	});

	// AskAntigravity tool: one-shot delegation to agy (ported from
	// pi-ask-antigravity). When both extensions are installed, the bridge wins
	// and pi-ask-antigravity registers nothing (its load-time defer guard
	// detects this package via import.meta.resolve). Opt-out: askTool=false
	// (config file, AGY_ASK_TOOL, /agy ask, or the picker) skips registration
	// entirely - users who want only the provider keep a clean tool list.
	// Note: the active flag below is set regardless of askTool, so
	// pi-ask-antigravity keeps deferring even then: off means NO delegation
	// tool from either package, not a fallback to pi-ask-antigravity.
	if (loadConfig().askTool) await registerAskAntigravityTool(pi, toolModels, fileLog.log.bind(fileLog), { gateDir });
	// Web tools are opt-in (config.webTools, default off): Antigravity sessions
	// already have native web tools; these serve NON-Antigravity providers.
	if (loadConfig().webTools) registerWebTools(pi, { log: fileLog.log.bind(fileLog) });

	// Display-only wrapper tool: the provider emits mutating agy steps as
	// toolCalls against it (never re-executed - execute() replays the output
	// agy already recorded). Empty description on purpose: no model should
	// call it, it exists so pi renders proper toolCall/toolResult cards.
	// It must stay active, since pi executes only active tools and the
	// provider's emitted calls would otherwise fail "not found", but
	// prepareLoadout leaves its declaration out of every model request and
	// model-only exposure keeps it out of codemode's callable catalog.
	pi.registerTool({
		name: "antigravity",
		label: "Antigravity",
		description: "",
		exposure: "model-only",
		prepareLoadout: () => ({ hiddenDeclarations: ["antigravity"] }),
		parameters: Type.Object({
			tool: Type.String({ description: "agy tool name that produced this step." }),
			key: Type.String({ description: "Internal replay key. Do not fabricate." }),
		}),
		execute: async (_toolCallId, params) => {
			const key = (params as { key?: string }).key ?? "";
			const output = replay.take(key) ?? `(no recorded output for ${key})`;
			return { content: [{ type: "text", text: output }], details: { replay: true } };
		},
	});

	function offerSetup(ui: ExtensionUIContext, explicit = false): void {
		if (agySetupOffer && explicit) {
			ui.notify(`CLI setup was already offered in this session. ${agyMissingMessage()}`, "info");
		}
		agySetupOffer ??= createAgySetupOffer({
			ui,
			binaryOverride: process.env.AGY_BIN || undefined,
			missingMessage: agyMissingMessage,
			log: (event, data, level) => fileLog.log(event, data, level),
		});
		void agySetupOffer();
	}

	// Availability checks never block bridge startup. The setup offer owns
	// prompting, deduplication, and failure containment.
	async function checkAgySetup(ctx: { ui: ExtensionUIContext; mode: string }, selectedEngine: Engine, explicit = false): Promise<void> {
		try {
			if (!isAgyInstalled(binary)) {
				if (ctx.mode === "tui") {
					offerSetup(ctx.ui, explicit);
				} else if (!agyMissingWarned) {
					agyMissingWarned = true;
					console.error(`[antigravity-bridge] ${agyMissingMessage()}`);
				}
				return;
			}
			if (agyVersionWarned) {
				// The installer no-ops on an existing install, so re-offering it
				// on an explicit re-check would toast a false "installed" (issue #19).
				if (explicit && ctx.mode === "tui") ctx.ui.notify(agyVersionMessage, "warning");
				return;
			}
			const rawCheck = await checkAgyCliVersion(binary);
			const floor = selectedEngine === "acp" ? MIN_AGY_ACP_VERSION : MIN_AGY_VERSION;
			const check = agyVersionVerdict(rawCheck.raw, floor);
			if (check.status !== "unsupported") return;
			agyVersionWarned = true;
			agyVersionMessage = agyUpdateMessage(check.version ?? rawCheck.raw, floor);
			if (ctx.mode === "tui") {
				ctx.ui.notify(agyVersionMessage, "warning");
			} else console.error(`[antigravity-bridge] ${agyVersionMessage}`);
		} catch (err) {
			fileLog.log("agy-version-check", { error: String(err) }, "warn");
		}
	}

	// MCP tool bridge: expose pi's tools to agy over localhost Streamable HTTP.
	// Calls park in the provider's round-trip store and complete through pi's
	// normal toolUse loop (native cards, permissions, hooks) - no patch, no
	// privileged API. Started on session_start, torn down on session_shutdown.
	pi.on("session_start", async (event, ctx) => {
		lastDelivery = undefined;
		currentSessionManager = ctx.sessionManager;
		sessionCwd = ctx.cwd;
		realmSession ??= joinRealm();
		if (ctx.hasUI) activeUi = ctx.ui;
		// First-run engine picker: ask once, on the first interactive start,
		// which turn engine to use. Skipped headless (ctx.mode !== "tui"),
		// when AGY_ENGINE is set, or once any config file exists (any save -
		// even of an unrelated knob - means the user has been here before).
		// esc = decide later: nothing is written, the picker reappears next
		// start. Like /agy engine, the choice applies on the next start
		// (drivers wire at load). The await intentionally runs before the
		// bridge startup below: on a genuine first run the modal blocks input
		// anyway, so the delay is invisible.
		let setupEngine = engine;
		if (event.reason === "startup" && ctx.mode === "tui" && shouldOfferEnginePicker(configPath())) {
			// Best-effort, like the legacy-patch notice below: a picker failure
			// (mid-prompt TUI teardown, resize races) must never take down the
			// rest of session_start - the MCP bridge startup included. The
			// default engine keeps working untouched.
			try {
				const picked = await showEnginePicker(ctx.ui);
				if (picked) {
					// Consent gate: a first-run stream-json pick gets the same
					// warning as every other path before it persists anything.
					let chosen: Engine | undefined = picked;
					if (picked === "stream-json") {
						const verdict = await showStreamJsonWarning(ctx.ui);
						if (verdict === undefined) {
							// Decide later: nothing persisted, this session runs the
								// acp default, the picker re-asks next start.
							ctx.ui.notify("Stream-json not confirmed; this session runs the acp default. Decide later with /agy engine.", "info");
							chosen = undefined;
						} else {
							chosen = verdict === "acp" ? "acp" : "stream-json";
							if (chosen === "stream-json") ctx.ui.notify(streamJsonKeptMessage(), "warning");
						}
					}
					if (chosen) {
						setupEngine = chosen;
						saveConfig(streamJsonSavePatch(chosen, chosen === "stream-json"));
						ctx.ui.notify(savedEngineMessage(chosen), "info");
					}
				}
			} catch (err) {
				fileLog.log("engine-picker", { error: String(err) }, "warn");
				console.error(`[antigravity-bridge] engine picker failed: ${String(err)}`);
			}
		}
		// stream-json consent migration (google-antigravity/antigravity-cli#1890):
		// existing installs resolved to stream-json (the legacy silent fallback or
		// an old explicit choice) see the warning once; esc re-asks next start,
		// exactly like the first-run picker. AGY_ENGINE=stream-json skips the
		// modal: typing the env var is the explicit act. The switch persists for
		// the next start (drivers wire at load), like /agy engine.
		try {
				const cfg = loadConfig();
				if (
				(event.reason === "startup" || event.reason === "resume") &&
					ctx.mode === "tui" &&
					process.env.AGY_ENGINE === undefined &&
					shouldWarnStreamJson(cfg.engine, cfg.streamJsonAcknowledged)
				) {
					const verdict = await showStreamJsonWarning(ctx.ui);
					if (verdict === "keep") {
						saveConfig(streamJsonSavePatch("stream-json", true));
						ctx.ui.notify(streamJsonKeptMessage(), "warning");
					} else if (verdict === "acp" && loadConfig().mode !== "plan") {
						saveConfig(streamJsonSavePatch("acp", true));
						ctx.ui.notify(savedEngineMessage("acp"), "info");
					} else if (verdict === "acp") {
						// Plan mode blocks ACP: refuse without persisting so the
						// modal re-asks once the mode allows the switch.
						ctx.ui.notify("mode is plan; provider plan turns are disabled on ACP. /agy mode accept-edits first.", "warning");
					}
				}
			} catch (err) {
				fileLog.log("streamjson-warning", { error: String(err) }, "warn");
				console.error(`[antigravity-bridge] stream-json warning failed: ${String(err)}`);
			}
		// The retired acp.bin key heals itself in the config file; the env var
		// lives outside our reach, so it is the only case that still warns.
		// Independent once-flags: a failed cleanup must never suppress the
		// env-var warning (or vice versa) for the rest of the process.
		if (!legacyConfigCleanupRan) {
			legacyConfigCleanupRan = true;
			try {
				removeLegacyAcpBin();
			} catch (err) {
				legacyConfigCleanupFailed = true;
				fileLog.log("legacy-acp-config-cleanup", { error: String(err) }, "error");
			}
		}
		// One-time digest-default migration (issue #25): a config saved before
		// the default flip carries digest:false as a bare default, silently
		// keeping mid-session context handoffs off. Best-effort like the
		// cleanup above: a failure must never block session_start.
		if (!digestMigrationRan) {
			digestMigrationRan = true;
			try {
				const migrated = migrateStaleDigestDefault().migrated;
				fileLog.log("digest-default-migration", { migrated }, migrated ? "info" : "debug");
				if (migrated && ctx.hasUI) {
					ctx.ui.notify(
						"digest was still off from an older default; enabled it (keeps context visible on model switches). Keep it off with /agy digest off.",
						"info",
					);
				}
			} catch (err) {
				fileLog.log("digest-default-migration", { error: String(err) }, "warn");
			}
		}
		if (!legacyEnvAcpWarningShown && process.env.AGY_ACP_BIN?.trim()) {
			legacyEnvAcpWarningShown = true;
			const msg = "AGY_ACP_BIN is set but no longer used; turns run \"agy acp\" from the CLI. Remove it from your shell config, then start a new terminal.";
			if (ctx.hasUI) ctx.ui.notify(msg, "warning");
			else console.error(`[antigravity-bridge] ${msg}`);
		}
		if (!legacyFileAcpWarningShown && legacyConfigCleanupFailed) {
			legacyFileAcpWarningShown = true;
			const msg = `Couldn't remove the old "bin" setting from ${configPath()} (details in the bridge log). Delete the "bin" line under "acp" by hand; turns run "agy acp" from the CLI.`;
			if (ctx.hasUI) ctx.ui.notify(msg, "warning");
			else console.error(`[antigravity-bridge] ${msg}`);
		}
		// A hand editor never runs /agy: surface parse fallbacks where they
		// happen (issue #23). Headless sessions keep the stderr record.
		const configWarnings = loadConfig().parseWarnings;
		if (configWarnings?.length) {
			const msg = configWarningsMessage(configWarnings);
			if (ctx.hasUI) ctx.ui.notify(msg, "warning");
			else console.error(`[antigravity-bridge] ${msg}`);
		}
		if (!managedAcpCleanupRan) {
			managedAcpCleanupRan = true;
			try {
				const cleanup = cleanupManagedAcpInstall();
				if (cleanup.removedBuilds.length > 0) fileLog.log("legacy-acp-cleanup", cleanup, "info");
			} catch (err) {
				fileLog.log("legacy-acp-cleanup", { error: String(err) }, "warn");
			}
		}
		void checkAgySetup(ctx, setupEngine);
		// Legacy cleanup: users who ran the old consent-gated patcher still
		// carry pi.invokeTool in their installed pi. Inert, but tell them once
		// and offer /agy patch-cleanup. Never auto-edits the install.
		try {
			if (!loadConfig().patchCleanupNotified && patchStatus().present) {
				// Flag after surfacing, not before: headless sessions log to
				// stderr (ctx.ui.notify is a no-op without a UI), so the notice
				// is never silently dropped.
				const msg =
					"Your pi install still carries the old pi.invokeTool patch. It is unused and harmless; a pi update also removes it. To restore the original files from the backup now: /agy patch-cleanup";
				if (ctx.hasUI) ctx.ui.notify(msg, "info");
				else console.error(`[antigravity-bridge] ${msg}`);
				saveConfig({ patchCleanupNotified: true });
			}
		} catch {
			/* detection is best-effort */
		}
		// Bridge failure logger. Routine lifecycle (listening,
		// bridge-config-written/removed, closed) is normal startup/teardown
		// traffic: toasting it every session, or pinning it via stderr in
		// headless mode, was noise. Only genuine failures surface - as a
		// warning toast (ctx.ui.notify, ephemeral) or stderr when headless.
		// Per-turn success events (list-tools / call-tool) stay silent.
		const mcpLog = (s: string, d?: unknown) => {
			const failures = new Set([
				"http-error", "bridge-config-write-failed", "call-tool-fail",
				"transport-error", "handleRequest-error", "request-error",
				"request-handler-error", "unauthorized",
			]);
			// Daily file log gets every bridge event (call-tool/list-tools
			// traffic included - it is how a parked round-trip is traced); the
			// filters below only decide what reaches the user. Bridge calls
			// start/end at info (one record per tool call, the fragile-path
			// skeleton); list-tools and startup chatter stay verbose.
			// Routine abort traffic (failAll on turn end / session shutdown
			// answers every parked call with an error) is not a fault: debug
			// only. Any other call-tool-fail is a real rejection (e.g. "no
			// active antigravity turn" from a client that should not see the
			// bridge) and lands at error tier - default mode records errors
			// only, so this is the sole durable trace of the incident.
			const detail = (d as { msg?: string } | undefined)?.msg ?? "";
			const routineAbort =
				s === "call-tool-fail" &&
				(detail.includes(FAIL_REASON_TURN_END) || detail.includes(FAIL_REASON_SHUTDOWN));
			const level = !failures.has(s)
				? s === "call-tool" || s === "call-tool-ok"
					? "info"
					: "debug"
				: routineAbort
					? "debug"
					: s === "call-tool-fail"
						? "error"
						: "warn";
			fileLog.log(s, d, level);
			if (routineAbort) return;
			if (!failures.has(s)) return;
			const msg = `[antigravity-bridge mcp] ${s}${d !== undefined ? " " + JSON.stringify(d) : ""}`;
			if (ctx.hasUI) ctx.ui.notify(msg, "warning");
			else console.error(msg);
		};
		// Sweep crashed sessions even when the bridge is disabled.
		sweepStaleBridgeServers();
		sweepStaleBridgeDirs();
		sweepStagedAgyHomes();
		// Start the bridge unless the user turned it off. No patch gate, no
		// consent flow: calls route through pi's normal toolUse loop. The
		// approval gate rides the same listener, so an active gate keeps it
		// running even with bridgeTools "none" (no pi tools are listed):
		// hiding pi tools from agy must never un-gate agy's native tools.
		const bridgeMode: BridgeTools = loadConfig().bridgeTools;
		// One resolution per session_start: the staging block below must gate
		// on the SAME verdict, or a mid-start flip leaves the gate unstaged
		// while gateUnavailable says pending (every turn refused until restart).
		const gateMode = resolveGateMode(
			loadConfig().approvals.gateMode,
			detectPermissionGateExtensions({ cwd: ctx.cwd }),
		);
		clearEligibleSkills();
		if (mcpHandle) return; // already running (reload re-fires session_start)
		gateUnavailable = gateMode === "off" ? undefined : "approval gate not staged yet";
		if (bridgeMode === "none" && gateMode === "off") return; // user opted out
		const listTools = (ctx?: { scope?: string }) => {
			// /mcp and pi.setActiveTools() update the same live catalog. ACP gets
			// this endpoint through session/new or session/load; no global config write.
			const mode = loadConfig().bridgeTools;
			const authorized = getBridgeTools();
			const codemode = mode === "codemode" ? codemodeCatalog(authorized) : null;
			const { direct } = partitionBridgeTools(authorized);
			const directDefs = codemode
				? codemode.direct
				: direct.map((t) => ({
						name: t.name,
						description: t.description ?? t.name,
						inputSchema: serializeToolSchema(t.parameters),
					}));
			const tools = directDefs;
			const proxiedForInfo = proxiedBridgeTools(authorized, mode);
			if (mode !== "none" && proxiedForInfo.length > 0) {
				tools.push(bridgeToolInfoDef(proxiedForInfo), bridgeCallToolDef());
			}
			const skills =
				mode !== "none" ? getEligibleSkills().filter((s) => readModelInvocableSkill(s.filePath).ok) : [];
			if (skills.length > 0 && mode !== "none") {
				tools.push({
					name: ACTIVATE_SKILL_TOOL_NAME,
					description: `Activate a pi Agent Skill by name. Catalog:\n${catalogSummary(skills)}`,
					inputSchema: activateSkillSchema(skills) as object,
				});
			}
			// Bridge-local, like activate_skill: answered from the escalation
			// registry without a pi round-trip. Pairs with the STILL RUNNING
			// early-ack that keeps slow calls under agy's ~180s request deadline.
			tools.push({
				name: POLL_TOOL_NAME,
				description:
					"Fetch the result of a long-running bridge tool call that answered STILL RUNNING with a callId. The poll blocks up to 110 seconds for the result; call it again immediately if it still reports running.",
				inputSchema: {
					type: "object",
					properties: { callId: { type: "string", description: "callId from the STILL RUNNING answer" } },
					required: ["callId"],
				},
			});
			const catalogKey = skillCatalogFingerprint(skills);
			servedSkillCatalogKey = catalogKey;
			servedSkillCatalogSeq += 1;
			if (ctx?.scope) {
				const prev = servedSkillCatalogByScope.get(ctx.scope);
				servedSkillCatalogByScope.set(ctx.scope, { seq: (prev?.seq ?? 0) + 1, key: catalogKey });
				if (servedSkillCatalogByScope.size > 256) {
					const oldest = servedSkillCatalogByScope.keys().next().value;
					if (oldest !== undefined) servedSkillCatalogByScope.delete(oldest);
				}
			}
			return tools;
		};
		// activate_skill never round-trips through pi: the bridge answers it
		// directly by reading the SKILL.md (pi has no skill tool to execute).
		const bridgeOnToolCall = (
			callId: string,
			name: string,
			args: Record<string, unknown>,
			signal: AbortSignal,
		) => {
			// Bridge-local, like activate_skill: answered from the escalation
			// registry, never parked into pi.
			if (name === POLL_TOOL_NAME) {
				const wanted = typeof args.callId === "string" ? args.callId : "";
				mcpLog("poll-tool", { callId: wanted });
				return answerPoll(roundTrips, wanted, signal, mcpLog);
			}
			if (name === TOOL_INFO_TOOL_NAME) {
				const proxied = proxiedBridgeTools(getBridgeTools(), loadConfig().bridgeTools);
				return Promise.resolve(formatBridgeToolInfo(proxied, args.names));
			}
			const dispatchPiTool = (targetName: string, targetArgs: Record<string, unknown>) =>
				roundTrips.onToolCall(callId, targetName, targetArgs, signal).then((r) => {
					// Early-ack: answer the HTTP request before agy's ~180s client
					// deadline with a poll handle; pi keeps executing meanwhile.
					if (!("escalated" in r)) return r;
					mcpLog("call-tool-escalated", { name: targetName, callId: r.callId });
					return formatEscalatedAck(r);
				});
			if (name === CALL_TOOL_NAME) {
				const parsed = parseBridgeCallRequest(args, getBridgeTools());
				if (!parsed.ok) {
					return Promise.resolve({ content: [{ type: "text", text: parsed.error }], isError: true });
				}
				return dispatchPiTool(parsed.name, parsed.args);
			}
			if (name !== ACTIVATE_SKILL_TOOL_NAME) {
				// Direct calls by tool name stay authorized so cached schemas from
				// earlier sessions still work, while disabled/hidden tools stay blocked.
				if (!getBridgeTools().some((tool) => tool.name === name)) {
					return Promise.resolve({ content: [{ type: "text", text: `Pi tool ${name} is not active or not exposed to Antigravity` }], isError: true });
				}
				return dispatchPiTool(name, args);
			}
			const wanted = typeof args.name === "string" ? args.name : "";
			const skill = loadConfig().bridgeTools !== "none" ? findSkillByName(getEligibleSkills(), wanted) : undefined;
			if (!skill) {
				return Promise.resolve({
					content: [{ type: "text", text: `Error: unknown skill: ${wanted || "(none given)"}` }],
					isError: true,
				});
			}
			const read = readModelInvocableSkill(skill.filePath);
			return Promise.resolve({
				content: [
					{
						type: "text",
						text: read.ok ? `${read.body}\n\n[skill resources dir: ${skill.dir}]` : `Error: ${read.error}`,
					},
				],
				isError: !read.ok,
			});
		};
		const r = await realmSession.attachBridge(
			{
				listTools,
				onToolCall: bridgeOnToolCall,
				onApproval: (ticket, payload) => roundTrips.onApproval(ticket, payload),
			},
			mcpLog,
		);
		if (r.ok && r.handle) {
			mcpHandle = r.handle;
			// Entries a crashed delegation left suppressed are healed here,
			// but only when no live delegation is in
			// flight anywhere (marker-aware heal). A blind re-enable used to
			// un-hide the bridge during another session's active delegation.
			// Global-config hygiene runs on BOTH engines: a crashed stream-json
			// session must not leave dead-pid entries or stuck suppression flags
			// for the next one.
			if (r.first) healBridgeSuppression();
			// ACP supplies the bridge per-session (session/new | session/load).
			// stream-json skips the global file entirely when the isolated home
			// is active (issue #14): this session's bridge rides the staged
			// config instead, so no other agy on the machine can see or call it.
			// bridgeTools "none" skips it too: with no pi tools exposed, a global
			// entry would only announce the listener to agy processes the user
			// opted out of; the gate needs no registration (its hook rides the
			// session's own add-dir).
			if (engine === "stream-json" && !streamHome.isolated && bridgeMode !== "none") {
				if (r.first) {
					registerBridgeServer({
						pid: process.pid,
						port: r.handle.port,
						token: r.handle.realmToken,
						tokenHeader: TOKEN_HEADER,
					});
				}
			} else if (streamHome.path) {
				// Bridge enabled after the home was staged without one: refresh
				// the staged copy directly. agy reads the home once at spawn;
				// the running child sees it on its next start.
				try {
					writeOwnBridgeEntry(streamHome.path, { pid: process.pid, port: r.handle.port, token: r.handle.token, tokenHeader: TOKEN_HEADER });
				} catch (err) {
					fileLog.log("stream-home-entry-failed", { error: String(err) }, "warn");
				}
			}
			if (streamHome.fallbackReason) {
				// Isolation degraded to the legacy global path: say so once.
				const msg = `[antigravity-bridge] ${streamHome.fallbackReason}; using the global MCP registration (issue #14 isolation unavailable).`;
				if (ctx.hasUI) ctx.ui.notify(msg, "warning");
				else console.error(msg);
			}
			// --- Approval gate (docs/TODO.md 2.5) ------------------------------
			// agy native tool calls pass through a pi-side approval: a PreToolUse
			// hook parks in the bridge, the provider emits a shadow toolUse, and
			// pi's permission extensions gate it like any native call. Off until
			// enabled (auto = on only when a third-party gate extension exists).
			{
				const cfg = loadConfig();
				const mode = gateMode;
				stagedMode = mode;
				if (mode !== "off" && engine === "acp") {
					// Staged-home hook delivery is probe-verified on agy 1.5.12
					// only (issue #18); older ACP builds may not honor it. Warn
					// so a silently inert gate is at least visible in the log.
					const cli = await checkAgyCliVersion(resolveAgyBinary());
					if (cli.status === "ok" && agyVersionVerdict(cli.raw, "1.5.12").status === "unsupported") {
						fileLog.log("approval-gate-agy-version-unverified", { version: cli.raw }, "warn");
					}
				}
				if (mode === "dedicated") {
					// The explicit antigravity_approve variant is planned; until it
					// ships, dedicated stages the same shadow tools. Say so, so the
					// config value never lies silently.
					fileLog.log("approval-dedicated-as-shadow", {}, "warn");
				}
				// Legacy cleanup (issue #5): 1.6.x staged the gate into the shared
				// workspace hooks.json, where standalone IDE/CLI sessions load it.
				// Staging now lives in the session-private add-dir; sweep groups left
				// behind by dead sessions from the old scheme. Live sessions' and
				// foreign groups are never touched. Each session sweeps its own
				// workspace: agy loads that workspace's hooks, and a resumed
				// session's differs from the process cwd.
				const sweptLegacy = sweepWorkspaceGateGroups(ctx.cwd);
				if (sweptLegacy > 0) fileLog.log("approval-workspace-swept", { swept: sweptLegacy }, "info");
				if (mode === "off") {
					// Gate off: drop this session's private hooks file.
					const unstaged = removeGateHooks(gateDir);
					if (unstaged.wrote) fileLog.log("approval-unstaged", unstaged, "info");
				} else {
					// Script: per-realm file; 0600 because the realm token is
					// embedded (peer review 2026-09-07). Re-stage idempotently so
					// a partial failure on an earlier session never leaves the
					// gate un-staged while gateActive is true.
					const scriptPath = approvalHookScriptPath();
					fs.mkdirSync(path.dirname(scriptPath), { recursive: true, mode: 0o700 });
					fs.writeFileSync(
						scriptPath,
						hookScriptSource({
							port: r.handle.port,
							token: r.handle.realmToken,
							deadlineMs: APPROVAL_PARK_MS,
						}),
						{ mode: 0o600 },
					);
					// Private per-session staging (issue #5 isolation): the gate group
					// goes into the gate dir that ONLY this session's agy receives.
					const staged = stageGateHooks(gateDir, {
						port: r.handle.port,
						token: r.handle.realmToken,
						scriptPath,
						parkBudgetMs: APPROVAL_PARK_MS,
					});
					fileLog.log("approval-staged", { mode, script: scriptPath, ...staged }, staged.wrote ? "info" : "debug");

					// Shadow bases: factory twins of pi's own builtins (public API).
					// pi.getAllTools() is unusable here: it returns ToolInfo, which
					// strips execute. Marker calls never execute; non-marker calls
					// delegate to the twins, so behavior matches the standard
					// builtins. The shadow replaces bash for EVERY model, so the
					// twin gets the same shellCommandPrefix/shellPath settings pi
					// gives its own bash (session-level bash-operations overrides
					// are still not inherited; documented in README).
					const gateCwd = ctx.cwd;
					const bases: Record<string, AnyToolDefinition> = {
						bash: createBashToolDefinition(gateCwd, bashSettingsOptions(pi)) as unknown as AnyToolDefinition,
						write: createWriteToolDefinition(gateCwd) as unknown as AnyToolDefinition,
						edit: createEditToolDefinition(gateCwd) as unknown as AnyToolDefinition,
					};
					const askMode = cfg.approvals.mode;
					const policy: GatePolicy = async ({ tool, params, ctx }) => {
						if (askMode === "allow") return { allow: true };
						if (askMode === "deny") {
							return { allow: false, reason: `blocked by approval gate (mode: deny): ${tool}` };
						}
						const extCtx = ctx as { hasUI?: boolean; ui?: Pick<ExtensionUIContext, "confirm"> } | undefined;
						if (!extCtx?.hasUI || typeof extCtx.ui?.confirm !== "function") {
							return { allow: false, reason: `approval gate: no UI to approve ${tool} (headless)` };
						}
						const what =
							typeof params.command === "string"
								? params.command
								: typeof params.path === "string"
									? params.path
									: JSON.stringify(stripMarkerFields(params)).slice(0, 200);
						// Dialog lock: parallel agy tool approvals queue up instead of
						// clobbering the live dialog (which silently loses the approval).
						// Capture the narrowed method: TS drops the guard's narrowing
						// inside the deferred closure.
						const uiConfirm = extCtx.ui.confirm.bind(extCtx.ui);
						const ok = await withDialogLock(() =>
							uiConfirm(`agy ${tool}?`, what, { timeout: APPROVAL_PARK_MS }),
						);
						return ok ? { allow: true } : { allow: false, reason: `declined in pi (agy ${tool})` };
					};
					const handle = r.handle;
					for (const [name, base] of Object.entries(bases)) {
						pi.registerTool(
							createShadowTool(base, policy, { verifyTicket: (t) => handle.approvals.has(t) }),
						);
					}
					// The park is wired ONLY after the shadows are registered: an
					// approval toolUse must never dispatch to the REAL builtin and
					// execute locally.
					roundTrips.approvalPark = handle.approvals;
					gateUnavailable = undefined;
				}
			}
		} else {
			if (gateUnavailable) gateUnavailable = `MCP listener failed: ${r.reason}`;
			console.error(`[antigravity-bridge] MCP tool bridge disabled: ${r.reason}`);
		}
	});
	pi.on("session_shutdown", async () => {
		// The UI is going away; a later auth-url must fall back to stderr
		// instead of toasting into a dead UI (where it would be lost).
		activeUi = null;
		currentSessionManager = undefined;
		sessionCwd = undefined;
		clearEligibleSkills();
		const h = mcpHandle;
		mcpHandle = null;
		try {
			// "recycle", NOT "shutdown": pi fires session_shutdown on /new, /resume
			// and /fork (docs/extensions.md session lifecycle), not only on process
			// exit. The drivers are process-lifetime singletons; closing them with
			// "shutdown" latched them permanently and every later turn failed with
			// "ACP driver is shut down." (regression 2026-09-07). Recycle kills the
			// connection now; the next turn respawns it. event.reason is
			// deliberately ignored: recycle is correct even on real process exit
			// ("quit") - the connection kill is identical and nothing runs after.
			await streamDriver.close("recycle", "session shutdown");
			await acpDriver.close("recycle", "session shutdown");
			roundTrips.failAll(FAIL_REASON_SHUTDOWN);
			await h?.close();
			hiddenBridgeTools.clear();
		} finally {
			// Leaving the realm revokes this session's route; only the last session
			// to leave tears down the shared listener and per-realm artifacts.
			await realmSession?.leave();
			realmSession = null;
		}
	});
}
