// ACP driver, provider and tool bridge turn contract.

export type DriverState = "idle" | "starting" | "ready" | "running" | "dead";

export interface DriverProfile {
	cwd: string;
	model: string;
	effort?: string;
	mode: string;
	skipPermissions: boolean;

}

export interface DriverTurnRequest extends DriverProfile {
	/** One-shot helper callers cannot execute Pi tool calls or resume a park. */
	noToolParks?: boolean;
	/** Existing ACP session to load. */
	conversationId?: string | null;
	prompt: string;
	/** Native image content blocks. */
	images?: Array<{ data: string; mimeType: string }>;
	/** Pi context delivered as a separate embedded resource. */
	contextBlock?: { uri: string; text: string };
	/** Fresh-session variant for the ACP load-failure path (issue #25): when
	 *  session/load fails and the driver falls back to a new session, it
	 *  swaps prompt/contextBlock for this, so the fresh conversation still
	 *  receives the system prompt and the full bound:false digest instead of
	 *  answering blind. */
	fallback?: { prompt: string; contextBlock?: { uri: string; text: string } };
	/** History-sync lifecycle hooks (ACP only; optional). onSessionBound
	 *  fires after the session is established (new, loaded, reused, or the
	 *  load-failure fresh creation) and before config apply, so the provider
	 *  can persist the binding first. onBeforePrompt fires just before the
	 *  prompt RPC (write-ahead dispatch signal). Both fail the turn when they
	 *  throw: a silent hook failure would checkpoint state the transport
	 *  never confirmed. */
	onSessionBound?: (info: { sessionId: string; reused: boolean; fresh: boolean }) => void | Promise<void>;
	onBeforePrompt?: (info: { sessionId: string }) => void | Promise<void>;
	/** Fired when session/load fails, BEFORE the fresh-session creation, so
	 *  the provider can invalidate and re-prepare without an orphaned
	 *  session. Returning a rebuild input swaps it in as the fresh
	 *  conversation's prompt/contextBlock/images (replacing the fix-3
	 *  fallback swap, which digest mode uses instead); images must carry the
	 *  full rebuild set, since a fresh conversation holds no history. */
	onSessionLoadFailed?: (info: {
		sessionId: string;
		error: unknown;
	}) => { prompt: string; contextBlock?: { uri: string; text: string }; images?: Array<{ data: string; mimeType: string }> } | void;
	signal?: AbortSignal;
	/** Overall turn cap in minutes (default 10). Fractional values are valid
	 *  (tests use sub-minute caps). 0 disables the cap. */
	timeoutMin?: number;
	/** Stdout-inactivity cap in minutes (default 5). 0 disables the cap. */
	inactivityMin?: number;
}

export type AgyUsage = {
	input_tokens?: number;
	output_tokens?: number;
	thinking_tokens?: number;
	cache_read_tokens?: number;
	total_tokens?: number;
};

export type DriverActivity =
	| { type: "text"; delta: string }
	| { type: "thought"; tokens?: number; delta?: string }
	| { type: "tool_start"; stepId?: number; name: string; args: Record<string, unknown>; mcpServer?: string; toolCallId?: string }
	| {
			type: "tool_done";
			stepId?: number;
			name: string;
			args: Record<string, unknown>;
			mcpServer?: string;
			/** ACP only: the protocol toolCallId; pairs done/error with their start. */
			toolCallId?: string;
			output?: string;
			durationSeconds?: number;
			/** Native edit diff from the ACP tool call. */
			diff?: { path: string; oldText?: string; newText: string };
	  }
	| { type: "tool_error"; stepId?: number; name: string; message: string; mcpServer?: string; toolCallId?: string }
	| { type: "usage"; usage: AgyUsage }
	/** Synthetic: injected by the provider when the MCP bridge receives a call
	 *  (G9). Parks the turn: output is expected to stall while pi executes the
	 *  tool, so the driver suspends its idle/overall timers. */
	| { type: "bridge_call"; callId: string; name: string; args: Record<string, unknown> };

export interface TurnOutcome {
	conversationId?: string;
	status: "OK" | "ERROR" | "UNKNOWN";
	response: string;
	error?: string;
	usage?: AgyUsage;
	finished: boolean;
	aborted: boolean;
	/** An attempted submission is not proof of receipt. */
	promptAttempted?: boolean;
	/** ACP returned a PromptResponse or a definitive pre-execution rejection. */
	promptTerminal?: boolean;
	/** The RPC was sent, but ACP explicitly declined it before work began. */
	promptRejected?: boolean;
}

export interface TurnHandle {
	readonly noToolParks?: boolean;
	id: string;
	/** Resolves when the turn settles (result event, exit, abort, recycle). */
	outcome: Promise<TurnOutcome>;
	/** Pull the next activity. Resolves null once the activity stream closes. */
	next(): Promise<DriverActivity | null>;
	/** Inject a synthetic activity (bridge inbox). No-op after settle. */
	pushExternal(activity: DriverActivity): void;
}

export interface DriverSnapshot {
	state: DriverState;
	pid?: number;
	conversationId?: string;
	stats: {
		spawns: number;
		turns: number;
		reused: number;
		recycles: number;
		lastRecycleReason?: string;
		recycleReasons: Record<string, number>;
	};
	lifecycle: string[];

	engine?: "acp";
	acp?: {
		sessionId?: string;
		prompts: number;
		sessionsCreated: number;
		sessionsLoaded: number;
		kills: number;
		serverVersion?: string;
		/** Connections beyond the first this driver process made = server
		 *  restarts (Gate D kills + stale-exit replacements). */
		reconnects: number;
		/** From the initialize handshake agentInfo block. */
		agentName?: string;
		agentTitle?: string;
		/** Gate B watch: true once this server process sent usage/token fields
		 *  in any session/update frame. /agy doctor surfaces it when true and
		 *  stays silent otherwise. */
		usageSeen: boolean;
	};
}

/** Provider-facing contract of the official ACP driver. */
export interface TurnDriver {
	readonly state: DriverState;
	readonly activeHandle: TurnHandle | null;
	run(request: DriverTurnRequest): Promise<TurnHandle>;
	/** Re-attach to the active turn (pi toolUse continuation). */
	reentry(): TurnHandle | null;
	/** Resume turn timers after a parked G9 round-trip settles. */
	kickIdle(): void;
	set onTurnEnd(fn: ((outcome: TurnOutcome) => void) | undefined);
	snapshot(): DriverSnapshot;
	close(reason: "recycle" | "shutdown", cause?: string): Promise<void>;
}
