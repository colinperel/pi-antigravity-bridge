// Takeover decision for a fresh dispatch: does this pass ship the user's own
// prompt, or re-open the session with a synthetic takeover, and what history
// must that takeover carry? Pure: the provider supplies the transcript and
// binding facts, acts on the plan (dispatch, logging, settle), and owns the
// latches and stores. Prompt text and digest rendering live in
// prompt-digest.ts.
//
// The shapes (retry tails are a toolResult or assistant message with no user
// input, nothing late, and no foreign result at the tail):
// - resume (issue #8): pi's retry dropped the failed attempt and a bound
//   conversation holds the task history; re-open it with RESUME_PROMPT
//   instead of the unretryable "no user message" error.
// - bound takeover: the same, but the window since the trusted watermark (or
//   the confirmed sync checkpoint) holds turns agy did not produce; that
//   window ships in the bound digest under BOUND_HANDOFF_RESUME_PROMPT.
// - fresh takeover: a retry tail with NO bound conversation (e.g. a mid-turn
//   failover from another provider) seeds a fresh conversation from the full
//   fresh-mode digest under HANDOFF_RESUME_PROMPT.
// - compaction takeover: the fresh shape right after session_compact rotated
//   the binding (or with a summary in the transcript); the summary leads the
//   digest under COMPACTION_RESUME_PROMPT.
// In sync handoff mode every takeover rides the sync coordinator instead, so
// the settle leaves a checkpoint; its prompts depend on whether the plan
// continues the bound conversation or rebuilds a fresh one.

import type { Message } from "@earendil-works/pi-ai";
import { checkpointMessageEnd, type SessionSyncState } from "./history-sync.js";
import {
	BOUND_HANDOFF_RESUME_PROMPT,
	COMPACTION_RESUME_PROMPT,
	HANDOFF_RESUME_PROMPT,
	RESUME_PROMPT,
	findLastCompactionIdx,
	windowHasForeignTurns,
} from "./prompt-digest.js";

export type HandoffKind = "prompt" | "resume" | "bound-takeover" | "fresh-takeover" | "compaction-takeover";

export interface HandoffInput {
	/** The projected transcript of this pass. */
	messages: Message[];
	/** The dispatch carries user input: prompt text or images, steers included. */
	hasUserInput: boolean;
	/** Late or stranded tool results ride this dispatch. */
	hasLateResults: boolean;
	/** The transcript tail is a tool result confirmed to belong to another
	 *  store or conversation: no synthetic prompt may re-open around it. */
	tailIsForeignResult: boolean;
	/** The session has a bound agy conversation. */
	bound: boolean;
	ephemeral: boolean;
	/** The one-shot compaction latch is armed on an unbound session. */
	compactionHandoff: boolean;
	/** Trusted digest watermark: 0 when the stored boundary did not match. */
	watermark: number;
	/** Present when sync handoff mode owns takeovers (ACP, `handoff: sync`,
	 *  not latched to digest): the session's sync record and the tool results
	 *  excluded from outbound history. */
	sync?: { state?: SessionSyncState; excluded?: ReadonlySet<Message> };
}

export interface HandoffPlan {
	kind: HandoffKind;
	/** Bound retry tail: plain resume or bound takeover. */
	resume: boolean;
	/** Bound takeover: the resume window holds turns agy did not produce. */
	foreignResume: boolean;
	/** End of the confirmed sync checkpoint when the trusted watermark is 0
	 *  (sync records zero it by contract): it bounds a bound resume window
	 *  and the window of any digest dispatch over the sync record. */
	digestWatermark: number;
	/** Synthetic takeover prompt; undefined ships the user's own prompt. */
	prompt: string | undefined;
	/** The digest window includes the trailing messages and pins the latest
	 *  user request: the takeover prompt points at that history. */
	carriesHistory: boolean;
	/** The digest ships even with `config.digest` off: it is the only carrier
	 *  of history agy never saw (compaction handoff or a history takeover). */
	forcesDigest: boolean;
	/** Prompt for a bound takeover whose ACP session/load fails into a fresh
	 *  conversation: it must not claim agy's own history. */
	loadFailurePrompt: string | undefined;
	/** Sync takeover prompts by destination: a rebuilt (fresh) conversation
	 *  gets the seeding wording, a continued one the bound wording. */
	syncPrompts: { fresh: string; bound: string } | undefined;
}

/** Synthetic prompt per kind on the digest flow; "prompt" ships the user's own. */
const TAKEOVER_PROMPTS: Record<HandoffKind, string | undefined> = {
	prompt: undefined,
	resume: RESUME_PROMPT,
	"bound-takeover": BOUND_HANDOFF_RESUME_PROMPT,
	"fresh-takeover": HANDOFF_RESUME_PROMPT,
	"compaction-takeover": COMPACTION_RESUME_PROMPT,
};

export function planHandoff(input: HandoffInput): HandoffPlan {
	const { messages, watermark } = input;
	const lastRole = messages[messages.length - 1]?.role;
	const retryTail =
		!input.hasUserInput &&
		!input.hasLateResults &&
		!input.tailIsForeignResult &&
		(lastRole === "toolResult" || lastRole === "assistant");
	const resume = retryTail && input.bound;
	// A zero watermark (an untrusted boundary) has no known window and keeps
	// the plain resume unless a sync checkpoint bounds it.
	const syncCheckpointEnd =
		watermark === 0 && input.sync?.state
			? checkpointMessageEnd(messages, input.sync.state, input.sync.excluded)
			: undefined;
	const foreignResume =
		resume &&
		(watermark > 0
			? windowHasForeignTurns(messages, watermark)
			: syncCheckpointEnd !== undefined && windowHasForeignTurns(messages, syncCheckpointEnd));
	const freshResume = !input.ephemeral && retryTail && !input.bound;
	const hasCompactionSummary = findLastCompactionIdx(messages) >= 0;
	const compactionResume = freshResume && (input.compactionHandoff || hasCompactionSummary);
	const syncTakeover = input.sync !== undefined && (resume || freshResume);
	const kind: HandoffKind = resume
		? foreignResume
			? "bound-takeover"
			: "resume"
		: compactionResume
			? "compaction-takeover"
			: freshResume
				? "fresh-takeover"
				: "prompt";
	const carriesHistory = freshResume || foreignResume;
	return {
		kind,
		resume,
		foreignResume,
		digestWatermark: syncCheckpointEnd ?? watermark,
		prompt: TAKEOVER_PROMPTS[kind],
		carriesHistory,
		forcesDigest: input.compactionHandoff || carriesHistory,
		loadFailurePrompt: foreignResume ? HANDOFF_RESUME_PROMPT : undefined,
		syncPrompts: syncTakeover
			? {
					fresh:
						input.compactionHandoff || hasCompactionSummary
							? COMPACTION_RESUME_PROMPT
							: windowHasForeignTurns(messages, 0)
								? HANDOFF_RESUME_PROMPT
								: RESUME_PROMPT,
					bound: foreignResume ? BOUND_HANDOFF_RESUME_PROMPT : RESUME_PROMPT,
				}
			: undefined,
	};
}
