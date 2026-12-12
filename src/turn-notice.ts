// Settled-turn notice classification. agy can end a turn `end_turn` and
// stream an account or login failure as agent text; the provider settles
// such a response as a pi error instead of a successful reply. Each notice
// family owns its detector (quota-notice.ts, auth-state.ts,
// executor-notice.ts); this module is
// the one place that decides their order and gates, so every settle path
// (the main turn, the late redelivery run, the detached steer run)
// classifies alike.

import { authErrorMessage, detectAuthNotice } from "./auth-state.js";
import { detectExecutorNotice, executorAfterToolsErrorMessage, executorErrorMessage, executorNoticeStatus } from "./executor-notice.js";
import { detectQuotaNotice, detectStrictQuotaNotice, quotaAfterToolsErrorMessage, quotaErrorMessage, type QuotaNotice } from "./quota-notice.js";

export interface SettledNotice {
	/** `turn-error` log reason. */
	reason: "quota-exhausted" | "auth-expired" | "backend-notice";
	/** pi errorMessage; its wording decides pi-ai retryability. */
	errorMessage: string;
	/** Extra structured fields for the turn-error log line. */
	log: Record<string, unknown>;
	/** A possibly effectful tool ran before the notice: agy received and
	 *  acted on the prompt, so its input counts as delivered (settle the
	 *  watermark, drop steer recovery) and nothing may replay it. */
	afterEffectfulTool: boolean;
}

export interface SettledNoticeInput {
	/** Settled driver response. */
	response: string;
	/** The turn ran thinking or tool activity. */
	sawActivity: boolean;
	/** The dispatch ran a tool that may have side effects (anything but a
	 *  native file read, see isNativeReadActivity): a retry could repeat
	 *  them. */
	sawEffectfulTool?: boolean;
	/** Text streamed after the last non-text activity of the dispatch. */
	tailText?: string;
}

/** Classify an OK-settled response. Quota first (retryable, so provider
 *  failover fires; after a possibly effectful tool ran in the dispatch,
 *  quota and backend notices fail explicitly instead, because a retry
 *  re-sends the request and repeats the tool's side effects; native file
 *  reads are exempt), then auth (fail-fast: login is a human action), then
 *  backend notices (retryable, upstream 1.21.5, issue #50: a transient
 *  executor failure streamed as `⚠` notice text; its required `⚠` shape
 *  never occurs in real prose, so it needs no post-activity variant).
 *
 *  After thought/tool activity (upstream 1.20.2, issue #43) only the agy
 *  quota signature reclassifies, checked against the post-activity tail and
 *  the full response (a stray activity after the notice wipes the tail).
 *  A notice preceded by prose in the same post-activity text run misses the
 *  start anchor and stays a reply: scanning for the signature anywhere would
 *  reclassify real quota prose. The auth detector carries its vendor gate on
 *  every turn in the fork, so it needs no post-activity variant. */
export function classifySettledNotice(input: SettledNoticeInput): SettledNotice | undefined {
	const tail = input.tailText ?? "";
	const afterEffectfulTool = input.sawEffectfulTool === true;
	const quota: QuotaNotice | undefined = input.sawActivity
		? detectStrictQuotaNotice(tail) || detectStrictQuotaNotice(input.response)
		: detectQuotaNotice(input.response);
	if (quota) {
		// After a tool ran, a retry or failover re-sends the request and the
		// work is redone: surface an explicit, non-retryable failure instead.
		return input.sawEffectfulTool
			? { reason: "quota-exhausted", errorMessage: quotaAfterToolsErrorMessage(quota), log: { resetsIn: quota.resetsIn ?? null, afterTools: true }, afterEffectfulTool }
			: { reason: "quota-exhausted", errorMessage: quotaErrorMessage(quota), log: { resetsIn: quota.resetsIn ?? null }, afterEffectfulTool };
	}
	const texts = input.sawActivity ? [tail, input.response] : [input.response];
	const auth = texts.some((t) => detectAuthNotice(t) || executorNoticeStatus(t) === "UNAUTHENTICATED");
	if (auth) return { reason: "auth-expired", errorMessage: authErrorMessage(), log: {}, afterEffectfulTool };
	// The tail first: a post-activity notice after streamed prose fails the
	// start anchor on the full response. The raw notice is never echoed into
	// the errorMessage (fail-fast markers in it would poison retryability).
	if (detectExecutorNotice(tail) || detectExecutorNotice(input.response)) {
		// After a tool ran, an automatic retry re-sends the request and agy
		// redoes the work: surface an explicit, non-retryable failure instead.
		return input.sawEffectfulTool
			? { reason: "backend-notice", errorMessage: executorAfterToolsErrorMessage(), log: { afterTools: true }, afterEffectfulTool }
			: { reason: "backend-notice", errorMessage: executorErrorMessage(), log: {}, afterEffectfulTool };
	}
	return undefined;
}
