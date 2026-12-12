// Executor/backend error notice detection (issue #50). agy can settle a
// transient executor or backend failure as ⚠ notice text with end_turn
// instead of a driver error, so the provider reclassifies the settled
// response into a retryable pi error; otherwise pi's retry and provider
// failover never fire and unattended sessions publish the error line.
//
// The shape gate is the false-positive guard, not a status taxonomy: every
// matched notice gets the same constant message because pi-ai's
// isRetryableAssistantError has no 404 and nothing for NOT_FOUND, so the raw
// text cannot decide retryability. The raw notice is never echoed: its text
// can carry non-retryable markers ("insufficient_quota") that poison the
// classification. ⚠ is required (unlike the quota and auth gates) because
// these shapes never occur in real prose, which also lets one gate cover
// text-only and post-activity turns without the loose/strict split.

// Start-anchored and length-capped so only a notice-shaped (near-)whole
// response reclassifies. The executor prefix and the uppercase grpc status
// with a 3-digit code are the two observed agy shapes.
const EXECUTOR_NOTICE_PATTERN = /^\s*⚠\s*(?:agent executor error:|([A-Z][A-Z_]+) \(code \d{3}\):)/;
const EXECUTOR_NOTICE_MAX_CHARS = 500;

/** Classify a settled driver response as an agy executor/backend notice.
 *  Conservative by design: false negatives keep a normal reply, false
 *  positives would turn real answers into errors. */
export function detectExecutorNotice(response: string): boolean {
	return matchExecutorNotice(response) !== undefined;
}

/** Status name of a grpc-shaped notice (`⚠ UNAUTHENTICATED (code 401): ...`),
 *  undefined for the executor-prefix shape or a non-notice. The fork routes
 *  UNAUTHENTICATED to the auth fail-fast path: its auth detector requires a
 *  vendor name, and this shape carries none, so without the status check a
 *  logged-out account would burn pi's retry budget. */
export function executorNoticeStatus(response: string): string | undefined {
	return matchExecutorNotice(response)?.[1];
}

function matchExecutorNotice(response: string): RegExpExecArray | undefined {
	const trimmed = response.trim();
	if (trimmed.length === 0 || trimmed.length > EXECUTOR_NOTICE_MAX_CHARS) return undefined;
	return EXECUTOR_NOTICE_PATTERN.exec(trimmed) ?? undefined;
}

/** Retryable-classified pi errorMessage for a detected notice. */
export function executorErrorMessage(): string {
	return "agy server error: Antigravity backend failed transiently";
}

/** Non-retryable pi errorMessage for a notice that settled after tools ran
 *  in the same dispatch. pi's automatic retry re-sends the user request into
 *  the bound conversation, so agy would redo work whose side effects already
 *  happened (fork decision; upstream retries regardless). The wording must
 *  match no pi-ai retryable marker and no account-failover rule. */
export function executorAfterToolsErrorMessage(): string {
	return "Antigravity backend failed after tools ran in this turn. Not retried automatically, so their side effects are not repeated: check the workspace, then continue or resend.";
}
