// Zero-credential auth-state detection for the local agy runtime.
//
// Two signals, both deliberately content-blind: deterministic driver error
// TEXT classifies a logged-out or expired account, and credential-file
// METADATA (statSync only, never a content read) reports whether any
// credential marker exists on disk. agy 1.5.x keeps tokens in the OS
// credential store, so missing marker files are a hint, not proof.
//
// The reclassified errorMessage wording is load-bearing: pi-ai's
// isRetryableAssistantError gates provider failover, and login is a
// deterministic, human-fixable failure, so the message carries no
// retryable marker (fail fast, no retry loop, no provider handoff). Raw
// upstream error text is never echoed, so copy drift cannot poison the
// classification or leak credential-store details.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export interface AuthMetadataOptions {
	home?: string;
	env?: NodeJS.ProcessEnv;
	platform?: NodeJS.Platform;
}

/** Cross-platform user config dir (holds antigravity/credential-user-scope). */
export function resolveAntigravityUserConfigDir(
	platform: NodeJS.Platform = process.platform,
	home: string = os.homedir(),
	env: NodeJS.ProcessEnv = process.env,
): string {
	if (platform === "win32") {
		const appData = env.APPDATA?.trim();
		return appData ? path.resolve(appData) : path.join(home, "AppData", "Roaming");
	}
	if (platform === "darwin") return path.join(home, "Library", "Application Support");
	const xdg = env.XDG_CONFIG_HOME?.trim();
	return xdg ? path.resolve(xdg) : path.join(home, ".config");
}

/** Every file agy is known to keep account credential state in. Watched by
 *  stat metadata only; newer agy versions keep tokens in the OS credential
 *  store and leave only the scope marker on disk. */
export function antigravityAuthMetadataPaths(options: AuthMetadataOptions = {}): string[] {
	const home = options.home ?? os.homedir();
	const env = options.env ?? process.env;
	const gemini = path.join(home, ".gemini");
	const appData = path.join(gemini, "antigravity-cli");
	const userConfig = resolveAntigravityUserConfigDir(options.platform ?? process.platform, home, env);
	return [
		path.join(gemini, "jetski-standalone-oauth-token"),
		path.join(gemini, "oauth_creds.json"),
		path.join(gemini, "google_accounts.json"),
		path.join(appData, "antigravity-oauth-token"),
		path.join(userConfig, "antigravity", "credential-user-scope"),
	];
}

function metadataSignature(file: string): string {
	try {
		const stat = fs.statSync(file);
		// Size + mtime + inode identify state without one content byte.
		return stat.isFile() ? `f:${stat.size}:${stat.mtimeMs}:${stat.ino}` : "nonfile";
	} catch {
		return "missing";
	}
}

/** True when at least one credential marker file exists on disk. */
export function hasAntigravityAuthMetadata(options: AuthMetadataOptions = {}): boolean {
	return antigravityAuthMetadataPaths(options).some((file) => metadataSignature(file) !== "missing");
}

// Evidence-based agy/gRPC auth failure wording. Unanchored by design: it
// runs on machine-generated driver error strings, never on settled agent
// prose (detectAuthNotice guards that path instead).
const AUTH_ERROR_PATTERN =
	/(?:authentication\s+required|not\s+logged\s+in(?:\s+to|to)?\s+antigravity|oauth\s+session\s+expired|token\s+(?:has\s+)?(?:expired|revoked|invalid)|invalid\s+token|invalid_grant|\bunauthenticated\b|\bHTTP\s*401\b|\bcode["\s:]+401\b|error\s+getting\s+token\s+source)/i;

/** Classify a driver/spawn error string as an agy login or session failure. */
export function isAuthErrorMessage(text: string): boolean {
	if (!text) return false;
	return AUTH_ERROR_PATTERN.test(text);
}

const AUTH_NOTICE_MAX_CHARS = 400;
// Start-anchored like the quota notice: only a notice-shaped (near-)whole
// response reclassifies; an answer that merely discusses 401s stays an answer.
// Fork guard (same rule as the quota notice): the auth phrase must close its
// clause (end of text or `.`/`!`/`:`/`;`), so prose that opens with it and
// continues ("Token expired errors happen when ...") stays a reply.
const AUTH_NOTICE_PATTERN =
	/^\s*(?:⚠\s*)?(?:(?:error)\s*:\s*)?(?:[a-z][a-z-]*\s+)?(?:authentication\s+required|not\s+logged\s+in(?:\s+to|to)?\s+antigravity|oauth\s+session\s+expired|token\s+(?:has\s+)?(?:expired|revoked|invalid)|invalid_grant|\bunauthenticated\b)\s*(?:[.!:;]|$)/i;
// Evidenced notices name the vendor or its login command. Upstream 1.20.2
// applies this gate only after thought/tool activity; the fork applies it on
// every turn, because a short text-only answer can open with the same
// phrases ("Token has expired. Refresh it in your client.").
const AUTH_NOTICE_MARKER = /\b(?:agy|antigravity)\b/i;

/** Classify a settled response as a login notice agy delivered as agent text.
 *  Conservative by design: false negatives keep a normal reply, false
 *  positives would turn real answers into errors. */
export function detectAuthNotice(response: string): boolean {
	const trimmed = response.trim();
	if (trimmed.length === 0 || trimmed.length > AUTH_NOTICE_MAX_CHARS) return false;
	return AUTH_NOTICE_PATTERN.test(trimmed) && AUTH_NOTICE_MARKER.test(trimmed);
}

/** Opening of every explicit ACP sign-in failure (`AcpAuthError`, the
 *  JSON-RPC -32000 family). The settled pi errorMessage keeps this exact,
 *  case-sensitive substring for an explicit ACP auth failure only: account
 *  failover policies key the signed-out state on it, so generic auth
 *  notices and driver errors must never carry it. */
export const ACP_AUTH_REQUIRED = "ACP authentication required";

/** Retryability-relevant pi errorMessage for a detected auth failure. */
export function authErrorMessage(): string {
	// The fork's ACP auth error used to say "restart pi": a running agy
	// process may keep its stale session after a fresh login, so keep that
	// fallback. No retryable marker either way (fail fast).
	return "Antigravity login missing or expired. Run `agy acp --login` in a terminal, then retry this turn; if it still fails, restart pi.";
}

/** pi errorMessage for a driver/start error, or undefined when it is not an
 *  auth failure. An explicit ACP auth failure keeps `ACP_AUTH_REQUIRED`;
 *  every other auth match gets the generic message. Neither echoes the raw
 *  upstream detail. */
export function authFailureMessage(error: string): string | undefined {
	if (error.includes(ACP_AUTH_REQUIRED)) return `${ACP_AUTH_REQUIRED}: ${authErrorMessage()}`;
	return isAuthErrorMessage(error) ? authErrorMessage() : undefined;
}
