// Persisted map: pi session key -> agy conversation id + last streamed step.
//
// agy holds its own conversation history in the DB keyed by conversation id.
// To resume a multi-turn pi conversation, we thread the same agy id across
// streamSimple calls and skip steps we already streamed last turn.
//
// The key is options.sessionId when pi provides it, else the cwd (single-
// conversation-per-process fallback). Stored at
// <agentDir>/antigravity-bridge/sessions.json with cross-process locking and
// atomic rename.

import { randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { bridgeDir } from "./config.js";
import { narrowSessionSync, type SessionSyncState } from "./history-sync.js";

const LOCK_TIMEOUT_MS = 15_000;
const LOCK_STALE_MS = 10_000;
const MIN_STALE_MS = 50;
const MAX_LEASE_MS = 300_000;
const MAX_SYMLINK_HOPS = 40;
const CLEAR_EPOCH_KEY = "__clearEpoch__";
const CLEAR_ID_KEY = "__clearId__";
const SLOT_DIR_RE = /^slot-\d+-[a-f0-9]{24}$/;
const STAGING_SUFFIX_RE = /^\.staging\.((\d+)-[a-f0-9]{24})$/;
const KNOWN_SLOT_FILES = new Set(["owner", "commit.tmp"]);

export interface SessionStoreOptions {
	lockTimeoutMs?: number;
	lockStaleMs?: number;
	onError?: (err: Error) => void;
}

export interface SessionFence {
	clearEpoch: number;
	/** Unique token of the committed clear that established `clearEpoch` (null before any clear or on legacy files). */
	clearId: string | null;
	/** Canonical target path captured when the fence was observed. */
	target: string | null;
}

export interface SessionWriteOptions {
	/** Require that no committed clear has advanced past this epoch. Defaults to
	 *  the store's current observed clear epoch. */
	clearEpoch?: number;
	/** Require that the store's clear incarnation token still matches this value.
	 *  Distinguishes two clears with the same path and numeric epoch (e.g. after
	 *  deleting and recreating sessions.json via clearNow()). */
	clearId?: string | null;
	/** Require that the write still targets this canonical store path (captured
	 *  at turn start). Rejected if the store path now resolves elsewhere. */
	target?: string | null;
	/** Require that the key's current persisted conversationId still matches
	 *  this value (`null` requires the key to be unbound). Protects against
	 *  per-key rotation committed by another SessionStore instance on the same
	 *  file without a store-wide clear. */
	expectedConversationId?: string | null;
	/** Invoked once this specific mutation either survives the commit fence and
	 *  reaches disk (`true`) or is fenced out / superseded / compromised (`false`). */
	onSettled?: (committed: boolean) => void;
}

type PendingMutation =
	| {
			kind: "set";
			key: string;
			session: AgySession;
			baseClearEpoch: number;
			baseClearId: string | null | undefined;
			pinnedEpoch?: boolean;
			expectedConversationId?: string | null;
			target: string;
			onSettled?: (committed: boolean) => void;
	  }
	| {
			kind: "delete";
			key: string;
			baseClearEpoch: number;
			baseClearId: string | null | undefined;
			pinnedEpoch?: boolean;
			expectedConversationId?: string | null;
			target: string;
			onSettled?: (committed: boolean) => void;
	  };

type PendingOp =
	| PendingMutation
	| { kind: "clear"; target: string }
	| { kind: "clearNow"; target: string; resolve: () => void; reject: (err: Error) => void };

interface ActiveLock {
	lockPath: string;
	slotPath: string;
	ownerFilePath: string;
	commitTmpPath: string;
}

const activeLocks = new Set<ActiveLock>();
let exitHookRegistered = false;

function lockLostError(lockPath: string): NodeJS.ErrnoException {
	return Object.assign(new Error(`Session store lock was lost before commit: ${lockPath}`), {
		code: "ECOMPROMISED",
	});
}

function unrecognizedLockError(lockPath: string): Error {
	return new Error(`Session store lock directory contains unrecognized entries: ${lockPath}`);
}

function releaseLockSync(lock: ActiveLock): void {
	try {
		fs.unlinkSync(lock.commitTmpPath);
	} catch {
		/* already removed or moved */
	}
	try {
		fs.unlinkSync(lock.ownerFilePath);
	} catch {
		/* already removed or moved */
	}
	let removedOwnSlot = false;
	try {
		fs.rmdirSync(lock.slotPath);
		removedOwnSlot = true;
	} catch {
		/* ENOENT if already reclaimed */
	}
	if (removedOwnSlot) {
		try {
			fs.rmdirSync(lock.lockPath);
		} catch {
			/* ENOENT, ENOTEMPTY (successor owns it), etc. */
		}
	}
}

function ensureExitHook(): void {
	if (exitHookRegistered) return;
	exitHookRegistered = true;
	process.on("exit", () => {
		for (const lock of activeLocks) {
			releaseLockSync(lock);
		}
		activeLocks.clear();
	});
}

function sleep(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

function isContentionRenameError(err: unknown): boolean {
	const code = (err as NodeJS.ErrnoException | null)?.code;
	return code === "ENOTEMPTY" || code === "EEXIST" || code === "EPERM" || code === "EACCES" || code === "ENOTDIR";
}

interface InspectedSlot {
	slotName: string;
	slotPath: string;
	mtimeMs: number;
	leaseMs?: number;
}

/** Validate that `lockPath` contains only a bridge-owned `slot-<pid>-<hex>`
 *  directory holding only known regular files (`owner`, optional `commit.tmp`).
 *  Returns `"empty"` if the directory is empty, `"vanished"` if it disappeared
 *  mid-inspection, or the inspected slot metadata (including the holder's
 *  recorded lease duration when present). Throws on any unrecognized entry or
 *  non-regular file so arbitrary user files are never deleted. */
async function inspectLockSlot(lockPath: string): Promise<"empty" | "vanished" | InspectedSlot> {
	let entries: string[];
	try {
		entries = await fs.promises.readdir(lockPath);
	} catch (err) {
		const code = (err as NodeJS.ErrnoException).code;
		if (code === "ENOENT" || code === "ENOTDIR") return "vanished";
		throw err;
	}
	if (entries.length === 0) return "empty";
	if (entries.length !== 1 || !SLOT_DIR_RE.test(entries[0]!)) {
		throw unrecognizedLockError(lockPath);
	}
	const slotName = entries[0]!;
	const slotPath = path.join(lockPath, slotName);
	let slotStat: fs.Stats;
	try {
		slotStat = await fs.promises.lstat(slotPath);
	} catch (err) {
		if ((err as NodeJS.ErrnoException).code === "ENOENT") return "vanished";
		throw err;
	}
	if (!slotStat.isDirectory()) {
		throw unrecognizedLockError(lockPath);
	}
	let slotEntries: string[];
	try {
		slotEntries = await fs.promises.readdir(slotPath);
	} catch (err) {
		if ((err as NodeJS.ErrnoException).code === "ENOENT") return "vanished";
		throw err;
	}
	let ownerMtimeMs: number | null = null;
	let ownerLeaseMs: number | undefined;
	for (const name of slotEntries) {
		if (!KNOWN_SLOT_FILES.has(name)) {
			throw unrecognizedLockError(lockPath);
		}
		const entryPath = path.join(slotPath, name);
		let entryStat: fs.Stats;
		try {
			entryStat = await fs.promises.lstat(entryPath);
		} catch (err) {
			if ((err as NodeJS.ErrnoException).code === "ENOENT") return "vanished";
			throw err;
		}
		if (!entryStat.isFile()) {
			throw unrecognizedLockError(lockPath);
		}
		if (name === "owner") {
			ownerMtimeMs = entryStat.mtimeMs;
			let raw: string;
			try {
				raw = await fs.promises.readFile(entryPath, "utf8");
			} catch (err) {
				if ((err as NodeJS.ErrnoException | null)?.code === "ENOENT") return "vanished";
				throw err;
			}
			try {
				const parsed: unknown = JSON.parse(raw);
				if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
					const lease = (parsed as { leaseMs?: unknown }).leaseMs;
					if (typeof lease === "number" && Number.isFinite(lease) && lease >= MIN_STALE_MS) {
						ownerLeaseMs = Math.min(lease, MAX_LEASE_MS);
					}
				}
			} catch {
				/* Legacy plain-text owner token: fall back to contender's staleMs */
			}
		}
	}
	return {
		slotName,
		slotPath,
		mtimeMs: ownerMtimeMs !== null ? Math.max(ownerMtimeMs, slotStat.mtimeMs) : slotStat.mtimeMs,
		...(ownerLeaseMs !== undefined ? { leaseMs: ownerLeaseMs } : {}),
	};
}

function isPidAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch (err) {
		return (err as NodeJS.ErrnoException).code === "EPERM";
	}
}

/** Best-effort sweep of orphaned `.staging.<pid>-<hex>` directories left behind
 *  by killed waiting processes. Validates each candidate with `inspectLockSlot`,
 *  requires the inner `slot-<token>` to match the outer `.staging.<token>`, and
 *  removes only known lock files via non-recursive `rmdir` so unrecognized or
 *  mismatched trees are never touched. Never touches a live PID's staging
 *  directory: another contender cannot know a live waiter's timeout. */
async function sweepStaleStagingDirs(
	canonicalDir: string,
	lockBaseName: string,
	staleMs: number,
	ownStagingName: string,
): Promise<void> {
	let entries: string[];
	try {
		entries = await fs.promises.readdir(canonicalDir);
	} catch {
		return;
	}
	const now = Date.now();
	for (const name of entries) {
		if (name === ownStagingName || !name.startsWith(lockBaseName)) continue;
		const suffix = name.slice(lockBaseName.length);
		const match = STAGING_SUFFIX_RE.exec(suffix);
		if (!match) continue;
		const outerToken = match[1]!;
		const pid = Number(match[2]);
		if (isPidAlive(pid)) continue;
		const expectedSlotName = `slot-${outerToken}`;
		const stagingDir = path.join(canonicalDir, name);
		try {
			const st = await fs.promises.lstat(stagingDir);
			if (!st.isDirectory() || now - st.mtimeMs < staleMs) continue;
			const inspected = await inspectLockSlot(stagingDir);
			if (inspected === "vanished") continue;
			if (inspected !== "empty") {
				if (inspected.slotName !== expectedSlotName) continue;
				const effectiveStaleMs = inspected.leaseMs ?? staleMs;
				if (now - inspected.mtimeMs < effectiveStaleMs) continue;
				await fs.promises.unlink(path.join(inspected.slotPath, "commit.tmp")).catch(() => {});
				await fs.promises.unlink(path.join(inspected.slotPath, "owner")).catch(() => {});
				await fs.promises.rmdir(inspected.slotPath).catch(() => {});
			}
			await fs.promises.rmdir(stagingDir).catch(() => {});
		} catch {
			/* ignore unrecognized or concurrently removed staging dirs */
		}
	}
}

/** Owner-verified cross-process directory lock guarding read-merge-rename on
 *  sessions.json.
 *
 *  Each lock directory is born non-empty containing a unique
 *  `slot-<pid>-<hex>/owner` directory via atomic rename from a private staging
 *  directory:
 *   1. Fenced commit: the writer stages `commit.tmp` inside its own
 *      `lockPath/slot-<token>/` and commits with `renameSync(commitTmp, target)`.
 *      Both read/merge and commit operate on the same resolved `canonicalTarget`.
 *   2. In-place owner-scoped stale reclaim: reclaimers never move `lockPath`
 *      or move a stale slot out while `commit.tmp` is still linked. Instead
 *      they unlink `commit.tmp` and `owner` and non-recursively `rmdir` the
 *      observed `lockPath/slot-<staleToken>` in place. Only after `rmdir`
 *      succeeds (marking the slot `S_DEAD` in the kernel VFS so no in-flight
 *      `rename()` or `open(O_CREAT)` can resolve `commit.tmp` inside it) does
 *      `lockPath` become empty and claimable by any successor. A paused
 *      reclaimer operates only on the stale slot pathname (`ENOENT`) and
 *      cannot touch a fresh successor's lock; unrecognized contents fail closed.
 *   3. Owner-scoped release and heartbeat: both address only `slot-<token>`,
 *      so a former holder can never refresh or remove a successor's lock. */
async function withFileLock<T>(
	targetPath: string,
	fn: (ctx: { targetPath: string; commit: (content: string) => Promise<void> }) => Promise<T>,
	opts: { timeoutMs?: number; staleMs?: number } = {},
): Promise<T> {
	const timeoutMs = opts.timeoutMs ?? LOCK_TIMEOUT_MS;
	const staleMs = Math.min(Math.max(opts.staleMs ?? LOCK_STALE_MS, MIN_STALE_MS), MAX_LEASE_MS);
	const prelimTarget = await resolveCanonicalTargetAsync(targetPath);
	await fs.promises.mkdir(path.dirname(prelimTarget), { recursive: true });
	const canonicalTarget = await resolveCanonicalTargetAsync(prelimTarget);
	const canonicalDir = path.dirname(canonicalTarget);
	const lockPath = `${canonicalTarget}.lock`;
	const lockBaseName = path.basename(lockPath);
	const deadline = Date.now() + timeoutMs;

	const ownerToken = `${process.pid}-${randomBytes(12).toString("hex")}`;
	const slotName = `slot-${ownerToken}`;
	const stagingName = `${lockBaseName}.staging.${ownerToken}`;
	const stagingPath = path.join(canonicalDir, stagingName);
	const stagingSlotPath = path.join(stagingPath, slotName);
	const stagingOwnerPath = path.join(stagingSlotPath, "owner");
	const slotPath = path.join(lockPath, slotName);
	const ownerFilePath = path.join(slotPath, "owner");
	const commitTmpPath = path.join(slotPath, "commit.tmp");

	let stagingCreated = false;
	let stagingMoved = false;
	let ownerDev = 0;
	let ownerIno = 0;
	let claimUtimeMs = Date.now();

	const tryClaimViaRename = async (): Promise<boolean> => {
		const now = new Date();
		claimUtimeMs = now.getTime();
		await fs.promises.utimes(stagingOwnerPath, now, now);
		await fs.promises.utimes(stagingSlotPath, now, now);
		await fs.promises.utimes(stagingPath, now, now);
		try {
			await fs.promises.rename(stagingPath, lockPath);
			stagingMoved = true;
			return true;
		} catch (renameErr) {
			if (isContentionRenameError(renameErr)) return false;
			throw renameErr;
		}
	};

	const tryClaimOverEmptyRoot = async (): Promise<boolean> => {
		// On POSIX, rename(stagingPath, emptyLockPath) atomically replaces the
		// empty root in one syscall. On Windows, MoveFileExW fails if the
		// destination is an existing directory even when empty, so remove only
		// an empty lockPath with non-recursive rmdir (leaving any nonempty
		// successor untouched) and retry the claim.
		if (await tryClaimViaRename()) return true;
		await fs.promises.rmdir(lockPath).catch(() => {});
		return tryClaimViaRename();
	};

	const teardownStaleSlotInPlace = async (staleSlotPath: string): Promise<boolean> => {
		for (let attempt = 0; attempt < 4; attempt++) {
			// Remove owner BEFORE commit.tmp so any paused writer immediately fails
			// assertHeldSync() as soon as reclaim begins.
			await fs.promises.unlink(path.join(staleSlotPath, "owner")).catch(() => {});
			await fs.promises.unlink(path.join(staleSlotPath, "commit.tmp")).catch(() => {});
			try {
				await fs.promises.rmdir(staleSlotPath);
				return true;
			} catch (err) {
				const code = (err as NodeJS.ErrnoException).code;
				if (code === "ENOENT" || code === "ENOTDIR" || code === "EBUSY") return false;
				if (code === "ENOTEMPTY" || code === "EEXIST") {
					let remaining: string[];
					try {
						remaining = await fs.promises.readdir(staleSlotPath);
					} catch (rdErr) {
						const rdCode = (rdErr as NodeJS.ErrnoException).code;
						if (rdCode === "ENOENT" || rdCode === "ENOTDIR") return false;
						throw rdErr;
					}
					for (const name of remaining) {
						if (!KNOWN_SLOT_FILES.has(name)) {
							throw unrecognizedLockError(lockPath);
						}
					}
					continue;
				}
				throw err;
			}
		}
		return false;
	};

	try {
		await fs.promises.mkdir(stagingPath, { mode: 0o700 });
		stagingCreated = true;
		await fs.promises.mkdir(stagingSlotPath, { mode: 0o700 });
		await fs.promises.writeFile(
			stagingOwnerPath,
			JSON.stringify({ token: ownerToken, leaseMs: staleMs }),
			{ mode: 0o600 },
		);
		const ownerStat = await fs.promises.lstat(stagingOwnerPath);
		ownerDev = ownerStat.dev;
		ownerIno = ownerStat.ino;

		await sweepStaleStagingDirs(canonicalDir, lockBaseName, staleMs, stagingName);

		while (!stagingMoved) {
			let existing: fs.Stats | null = null;
			try {
				existing = await fs.promises.lstat(lockPath);
			} catch (statErr) {
				if ((statErr as NodeJS.ErrnoException).code !== "ENOENT") throw statErr;
			}

			if (!existing) {
				if (await tryClaimViaRename()) break;
			} else {
				if (!existing.isDirectory()) {
					throw new Error(`Session store lock path is not a directory: ${lockPath}`);
				}
				// Capture the expiry cutoff BEFORE inspecting so a scheduler or I/O pause
				// between stat and comparison cannot age a fresh heartbeat past leaseMs.
				const inspectedAt = Date.now();
				const inspected = await inspectLockSlot(lockPath);
				if (inspected === "vanished") {
					if (await tryClaimViaRename()) break;
				} else if (inspected === "empty") {
					if (await tryClaimOverEmptyRoot()) break;
				} else {
					const effectiveStaleMs = inspected.leaseMs ?? staleMs;
					if (inspectedAt - inspected.mtimeMs >= effectiveStaleMs) {
						if (await teardownStaleSlotInPlace(inspected.slotPath)) {
							if (await tryClaimOverEmptyRoot()) break;
						}
					}
				}
			}

			if (Date.now() >= deadline) {
				throw new Error(`Timed out waiting for session store lock: ${lockPath}`);
			}
			await sleep(8 + Math.floor(Math.random() * 16));
		}
	} finally {
		if (stagingCreated && !stagingMoved) {
			await fs.promises.unlink(stagingOwnerPath).catch(() => {});
			await fs.promises.rmdir(stagingSlotPath).catch(() => {});
			await fs.promises.rmdir(stagingPath).catch(() => {});
		}
	}

	const activeLock: ActiveLock = { lockPath, slotPath, ownerFilePath, commitTmpPath };
	ensureExitHook();
	activeLocks.add(activeLock);

	let compromisedError: Error | null = null;
	let lastConfirmedAt = claimUtimeMs;
	let released = false;
	const heartbeatIntervalMs = Math.max(20, Math.floor(staleMs / 3));
	let heartbeatTimer: ReturnType<typeof setTimeout> | null = null;

	const slotExistsSync = (): boolean => {
		try {
			const st = fs.lstatSync(ownerFilePath);
			return st.isFile() && st.dev === ownerDev && st.ino === ownerIno;
		} catch {
			return false;
		}
	};

	const scheduleHeartbeat = (): void => {
		if (released || compromisedError) return;
		heartbeatTimer = setTimeout(() => {
			heartbeatTimer = null;
			void (async () => {
				if (released || compromisedError) return;
				if (Date.now() - lastConfirmedAt >= staleMs) {
					compromisedError = lockLostError(lockPath);
					return;
				}
				try {
					const st = await fs.promises.lstat(ownerFilePath);
					if (!st.isFile() || st.dev !== ownerDev || st.ino !== ownerIno) {
						compromisedError = lockLostError(lockPath);
						return;
					}
					if (Date.now() - lastConfirmedAt >= staleMs) {
						compromisedError = lockLostError(lockPath);
						return;
					}
					const now = new Date();
					await fs.promises.utimes(ownerFilePath, now, now);
					lastConfirmedAt = now.getTime();
				} catch {
					compromisedError = lockLostError(lockPath);
					return;
				}
				scheduleHeartbeat();
			})();
		}, heartbeatIntervalMs);
		heartbeatTimer.unref?.();
	};
	scheduleHeartbeat();

	const assertHeldSync = (): void => {
		if (compromisedError) throw compromisedError;
		const now = Date.now();
		if (now - lastConfirmedAt >= staleMs) {
			compromisedError = lockLostError(lockPath);
			throw compromisedError;
		}
		let st: fs.Stats;
		try {
			st = fs.lstatSync(ownerFilePath);
		} catch {
			compromisedError = lockLostError(lockPath);
			throw compromisedError;
		}
		if (!st.isFile() || st.dev !== ownerDev || st.ino !== ownerIno || now - st.mtimeMs >= staleMs) {
			compromisedError = lockLostError(lockPath);
			throw compromisedError;
		}
	};

	const commit = async (content: string): Promise<void> => {
		assertHeldSync();
		let staged = false;
		try {
			await fs.promises.writeFile(commitTmpPath, content, { mode: 0o600 });
			staged = true;
			assertHeldSync();
			try {
				const dstStat = fs.lstatSync(canonicalTarget);
				if (dstStat.isSymbolicLink()) {
					throw new Error(`Session store canonical target became a symlink before commit: ${canonicalTarget}`);
				}
			} catch (dstErr) {
				if ((dstErr as NodeJS.ErrnoException | null)?.code !== "ENOENT") throw dstErr;
			}
			fs.renameSync(commitTmpPath, canonicalTarget);
		} catch (err) {
			await fs.promises.unlink(commitTmpPath).catch(() => {});
			const code = (err as NodeJS.ErrnoException | null)?.code;
			// Once commit.tmp was staged, ENOENT on rename means the staged commit
			// (or enclosing slot) vanished under reclaim even if owner still existed.
			if (code === "ENOENT" && (staged || !slotExistsSync())) {
				compromisedError = lockLostError(lockPath);
				throw compromisedError;
			}
			throw err;
		}
	};

	try {
		return await fn({ targetPath: canonicalTarget, commit });
	} finally {
		released = true;
		if (heartbeatTimer) {
			clearTimeout(heartbeatTimer);
			heartbeatTimer = null;
		}
		activeLocks.delete(activeLock);
		await fs.promises.unlink(commitTmpPath).catch(() => {});
		await fs.promises.unlink(ownerFilePath).catch(() => {});
		let removedOwnSlot = false;
		try {
			await fs.promises.rmdir(slotPath);
			removedOwnSlot = true;
		} catch {
			/* ENOENT if already reclaimed */
		}
		if (removedOwnSlot) {
			for (let attempt = 0; attempt < 4; attempt++) {
				try {
					await fs.promises.rmdir(lockPath);
					break;
				} catch (err) {
					const code = (err as NodeJS.ErrnoException).code;
					if (code === "ENOENT" || code === "ENOTEMPTY" || code === "EEXIST") break;
					if (attempt < 3) await sleep(10 * (attempt + 1));
				}
			}
		}
	}
}

function defaultStorePath(): string {
	return path.join(bridgeDir(), "sessions.json");
}

function resolveExistingAncestorSync(dirPath: string): { ok: true; dir: string } | { ok: false; error: unknown } {
	const missing: string[] = [];
	let cur = path.resolve(dirPath);
	for (;;) {
		try {
			const real = fs.realpathSync(cur);
			return { ok: true, dir: path.join(real, ...missing.reverse()) };
		} catch (err) {
			const code = (err as NodeJS.ErrnoException | null)?.code;
			if (code !== "ENOENT") return { ok: false, error: err };
			const parent = path.dirname(cur);
			if (parent === cur) return { ok: true, dir: path.resolve(dirPath) };
			missing.push(path.basename(cur));
			cur = parent;
		}
	}
}

async function resolveExistingAncestorAsync(dirPath: string): Promise<string> {
	const missing: string[] = [];
	let cur = path.resolve(dirPath);
	for (;;) {
		try {
			const real = await fs.promises.realpath(cur);
			return path.join(real, ...missing.reverse());
		} catch (err) {
			const code = (err as NodeJS.ErrnoException | null)?.code;
			if (code !== "ENOENT") throw err;
			const parent = path.dirname(cur);
			if (parent === cur) return path.resolve(dirPath);
			missing.push(path.basename(cur));
			cur = parent;
		}
	}
}

function resolveCanonicalTargetSync(
	storePath: string,
): { ok: true; target: string } | { ok: false; error: unknown } {
	let cur = path.resolve(storePath);
	for (let hops = 0; hops < MAX_SYMLINK_HOPS; hops++) {
		try {
			return { ok: true, target: fs.realpathSync(cur) };
		} catch (err) {
			const code = (err as NodeJS.ErrnoException | null)?.code;
			if (code !== "ENOENT") return { ok: false, error: err };
			const dirRes = resolveExistingAncestorSync(path.dirname(cur));
			if (!dirRes.ok) return dirRes;
			const candidate = path.join(dirRes.dir, path.basename(cur));
			let st: fs.Stats;
			try {
				st = fs.lstatSync(candidate);
			} catch (lstatErr) {
				if ((lstatErr as NodeJS.ErrnoException | null)?.code === "ENOENT") {
					return { ok: true, target: candidate };
				}
				return { ok: false, error: lstatErr };
			}
			if (!st.isSymbolicLink()) {
				cur = candidate;
				continue;
			}
			let linkTarget: string;
			try {
				linkTarget = fs.readlinkSync(candidate);
			} catch (rlErr) {
				if ((rlErr as NodeJS.ErrnoException | null)?.code === "ENOENT") {
					return { ok: true, target: candidate };
				}
				return { ok: false, error: rlErr };
			}
			cur = path.resolve(path.dirname(candidate), linkTarget);
		}
	}
	const loopErr = Object.assign(new Error(`Too many symbolic links resolving session store path: ${storePath}`), {
		code: "ELOOP",
	});
	return { ok: false, error: loopErr };
}

async function resolveCanonicalTargetAsync(storePath: string): Promise<string> {
	let cur = path.resolve(storePath);
	for (let hops = 0; hops < MAX_SYMLINK_HOPS; hops++) {
		try {
			return await fs.promises.realpath(cur);
		} catch (err) {
			const code = (err as NodeJS.ErrnoException | null)?.code;
			if (code !== "ENOENT") throw err;
			const dir = await resolveExistingAncestorAsync(path.dirname(cur));
			const candidate = path.join(dir, path.basename(cur));
			let st: fs.Stats;
			try {
				st = await fs.promises.lstat(candidate);
			} catch (lstatErr) {
				if ((lstatErr as NodeJS.ErrnoException | null)?.code === "ENOENT") return candidate;
				throw lstatErr;
			}
			if (!st.isSymbolicLink()) {
				cur = candidate;
				continue;
			}
			let linkTarget: string;
			try {
				linkTarget = await fs.promises.readlink(candidate);
			} catch (rlErr) {
				if ((rlErr as NodeJS.ErrnoException | null)?.code === "ENOENT") return candidate;
				throw rlErr;
			}
			cur = path.resolve(path.dirname(candidate), linkTarget);
		}
	}
	throw Object.assign(new Error(`Too many symbolic links resolving session store path: ${storePath}`), {
		code: "ELOOP",
	});
}

interface StoreSnapshot {
	bindings: StoreMap;
	clearEpoch: number;
	clearId: string | null;
}

interface DiskSnapshotState {
	snapshot: StoreSnapshot;
	exists: boolean;
	identity: string | null;
	raw: string | null;
}

function statIdentity(st: fs.Stats): string {
	return `${st.dev}:${st.ino}:${st.size}:${st.mtimeMs}`;
}

function statIdentitySync(targetPath: string): string | null {
	try {
		return statIdentity(fs.statSync(targetPath));
	} catch {
		return null;
	}
}

function parseStoreSnapshot(parsed: unknown): StoreSnapshot {
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
		return { bindings: {}, clearEpoch: 0, clearId: null };
	}
	const record = parsed as Record<string, unknown>;
	const rawEpoch = record[CLEAR_EPOCH_KEY];
	const clearEpoch =
		typeof rawEpoch === "number" && Number.isSafeInteger(rawEpoch) && rawEpoch > 0 ? rawEpoch : 0;
	const rawClearId = record[CLEAR_ID_KEY];
	const clearId = typeof rawClearId === "string" && rawClearId.length > 0 ? rawClearId : null;
	return { bindings: narrowStoreMap(parsed), clearEpoch, clearId };
}

function serializeStoreSnapshot(bindings: StoreMap, clearEpoch: number, clearId: string | null): string {
	if (clearEpoch > 0 || clearId !== null) {
		const out: Record<string, unknown> = {};
		if (clearEpoch > 0) out[CLEAR_EPOCH_KEY] = clearEpoch;
		if (clearId !== null) out[CLEAR_ID_KEY] = clearId;
		for (const [key, value] of Object.entries(bindings)) {
			if (key !== CLEAR_EPOCH_KEY && key !== CLEAR_ID_KEY) out[key] = value;
		}
		return JSON.stringify(out, null, 2) + "\n";
	}
	return JSON.stringify(bindings, null, 2) + "\n";
}

function fenceMatches(
	baseClearEpoch: number,
	baseClearId: string | null | undefined,
	diskEpoch: number,
	diskClearId: string | null,
): boolean {
	if (baseClearEpoch !== diskEpoch) return false;
	if (baseClearId !== undefined && baseClearId !== diskClearId) return false;
	return true;
}

function readSnapshotSync(targetPath: string): ({ ok: true } & DiskSnapshotState) | { ok: false; error: unknown } {
	let raw: string;
	try {
		raw = fs.readFileSync(targetPath, "utf8");
	} catch (err) {
		if ((err as NodeJS.ErrnoException | null)?.code === "ENOENT") {
			return {
				ok: true,
				exists: false,
				identity: null,
				raw: null,
				snapshot: { bindings: {}, clearEpoch: 0, clearId: null },
			};
		}
		return { ok: false, error: err };
	}
	const identity = statIdentitySync(targetPath);
	try {
		const parsed: unknown = JSON.parse(raw);
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
			return { ok: false, error: new SyntaxError(`Session store at ${targetPath} is not a JSON object`) };
		}
		return { ok: true, exists: true, identity, raw, snapshot: parseStoreSnapshot(parsed) };
	} catch (err) {
		return { ok: false, error: err };
	}
}

async function readSnapshotAsync(targetPath: string): Promise<DiskSnapshotState> {
	let raw: string;
	try {
		raw = await fs.promises.readFile(targetPath, "utf8");
	} catch (err) {
		if ((err as NodeJS.ErrnoException | null)?.code === "ENOENT") {
			return { exists: false, identity: null, raw: null, snapshot: { bindings: {}, clearEpoch: 0, clearId: null } };
		}
		throw err;
	}
	let identity: string | null = null;
	try {
		identity = statIdentity(await fs.promises.stat(targetPath));
	} catch {
		identity = null;
	}
	const parsed: unknown = JSON.parse(raw);
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
		throw new SyntaxError(`Session store at ${targetPath} is not a JSON object`);
	}
	return { exists: true, identity, raw, snapshot: parseStoreSnapshot(parsed) };
}

function keyExpectationMatches(map: StoreMap, key: string, expected: string | null | undefined): boolean {
	if (expected === undefined) return true;
	return (map[key]?.conversationId ?? null) === expected;
}

function notifySettled(op: PendingMutation, committed: boolean): void {
	try {
		op.onSettled?.(committed);
	} catch {
		/* never break persistence on caller callback errors */
	}
}

function sameMutationFence(prev: PendingMutation, next: PendingMutation): boolean {
	return prev.baseClearEpoch === next.baseClearEpoch && prev.baseClearId === next.baseClearId;
}

function mutationDominates(prev: PendingMutation, next: PendingMutation, afterClear: boolean): boolean {
	if (next.expectedConversationId !== undefined) {
		const prevResultConv = prev.kind === "set" ? prev.session.conversationId : null;
		if (prev.expectedConversationId !== next.expectedConversationId || prevResultConv !== next.expectedConversationId) {
			return false;
		}
	}
	if (afterClear) {
		if (!next.pinnedEpoch) return true;
		return Boolean(prev.pinnedEpoch) && sameMutationFence(prev, next);
	}
	if (prev.baseClearEpoch === next.baseClearEpoch) {
		return prev.baseClearId === next.baseClearId;
	}
	return next.baseClearEpoch > prev.baseClearEpoch;
}

export interface AgySession {
	conversationId: string;
	lastStepIdx: number;
	/** pi context.messages length captured at the start of the last agy turn.
	 *  Used by the provider to compute a delta digest of pi-side context agy
	 *  was not spawned for (compaction summaries, other-provider turns). 0 on a
	 *  fresh or pre-watermark session. Optional for backward compat with older
	 *  persisted sessions that predate the watermark. */
	lastMessageCount?: number;
	/** role:timestamp fingerprint of messages[lastMessageCount - 1] at write
	 *  time. The provider compares it against the live boundary message: a
	 *  mismatch (branch, fork, context-hook rewrite) resets the digest window
	 *  to the full delta. Optional: absent on records predating the
	 *  fingerprint, which the provider treats as a mismatch. */
	digestBoundary?: string;
	/** Compaction index already delivered in a previous digest, so the
	 *  builder neither re-injects that summary nor restarts its window on
	 *  it. Optional/absent when no compaction existed at write time. */
	digestSummaryId?: string;
	/** SHA-256 of the pi system prompt last delivered to this conversation,
	 *  fresh block or update (issue #45). Absent on records predating the
	 *  field: the provider adopts the current prompt as the baseline instead
	 *  of re-shipping the block to every existing conversation. */
	systemPromptHash?: string;
	/** How many system prompt update blocks this conversation has accepted.
	 *  Gates the per-conversation update cap (prompt churn guard). */
	systemPromptUpdates?: number;
	/** History-sync protocol journal (handoff = "sync"). Absent on digest
	 *  records and on records predating the sync mode. Zeroed digest
	 *  watermark fields accompany it (the sync persist contract), so a
	 *  later flip back to digest re-offers the backlog once, safely. */
	sync?: SessionSyncState;
}

type StoreMap = Record<string, AgySession>;

/** Narrow untrusted parsed JSON into a clean StoreMap, validating each entry's
 *  shape instead of trusting the whole structure (the cast previously let a
 *  hand-edited or corrupt file plant wrong-typed fields into the cache).
 *  Drops any entry whose `conversationId` isn't a string; falls back to -1 when
 *  `lastStepIdx` is missing or not a finite number. Returns {} for non-object
 *  input. */
function narrowStoreMap(parsed: unknown): StoreMap {
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
	const clean: StoreMap = {};
	for (const [key, value] of Object.entries(parsed as Record<string, unknown>)) {
		if (key === CLEAR_EPOCH_KEY || key === CLEAR_ID_KEY) continue;
		if (!value || typeof value !== "object") continue;
		const conversationId = (value as { conversationId?: unknown }).conversationId;
		if (typeof conversationId !== "string") continue;
		const idx = (value as { lastStepIdx?: unknown }).lastStepIdx;
		const mc = (value as { lastMessageCount?: unknown }).lastMessageCount;
		const db = (value as { digestBoundary?: unknown }).digestBoundary;
		const dci = (value as { digestSummaryId?: unknown }).digestSummaryId;
		const sph = (value as { systemPromptHash?: unknown }).systemPromptHash;
		const spu = (value as { systemPromptUpdates?: unknown }).systemPromptUpdates;
		// Malformed sync journals narrow to an invalid-sync-state marker
		// (never throws; self-heals via a named rebuild), so the field is
		// kept but flagged.
		const sync = narrowSessionSync((value as { sync?: unknown }).sync);
		clean[key] = {
			conversationId,
			lastStepIdx: typeof idx === "number" && Number.isFinite(idx) ? idx : -1,
			lastMessageCount: typeof mc === "number" && Number.isFinite(mc) ? mc : 0,
			...(typeof db === "string" ? { digestBoundary: db } : {}),
			...(typeof dci === "string" ? { digestSummaryId: dci } : {}),
			...(typeof sph === "string" ? { systemPromptHash: sph } : {}),
			...(typeof spu === "number" && Number.isFinite(spu) ? { systemPromptUpdates: spu } : {}),
			...(sync ? { sync } : {}),
		};
	}
	return clean;
}

/** Atomic-write JSON session store. Queued mutations coalesce into one
 *  serialized persist loop so concurrent turns or rapid synchronous writes
 *  don't interleave renames or stack lock timeouts.
 *
 *  Multi-process safety: persist() holds an owner-verified cross-process
 *  directory lock, re-reads sessions.json fresh, and replays only this
 *  instance's queued mutation batch before atomic rename. */
export class SessionStore {
	private readonly path: string;
	private readonly lockOpts: { timeoutMs?: number; staleMs?: number };
	private readonly onError?: (err: Error) => void;
	private cache: StoreMap = {};
	private canonicalTarget: string | null = null;
	private snapshotLoaded = false;
	private snapshotExists = false;
	private snapshotIdentity: string | null = null;
	private snapshotRaw: string | null = null;
	private observedClearEpoch = 0;
	private observedClearId: string | null = null;
	private lastSyncError: Error | null = null;
	private readonly pendingOps: PendingOp[] = [];
	private activePersist: Promise<Error | null> | null = null;
	private needsAnotherPersist = false;
	private lastError: Error | null = null;
	private unreportedError: Error | null = null;

	constructor(storePath: string = defaultStorePath(), opts: SessionStoreOptions = {}) {
		this.path = storePath;
		this.lockOpts = {
			timeoutMs: opts.lockTimeoutMs,
			staleMs: opts.lockStaleMs,
		};
		this.onError = opts.onError;
		this.load();
	}

	private load(): void {
		const resolved = resolveCanonicalTargetSync(this.path);
		if (!resolved.ok) {
			this.canonicalTarget = null;
			this.observedClearEpoch = 0;
			this.observedClearId = null;
			this.cache = {};
			this.snapshotLoaded = false;
			this.snapshotExists = false;
			this.snapshotIdentity = null;
			this.snapshotRaw = null;
			this.lastSyncError = resolved.error instanceof Error ? resolved.error : new Error(String(resolved.error));
			return;
		}
		this.canonicalTarget = resolved.target;
		const res = readSnapshotSync(resolved.target);
		if (res.ok) {
			this.observedClearEpoch = res.snapshot.clearEpoch;
			this.observedClearId = res.snapshot.clearId;
			this.cache = res.snapshot.bindings;
			this.snapshotLoaded = true;
			this.snapshotExists = res.exists;
			this.snapshotIdentity = res.identity;
			this.snapshotRaw = res.raw;
			this.lastSyncError = null;
		} else {
			this.observedClearEpoch = 0;
			this.observedClearId = null;
			this.cache = {};
			this.snapshotLoaded = false;
			this.snapshotExists = false;
			this.snapshotIdentity = null;
			this.snapshotRaw = null;
			this.lastSyncError = res.error instanceof Error ? res.error : new Error(String(res.error));
		}
	}

	private rebuildCacheFrom(base: StoreMap, minEpoch: number, minClearId: string | null): void {
		const nextCache: StoreMap = { ...base };
		const target = this.canonicalTarget;
		let lastLocalClear = -1;
		for (let i = this.pendingOps.length - 1; i >= 0; i--) {
			const op = this.pendingOps[i]!;
			if ((op.kind === "clear" || op.kind === "clearNow") && (target === null || op.target === target)) {
				lastLocalClear = i;
				break;
			}
		}
		if (lastLocalClear >= 0) {
			if (this.pendingOps[lastLocalClear]!.kind === "clear") {
				for (const k of Object.keys(nextCache)) delete nextCache[k];
			}
			for (let i = lastLocalClear + 1; i < this.pendingOps.length; i++) {
				const op = this.pendingOps[i]!;
				if (op.kind !== "set" && op.kind !== "delete") continue;
				if (target !== null && op.target !== target) continue;
				// Apply peer clear fence to pinned turn writes even while a local
				// clearNow() is still queued, so get() can never pair a cleared
				// binding with the newer clear epoch.
				if (op.pinnedEpoch && !fenceMatches(op.baseClearEpoch, op.baseClearId, minEpoch, minClearId)) continue;
				if (!keyExpectationMatches(nextCache, op.key, op.expectedConversationId)) continue;
				if (op.kind === "set") nextCache[op.key] = op.session;
				else delete nextCache[op.key];
			}
		} else {
			for (const op of this.pendingOps) {
				if (op.kind !== "set" && op.kind !== "delete") continue;
				if (target !== null && op.target !== target) continue;
				if (
					fenceMatches(op.baseClearEpoch, op.baseClearId, minEpoch, minClearId) &&
					keyExpectationMatches(nextCache, op.key, op.expectedConversationId)
				) {
					if (op.kind === "set") nextCache[op.key] = op.session;
					else delete nextCache[op.key];
				}
			}
		}
		this.cache = nextCache;
	}

	/** Synchronize the cache and clear epoch from the single atomic snapshot file.
	 *  Invalidates both cache and epoch if the canonical target identity changed
	 *  (e.g. a store-directory or leaf symlink was repointed) or if the file
	 *  disappeared / was recreated / changed on disk. Distinguishes ENOENT from
	 *  I/O failures: returns false on read error without advancing observedClearEpoch
	 *  so callers fail closed and recover once reads succeed. */
	private syncFromDisk(): boolean {
		const resolved = resolveCanonicalTargetSync(this.path);
		if (!resolved.ok) {
			this.lastSyncError = resolved.error instanceof Error ? resolved.error : new Error(String(resolved.error));
			return false;
		}
		const target = resolved.target;
		const targetChanged = this.canonicalTarget !== null && target !== this.canonicalTarget;
		const res = readSnapshotSync(target);
		if (!res.ok) {
			this.lastSyncError = res.error instanceof Error ? res.error : new Error(String(res.error));
			if (targetChanged) {
				this.canonicalTarget = target;
				this.observedClearEpoch = 0;
				this.observedClearId = null;
				this.cache = {};
				this.snapshotLoaded = false;
				this.snapshotExists = false;
				this.snapshotIdentity = null;
				this.snapshotRaw = null;
			}
			return false;
		}
		this.lastSyncError = null;
		const incarnationChanged =
			targetChanged ||
			!this.snapshotLoaded ||
			res.exists !== this.snapshotExists ||
			res.identity !== this.snapshotIdentity ||
			res.raw !== this.snapshotRaw ||
			res.snapshot.clearEpoch !== this.observedClearEpoch ||
			res.snapshot.clearId !== this.observedClearId;
		if (incarnationChanged) {
			this.canonicalTarget = target;
			this.observedClearEpoch = res.snapshot.clearEpoch;
			this.observedClearId = res.snapshot.clearId;
			this.snapshotLoaded = true;
			this.snapshotExists = res.exists;
			this.snapshotIdentity = res.identity;
			this.snapshotRaw = res.raw;
			this.rebuildCacheFrom(res.snapshot.bindings, res.snapshot.clearEpoch, res.snapshot.clearId);
		}
		return true;
	}

	/** Return the clear epoch last observed by this store (e.g. immediately after
	 *  `get()`). Used by callers to fence turn-end writes against a concurrent
	 *  clear even when another session in the same realm advances the store. */
	currentClearEpoch(): number {
		return this.observedClearEpoch;
	}

	/** Return the observed clear epoch, unique clear incarnation token, and
	 *  canonical target identity so turns never reinterpret an epoch on another
	 *  store or across a delete-and-recreate clear at the same numeric epoch. */
	currentFence(): SessionFence {
		return { clearEpoch: this.observedClearEpoch, clearId: this.observedClearId, target: this.canonicalTarget };
	}

	private schedulePersist(): void {
		if (this.activePersist) {
			this.needsAnotherPersist = true;
			return;
		}
		this.activePersist = this.runPersistLoop();
	}

	private rejectPendingClearNowsInBatch(batch: PendingOp[], error: Error): void {
		const batchSet = new Set<PendingOp>(batch);
		for (let i = this.pendingOps.length - 1; i >= 0; i--) {
			const op = this.pendingOps[i]!;
			if (op.kind === "clearNow" && batchSet.has(op)) {
				this.pendingOps.splice(i, 1);
				op.reject(error);
			}
		}
	}

	/** Compact remaining ordinary mutations from one failed batch after rejecting
	 *  that batch's failed clearNow requests, preserving exact replay semantics,
	 *  moving healthy targets ahead so a failed target never starves them, and
	 *  keeping newer ops queued for the same target after the failed batch intact
	 *  so repaired targets run newly queued work immediately. */
	private compactFailedBatchForTarget(target: string, batch: PendingOp[]): PendingOp[] {
		const batchSet = new Set<PendingOp>(batch);
		const ops: PendingOp[] = [];
		const newerForTarget: PendingOp[] = [];
		const others: PendingOp[] = [];
		for (const op of this.pendingOps) {
			if (op.target !== target) others.push(op);
			else if (batchSet.has(op)) ops.push(op);
			else newerForTarget.push(op);
		}
		if (ops.length === 0) return [];
		const compacted: PendingOp[] = [];
		let lastClear = -1;
		for (let i = ops.length - 1; i >= 0; i--) {
			if (ops[i]!.kind === "clear") {
				lastClear = i;
				break;
			}
		}
		// Drop mutations strictly before the last clear in the failed batch.
		for (let i = 0; i < lastClear; i++) {
			const dropped = ops[i]!;
			if (dropped.kind === "set" || dropped.kind === "delete") {
				notifySettled(dropped, false);
			}
		}
		if (lastClear >= 0) compacted.push({ kind: "clear", target });
		const hasClear = lastClear >= 0;
		// Compact per-key only when a newer mutation dominates an earlier one.
		// Never forward a newer write's settlement to an older write with a
		// different fence: a pre-clear write must settle `false` even if a
		// post-clear write for the same conversation succeeds.
		const keptByKey = new Map<string, PendingMutation[]>();
		const keyOrder: string[] = [];
		for (let i = lastClear + 1; i < ops.length; i++) {
			const op = ops[i]!;
			if (op.kind !== "set" && op.kind !== "delete") continue;
			let stack = keptByKey.get(op.key);
			if (!stack) {
				stack = [];
				keptByKey.set(op.key, stack);
				keyOrder.push(op.key);
			}
			while (stack.length > 0 && mutationDominates(stack[stack.length - 1]!, op, hasClear)) {
				const dominated = stack.pop()!;
				const sameFenceForCallback =
					dominated.expectedConversationId === op.expectedConversationId &&
					(hasClear ? !dominated.pinnedEpoch && !op.pinnedEpoch : sameMutationFence(dominated, op));
				if (
					sameFenceForCallback &&
					dominated.kind === "set" &&
					op.kind === "set" &&
					dominated.session.conversationId === op.session.conversationId &&
					dominated.onSettled
				) {
					const prevCb = dominated.onSettled;
					const nextCb = op.onSettled;
					op.onSettled = (committed) => {
						try {
							prevCb(committed);
						} finally {
							nextCb?.(committed);
						}
					};
				} else {
					notifySettled(dominated, false);
				}
			}
			stack.push(op);
		}
		for (const key of keyOrder) {
			const stack = keptByKey.get(key)!;
			if (hasClear && stack.length === 1 && stack[0]!.kind === "delete") {
				// A lone delete right after a clear on the same target is a no-op;
				// if it carries a callback, keep it so onSettled still resolves.
				if (!stack[0]!.onSettled) continue;
			}
			compacted.push(...stack);
		}
		this.pendingOps.splice(0, this.pendingOps.length, ...others, ...compacted, ...newerForTarget);
		return compacted;
	}

	private async runPersistLoop(): Promise<Error | null> {
		// Yield one microtask so synchronous bursts (e.g. set/clear/set) coalesce
		// into a single lock acquisition and rename.
		await Promise.resolve();
		let failedError: Error | null = null;
		// Track specific ops retained from failed batches rather than blacklisting
		// target strings for the entire loop, so newly queued work (e.g. clearNow
		// after a target is repaired while another target is finishing) runs in
		// this loop instead of hanging until an unrelated flush().
		const deferredRetryOps = new Set<PendingOp>();
		try {
			while (true) {
				const nextOp = this.pendingOps.find((op) => !deferredRetryOps.has(op));
				if (!nextOp) break;
				this.needsAnotherPersist = false;
				const batchTarget = nextOp.target;
				const batch = this.pendingOps.filter((op) => op.target === batchTarget);
				try {
					await this.persistTarget(batchTarget, batch);
				} catch (err) {
					const error = err instanceof Error ? err : new Error(String(err));
					failedError = error;
					this.lastError = error;
					this.rejectPendingClearNowsInBatch(batch, error);
					const retained = this.compactFailedBatchForTarget(batchTarget, batch);
					for (const op of retained) deferredRetryOps.add(op);
					this.onError?.(error);
				}
			}
			if (failedError === null && this.pendingOps.length === 0) {
				this.lastError = null;
			}
		} finally {
			this.activePersist = null;
			if (this.needsAnotherPersist && this.pendingOps.some((op) => !deferredRetryOps.has(op))) {
				this.schedulePersist();
			}
		}
		return failedError;
	}

	private readCached(key: string): AgySession | null {
		const s = this.cache[key];
		if (!s || typeof s.conversationId !== "string") return null;
		return {
			conversationId: s.conversationId,
			lastStepIdx: s.lastStepIdx ?? -1,
			lastMessageCount: s.lastMessageCount ?? 0,
			...(s.digestBoundary !== undefined ? { digestBoundary: s.digestBoundary } : {}),
			...(s.digestSummaryId !== undefined ? { digestSummaryId: s.digestSummaryId } : {}),
			...(s.systemPromptHash !== undefined ? { systemPromptHash: s.systemPromptHash } : {}),
			...(s.systemPromptUpdates !== undefined ? { systemPromptUpdates: s.systemPromptUpdates } : {}),
			...(s.sync !== undefined ? { sync: structuredClone(s.sync) } : {}),
		};
	}

	get(key: string): AgySession | null {
		if (!this.syncFromDisk()) return null;
		return this.readCached(key);
	}

	/** Checked lookup distinguishing an absent binding from an unreadable store
	 *  (EIO/EACCES/ELOOP), returning the matching canonical fence alongside the
	 *  binding so callers fail closed on storage errors. */
	getChecked(key: string): { ok: true; session: AgySession | null; fence: SessionFence } | { ok: false; error: Error } {
		if (!this.syncFromDisk()) {
			return { ok: false, error: this.lastSyncError ?? new Error(`Failed to read session store: ${this.path}`) };
		}
		return { ok: true, session: this.readCached(key), fence: this.currentFence() };
	}

	/** Update one session and persist atomically (temp file + rename). The
	 *  write is queued; callers don't need to await it. Returns false when
	 *  fenced out by a committed clear epoch, target mismatch, or unreadable
	 *  store. Use `opts.onSettled` to observe whether the write survived commit. */
	set(key: string, session: AgySession, opts?: SessionWriteOptions): boolean {
		if (key === CLEAR_EPOCH_KEY || key === CLEAR_ID_KEY) {
			opts?.onSettled?.(false);
			return false;
		}
		if (!this.syncFromDisk() || this.canonicalTarget === null) {
			if (this.lastSyncError) {
				this.lastError = this.lastSyncError;
				this.unreportedError = this.lastSyncError;
				this.onError?.(this.lastSyncError);
			}
			opts?.onSettled?.(false);
			return false;
		}
		if (opts?.target !== undefined && (opts.target === null || opts.target !== this.canonicalTarget)) {
			opts.onSettled?.(false);
			return false;
		}
		const pinnedEpoch = opts?.clearEpoch !== undefined || opts?.clearId !== undefined;
		const baseClearEpoch = opts?.clearEpoch !== undefined ? opts.clearEpoch : this.observedClearEpoch;
		const baseClearId = opts?.clearId !== undefined ? opts.clearId : pinnedEpoch ? undefined : this.observedClearId;
		if (pinnedEpoch && !fenceMatches(baseClearEpoch, baseClearId, this.observedClearEpoch, this.observedClearId)) {
			opts?.onSettled?.(false);
			return false;
		}
		if (!keyExpectationMatches(this.cache, key, opts?.expectedConversationId)) {
			opts?.onSettled?.(false);
			return false;
		}
		this.cache[key] = session;
		this.pendingOps.push({
			kind: "set",
			key,
			session,
			baseClearEpoch,
			baseClearId,
			pinnedEpoch,
			...(opts?.expectedConversationId !== undefined ? { expectedConversationId: opts.expectedConversationId } : {}),
			target: this.canonicalTarget,
			onSettled: opts?.onSettled,
		});
		this.schedulePersist();
		return true;
	}

	/** Drop one session binding and persist the deletion. Used when the driver
	 *  recreated the conversation under us: the record's watermark claims
	 *  history the new conversation never saw, and its bound id keeps the
	 *  sysPrompt gate closed. Dropping resets the watermark to 0 AND re-arms
	 *  the gate on the next turn (issue #1). The write is queued. Returns false
	 *  when fenced out by a committed clear epoch, target mismatch, or unreadable
	 *  store. */
	delete(key: string, opts?: SessionWriteOptions): boolean {
		if (key === CLEAR_EPOCH_KEY || key === CLEAR_ID_KEY) {
			opts?.onSettled?.(false);
			return false;
		}
		if (!this.syncFromDisk() || this.canonicalTarget === null) {
			if (this.lastSyncError) {
				this.lastError = this.lastSyncError;
				this.unreportedError = this.lastSyncError;
				this.onError?.(this.lastSyncError);
			}
			opts?.onSettled?.(false);
			return false;
		}
		if (opts?.target !== undefined && (opts.target === null || opts.target !== this.canonicalTarget)) {
			opts.onSettled?.(false);
			return false;
		}
		const pinnedEpoch = opts?.clearEpoch !== undefined || opts?.clearId !== undefined;
		const baseClearEpoch = opts?.clearEpoch !== undefined ? opts.clearEpoch : this.observedClearEpoch;
		const baseClearId = opts?.clearId !== undefined ? opts.clearId : pinnedEpoch ? undefined : this.observedClearId;
		if (pinnedEpoch && !fenceMatches(baseClearEpoch, baseClearId, this.observedClearEpoch, this.observedClearId)) {
			opts?.onSettled?.(false);
			return false;
		}
		if (!keyExpectationMatches(this.cache, key, opts?.expectedConversationId)) {
			opts?.onSettled?.(false);
			return false;
		}
		delete this.cache[key];
		this.pendingOps.push({
			kind: "delete",
			key,
			baseClearEpoch,
			baseClearId,
			pinnedEpoch,
			...(opts?.expectedConversationId !== undefined ? { expectedConversationId: opts.expectedConversationId } : {}),
			target: this.canonicalTarget,
			onSettled: opts?.onSettled,
		});
		this.schedulePersist();
		return true;
	}

	private removeBatch(batch: PendingOp[]): void {
		const batchSet = new Set<PendingOp>(batch);
		for (let i = this.pendingOps.length - 1; i >= 0; i--) {
			if (batchSet.has(this.pendingOps[i]!)) {
				this.pendingOps.splice(i, 1);
			}
		}
	}

	private async persistTarget(batchTarget: string, batch: PendingOp[]): Promise<void> {
		// Persist the snapshotted operations for `batchTarget` in relative order so
		// each canonical store persists independently and a failure on an old target
		// never blocks or rejects operations on a replacement store.
		if (batch.length === 0) return;
		let batchCommitted = false;

		try {
			await withFileLock(
				batchTarget,
				async ({ targetPath, commit }) => {
					if (targetPath !== batchTarget) {
						// The captured canonical target itself became a symlink to a
						// different path: never mutate the new target.
						batchCommitted = true;
						this.removeBatch(batch);
						const mismatchErr = new Error(
							`Session store canonical target changed before commit (${batchTarget} -> ${targetPath})`,
						);
						let hadNonClearNow = false;
						for (const op of batch) {
							if (op.kind === "clearNow") op.reject(mismatchErr);
							else if (op.kind === "set" || op.kind === "delete") {
								hadNonClearNow = true;
								notifySettled(op, false);
							} else {
								hadNonClearNow = true;
							}
						}
						if (hadNonClearNow) {
							this.lastError = mismatchErr;
							this.unreportedError = mismatchErr;
							this.onError?.(mismatchErr);
						}
						return;
					}
					const diskSnap = await readSnapshotAsync(targetPath);
					const diskEpoch = diskSnap.snapshot.clearEpoch;
					const diskClearId = diskSnap.snapshot.clearId;
					let lastClear = -1;
					let hasClearNow = false;
					for (let i = batch.length - 1; i >= 0; i--) {
						const kind = batch[i]!.kind;
						if (kind === "clearNow") hasClearNow = true;
						if (lastClear < 0 && (kind === "clear" || kind === "clearNow")) {
							lastClear = i;
						}
					}
					const appliedOps = new Set<PendingMutation>();
					if (lastClear >= 0) {
						const nextEpoch = diskEpoch + 1;
						const nextClearId = randomBytes(12).toString("hex");
						const merged: StoreMap = {};
						for (let i = lastClear + 1; i < batch.length; i++) {
							const op = batch[i]!;
							if (op.kind !== "set" && op.kind !== "delete") continue;
							if (op.target !== targetPath) continue;
							if (op.pinnedEpoch && !fenceMatches(op.baseClearEpoch, op.baseClearId, nextEpoch, nextClearId)) continue;
							if (!keyExpectationMatches(merged, op.key, op.expectedConversationId)) continue;
							if (op.kind === "set") merged[op.key] = op.session;
							else delete merged[op.key];
							appliedOps.add(op);
						}
						const content = serializeStoreSnapshot(merged, nextEpoch, nextClearId);
						await commit(content);
						// Acknowledge the committed batch immediately after rename so any
						// subsequent unlock hiccup never replays an already-durable write.
						batchCommitted = true;
						this.removeBatch(batch);
						// Unpinned ops queued in this instance after the clear for the same
						// target belong to the new epoch; ops pinned to a pre-clear turn
						// epoch stay fenced.
						for (const op of this.pendingOps) {
							if (
								(op.kind === "set" || op.kind === "delete") &&
								!op.pinnedEpoch &&
								op.target === targetPath
							) {
								op.baseClearEpoch = nextEpoch;
								op.baseClearId = nextClearId;
							}
						}
						if (this.canonicalTarget === null || targetPath === this.canonicalTarget) {
							this.canonicalTarget = targetPath;
							this.observedClearEpoch = nextEpoch;
							this.observedClearId = nextClearId;
							this.snapshotLoaded = true;
							this.snapshotExists = true;
							this.snapshotRaw = content;
							this.snapshotIdentity = statIdentitySync(targetPath);
							// Rebuild cache from the committed post-clear state plus any ops
							// queued during lock/rename whose epoch is current.
							this.rebuildCacheFrom(merged, nextEpoch, nextClearId);
						}
						if (hasClearNow) {
							for (const op of batch) {
								if (op.kind === "clearNow") op.resolve();
							}
						}
						for (const op of batch) {
							if (op.kind === "set") {
								notifySettled(op, appliedOps.has(op) && merged[op.key]?.conversationId === op.session.conversationId);
							} else if (op.kind === "delete") {
								notifySettled(op, appliedOps.has(op) && !(op.key in merged));
							}
						}
					} else {
						const merged: StoreMap = { ...diskSnap.snapshot.bindings };
						let applied = 0;
						for (let i = 0; i < batch.length; i++) {
							const op = batch[i]!;
							if (op.kind !== "set" && op.kind !== "delete") continue;
							if (op.target !== targetPath) continue;
							// Drop pre-clear / pre-recreation writes if another process committed /agy clear,
							// or stale turn writes if another store instance rotated this key.
							if (!fenceMatches(op.baseClearEpoch, op.baseClearId, diskEpoch, diskClearId)) continue;
							if (!keyExpectationMatches(merged, op.key, op.expectedConversationId)) continue;
							if (op.kind === "set") merged[op.key] = op.session;
							else delete merged[op.key];
							appliedOps.add(op);
							applied += 1;
						}
						let committedContent: string | null = null;
						if (applied > 0) {
							committedContent = serializeStoreSnapshot(merged, diskEpoch, diskClearId);
							await commit(committedContent);
						}
						batchCommitted = true;
						this.removeBatch(batch);
						if (this.canonicalTarget === null || targetPath === this.canonicalTarget) {
							const diskMoved =
								!this.snapshotLoaded ||
								diskEpoch !== this.observedClearEpoch ||
								diskClearId !== this.observedClearId ||
								diskSnap.exists !== this.snapshotExists ||
								diskSnap.identity !== this.snapshotIdentity ||
								diskSnap.raw !== this.snapshotRaw;
							if (committedContent !== null) {
								this.canonicalTarget = targetPath;
								this.observedClearEpoch = diskEpoch;
								this.observedClearId = diskClearId;
								this.snapshotLoaded = true;
								this.snapshotExists = true;
								this.snapshotRaw = committedContent;
								this.snapshotIdentity = statIdentitySync(targetPath);
								this.rebuildCacheFrom(merged, diskEpoch, diskClearId);
							} else if (diskMoved) {
								this.canonicalTarget = targetPath;
								this.observedClearEpoch = diskEpoch;
								this.observedClearId = diskClearId;
								this.snapshotLoaded = true;
								this.snapshotExists = diskSnap.exists;
								this.snapshotRaw = diskSnap.raw;
								this.snapshotIdentity = diskSnap.identity;
								this.rebuildCacheFrom(merged, diskEpoch, diskClearId);
							}
						}
						for (const op of batch) {
							if (op.kind === "set") {
								notifySettled(op, appliedOps.has(op) && merged[op.key]?.conversationId === op.session.conversationId);
							} else if (op.kind === "delete") {
								notifySettled(op, appliedOps.has(op) && !(op.key in merged));
							}
						}
					}
				},
				this.lockOpts,
			);
		} catch (err) {
			if (!batchCommitted && (err as NodeJS.ErrnoException | null)?.code === "ECOMPROMISED") {
				// Lock was lost to a successor before commit: drop the compromised batch
				// instead of leaving stale mutations queued to overwrite the successor on
				// a later flush() (e.g. session_shutdown).
				const error = err instanceof Error ? err : new Error(String(err));
				this.removeBatch(batch);
				let droppedNonClearNow = false;
				for (const op of batch) {
					if (op.kind === "clearNow") op.reject(error);
					else if (op.kind === "set" || op.kind === "delete") {
						droppedNonClearNow = true;
						notifySettled(op, false);
					} else {
						droppedNonClearNow = true;
					}
				}
				if (droppedNonClearNow) {
					this.unreportedError = error;
				}
				const resolved = resolveCanonicalTargetSync(this.path);
				const snap = resolved.ok ? readSnapshotSync(resolved.target) : { ok: false as const, error: resolved.error };
				if (resolved.ok && snap.ok) {
					this.canonicalTarget = resolved.target;
					this.observedClearEpoch = snap.snapshot.clearEpoch;
					this.observedClearId = snap.snapshot.clearId;
					this.snapshotLoaded = true;
					this.snapshotExists = snap.exists;
					this.snapshotIdentity = snap.identity;
					this.snapshotRaw = snap.raw;
					this.lastSyncError = null;
					this.rebuildCacheFrom(snap.snapshot.bindings, snap.snapshot.clearEpoch, snap.snapshot.clearId);
				} else {
					this.cache = {};
					this.snapshotLoaded = false;
					this.snapshotExists = false;
					this.snapshotIdentity = null;
					this.snapshotRaw = null;
				}
			}
			throw err;
		}
	}

	/** Wipe all session bindings (forces fresh agy conversations on every
	 *  active session). Queues an asynchronous clear scoped to the store's
	 *  current canonical target. */
	clear(): void {
		const resolved = resolveCanonicalTargetSync(this.path);
		if (!resolved.ok) {
			const err = resolved.error instanceof Error ? resolved.error : new Error(String(resolved.error));
			this.lastSyncError = err;
			this.unreportedError = err;
			this.onError?.(err);
			return;
		}
		if (this.canonicalTarget === null || resolved.target === this.canonicalTarget) {
			this.canonicalTarget = resolved.target;
			this.cache = {};
		}
		this.pendingOps.push({ kind: "clear", target: resolved.target });
		this.schedulePersist();
	}

	/** Wipe all session bindings at this point in the mutation queue, scoped to
	 *  the canonical target resolved at invocation time. Writes queued after
	 *  clearNow() are preserved on disk and in memory; a failed clear rejects
	 *  without leaving a destructive retry queued for a later flush(), while
	 *  preserving ordinary pending writes. */
	clearNow(): Promise<void> {
		const resolved = resolveCanonicalTargetSync(this.path);
		if (!resolved.ok) {
			const err = resolved.error instanceof Error ? resolved.error : new Error(String(resolved.error));
			this.lastSyncError = err;
			return Promise.reject(err);
		}
		return new Promise<void>((resolve, reject) => {
			this.pendingOps.push({ kind: "clearNow", target: resolved.target, resolve, reject });
			this.schedulePersist();
		});
	}

	/** Resolve once every queued write (set, delete, clear) has reached disk,
	 *  including writes queued while waiting. Rejects if writes could not reach
	 *  disk. */
	async flush(): Promise<void> {
		let err: Error | null = null;
		if (this.activePersist) {
			err = await this.activePersist;
		} else if (this.pendingOps.length > 0) {
			this.schedulePersist();
			err = await this.activePersist;
		}
		while (this.activePersist) {
			const nextErr = await this.activePersist;
			if (nextErr) err = nextErr;
		}
		if (!err && this.unreportedError) {
			err = this.unreportedError;
		}
		if (err) {
			if (this.unreportedError === err) this.unreportedError = null;
			throw err;
		}
		if (this.pendingOps.length > 0) {
			throw this.lastError ?? new Error(`Failed to persist session store: ${this.path}`);
		}
	}

	/** Count persisted session bindings (for status display). */
	get size(): number {
		if (!this.syncFromDisk()) return 0;
		return Object.keys(this.cache).length;
	}
}
