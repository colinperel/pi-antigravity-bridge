// Unit tests for SessionStore load-time narrowing (src/sessions.ts).
//
// Proves a corrupt or hand-edited sessions.json can't plant wrong-typed fields
// into the cache: malformed entries are dropped and bad lastStepIdx values fall
// back to -1. Written as raw JSON text (not JSON.stringify) so the 1e999 token
// survives as Infinity through JSON.parse.
// Run: npm test

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, test, vi } from "vitest";
import { SessionStore } from "../src/sessions.js";

const SESSIONS_MODULE_URL = new URL("../src/sessions.ts", import.meta.url).href;
// Child processes resolve `--import tsx` from their cwd: the package root
// works standalone and, through hoisting, inside the monorepo.
const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const createdTmpRoots: string[] = [];

function tmpStorePath(): string {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sessions-"));
	createdTmpRoots.push(root);
	return path.join(root, "sessions.json");
}

afterEach(() => {
	vi.restoreAllMocks();
	while (createdTmpRoots.length > 0) {
		fs.rmSync(createdTmpRoots.pop()!, { recursive: true, force: true });
	}
});

test("SessionStore: missing file starts empty (no throw)", () => {
	const store = new SessionStore(tmpStorePath());
	assert.equal(store.size, 0);
	assert.equal(store.get("anything"), null);
});

test("SessionStore: load drops malformed entries, keeps valid ones", () => {
	const p = tmpStorePath();
	fs.writeFileSync(
		p,
		JSON.stringify({
			good: { conversationId: "abc-123", lastStepIdx: 5 },
			badId: { conversationId: 123, lastStepIdx: 2 }, // id not a string -> drop
			badIdx: { conversationId: "xyz", lastStepIdx: "no" }, // idx not a number -> keep, -1
			nonObj: "string-value", // not an object -> drop
			missing: { lastStepIdx: 3 }, // no conversationId -> drop
		}) + "\n",
	);
	const store = new SessionStore(p);
	assert.deepEqual(store.get("good"), { conversationId: "abc-123", lastStepIdx: 5, lastMessageCount: 0 });
	assert.equal(store.get("badId"), null);
	assert.deepEqual(store.get("badIdx"), { conversationId: "xyz", lastStepIdx: -1, lastMessageCount: 0 });
	assert.equal(store.get("nonObj"), null);
	assert.equal(store.get("missing"), null);
});

test("SessionStore: non-finite lastStepIdx (Infinity from 1e999) falls back to -1", () => {
	const p = tmpStorePath();
	// Raw text: 1e999 parses to Infinity, which Number.isFinite rejects.
	fs.writeFileSync(p, `{"huge": {"conversationId": "big", "lastStepIdx": 1e999}}\n`);
	const store = new SessionStore(p);
	assert.deepEqual(store.get("huge"), { conversationId: "big", lastStepIdx: -1, lastMessageCount: 0 });
});

test("SessionStore: set/get round-trip in memory (incl. lastMessageCount watermark)", async () => {
	const store = new SessionStore(tmpStorePath());
	store.set("k", { conversationId: "c-1", lastStepIdx: 9, lastMessageCount: 42 });
	assert.deepEqual(store.get("k"), { conversationId: "c-1", lastStepIdx: 9, lastMessageCount: 42 });
	assert.equal(store.size, 1);
	await store.flush();
});

test("SessionStore: digest bookkeeping survives a reload (fingerprint + compaction index)", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("k", {
		conversationId: "c-1",
		lastStepIdx: -1,
		lastMessageCount: 3,
		digestBoundary: "user:1700000000000",
		digestSummaryId: "8301:ff2a91c7",
	});
	// The write is queued; wait for it to land before a fresh instance reads.
	await store.flush();
	const reloaded = new SessionStore(p);
	assert.deepEqual(reloaded.get("k"), {
		conversationId: "c-1",
		lastStepIdx: -1,
		lastMessageCount: 3,
		digestBoundary: "user:1700000000000",
		digestSummaryId: "8301:ff2a91c7",
	});
});

test("SessionStore: top-level non-object file is treated as empty", () => {
	const p = tmpStorePath();
	fs.writeFileSync(p, `[1, 2, 3]`); // array, not an object
	const store = new SessionStore(p);
	assert.equal(store.size, 0);
});

test("SessionStore: delete drops only the target key, in memory and on disk", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("a", { conversationId: "conv-a", lastStepIdx: 1, lastMessageCount: 5 });
	store.set("b", { conversationId: "conv-b", lastStepIdx: 2, lastMessageCount: 7 });
	store.delete("a");
	assert.equal(store.get("a"), null);
	assert.equal(store.get("b")?.conversationId, "conv-b");
	assert.equal(store.size, 1);
	// persist() overlays dirty keys on the on-disk state; the deleted key must
	// not resurrect from it.
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8"));
	assert.ok(!("a" in disk), "deleted key must not persist");
	assert.equal(disk.b?.conversationId, "conv-b");
});

test("SessionStore: set after delete resurrects the key", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("k", { conversationId: "c-1", lastStepIdx: 0, lastMessageCount: 3 });
	store.delete("k");
	store.set("k", { conversationId: "c-2", lastStepIdx: -1, lastMessageCount: 0 });
	assert.deepEqual(store.get("k"), { conversationId: "c-2", lastStepIdx: -1, lastMessageCount: 0 });
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8"));
	assert.equal(disk.k?.conversationId, "c-2");
});

test("SessionStore: a removed key stops being deleted once its persist lands (multi-process)", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("a", { conversationId: "conv-a", lastStepIdx: 0, lastMessageCount: 1 });
	store.delete("a");
	await store.flush();
	assert.ok(!("a" in JSON.parse(fs.readFileSync(p, "utf8"))), "delete must land first");
	// Another process reclaims the key (the cwd-fallback key is shared across
	// pi processes in one directory). Our NEXT unrelated persist must honor
	// its write, not replay our stale deletion.
	fs.writeFileSync(
		p,
		JSON.stringify({ a: { conversationId: "conv-other-process", lastStepIdx: 3, lastMessageCount: 9 } }) + "\n",
	);
	store.set("b", { conversationId: "conv-b", lastStepIdx: 0, lastMessageCount: 2 });
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8"));
	assert.equal(disk.a?.conversationId, "conv-other-process", "unrelated persist must not re-delete a reclaimed key");
	assert.equal(disk.b?.conversationId, "conv-b");
});

test("flush resolves only after queued sets and deletes reach disk", async () => {
	const p = tmpStorePath();

	const store = new SessionStore(p);
	store.set("sid:a", { conversationId: "conv-a", lastStepIdx: -1, lastMessageCount: 1 });
	store.set("sid:b", { conversationId: "conv-b", lastStepIdx: 2, lastMessageCount: 4 });
	store.delete("sid:a");

	await store.flush();

	const disk = JSON.parse(fs.readFileSync(p, "utf8"));
	assert.equal(disk["sid:a"], undefined);
	assert.equal(disk["sid:b"]?.conversationId, "conv-b");
});

const syncState = {
	version: 1 as const,
	epoch: 1,
	checkpoint: { entryCount: 2, hash: "a".repeat(64), entryId: "m1-0123456789abcdef" },
	inFlight: { turnId: "t1", target: { entryCount: 2, hash: "a".repeat(64) }, submission: "prepared" as const },
};

test("SessionStore: sync journal survives a reload and get() carries it", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("s1", { conversationId: "conv-1", lastStepIdx: 0, lastMessageCount: 0, sync: structuredClone(syncState) });
	await store.flush();
	const reloaded = new SessionStore(p);
	const record = reloaded.get("s1");
	assert.ok(record?.sync);
	assert.equal(record.sync.epoch, 1);
	assert.equal(record.sync.checkpoint?.entryCount, 2);
	assert.equal(record.sync.inFlight?.turnId, "t1");
});

test("SessionStore: a malformed sync field drops the field but keeps the entry", async () => {
	const p = tmpStorePath();
	fs.writeFileSync(p, JSON.stringify({
		"s1": { conversationId: "conv-1", lastStepIdx: 0, sync: { version: 1, checkpoint: { entryCount: 1, hash: "not-a-hash" } } },
	}));
	const store = new SessionStore(p);
	const record = store.get("s1");
	assert.ok(record);
	assert.equal(record.conversationId, "conv-1");
	// malformed journals narrow to the invalid marker, never drop
	assert.equal(record.sync?.invalidReason, "invalid-sync-state");
	// the disk copy normalizes on the next write (an idle store never rewrites)
	store.set("s1", { ...record, lastStepIdx: 1 });
	await store.flush();
	const raw = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { sync?: { invalidReason?: string } }>;
	assert.equal(raw.s1?.sync?.invalidReason, "invalid-sync-state");
});

test("SessionStore: concurrent stores racing on one sessions.json preserve every key", async () => {
	const p = tmpStorePath();
	const stores = Array.from({ length: 12 }, () => new SessionStore(p));
	await Promise.all(
		stores.map(async (s, i) => {
			s.set(`session-${i}`, { conversationId: `conv-${i}`, lastStepIdx: i, lastMessageCount: i + 1 });
			await s.flush();
		}),
	);
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string; lastStepIdx: number }>;
	assert.equal(Object.keys(disk).length, 12);
	for (let i = 0; i < 12; i++) {
		assert.equal(disk[`session-${i}`]?.conversationId, `conv-${i}`);
		assert.equal(disk[`session-${i}`]?.lastStepIdx, i);
	}
	assert.equal(fs.existsSync(`${p}.lock`), false, "lockfile must be removed after flush");
});

function createExternalBridgeLock(lockDir: string, slotId = "slot-1-000000000000000000000001", mtime?: Date): { slotDir: string; ownerFile: string } {
	const slotDir = path.join(lockDir, slotId);
	const ownerFile = path.join(slotDir, "owner");
	fs.mkdirSync(slotDir, { recursive: true });
	fs.writeFileSync(ownerFile, slotId);
	if (mtime) {
		fs.utimesSync(ownerFile, mtime, mtime);
		fs.utimesSync(slotDir, mtime, mtime);
		fs.utimesSync(lockDir, mtime, mtime);
	}
	return { slotDir, ownerFile };
}

test("SessionStore: recovers a stale lock directory left by a crashed process", async () => {
	const p = tmpStorePath();
	const staleTime = new Date(Date.now() - 60_000);
	createExternalBridgeLock(`${p}.lock`, "slot-99999-000000000000000000000001", staleTime);
	const store = new SessionStore(p, { lockStaleMs: 2_000 });
	store.set("recovered", { conversationId: "conv-ok", lastStepIdx: 1, lastMessageCount: 2 });
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.recovered?.conversationId, "conv-ok");
	assert.equal(fs.existsSync(`${p}.lock`), false);
});

test("SessionStore: fails closed without deleting unrecognized files in lock directory", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	fs.mkdirSync(lockDir);
	const unrelated = path.join(lockDir, "unrelated.txt");
	fs.writeFileSync(unrelated, "keep-me");
	const staleTime = new Date(Date.now() - 60_000);
	fs.utimesSync(unrelated, staleTime, staleTime);
	fs.utimesSync(lockDir, staleTime, staleTime);

	try {
		const store = new SessionStore(p, { lockTimeoutMs: 2_000, lockStaleMs: 50 });
		store.set("k", { conversationId: "c", lastStepIdx: 0, lastMessageCount: 1 });
		await assert.rejects(() => store.flush(), /unrecognized entries/);
		assert.equal(fs.readFileSync(unrelated, "utf8"), "keep-me", "unrelated file must never be deleted");
	} finally {
		fs.rmSync(lockDir, { recursive: true, force: true });
	}
});

test("SessionStore: cleans up staging directory when writing owner marker fails", async () => {
	const p = tmpStorePath();
	const origWriteFile = fs.promises.writeFile.bind(fs.promises);
	const spy = vi.spyOn(fs.promises, "writeFile").mockImplementation(((file: any, ...rest: any[]) => {
		if (typeof file === "string" && file.includes(".staging.") && file.endsWith(`${path.sep}owner`)) {
			const err = Object.assign(new Error("no space left on device"), { code: "ENOSPC" });
			return Promise.reject(err);
		}
		return (origWriteFile as (...a: any[]) => any)(file, ...rest);
	}) as typeof fs.promises.writeFile);

	try {
		const store = new SessionStore(p, { lockTimeoutMs: 2_000 });
		for (let i = 0; i < 3; i++) {
			store.set(`k-${i}`, { conversationId: `c-${i}`, lastStepIdx: i, lastMessageCount: i + 1 });
			await assert.rejects(() => store.flush(), /no space left on device/);
		}
		const leftovers = fs.readdirSync(path.dirname(p)).filter((name) => name.includes(".staging."));
		assert.deepEqual(leftovers, [], `expected no leaked staging dirs, found ${JSON.stringify(leftovers)}`);
	} finally {
		spy.mockRestore();
	}
});

test("SessionStore: waits for a live lock directory holder until released and then persists", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	createExternalBridgeLock(lockDir);
	const store = new SessionStore(p);
	store.set("waited", { conversationId: "conv-wait", lastStepIdx: 0, lastMessageCount: 1 });
	setTimeout(() => {
		fs.rmSync(lockDir, { recursive: true, force: true });
	}, 45);
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.waited?.conversationId, "conv-wait");
	assert.equal(fs.existsSync(lockDir), false);
});

test("SessionStore: set -> clear -> set keeps only post-clear mutations on disk", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("before", { conversationId: "conv-before", lastStepIdx: 1, lastMessageCount: 2 });
	store.clear();
	store.set("after", { conversationId: "conv-after", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.before, undefined);
	assert.equal(disk.after?.conversationId, "conv-after");
});

test("SessionStore: synchronous bursts under a held lock coalesce into one timeout instead of stacking", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	createExternalBridgeLock(lockDir);
	try {
		const store = new SessionStore(p, { lockTimeoutMs: 80 });
		const start = Date.now();
		for (let i = 0; i < 8; i++) {
			store.set(`k-${i}`, { conversationId: `c-${i}`, lastStepIdx: i, lastMessageCount: 1 });
		}
		await assert.rejects(() => store.flush(), /Timed out waiting for session store lock/);
		const elapsed = Date.now() - start;
		assert.ok(elapsed < 400, `expected single coalesced timeout (~80ms), got ${elapsed}ms`);
		// Once released, a follow-up flush persists all 8 coalesced keys.
		fs.rmSync(lockDir, { recursive: true, force: true });
		await store.flush();
		const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
		assert.equal(Object.keys(disk).length, 8);
		assert.equal(disk["k-7"]?.conversationId, "c-7");
	} finally {
		fs.rmSync(lockDir, { recursive: true, force: true });
	}
});

test("SessionStore: non-directory lock paths (file, dangling symlink, FIFO) fail promptly", async () => {
	const pFile = tmpStorePath();
	fs.writeFileSync(`${pFile}.lock`, "stray-file\n");
	const storeFile = new SessionStore(pFile, { lockTimeoutMs: 2_000 });
	storeFile.set("k", { conversationId: "c", lastStepIdx: 0, lastMessageCount: 1 });
	await assert.rejects(() => storeFile.flush(), /lock path is not a directory/);

	if (process.platform !== "win32") {
		const pSym = tmpStorePath();
		fs.symlinkSync(path.join(path.dirname(pSym), "does-not-exist"), `${pSym}.lock`);
		const storeSym = new SessionStore(pSym, { lockTimeoutMs: 2_000 });
		storeSym.set("k", { conversationId: "c", lastStepIdx: 0, lastMessageCount: 1 });
		await assert.rejects(() => storeSym.flush(), /lock path is not a directory/);

		const pFifo = tmpStorePath();
		execFileSync("mkfifo", [`${pFifo}.lock`]);
		const storeFifo = new SessionStore(pFifo, { lockTimeoutMs: 2_000 });
		storeFifo.set("k", { conversationId: "c", lastStepIdx: 0, lastMessageCount: 1 });
		const start = Date.now();
		await assert.rejects(() => storeFifo.flush(), /lock path is not a directory/);
		assert.ok(Date.now() - start < 500, "FIFO lock path must fail immediately without blocking");
	}
});

test("SessionStore: unreadable sessions.json throws on flush instead of overwriting unrelated bindings", async () => {
	const p = tmpStorePath();
	fs.writeFileSync(p, JSON.stringify({ existing: { conversationId: "keep-me", lastStepIdx: 2, lastMessageCount: 3 } }) + "\n");
	const useChmod = process.platform !== "win32" && process.getuid?.() !== 0;
	const origReadFile = fs.promises.readFile.bind(fs.promises);
	const readSpy = useChmod
		? null
		: vi.spyOn(fs.promises, "readFile").mockImplementation(((filePath: Parameters<typeof fs.promises.readFile>[0], ...rest: any[]) => {
				if (String(filePath) === p) {
					return Promise.reject(Object.assign(new Error(`EACCES: permission denied, open '${p}'`), { code: "EACCES" }));
				}
				return origReadFile(filePath, ...(rest as []));
			}) as typeof fs.promises.readFile);
	if (useChmod) fs.chmodSync(p, 0o000);
	try {
		const store = new SessionStore(p);
		store.set("new-key", { conversationId: "c-new", lastStepIdx: 0, lastMessageCount: 1 });
		await assert.rejects(() => store.flush(), /EACCES/);
	} finally {
		readSpy?.mockRestore();
		if (useChmod) fs.chmodSync(p, 0o600);
	}
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.existing?.conversationId, "keep-me");
	assert.equal(disk["new-key"], undefined);
});

test("SessionStore: failed clearNow() leaves no destructive retry queued for a later flush()", async () => {
	const p = tmpStorePath();
	const storeA = new SessionStore(p, { lockTimeoutMs: 2_000 });
	storeA.set("initial", { conversationId: "c-initial", lastStepIdx: 0, lastMessageCount: 1 });
	await storeA.flush();

	// Break locking so clearNow() fails.
	fs.writeFileSync(`${p}.lock`, "stray-file\n");
	await assert.rejects(() => storeA.clearNow(), /lock path is not a directory/);
	// In-memory state stays intact on failed clear.
	assert.equal(storeA.get("initial")?.conversationId, "c-initial");

	// Clear the lock obstruction and let another process persist a new binding.
	fs.unlinkSync(`${p}.lock`);
	const storeB = new SessionStore(p);
	storeB.set("later", { conversationId: "c-later", lastStepIdx: 1, lastMessageCount: 2 });
	await storeB.flush();

	// A later flush() on storeA (e.g. session_shutdown) must not replay the failed clear.
	await storeA.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.initial?.conversationId, "c-initial");
	assert.equal(disk.later?.conversationId, "c-later");

	// Ordinary pending writes still retry after a failed clearNow().
	fs.writeFileSync(`${p}.lock`, "stray-file\n");
	storeA.set("queued", { conversationId: "c-queued", lastStepIdx: 2, lastMessageCount: 3 });
	await assert.rejects(() => storeA.flush(), /lock path is not a directory/);
	await assert.rejects(() => storeA.clearNow(), /lock path is not a directory/);
	fs.unlinkSync(`${p}.lock`);
	await storeA.flush();
	const diskAfter = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(diskAfter.initial?.conversationId, "c-initial");
	assert.equal(diskAfter.later?.conversationId, "c-later");
	assert.equal(diskAfter.queued?.conversationId, "c-queued");
});

test("SessionStore: clearNow() establishes clear boundary at invocation and preserves later writes", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	store.set("before", { conversationId: "c-before", lastStepIdx: 0, lastMessageCount: 1 });
	const clearPromise = store.clearNow();
	store.set("after", { conversationId: "c-after", lastStepIdx: 1, lastMessageCount: 2 });
	await clearPromise;
	await store.flush();

	assert.equal(store.get("before"), null);
	assert.equal(store.get("after")?.conversationId, "c-after");
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.before, undefined);
	assert.equal(disk.after?.conversationId, "c-after");
});

test("/agy clear reports flush failure to stderr without UI, via ui.notify with UI, and keeps shutdown warnings on stderr", async () => {
	const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "agy-clear-"));
	const home = path.join(scratch, "home");
	const agentDir = path.join(scratch, "agent");
	const bridgeRoot = path.join(agentDir, "antigravity-bridge");
	fs.mkdirSync(home, { recursive: true });
	fs.mkdirSync(bridgeRoot, { recursive: true });
	const sessionsFile = path.join(bridgeRoot, "sessions.json");
	fs.writeFileSync(sessionsFile, JSON.stringify({ keep: { conversationId: "c-1", lastStepIdx: 0, lastMessageCount: 1 } }) + "\n");
	fs.writeFileSync(`${sessionsFile}.lock`, "stray-file\n");

	const envKeys = ["PI_CODING_AGENT_DIR", "HOME", "USERPROFILE", "AGY_BIN", "AGY_AGENTS_ROOT", "AGY_ASK_TOOL"] as const;
	const prevEnvs = envKeys.map((k) => [k, process.env[k]] as const);
	const realmKey = Symbol.for("pi-antigravity-bridge.runtime");
	const legacyActiveKey = Symbol.for("pi-antigravity-bridge:active");
	const prevRealm = (globalThis as Record<symbol, unknown>)[realmKey];
	const prevLegacyActive = (globalThis as Record<symbol, unknown>)[legacyActiveKey];

	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.HOME = home;
	process.env.USERPROFILE = home;
	process.env.AGY_BIN = path.join(scratch, "missing-agy");
	process.env.AGY_AGENTS_ROOT = path.join(scratch, "agents");
	process.env.AGY_ASK_TOOL = "off";
	delete (globalThis as Record<symbol, unknown>)[realmKey];
	delete (globalThis as Record<symbol, unknown>)[legacyActiveKey];

	const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
	try {
		vi.resetModules();
		const commands = new Map<string, (args: string, ctx: any) => Promise<void>>();
		const handlers = new Map<string, Array<(event: any, ctx: any) => unknown>>();
		const pi: any = new Proxy(
			{
				registerCommand: (name: string, opts: any) => commands.set(name, opts.handler),
				on: (event: string, fn: any) => {
					const list = handlers.get(event) ?? [];
					list.push(fn);
					handlers.set(event, list);
				},
			},
			{
				get(target, prop) {
					return prop in target ? (target as any)[prop] : () => {};
				},
			},
		);
		const { default: register } = await import("../extensions/index.js");
		await register(pi);
		const agyHandler = commands.get("agy");
		assert.ok(agyHandler, "expected /agy command to be registered");

		// Print-mode /agy clear fails on stray lock: writes to stderr and must not cache no-op UI.
		const headlessNotify = vi.fn();
		await agyHandler("clear", { hasUI: false, mode: "print", ui: { notify: headlessNotify } });
		assert.equal(headlessNotify.mock.calls.length, 0);
		assert.ok(
			errSpy.mock.calls.some(([msg]) =>
				String(msg).includes("[antigravity-bridge] Failed to clear antigravity session bindings:"),
			),
			`expected stderr error, got: ${JSON.stringify(errSpy.mock.calls)}`,
		);

		// A later shutdown flush failure after a print-mode command must still reach stderr.
		const realm = (globalThis as Record<symbol, unknown>)[realmKey] as { store: SessionStore } | undefined;
		assert.ok(realm, "expected bridge realm");
		errSpy.mockClear();
		realm.store.set("unsaved", { conversationId: "c-unsaved", lastStepIdx: 0, lastMessageCount: 1 });
		for (const fn of handlers.get("session_shutdown") ?? []) {
			await fn({}, { hasUI: false, ui: { notify: headlessNotify } });
		}
		assert.equal(headlessNotify.mock.calls.length, 0);
		assert.ok(
			errSpy.mock.calls.some(([msg]) =>
				String(msg).includes("[antigravity-bridge] Failed to persist Antigravity session bindings:"),
			),
			`expected shutdown stderr warning, got: ${JSON.stringify(errSpy.mock.calls)}`,
		);

		// UI-capable /agy clear reports via ui.notify("error") instead of stderr.
		errSpy.mockClear();
		const uiNotify = vi.fn();
		await agyHandler("clear", { hasUI: true, mode: "interactive", ui: { notify: uiNotify } });
		assert.equal(errSpy.mock.calls.length, 0);
		assert.equal(uiNotify.mock.calls.length, 1);
		assert.match(String(uiNotify.mock.calls[0]?.[0]), /^Failed to clear antigravity session bindings:/);
		assert.equal(uiNotify.mock.calls[0]?.[1], "error");
	} finally {
		errSpy.mockRestore();
		if (prevRealm === undefined) delete (globalThis as Record<symbol, unknown>)[realmKey];
		else (globalThis as Record<symbol, unknown>)[realmKey] = prevRealm;
		if (prevLegacyActive === undefined) delete (globalThis as Record<symbol, unknown>)[legacyActiveKey];
		else (globalThis as Record<symbol, unknown>)[legacyActiveKey] = prevLegacyActive;
		for (const [k, prev] of prevEnvs) {
			if (prev === undefined) delete process.env[k];
			else process.env[k] = prev;
		}
		fs.rmSync(scratch, { recursive: true, force: true });
	}
});

test("SessionStore: repeated failed flushes compact retry state to last clear and final mutation per key", async () => {
	const p = tmpStorePath();
	fs.writeFileSync(`${p}.lock`, "stray-file\n");
	const store = new SessionStore(p, { lockTimeoutMs: 500 });

	for (let round = 0; round < 5; round++) {
		for (let i = 0; i < 1_000; i++) {
			store.set("hot-key", { conversationId: `conv-${round}-${i}`, lastStepIdx: i, lastMessageCount: i + 1 });
		}
		await assert.rejects(() => store.flush(), /lock path is not a directory/);
	}
	const pendingAfterSets = (store as unknown as { pendingOps: unknown[] }).pendingOps;
	assert.equal(pendingAfterSets.length, 1, `expected compacted retry queue of 1, got ${pendingAfterSets.length}`);

	// Verify compaction across a clear boundary keeps clear + final surviving sets only.
	store.clear();
	store.set("ephemeral", { conversationId: "c-eph", lastStepIdx: 0, lastMessageCount: 1 });
	store.delete("ephemeral");
	store.set("survivor", { conversationId: "c-surv-1", lastStepIdx: 0, lastMessageCount: 1 });
	store.set("survivor", { conversationId: "c-surv-2", lastStepIdx: 1, lastMessageCount: 2 });
	await assert.rejects(() => store.flush(), /lock path is not a directory/);
	const pendingAfterClear = (store as unknown as { pendingOps: Array<{ kind: string; key?: string }> }).pendingOps;
	assert.deepEqual(
		pendingAfterClear.map((op) => (op.key ? `${op.kind}:${op.key}` : op.kind)),
		["clear", "set:survivor"],
	);

	fs.unlinkSync(`${p}.lock`);
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string } | number | string>;
	assert.deepEqual(
		Object.keys(disk).filter((k) => k !== "__clearEpoch__" && k !== "__clearId__"),
		["survivor"],
	);
	assert.equal(disk.__clearEpoch__, 1);
	assert.equal(typeof disk.__clearId__, "string");
	assert.equal((disk.survivor as { conversationId: string } | undefined)?.conversationId, "c-surv-2");
});

test("SessionStore: 6 separate processes contending on one stale lock directory preserve all 6 keys", { timeout: 20_000 }, async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const staleTime = new Date(Date.now() - 60_000);
	createExternalBridgeLock(lockDir, "slot-99999-000000000000000000000001", staleTime);

	const workerScript = `
		import { SessionStore } from ${JSON.stringify(SESSIONS_MODULE_URL)};
		const [storePath, key, convId] = process.argv.slice(1);
		const store = new SessionStore(storePath, { lockTimeoutMs: 10000, lockStaleMs: 300 });
		store.set(key, { conversationId: convId, lastStepIdx: 1, lastMessageCount: 2 });
		await store.flush();
	`;

	const results = await Promise.all(
		Array.from({ length: 6 }, (_, i) => {
			return new Promise<{ code: number | null; stderr: string }>((resolve) => {
				const child = spawn(
					process.execPath,
					["--import", "tsx", "--input-type=module", "-e", workerScript, p, `proc-${i}`, `conv-${i}`],
					{ cwd: PACKAGE_ROOT, stdio: ["ignore", "ignore", "pipe"] },
				);
				let stderr = "";
				child.stderr.on("data", (chunk) => {
					stderr += String(chunk);
				});
				child.on("close", (code) => resolve({ code, stderr }));
			});
		}),
	);

	for (const [i, res] of results.entries()) {
		assert.equal(res.code, 0, `worker ${i} failed: ${res.stderr}`);
	}
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(Object.keys(disk).length, 6, `expected all 6 keys, got ${JSON.stringify(Object.keys(disk))}`);
	for (let i = 0; i < 6; i++) {
		assert.equal(disk[`proc-${i}`]?.conversationId, `conv-${i}`);
	}
	const debris = fs.readdirSync(path.dirname(p)).filter((name) => name !== "sessions.json");
	assert.deepEqual(debris, [], `unexpected lock debris left behind: ${JSON.stringify(debris)}`);
});

test.skipIf(process.platform === "win32")("SessionStore: paused stale writer after ownership check cannot overwrite successor commit or remove successor lock (separate processes)", { timeout: 20_000 }, async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const readyFlag = path.join(path.dirname(p), "writer-a-at-rename.flag");
	const resumeFlag = path.join(path.dirname(p), "writer-a-resume.flag");

	// Writer A pauses synchronously INSIDE fs.renameSync — strictly AFTER
	// assertHeldSync() has already passed and right before the kernel rename.
	// While paused, its lock goes stale, separate process Writer B reclaims and
	// commits [B], and a fresh successor lock C is placed at lockDir. When Writer A
	// resumes and executes the real renameSync, the kernel rejects it (ENOENT) so
	// flush() fails closed with ECOMPROMISED without clobbering B's commit or C's lock.
	const writerAScript = `
		import fs from "node:fs";
		import { SessionStore } from ${JSON.stringify(SESSIONS_MODULE_URL)};
		const [storePath, readyPath, resumePath] = process.argv.slice(1);
		const origRenameSync = fs.renameSync.bind(fs);
		const waitBuf = new Int32Array(new SharedArrayBuffer(4));
		let paused = false;
		fs.renameSync = function patchedRenameSync(src, dst) {
			if (!paused && typeof src === "string" && src.endsWith("/commit.tmp")) {
				paused = true;
				fs.writeFileSync(readyPath, "ready");
				while (!fs.existsSync(resumePath)) {
					Atomics.wait(waitBuf, 0, 0, 15);
				}
			}
			return origRenameSync(src, dst);
		};
		const store = new SessionStore(storePath, { lockTimeoutMs: 5000, lockStaleMs: 120 });
		store.set("writer-a", { conversationId: "conv-a", lastStepIdx: 1, lastMessageCount: 1 });
		try {
			await store.flush();
			process.send?.({ done: true, ok: true });
		} catch (err) {
			process.send?.({ done: true, ok: false, code: err?.code ?? null, message: String(err?.message ?? err) });
		}
	`;

	const writerBScript = `
		import { SessionStore } from ${JSON.stringify(SESSIONS_MODULE_URL)};
		const [storePath] = process.argv.slice(1);
		const store = new SessionStore(storePath, { lockTimeoutMs: 5000, lockStaleMs: 120 });
		store.set("writer-b", { conversationId: "conv-b", lastStepIdx: 2, lastMessageCount: 2 });
		await store.flush();
	`;

	const childA = spawn(
		process.execPath,
		["--import", "tsx", "--input-type=module", "-e", writerAScript, p, readyFlag, resumeFlag],
		{ cwd: PACKAGE_ROOT, stdio: ["ignore", "ignore", "pipe", "ipc"] },
	);
	let stderrA = "";
	childA.stderr?.on("data", (chunk) => {
		stderrA += String(chunk);
	});

	try {
		const deadline = Date.now() + 5_000;
		while (!fs.existsSync(readyFlag)) {
			if (Date.now() > deadline) throw new Error(`writer A did not reach renameSync: ${stderrA}`);
			await new Promise((resolve) => setTimeout(resolve, 15));
		}

		// Wait past staleMs while Writer A is blocked synchronously inside renameSync
		// (so its heartbeat cannot fire), then let Writer B reclaim and commit.
		await new Promise((resolve) => setTimeout(resolve, 180));

		const resB = await new Promise<{ code: number | null; stderr: string }>((resolve) => {
			const childB = spawn(
				process.execPath,
				["--import", "tsx", "--input-type=module", "-e", writerBScript, p],
				{ cwd: PACKAGE_ROOT, stdio: ["ignore", "ignore", "pipe"] },
			);
			let stderr = "";
			childB.stderr.on("data", (chunk) => {
				stderr += String(chunk);
			});
			childB.on("close", (code) => resolve({ code, stderr }));
		});
		assert.equal(resB.code, 0, `writer B failed: ${resB.stderr}`);

		// Place a fresh successor lock C at lockDir before resuming A to ensure A's finally does not remove C's lock.
		const { ownerFile: successorOwner } = createExternalBridgeLock(lockDir, "slot-88888-000000000000000000000002");
		const successorIno = fs.lstatSync(lockDir).ino;

		const outcomeA = await new Promise<{ ok: boolean; code: string | null; message?: string }>((resolve, reject) => {
			childA.once("message", (msg: any) => {
				if (msg?.done) resolve(msg);
			});
			childA.once("exit", (code) => reject(new Error(`writer A exited without reporting (${code}): ${stderrA}`)));
			fs.writeFileSync(resumeFlag, "go");
		});

		assert.equal(outcomeA.ok, false, "paused writer A must fail closed after losing its lock");
		assert.equal(outcomeA.code, "ECOMPROMISED");

		const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
		assert.equal(disk["writer-b"]?.conversationId, "conv-b", "writer B's commit must survive");
		assert.equal(disk["writer-a"], undefined, "stale writer A must not overwrite writer B's commit");

		assert.equal(fs.existsSync(lockDir), true, "successor lock C must remain intact");
		assert.equal(fs.lstatSync(lockDir).ino, successorIno, "successor lock C inode must remain intact");
		assert.equal(fs.existsSync(successorOwner), true, "successor lock C owner file must remain intact");
	} finally {
		try {
			fs.writeFileSync(resumeFlag, "go");
		} catch {
			/* ignore */
		}
		if (childA.exitCode === null) {
			const exited = new Promise<void>((resolve) => childA.once("close", () => resolve()));
			childA.kill("SIGKILL");
			await exited;
		}
		fs.rmSync(lockDir, { recursive: true, force: true });
	}
});

test.skipIf(process.platform === "win32")("SessionStore: paused stale reclaimer cannot move or disturb a fresh successor lock (separate processes)", { timeout: 20_000 }, async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const staleSlotName = "slot-77777-000000000000000000000001";
	const staleTime = new Date(Date.now() - 60_000);
	createExternalBridgeLock(lockDir, staleSlotName, staleTime);

	// Reclaimer A pauses right before tearing down the observed stale slot in
	// place. While A is paused, Writer B reclaims the stale slot, acquires a
	// fresh lock (with compatible 1000ms stale threshold on both A and B), and
	// holds it while A resumes and executes its teardown syscalls on the stale
	// slot pathname. A must acknowledge the attempted teardown before B commits
	// and must leave B's fresh lock untouched.
	const reclaimerAScript = `
		import fs from "node:fs";
		import { SessionStore } from ${JSON.stringify(SESSIONS_MODULE_URL)};
		const [storePath, staleSlot] = process.argv.slice(1);
		const origUnlink = fs.promises.unlink.bind(fs.promises);
		const origRmdir = fs.promises.rmdir.bind(fs.promises);
		let paused = false;
		let notified = false;
		fs.promises.unlink = async function patchedUnlink(target) {
			if (!paused && typeof target === "string" && target.includes(staleSlot) && target.endsWith("/commit.tmp")) {
				paused = true;
				process.send?.("at-reclaim-teardown");
				await new Promise((resolve) => {
					process.once("message", (msg) => {
						if (msg === "resume-reclaim") resolve();
					});
				});
			}
			return origUnlink(target);
		};
		fs.promises.rmdir = async function patchedRmdir(target) {
			try {
				return await origRmdir(target);
			} finally {
				if (paused && !notified && typeof target === "string" && target.endsWith("/" + staleSlot)) {
					notified = true;
					process.send?.("reclaim-attempted");
				}
			}
		};
		const store = new SessionStore(storePath, { lockTimeoutMs: 5000, lockStaleMs: 1000 });
		store.set("reclaimer-a", { conversationId: "conv-a", lastStepIdx: 1, lastMessageCount: 1 });
		try {
			await store.flush();
			process.send?.({ done: true, ok: true });
		} catch (err) {
			process.send?.({ done: true, ok: false, code: err?.code ?? null, message: String(err?.message ?? err) });
		}
	`;

	const successorBScript = `
		import fs from "node:fs";
		import { SessionStore } from ${JSON.stringify(SESSIONS_MODULE_URL)};
		const [storePath] = process.argv.slice(1);
		const origWriteFile = fs.promises.writeFile.bind(fs.promises);
		let held = false;
		fs.promises.writeFile = async function patchedWriteFile(file, data, opts) {
			const res = await origWriteFile(file, data, opts);
			if (!held && typeof file === "string" && file.endsWith("/commit.tmp")) {
				held = true;
				process.send?.("b-holding-fresh-lock");
				await new Promise((resolve) => {
					process.once("message", (msg) => {
						if (msg === "b-commit") resolve();
					});
				});
			}
			return res;
		};
		const store = new SessionStore(storePath, { lockTimeoutMs: 5000, lockStaleMs: 1000 });
		store.set("successor-b", { conversationId: "conv-b", lastStepIdx: 2, lastMessageCount: 2 });
		try {
			await store.flush();
			process.send?.({ done: true, ok: true });
		} catch (err) {
			process.send?.({ done: true, ok: false, code: err?.code ?? null, message: String(err?.message ?? err) });
		}
	`;

	const childA = spawn(
		process.execPath,
		["--import", "tsx", "--input-type=module", "-e", reclaimerAScript, p, staleSlotName],
		{ cwd: PACKAGE_ROOT, stdio: ["ignore", "ignore", "pipe", "ipc"] },
	);
	let stderrA = "";
	childA.stderr?.on("data", (chunk) => {
		stderrA += String(chunk);
	});

	let childB: ReturnType<typeof spawn> | null = null;
	let stderrB = "";
	try {
		await new Promise<void>((resolve, reject) => {
			childA.once("message", (msg) => {
				if (msg === "at-reclaim-teardown") resolve();
			});
			childA.once("exit", (code) => reject(new Error(`reclaimer A exited early (${code}): ${stderrA}`)));
		});

		childB = spawn(
			process.execPath,
			["--import", "tsx", "--input-type=module", "-e", successorBScript, p],
			{ cwd: PACKAGE_ROOT, stdio: ["ignore", "ignore", "pipe", "ipc"] },
		);
		childB.stderr?.on("data", (chunk) => {
			stderrB += String(chunk);
		});
		await new Promise<void>((resolve, reject) => {
			childB!.once("message", (msg) => {
				if (msg === "b-holding-fresh-lock") resolve();
			});
			childB!.once("exit", (code) => reject(new Error(`successor B exited early (${code}): ${stderrB}`)));
		});

		const lockInoBefore = fs.lstatSync(lockDir).ino;
		const attempted = new Promise<void>((resolve, reject) => {
			const onMsg = (msg: unknown) => {
				if (msg === "reclaim-attempted") {
					childA.off("message", onMsg);
					resolve();
				}
			};
			childA.on("message", onMsg);
			childA.once("exit", (code) => reject(new Error(`reclaimer A exited before ack (${code}): ${stderrA}`)));
		});

		// Resume A while B is actively holding its fresh lock, and wait for A's
		// explicit IPC ack that teardown ran against the stale slot pathname.
		childA.send("resume-reclaim");
		await attempted;

		// B's fresh lock must still be untouched at lockDir.
		assert.equal(fs.lstatSync(lockDir).ino, lockInoBefore, "paused reclaimer A must not disturb successor B's fresh lock");

		const outcomeBPromise = new Promise<{ ok: boolean; code: string | null; message?: string }>((resolve, reject) => {
			childB!.once("message", (msg: any) => {
				if (msg?.done) resolve(msg);
			});
			childB!.once("exit", (code) => reject(new Error(`successor B exited without reporting (${code}): ${stderrB}`)));
		});
		const outcomeAPromise = new Promise<{ ok: boolean; code: string | null; message?: string }>((resolve, reject) => {
			childA.once("message", (msg: any) => {
				if (msg?.done) resolve(msg);
			});
			childA.once("exit", (code) => reject(new Error(`reclaimer A exited without reporting (${code}): ${stderrA}`)));
		});

		childB.send("b-commit");
		const [outcomeB, outcomeA] = await Promise.all([outcomeBPromise, outcomeAPromise]);
		assert.equal(outcomeB.ok, true, `successor B must commit cleanly, got: ${JSON.stringify(outcomeB)}`);
		assert.equal(outcomeA.ok, true, `reclaimer A must commit cleanly after B releases, got: ${JSON.stringify(outcomeA)}`);

		const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
		assert.equal(disk["successor-b"]?.conversationId, "conv-b");
		assert.equal(disk["reclaimer-a"]?.conversationId, "conv-a");
	} finally {
		for (const child of [childA, childB]) {
			if (child && child.exitCode === null) {
				const exited = new Promise<void>((resolve) => child.once("close", () => resolve()));
				child.kill("SIGKILL");
				await exited;
			}
		}
		fs.rmSync(lockDir, { recursive: true, force: true });
	}
});

test.skipIf(process.platform === "win32")("SessionStore: repointing a symlinked store dir while waiting reads and commits the locked canonical file", async () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-sessions-symlink-"));
	createdTmpRoots.push(root);
	const dirA = path.join(root, "dir-a");
	const dirB = path.join(root, "dir-b");
	const linkDir = path.join(root, "active-link");
	fs.mkdirSync(dirA, { recursive: true });
	fs.mkdirSync(dirB, { recursive: true });
	fs.writeFileSync(
		path.join(dirA, "sessions.json"),
		JSON.stringify({ "keep-a": { conversationId: "conv-a-existing", lastStepIdx: 1, lastMessageCount: 1 } }) + "\n",
	);
	fs.writeFileSync(
		path.join(dirB, "sessions.json"),
		JSON.stringify({ "only-b": { conversationId: "conv-b-only", lastStepIdx: 9, lastMessageCount: 9 } }) + "\n",
	);
	fs.symlinkSync(dirA, linkDir);

	const lockDirA = path.join(dirA, "sessions.json.lock");
	createExternalBridgeLock(lockDirA, "slot-55555-000000000000000000000001");

	const store = new SessionStore(path.join(linkDir, "sessions.json"), { lockTimeoutMs: 5000, lockStaleMs: 5000 });
	store.set("new-a", { conversationId: "conv-a-new", lastStepIdx: 2, lastMessageCount: 2 });
	const pending = store.flush();

	// Wait until flush() has resolved canonicalDir -> dirA and created its staging
	// directory inside dirA before repointing active-link -> dirB.
	const waitDeadline = Date.now() + 3000;
	while (!fs.readdirSync(dirA).some((name) => name.startsWith("sessions.json.lock.staging."))) {
		if (Date.now() >= waitDeadline) {
			throw new Error("Timed out waiting for staging directory in dirA");
		}
		await new Promise((resolve) => setTimeout(resolve, 5));
	}
	const tmpLink = path.join(root, "active-link.next");
	fs.symlinkSync(dirB, tmpLink);
	fs.renameSync(tmpLink, linkDir);
	fs.rmSync(lockDirA, { recursive: true, force: true });

	await pending;

	const diskA = JSON.parse(fs.readFileSync(path.join(dirA, "sessions.json"), "utf8")) as Record<string, { conversationId: string }>;
	const diskB = JSON.parse(fs.readFileSync(path.join(dirB, "sessions.json"), "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(diskA["keep-a"]?.conversationId, "conv-a-existing", "dirA's existing binding must be preserved");
	assert.equal(diskA["new-a"]?.conversationId, "conv-a-new", "new binding must land in locked dirA");
	assert.equal(diskA["only-b"], undefined, "dirB's bindings must never be merged into dirA");
	assert.equal(diskB["only-b"]?.conversationId, "conv-b-only", "dirB must remain untouched");
});

test("SessionStore: recovers an empty lock root even when rename over an existing empty dir fails (Windows MoveFileExW semantics)", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	fs.mkdirSync(lockDir);

	const canonicalLockDir = path.join(fs.realpathSync(path.dirname(p)), path.basename(lockDir));
	const origRename = fs.promises.rename.bind(fs.promises);
	const origRmdir = fs.promises.rmdir.bind(fs.promises);
	let blockedCount = 0;
	let removedEmptyRoot = false;
	vi.spyOn(fs.promises, "rename").mockImplementation(async (src, dst) => {
		// Reject EVERY rename while the empty lock root still exists (Windows
		// MoveFileExW semantics), so success requires removing the empty root first.
		if (String(dst) === canonicalLockDir && fs.existsSync(canonicalLockDir)) {
			blockedCount += 1;
			throw Object.assign(new Error("EPERM: operation not permitted, rename"), { code: "EPERM" });
		}
		return origRename(src, dst);
	});
	vi.spyOn(fs.promises, "rmdir").mockImplementation(async (dir) => {
		if (String(dir) === canonicalLockDir) removedEmptyRoot = true;
		return origRmdir(dir);
	});

	const store = new SessionStore(p, { lockTimeoutMs: 2000, lockStaleMs: 500 });
	store.set("win-k", { conversationId: "conv-win", lastStepIdx: 1, lastMessageCount: 1 });
	await store.flush();

	assert.ok(blockedCount >= 1, "expected at least one EPERM while empty lock root existed");
	assert.equal(removedEmptyRoot, true, "expected rmdir fallback to remove the empty lock root");
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk["win-k"]?.conversationId, "conv-win");
	assert.equal(fs.existsSync(lockDir), false);
});

test("SessionStore: sweeps orphaned dead-PID .staging.* directories while leaving unrecognized staging dirs untouched", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const deadToken = "999999-000000000000000000000001";
	const deadStaging = `${lockDir}.staging.${deadToken}`;
	const staleTime = new Date(Date.now() - 60_000);
	createExternalBridgeLock(deadStaging, `slot-${deadToken}`, staleTime);

	const foreignToken = "999999-000000000000000000000002";
	const foreignStaging = `${lockDir}.staging.${foreignToken}`;
	fs.mkdirSync(foreignStaging, { recursive: true });
	const foreignFile = path.join(foreignStaging, "unrelated.txt");
	fs.writeFileSync(foreignFile, "keep me\n");
	fs.utimesSync(foreignStaging, staleTime, staleTime);

	const store = new SessionStore(p, { lockTimeoutMs: 2000, lockStaleMs: 100 });
	store.set("sweep-k", { conversationId: "conv-sweep", lastStepIdx: 1, lastMessageCount: 1 });
	await store.flush();

	assert.equal(fs.existsSync(deadStaging), false, "stale bridge-owned dead-PID staging dir must be swept");
	assert.equal(fs.existsSync(foreignFile), true, "staging dir with unrecognized contents must not be deleted");
});

test("/agy clear preserves a compaction handoff re-armed for a snapshotted key while waiting on the lock", async () => {
	const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "agy-clear-handoff-"));
	const home = path.join(scratch, "home");
	const agentDir = path.join(scratch, "agent");
	const bridgeRoot = path.join(agentDir, "antigravity-bridge");
	fs.mkdirSync(home, { recursive: true });
	fs.mkdirSync(bridgeRoot, { recursive: true });
	const sessionsFile = path.join(bridgeRoot, "sessions.json");
	const lockDir = `${sessionsFile}.lock`;

	const envKeys = ["PI_CODING_AGENT_DIR", "HOME", "USERPROFILE", "AGY_BIN", "AGY_AGENTS_ROOT", "AGY_ASK_TOOL", "AGY_ENGINE"] as const;
	const prevEnvs = envKeys.map((k) => [k, process.env[k]] as const);
	const realmKey = Symbol.for("pi-antigravity-bridge.runtime");
	const legacyActiveKey = Symbol.for("pi-antigravity-bridge:active");
	const prevRealm = (globalThis as Record<symbol, unknown>)[realmKey];
	const prevLegacyActive = (globalThis as Record<symbol, unknown>)[legacyActiveKey];

	process.env.PI_CODING_AGENT_DIR = agentDir;
	process.env.HOME = home;
	process.env.USERPROFILE = home;
	process.env.AGY_BIN = path.join(scratch, "missing-agy");
	process.env.AGY_AGENTS_ROOT = path.join(scratch, "agents");
	process.env.AGY_ASK_TOOL = "off";
	process.env.AGY_ENGINE = "acp";
	delete (globalThis as Record<symbol, unknown>)[realmKey];
	delete (globalThis as Record<symbol, unknown>)[legacyActiveKey];

	let capturedHandoffs: Set<string> | undefined;
	let activeRealm: { store: SessionStore } | undefined;
	try {
		vi.resetModules();
		const realProvider = await import("../src/provider.js");
		vi.doMock("../src/provider.js", () => ({
			...realProvider,
			createStreamSimple: (deps: Parameters<typeof realProvider.createStreamSimple>[0]) => {
				capturedHandoffs = deps.pendingCompactionHandoff;
				return realProvider.createStreamSimple(deps);
			},
		}));

		const commands = new Map<string, (args: string, ctx: any) => Promise<void>>();
		const handlers = new Map<string, Array<(event: any, ctx: any) => unknown>>();
		const pi: any = new Proxy(
			{
				registerCommand: (name: string, opts: any) => commands.set(name, opts.handler),
				on: (event: string, fn: any) => {
					const list = handlers.get(event) ?? [];
					list.push(fn);
					handlers.set(event, list);
				},
			},
			{
				get(target, prop) {
					return prop in target ? (target as any)[prop] : () => {};
				},
			},
		);
		const { default: register } = await import("../extensions/index.js");
		await register(pi);
		const agyHandler = commands.get("agy");
		const compactHandlers = handlers.get("session_compact") ?? [];
		const realm = (globalThis as Record<symbol, unknown>)[realmKey] as { store: SessionStore } | undefined;
		activeRealm = realm;
		assert.ok(agyHandler && realm && capturedHandoffs, "expected command, realm, and handoff set");

		const keyOld = realProvider.sessionKey({ sessionId: "sid-old" }, scratch, "acp");
		const keyRearmed = realProvider.sessionKey({ sessionId: "sid-rearmed" }, scratch, "acp");

		// Bind both sessions and trigger initial session_compact to arm both handoffs.
		realm.store.set(keyOld, { conversationId: "conv-old-1", lastStepIdx: 1, lastMessageCount: 2 });
		realm.store.set(keyRearmed, { conversationId: "conv-rearmed-1", lastStepIdx: 1, lastMessageCount: 2 });
		await realm.store.flush();
		for (const fn of compactHandlers) {
			await fn({}, { cwd: scratch, sessionManager: { getSessionId: () => "sid-old" } });
			await fn({}, { cwd: scratch, sessionManager: { getSessionId: () => "sid-rearmed" } });
		}
		assert.equal(capturedHandoffs.has(keyOld), true);
		assert.equal(capturedHandoffs.has(keyRearmed), true);
		await realm.store.flush();

		// Hold the lock so /agy clear blocks after taking its handoff snapshot + cutoff.
		createExternalBridgeLock(lockDir);
		const clearPromise = agyHandler("clear", { hasUI: false, mode: "print", ui: { notify: () => {} } });
		// Yield so /agy clear captures its snapshot and enters clearNow().
		await new Promise((resolve) => setTimeout(resolve, 30));

		// Re-bind and re-arm keyRearmed while /agy clear is still waiting for the lock.
		realm.store.set(keyRearmed, { conversationId: "conv-rearmed-2", lastStepIdx: 0, lastMessageCount: 1 });
		for (const fn of compactHandlers) {
			await fn({}, { cwd: scratch, sessionManager: { getSessionId: () => "sid-rearmed" } });
		}

		// Release the lock and let /agy clear and subsequent queued mutations finish.
		fs.rmSync(lockDir, { recursive: true, force: true });
		await clearPromise;
		await realm.store.flush();

		assert.equal(capturedHandoffs.has(keyOld), false, "pre-clear handoff must be cleared");
		assert.equal(capturedHandoffs.has(keyRearmed), true, "handoff re-armed after /agy clear started must survive");
		assert.equal(
			realm.store.get(keyRearmed),
			null,
			"post-clear binding rotated by compaction must be absent so next turn opens a fresh conversation",
		);
	} finally {
		vi.doUnmock("../src/provider.js");
		fs.rmSync(lockDir, { recursive: true, force: true });
		if (activeRealm) {
			await activeRealm.store.flush().catch(() => {});
		}
		if (prevRealm === undefined) delete (globalThis as Record<symbol, unknown>)[realmKey];
		else (globalThis as Record<symbol, unknown>)[realmKey] = prevRealm;
		if (prevLegacyActive === undefined) delete (globalThis as Record<symbol, unknown>)[legacyActiveKey];
		else (globalThis as Record<symbol, unknown>)[legacyActiveKey] = prevLegacyActive;
		for (const [k, prev] of prevEnvs) {
			if (prev === undefined) delete process.env[k];
			else process.env[k] = prev;
		}
		fs.rmSync(scratch, { recursive: true, force: true });
	}
});

test("SessionStore: paused contender cannot reclaim a healthy heartbeating holder", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const canonicalLockDir = path.join(fs.realpathSync(path.dirname(p)), path.basename(lockDir));
	const origReadFile = fs.promises.readFile.bind(fs.promises);
	const origLstat = fs.promises.lstat.bind(fs.promises);

	let holderEntered = false;
	let releaseHolder!: () => void;
	const holderGate = new Promise<void>((resolve) => {
		releaseHolder = resolve;
	});

	// Hold storeA inside its locked readFile for ~320 ms (well past 120 ms staleMs)
	// while its heartbeat keeps refreshing owner mtime every ~40 ms.
	vi.spyOn(fs.promises, "readFile").mockImplementation((async (filePath: fs.PathLike, options?: unknown) => {
		if (!holderEntered && String(filePath).endsWith("sessions.json")) {
			holderEntered = true;
			await holderGate;
		}
		return origReadFile(filePath, options as Parameters<typeof origReadFile>[1]);
	}) as typeof fs.promises.readFile);

	// Delay ONLY the contender's inspectLockSlot owner lstat result by 240 ms
	// (> 120 ms staleMs) AFTER sampling mtime, simulating an observer pause
	// without stalling the holder's own heartbeat.
	let delayedContender = false;
	vi.spyOn(fs.promises, "lstat").mockImplementation((async (filePath: fs.PathLike, options?: unknown) => {
		const isContenderInspect = new Error().stack?.includes("inspectLockSlot") ?? false;
		const res = await origLstat(filePath, options as Parameters<typeof origLstat>[1]);
		if (
			holderEntered &&
			isContenderInspect &&
			!delayedContender &&
			String(filePath).startsWith(canonicalLockDir + path.sep) &&
			String(filePath).endsWith(`${path.sep}owner`)
		) {
			delayedContender = true;
			await new Promise((resolve) => setTimeout(resolve, 240));
		}
		return res;
	}) as typeof fs.promises.lstat);

	const storeA = new SessionStore(p, { lockTimeoutMs: 3000, lockStaleMs: 120 });
	const storeB = new SessionStore(p, { lockTimeoutMs: 3000, lockStaleMs: 120 });

	storeA.set("holder", { conversationId: "conv-holder", lastStepIdx: 1, lastMessageCount: 1 });
	const flushA = storeA.flush();
	while (!holderEntered) {
		await new Promise((resolve) => setTimeout(resolve, 5));
	}

	storeB.set("contender", { conversationId: "conv-contender", lastStepIdx: 2, lastMessageCount: 2 });
	const flushB = storeB.flush();

	await new Promise((resolve) => setTimeout(resolve, 320));
	releaseHolder();

	await Promise.all([flushA, flushB]);
	assert.equal(delayedContender, true, "expected contender's owner lstat to be delayed");
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.holder?.conversationId, "conv-holder");
	assert.equal(disk.contender?.conversationId, "conv-contender");
});

test("SessionStore: committed clear propagates to running peer without dropping genuine post-clear writes", async () => {
	const p = tmpStorePath();
	const seed = new SessionStore(p);
	seed.set("s1", { conversationId: "conv-old-1", lastStepIdx: 1, lastMessageCount: 2 });
	seed.set("s2", { conversationId: "conv-old-2", lastStepIdx: 3, lastMessageCount: 4 });
	await seed.flush();

	const peerA = new SessionStore(p);
	const peerB = new SessionStore(p);
	assert.equal(peerB.get("s1")?.conversationId, "conv-old-1");
	const inFlightTurnEpoch = peerB.currentClearEpoch();

	// Peer A commits /agy clear (single atomic snapshot containing the new epoch + clearId).
	await peerA.clearNow();
	const cleared1 = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, unknown>;
	assert.equal(cleared1.__clearEpoch__, 1);
	assert.equal(typeof cleared1.__clearId__, "string");
	assert.deepEqual(Object.keys(cleared1).filter((k) => k !== "__clearEpoch__" && k !== "__clearId__"), []);

	// An in-flight turn on peer B fenced to the pre-clear epoch must not restore old bindings.
	peerB.set(
		"s1",
		{ conversationId: "conv-old-1", lastStepIdx: 2, lastMessageCount: 3 },
		{ clearEpoch: inFlightTurnEpoch },
	);
	await peerB.flush();
	assert.deepEqual(JSON.parse(fs.readFileSync(p, "utf8")), cleared1);

	// Peer B observes the committed clear before resuming any session.
	assert.equal(peerB.get("s1"), null);
	assert.equal(peerB.get("s2"), null);
	assert.equal(peerB.size, 0);

	// Genuine post-clear writes on peer B persist normally.
	peerB.set("s1", { conversationId: "conv-fresh-1", lastStepIdx: 0, lastMessageCount: 1 });
	await peerB.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.s1?.conversationId, "conv-fresh-1");
	assert.equal(disk.s2, undefined);

	// A third running peer that never called get() after peer A's clear can still
	// persist a genuine post-clear write without losing it to a stale local epoch.
	const peerC = new SessionStore(p);
	await peerA.clearNow();
	peerC.set("s3", { conversationId: "conv-fresh-3", lastStepIdx: 0, lastMessageCount: 1 });
	await peerC.flush();
	const disk2 = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk2.s1, undefined);
	assert.equal(disk2.s3?.conversationId, "conv-fresh-3");
});

test("SessionStore: queued pre-clear write from a peer is dropped when another peer commits clear first", async () => {
	const p = tmpStorePath();
	const seed = new SessionStore(p);
	seed.set("s1", { conversationId: "conv-1", lastStepIdx: 1, lastMessageCount: 1 });
	await seed.flush();

	const peerA = new SessionStore(p);
	const peerB = new SessionStore(p);
	assert.equal(peerB.get("s1")?.conversationId, "conv-1");

	// Stall peerB before it acquires the lock so peerA commits clearNow() first.
	const origRealpath = fs.promises.realpath.bind(fs.promises);
	let stalledPeerB = false;
	let releasePeerB!: () => void;
	const peerBGate = new Promise<void>((resolve) => {
		releasePeerB = resolve;
	});
	vi.spyOn(fs.promises, "realpath").mockImplementation((async (filePath: fs.PathLike, options?: unknown) => {
		if (!stalledPeerB) {
			stalledPeerB = true;
			await peerBGate;
		}
		return origRealpath(filePath, options as Parameters<typeof origRealpath>[1]);
	}) as typeof fs.promises.realpath);

	peerB.set("s1", { conversationId: "conv-pre-clear-queued", lastStepIdx: 9, lastMessageCount: 9 });
	const peerBFlush = peerB.flush();
	while (!stalledPeerB) {
		await new Promise((resolve) => setTimeout(resolve, 5));
	}

	await peerA.clearNow();
	releasePeerB();
	await peerBFlush;

	const afterClear = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, unknown>;
	assert.equal(afterClear.__clearEpoch__, 1);
	assert.equal(typeof afterClear.__clearId__, "string");
	assert.deepEqual(Object.keys(afterClear).filter((k) => k !== "__clearEpoch__" && k !== "__clearId__"), []);
	assert.equal(peerB.get("s1"), null);
});

test("SessionStore: sweep preserves live-PID waiter staging dirs and mismatched staging/slot tokens", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const staleTime = new Date(Date.now() - 60_000);

	// 1) Live-PID waiter staging dir (using our own live PID), backdated well past any timeout.
	const liveToken = `${process.pid}-00000000000000000000000a`;
	const liveStaging = `${lockDir}.staging.${liveToken}`;
	createExternalBridgeLock(liveStaging, `slot-${liveToken}`, staleTime);
	const liveOwner = path.join(liveStaging, `slot-${liveToken}`, "owner");

	// 2) Dead-PID staging dir whose inner slot token does NOT match the outer staging token.
	const outerToken = "999999-00000000000000000000000a";
	const innerToken = "999999-00000000000000000000000b";
	const mismatchedStaging = `${lockDir}.staging.${outerToken}`;
	createExternalBridgeLock(mismatchedStaging, `slot-${innerToken}`, staleTime);
	const mismatchedOwner = path.join(mismatchedStaging, `slot-${innerToken}`, "owner");

	// Contender with a very short timeout (65 ms) and staleMs (50 ms).
	const store = new SessionStore(p, { lockTimeoutMs: 65, lockStaleMs: 50 });
	store.set("k", { conversationId: "conv-k", lastStepIdx: 1, lastMessageCount: 1 });
	await store.flush();

	assert.equal(fs.existsSync(liveOwner), true, "live-PID staging directory must never be swept");
	assert.equal(fs.existsSync(mismatchedOwner), true, "mismatched staging/slot token tree must never be swept");

	fs.rmSync(liveStaging, { recursive: true, force: true });
	fs.rmSync(mismatchedStaging, { recursive: true, force: true });
});

test("SessionStore: clearNow() commits bindings and clearEpoch in one atomic rename (no split-brain on EIO)", async () => {
	const p = tmpStorePath();
	const peerA = new SessionStore(p);
	peerA.set("s1", { conversationId: "conv-1", lastStepIdx: 1, lastMessageCount: 2 });
	await peerA.flush();
	const peerB = new SessionStore(p);
	assert.equal(peerB.get("s1")?.conversationId, "conv-1");

	// Fail the single renameSync with EIO: neither bindings nor epoch may advance.
	const origRename = fs.renameSync.bind(fs);
	let renameAttempts = 0;
	vi.spyOn(fs, "renameSync").mockImplementation((oldPath, newPath) => {
		renameAttempts += 1;
		if (renameAttempts === 1) {
			throw Object.assign(new Error("injected EIO"), { code: "EIO" });
		}
		return origRename(oldPath, newPath);
	});

	await assert.rejects(() => peerA.clearNow(), /injected EIO/);
	assert.equal(fs.existsSync(`${p}.clear-epoch`), false, "no separate .clear-epoch sidecar should exist");
	assert.equal(peerB.get("s1")?.conversationId, "conv-1");
	assert.equal(peerB.currentClearEpoch(), 0);

	// Retrying clearNow() succeeds in a single rename and propagates atomically to peerB.
	await peerA.clearNow();
	assert.equal(renameAttempts, 2, "clear must commit in exactly one rename");
	assert.equal(peerB.get("s1"), null);
	assert.equal(peerB.currentClearEpoch(), 1);
});

test("SessionStore: compromised lock (ECOMPROMISED) never replays stale mutation on a later flush()", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const storeA = new SessionStore(p, { lockStaleMs: 50, lockTimeoutMs: 2_000 });
	const storeB = new SessionStore(p, { lockStaleMs: 50, lockTimeoutMs: 2_000 });

	// Pause storeA inside withFileLock right after reading sessions.json, before commit.
	const origWriteFile = fs.promises.writeFile.bind(fs.promises);
	let pausedCommit = false;
	let releaseA!: () => void;
	const gateA = new Promise<void>((resolve) => {
		releaseA = resolve;
	});
	vi.spyOn(fs.promises, "writeFile").mockImplementation((async (filePath: fs.PathLike, data: unknown, opts?: unknown) => {
		if (!pausedCommit && String(filePath).endsWith("commit.tmp")) {
			pausedCommit = true;
			await gateA;
		}
		return origWriteFile(filePath, data as Parameters<typeof origWriteFile>[1], opts as Parameters<typeof origWriteFile>[2]);
	}) as typeof fs.promises.writeFile);

	storeA.set("shared", { conversationId: "conv-stale", lastStepIdx: 1, lastMessageCount: 1 });
	const flushA1 = storeA.flush();
	while (!pausedCommit) {
		await new Promise((resolve) => setTimeout(resolve, 5));
	}

	// Age storeA's lock slot past its 50 ms lease so successor storeB legitimately reclaims and commits.
	const slotEntry = fs.readdirSync(lockDir).find((n) => n.startsWith("slot-"));
	assert.ok(slotEntry, "expected active lock slot for storeA");
	const slotPath = path.join(lockDir, slotEntry);
	const oldTime = new Date(Date.now() - 5_000);
	fs.utimesSync(path.join(slotPath, "owner"), oldTime, oldTime);
	fs.utimesSync(slotPath, oldTime, oldTime);

	storeB.set("shared", { conversationId: "conv-successor", lastStepIdx: 5, lastMessageCount: 5 });
	await storeB.flush();

	// Release storeA: first flush() must fail with ECOMPROMISED and preserve storeB's binding.
	releaseA();
	await assert.rejects(
		() => flushA1,
		(err: unknown) => (err as NodeJS.ErrnoException | null)?.code === "ECOMPROMISED",
	);
	const afterFirst = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(afterFirst.shared?.conversationId, "conv-successor");

	// A second flush() (as performed on session_shutdown) must NOT replay conv-stale over conv-successor.
	await storeA.flush();
	const afterSecond = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(afterSecond.shared?.conversationId, "conv-successor");
	assert.equal(storeA.get("shared")?.conversationId, "conv-successor");
});

test("SessionStore: rebuildCacheFrom applies peer clear fence to pinned set queued behind local clearNow()", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const store = new SessionStore(p, { lockTimeoutMs: 2_000 });
	store.set("s1", { conversationId: "conv-0", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();

	// Block local clearNow() behind an external lock.
	createExternalBridgeLock(lockDir);
	try {
		const clearPromise = store.clearNow();
		await new Promise((resolve) => setTimeout(resolve, 20));
		// Queue a turn-end write pinned to epoch 0 behind the pending local clearNow().
		store.set("s1", { conversationId: "conv-0-late", lastStepIdx: 2, lastMessageCount: 3 }, { clearEpoch: 0 });

		// Simulate a peer committing clear epoch 1 before local clearNow() runs.
		fs.writeFileSync(p, JSON.stringify({ __clearEpoch__: 1 }, null, 2) + "\n", { mode: 0o600 });

		// get() must fence out the pinned epoch-0 write rather than pairing it with currentClearEpoch() === 1.
		assert.equal(store.get("s1"), null);
		assert.equal(store.currentClearEpoch(), 1);

		fs.rmSync(lockDir, { recursive: true, force: true });
		await clearPromise;
		await store.flush();
		assert.equal(store.get("s1"), null);
	} finally {
		fs.rmSync(lockDir, { recursive: true, force: true });
	}
});

test("SessionStore: repointing store-directory symlink invalidates both cache and clearEpoch", async () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-symlink-repoint-"));
	createdTmpRoots.push(root);
	const dirA = path.join(root, "dirA");
	const dirB = path.join(root, "dirB");
	const linkDir = path.join(root, "current");
	fs.mkdirSync(dirA);
	fs.mkdirSync(dirB);
	fs.writeFileSync(
		path.join(dirA, "sessions.json"),
		JSON.stringify({ __clearEpoch__: 7, s1: { conversationId: "conv-A", lastStepIdx: 1, lastMessageCount: 2 } }) + "\n",
	);
	fs.writeFileSync(path.join(dirB, "sessions.json"), JSON.stringify({ __clearEpoch__: 1 }) + "\n");
	fs.symlinkSync(dirA, linkDir);

	const store = new SessionStore(path.join(linkDir, "sessions.json"));
	assert.equal(store.get("s1")?.conversationId, "conv-A");
	assert.equal(store.currentClearEpoch(), 7);

	// Repoint symlink from A (epoch 7) to B (cleared at epoch 1).
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirB, linkDir);

	assert.equal(store.get("s1"), null, "cache from dirA must be invalidated after symlink repoint");
	assert.equal(store.currentClearEpoch(), 1, "clearEpoch must reset to dirB's epoch");

	// A stale epoch-0 write against B must be fenced out (0 < 1), while a fresh write lands in B only.
	assert.equal(
		store.set("s1", { conversationId: "conv-stale", lastStepIdx: 0, lastMessageCount: 1 }, { clearEpoch: 0 }),
		false,
	);
	assert.equal(store.set("s2", { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 1 }), true);
	await store.flush();

	const diskA = JSON.parse(fs.readFileSync(path.join(dirA, "sessions.json"), "utf8")) as Record<string, { conversationId: string }>;
	const diskB = JSON.parse(fs.readFileSync(path.join(dirB, "sessions.json"), "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(diskA.s1?.conversationId, "conv-A");
	assert.equal(diskA.s2, undefined);
	assert.equal(diskB.s1, undefined);
	assert.equal(diskB.s2?.conversationId, "conv-B");
});

test("SessionStore: readSnapshotSync distinguishes EIO from ENOENT and recovers cleanly", async () => {
	const p = tmpStorePath();
	const peerA = new SessionStore(p);
	peerA.set("s1", { conversationId: "conv-1", lastStepIdx: 1, lastMessageCount: 1 });
	await peerA.flush();
	const peerB = new SessionStore(p);
	assert.equal(peerB.get("s1")?.conversationId, "conv-1");

	// Peer A clears and binds s2 at epoch 1.
	await peerA.clearNow();
	peerA.set("s2", { conversationId: "conv-2", lastStepIdx: 0, lastMessageCount: 1 });
	await peerA.flush();

	// Inject EIO on sync reads: peerB must fail closed (never return stale conv-1) and not advance epoch.
	const origReadSync = fs.readFileSync.bind(fs);
	let failReads = true;
	vi.spyOn(fs, "readFileSync").mockImplementation(((filePath: fs.PathOrFileDescriptor, opts?: unknown) => {
		if (failReads && String(filePath).endsWith("sessions.json")) {
			throw Object.assign(new Error("transient EIO"), { code: "EIO" });
		}
		return origReadSync(filePath, opts as Parameters<typeof origReadSync>[1]);
	}) as typeof fs.readFileSync);

	assert.equal(peerB.get("s1"), null, "EIO must fail closed instead of returning pre-clear binding");
	assert.equal(peerB.currentClearEpoch(), 0, "EIO must not advance observedClearEpoch");

	// A store constructed during EIO also fails closed and loads the real snapshot once reads recover.
	const peerC = new SessionStore(p);
	assert.equal(peerC.get("s2"), null);

	failReads = false;
	assert.equal(peerB.get("s2")?.conversationId, "conv-2");
	assert.equal(peerB.currentClearEpoch(), 1);
	assert.equal(peerC.get("s2")?.conversationId, "conv-2");
	assert.equal(peerC.currentClearEpoch(), 1);
});

test("SessionStore: short-stale contender honors holder's recorded leaseMs", async () => {
	const p = tmpStorePath();
	const holder = new SessionStore(p, { lockStaleMs: 10_000, lockTimeoutMs: 5_000 });
	const contender = new SessionStore(p, { lockStaleMs: 50, lockTimeoutMs: 5_000 });

	// Hold the default-lease lock for 140 ms (longer than contender's 50 ms staleMs, well below holder's 10 s lease).
	const origReadFile = fs.promises.readFile.bind(fs.promises);
	let delayedHolder = false;
	vi.spyOn(fs.promises, "readFile").mockImplementation((async (filePath: fs.PathLike, opts?: unknown) => {
		if (!delayedHolder && String(filePath).endsWith("sessions.json")) {
			delayedHolder = true;
			await new Promise((resolve) => setTimeout(resolve, 140));
		}
		return origReadFile(filePath, opts as Parameters<typeof origReadFile>[1]);
	}) as typeof fs.promises.readFile);

	holder.set("from-holder", { conversationId: "conv-holder", lastStepIdx: 1, lastMessageCount: 1 });
	const holderFlush = holder.flush();
	while (!delayedHolder) {
		await new Promise((resolve) => setTimeout(resolve, 5));
	}
	contender.set("from-contender", { conversationId: "conv-contender", lastStepIdx: 1, lastMessageCount: 1 });
	await Promise.all([holderFlush, contender.flush()]);

	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk["from-holder"]?.conversationId, "conv-holder");
	assert.equal(disk["from-contender"]?.conversationId, "conv-contender");
});

test("provider: continuation reentry and stranded redelivery carry original dispatch clearEpoch, and fenced writes preserve re-armed handoff", async () => {
	const {
		createStreamSimple,
		rotateSessionOnCompaction,
		sessionKey,
		ToolRoundTrips,
		WrapperReplay,
	} = await import("../src/provider.js");

	const p = tmpStorePath();
	const store = new SessionStore(p);
	const peer = new SessionStore(p);
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-epoch" }, cwd, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 1_000_000,
		maxTokens: 65_536,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "MODEL_GEMINI_3_FLASH", efforts: [] }] as any;

	// --- 1) Continuation reentry carries Pass 1's pre-clear epoch ---
	let activeHandle: any = null;
	let pushActivity!: (a: any) => void;
	let resolveOutcome!: (o: any) => void;
	const queue: any[] = [];
	const waiters: Array<(a: any) => void> = [];
	const enqueue = (a: any) => {
		const w = waiters.shift();
		if (w) w(a);
		else queue.push(a);
	};
	pushActivity = enqueue;
	const driver1: any = {
		state: "idle",
		get activeHandle() {
			return activeHandle;
		},
		reentry() {
			return activeHandle;
		},
		kickIdle() {},
		snapshot() {
			return { state: "idle", conversationId: null, stats: {}, lifecycle: [] };
		},
		async run() {
			const outcome = new Promise((r) => {
				resolveOutcome = r;
			});
			activeHandle = {
				id: "turn-parked-1",
				outcome,
				next: () => (queue.length > 0 ? Promise.resolve(queue.shift()) : new Promise((r) => waiters.push(r))),
				pushExternal: (a: any) => enqueue(a),
			};
			return activeHandle;
		},
	};
	const roundTrips1 = new ToolRoundTrips(driver1, undefined, { escalateAfterMs: 0 });
	const streamSimple1 = createStreamSimple({
		entries,
		store,
		driver: driver1,
		roundTrips: roundTrips1,
		replay: new WrapperReplay(),
	});

	// Pass 1 dispatches at epoch 0 and parks on a bridged tool call.
	const pass1Stream = streamSimple1(
		model,
		{ messages: [{ role: "user", content: "run tool", timestamp: 1 }] } as any,
		{ sessionId: "sid-epoch", cwd } as any,
	);
	while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
	const bridgeCallPromise = roundTrips1.onToolCall("call-reentry-1", "bash", { command: "echo hi" }, new AbortController().signal);
	const pass1Msg = await pass1Stream.result();
	assert.equal(pass1Msg.stopReason, "toolUse");

	// Peer commits /agy clear (epoch 1) while the turn is parked.
	await peer.clearNow();
	assert.equal(store.get(key), null);
	assert.equal(store.currentClearEpoch(), 1);

	// Pass 2 arrives with toolResult after the peer clear and re-attaches via reentry().
	const pass2Stream = streamSimple1(
		model,
		{
			messages: [
				{ role: "user", content: "run tool", timestamp: 1 },
				pass1Msg,
				{
					role: "toolResult",
					toolCallId: "call-reentry-1",
					toolName: "bash",
					content: [{ type: "text", text: "hi" }],
					isError: false,
					timestamp: 2,
				},
			],
		} as any,
		{ sessionId: "sid-epoch", cwd } as any,
	);
	await bridgeCallPromise;
	pushActivity({ type: "text", text: "done" });
	pushActivity(null);
	resolveOutcome({ status: "OK", response: "done", conversationId: "conv-pre-clear-parked", finished: true, aborted: false });
	const pass2Msg = await pass2Stream.result();
	assert.equal(pass2Msg.stopReason, "stop");
	await store.flush();

	assert.equal(store.get(key), null, "continuation pass must carry Pass 1's pre-clear epoch and never persist conv-pre-clear-parked");

	// --- 2) Stranded redelivery carries original dispatch epoch ---
	activeHandle = null;
	const roundTrips2 = new ToolRoundTrips(driver1, undefined, { escalateAfterMs: 15, getClearEpoch: () => store.currentClearEpoch() });
	let redeliveryRunConv: string | null = null;
	const driver2: any = {
		state: "idle",
		get activeHandle() {
			return activeHandle;
		},
		reentry() {
			return null;
		},
		kickIdle() {},
		snapshot() {
			return { state: "idle", conversationId: null, stats: {}, lifecycle: [] };
		},
		async run(req: any) {
			redeliveryRunConv = req.conversationId ?? null;
			return {
				id: "turn-redeliver",
				outcome: Promise.resolve({
					status: "OK",
					response: "delivered",
					conversationId: req.conversationId ?? "conv-redelivered",
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	// Simulate an escalated call captured at epoch 1 (before peer clears to epoch 2).
	activeHandle = { id: "h-esc", outcome: Promise.resolve({}), next: async () => null, pushExternal() {} };
	const escPromise = roundTrips2.onToolCall("call-esc-1", "bash", { command: "sleep 1" }, new AbortController().signal);
	const escAck = await escPromise;
	assert.equal("escalated" in escAck && escAck.escalated, true);
	roundTrips2.stampConversation("conv-pre-clear-strand");
	roundTrips2.resolve("call-esc-1", "settled output", false);

	// Peer clears to epoch 2.
	await peer.clearNow();
	assert.equal(store.get(key), null);
	assert.equal(store.currentClearEpoch(), 2);

	const streamSimple2 = createStreamSimple({
		entries,
		store,
		driver: driver2,
		roundTrips: roundTrips2,
		replay: new WrapperReplay(),
	});
	// A fresh user-only prompt after clear must NOT be hijacked into conv-pre-clear-strand.
	const freshAfterClear = await streamSimple2(
		model,
		{ messages: [{ role: "user", content: "next", timestamp: 3 }] } as any,
		{ sessionId: "sid-epoch", cwd } as any,
	).result();
	assert.equal(freshAfterClear.stopReason, "stop");
	assert.equal(redeliveryRunConv, null, "fresh user prompt must not redirect into pre-clear conversation");
	await peer.clearNow();
	assert.equal(store.get(key), null);

	// A toolResult-tail pass redelivers conv-pre-clear-strand with its original pre-clear epoch
	// and never re-binds conv-pre-clear-strand in the cleared store.
	const strandMsg = await streamSimple2(
		model,
		{
			messages: [
				{ role: "user", content: "start", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-esc-1", name: "bash", arguments: {} }], timestamp: 2 },
				{ role: "toolResult", toolCallId: "call-esc-1", toolName: "bash", content: [{ type: "text", text: "settled output" }], isError: false, timestamp: 3 },
			],
		} as any,
		{ sessionId: "sid-epoch", cwd } as any,
	).result();
	assert.equal(strandMsg.stopReason, "stop");
	assert.equal(redeliveryRunConv, "conv-pre-clear-strand");
	await store.flush();
	assert.equal(store.get(key), null, "stranded redelivery must carry pre-clear epoch and never re-bind conv-pre-clear-strand");

	// --- 3) Fenced-out binding write must not consume a re-armed compaction handoff ---
	const handoff = new Set<string>();
	store.set(key, { conversationId: "conv-before-clear", lastStepIdx: 1, lastMessageCount: 1 });
	await store.flush();
	let releaseOldTurn!: () => void;
	const oldTurnGate = new Promise<void>((r) => {
		releaseOldTurn = r;
	});
	const driver3: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run() {
			return {
				id: "turn-old",
				outcome: oldTurnGate.then(() => ({
					status: "OK",
					response: "old reply",
					conversationId: "conv-before-clear",
					finished: true,
					aborted: false,
				})),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const streamSimple3 = createStreamSimple({
		entries,
		store,
		driver: driver3,
		roundTrips: new ToolRoundTrips(driver3),
		replay: new WrapperReplay(),
		pendingCompactionHandoff: handoff,
	});
	const oldTurnStream = streamSimple3(
		model,
		{ messages: [{ role: "user", content: "ordinary turn", timestamp: 10 }] } as any,
		{ sessionId: "sid-epoch", cwd } as any,
	);
	await new Promise((r) => setTimeout(r, 15));

	// Peer clears (epoch 3), a new binding is created, and compaction rotates & re-arms handoff.
	await peer.clearNow();
	store.set(key, { conversationId: "conv-post-clear", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();
	assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-post-clear");
	await store.flush();
	assert.equal(handoff.has(key), true);

	// Older ordinary turn settles: store.set is fenced out AND handoff must remain armed.
	releaseOldTurn();
	await oldTurnStream.result();
	await store.flush();
	assert.equal(store.get(key), null, "fenced-out turn must not write a binding");
	assert.equal(handoff.has(key), true, "fenced-out turn must not consume re-armed compaction handoff");
});

test("SessionStore: disappearance of staged commit.tmp while owner still exists fences batch as ECOMPROMISED", async () => {
	const p = tmpStorePath();
	const oldWriter = new SessionStore(p, { lockTimeoutMs: 2_000, lockStaleMs: 5_000 });
	const successor = new SessionStore(p, { lockTimeoutMs: 2_000, lockStaleMs: 5_000 });

	const origRenameSync = fs.renameSync.bind(fs);
	let injected = false;
	vi.spyOn(fs, "renameSync").mockImplementation(((oldPath: fs.PathLike, newPath: fs.PathLike) => {
		if (!injected && String(oldPath).endsWith("commit.tmp")) {
			injected = true;
			// Simulate partial reclaim removing commit.tmp while owner still exists.
			fs.unlinkSync(oldPath);
		}
		return origRenameSync(oldPath, newPath);
	}) as typeof fs.renameSync);

	oldWriter.set("k", { conversationId: "conv-stale", lastStepIdx: 1, lastMessageCount: 1 });
	await assert.rejects(() => oldWriter.flush(), /lock was lost before commit/);

	// Successor writes a new binding; oldWriter's second flush must NOT replay its compromised batch.
	successor.set("k", { conversationId: "conv-successor", lastStepIdx: 2, lastMessageCount: 2 });
	await successor.flush();
	await oldWriter.flush();

	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId: string }>;
	assert.equal(disk.k?.conversationId, "conv-successor");
});

test("SessionStore: queued clear and dispatched turns stay scoped to their original canonical target across symlink repoint", async () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-symlink-scope-"));
	try {
		const dirA = path.join(root, "dirA");
		const dirB = path.join(root, "dirB");
		const linkDir = path.join(root, "active");
		fs.mkdirSync(dirA);
		fs.mkdirSync(dirB);
		fs.symlinkSync(dirA, linkDir);

		const storePath = path.join(linkDir, "sessions.json");
		const realA = path.join(dirA, "sessions.json");
		const realB = path.join(dirB, "sessions.json");
		fs.writeFileSync(realA, JSON.stringify({ __clearEpoch__: 7, kA: { conversationId: "cA", lastStepIdx: 1, lastMessageCount: 1 } }) + "\n");
		fs.writeFileSync(realB, JSON.stringify({ __clearEpoch__: 2, kB: { conversationId: "cB", lastStepIdx: 1, lastMessageCount: 1 } }) + "\n");

		// Part 1: queued clearNow() captured target A before symlink repoints to B.
		const store = new SessionStore(storePath);
		assert.equal(store.get("kA")?.conversationId, "cA");
		const fenceA = store.currentFence();
		const clearPromise = store.clearNow();
		// Repoint symlink synchronously before persist microtask runs.
		fs.unlinkSync(linkDir);
		fs.symlinkSync(dirB, linkDir);
		await clearPromise;

		const diskA = JSON.parse(fs.readFileSync(realA, "utf8")) as Record<string, unknown>;
		const diskB = JSON.parse(fs.readFileSync(realB, "utf8")) as Record<string, { conversationId?: string }>;
		assert.equal(diskA.kA, undefined, "original target A must be cleared");
		assert.equal(diskA.__clearEpoch__, 8);
		assert.equal(diskB.kB?.conversationId, "cB", "repointed target B must stay untouched");

		// Part 2: turn dispatched on A at epoch 7 must NOT be accepted into B at epoch 2.
		assert.equal(store.get("kB")?.conversationId, "cB");
		let settledCommitted: boolean | undefined;
		const accepted = store.set(
			"kB",
			{ conversationId: "cA-leaked", lastStepIdx: 9, lastMessageCount: 9 },
			{ clearEpoch: fenceA.clearEpoch, target: fenceA.target, onSettled: (c) => (settledCommitted = c) },
		);
		assert.equal(accepted, false);
		assert.equal(settledCommitted, false);
		await store.flush();
		const diskBAfter = JSON.parse(fs.readFileSync(realB, "utf8")) as Record<string, { conversationId?: string }>;
		assert.equal(diskBAfter.kB?.conversationId, "cB");
	} finally {
		fs.rmSync(root, { recursive: true, force: true });
	}
});

test("SessionStore: leaf symlink sessions.json locks and updates the real target without replacing the symlink", async () => {
	const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-leaf-symlink-"));
	try {
		const realFile = path.join(root, "real-sessions.json");
		const linkFile = path.join(root, "sessions.json");
		fs.writeFileSync(realFile, JSON.stringify({ k1: { conversationId: "c1", lastStepIdx: 1, lastMessageCount: 1 } }) + "\n");
		fs.symlinkSync(realFile, linkFile);

		const store = new SessionStore(linkFile);
		assert.equal(store.get("k1")?.conversationId, "c1");
		store.set("k2", { conversationId: "c2", lastStepIdx: 2, lastMessageCount: 2 });
		await store.flush();

		assert.equal(fs.lstatSync(linkFile).isSymbolicLink(), true, "leaf symlink must stay a symlink after set");
		const afterSet = JSON.parse(fs.readFileSync(realFile, "utf8")) as Record<string, { conversationId?: string }>;
		assert.equal(afterSet.k1?.conversationId, "c1");
		assert.equal(afterSet.k2?.conversationId, "c2");

		await store.clearNow();
		assert.equal(fs.lstatSync(linkFile).isSymbolicLink(), true, "leaf symlink must stay a symlink after clearNow");
		const afterClear = JSON.parse(fs.readFileSync(realFile, "utf8")) as Record<string, unknown>;
		assert.equal(afterClear.k1, undefined);
		assert.equal(afterClear.k2, undefined);
		assert.equal(afterClear.__clearEpoch__, 1);
	} finally {
		fs.rmSync(root, { recursive: true, force: true });
	}
});

test("SessionStore: ENOENT disappearance and peer recreation invalidate loaded cache", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p);
	await store.clearNow();
	store.set("s1", { conversationId: "conv-1", lastStepIdx: 1, lastMessageCount: 1 });
	await store.flush();
	assert.equal(store.currentClearEpoch(), 1);
	assert.equal(store.get("s1")?.conversationId, "conv-1");

	// File removed externally: cache must invalidate instead of serving stale s1.
	fs.unlinkSync(p);
	assert.equal(store.get("s1"), null, "ENOENT must invalidate cached binding");
	assert.equal(store.currentClearEpoch(), 0);

	// Fresh peer recreates file and commits a clear at epoch 1.
	const peer = new SessionStore(p);
	await peer.clearNow();
	assert.equal(store.get("s1"), null, "recreated cleared store must not resurrect old binding");
	assert.equal(store.currentClearEpoch(), 1);
});

test("SessionStore: retry compaction preserves unpinned post-clear write when followed by fenced pinned write", async () => {
	const p = tmpStorePath();
	const store = new SessionStore(p, { lockTimeoutMs: 500 });
	store.set("k", { conversationId: "conv-init", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();

	// Fail the first persist attempt once with EACCES on readFile.
	const origReadFile = fs.promises.readFile.bind(fs.promises);
	let failOnce = true;
	vi.spyOn(fs.promises, "readFile").mockImplementation(((filePath: fs.PathLike, opts?: unknown) => {
		if (failOnce && String(filePath).endsWith("sessions.json")) {
			failOnce = false;
			return Promise.reject(Object.assign(new Error("transient EIO"), { code: "EIO" }));
		}
		return origReadFile(filePath, opts as Parameters<typeof origReadFile>[1]);
	}) as typeof fs.promises.readFile);

	store.clear();
	store.set("k", { conversationId: "conv-good", lastStepIdx: 1, lastMessageCount: 1 });
	store.set("k", { conversationId: "conv-old-turn", lastStepIdx: 0, lastMessageCount: 1 }, { clearEpoch: 0 });
	await assert.rejects(() => store.flush(), /transient EIO/);

	// Recovery flush must retain conv-good and fence out conv-old-turn, matching a healthy flush.
	await store.flush();
	const disk = JSON.parse(fs.readFileSync(p, "utf8")) as Record<string, { conversationId?: string }>;
	assert.equal(disk.k?.conversationId, "conv-good");
});

test("provider: fresh TurnHandle wrappers preserve dispatch fence across bridge and approval parks", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const p = tmpStorePath();
	const store = new SessionStore(p);
	const peer = new SessionStore(p);
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-wrapper" }, cwd, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	// Production-style driver: activeHandle and reentry() always return fresh wrappers around one turn.outcome.
	let activeTurn: {
		id: string;
		outcome: Promise<any>;
		resolveOutcome: (o: any) => void;
		queue: any[];
		waiters: Array<() => void>;
		closed: boolean;
	} | null = null;
	const wrapTurn = (t: NonNullable<typeof activeTurn>) => ({
		id: t.id,
		outcome: t.outcome,
		async next() {
			for (;;) {
				if (t.queue.length > 0) return t.queue.shift()!;
				if (t.closed) return null;
				await new Promise<void>((r) => t.waiters.push(r));
			}
		},
		pushExternal(a: any) {
			t.queue.push(a);
			t.waiters.shift()?.();
		},
	});
	const driver: any = {
		state: "idle",
		get activeHandle() {
			return activeTurn && !activeTurn.closed ? wrapTurn(activeTurn) : null;
		},
		reentry() {
			return activeTurn && !activeTurn.closed ? wrapTurn(activeTurn) : null;
		},
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run() {
			let resolveOutcome!: (o: any) => void;
			const outcome = new Promise<any>((r) => {
				resolveOutcome = r;
			});
			activeTurn = { id: "turn-wrap", outcome, resolveOutcome, queue: [], waiters: [], closed: false };
			return wrapTurn(activeTurn);
		},
	};

	const roundTrips = new ToolRoundTrips(driver, undefined, { getFence: () => store.currentFence() });
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
	});

	// Turn dispatches at epoch 0.
	const pass1 = streamSimple(
		model,
		{ messages: [{ role: "user", content: "hi", timestamp: 1 }] } as any,
		{ sessionId: "sid-wrapper", cwd } as any,
	);
	await new Promise((r) => setTimeout(r, 10));

	// Clear commits AFTER dispatch but BEFORE the tool call parks (epoch -> 1).
	await peer.clearNow();
	assert.equal(store.get(key), null);
	assert.equal(store.currentClearEpoch(), 1);

	// Tool call parks on a fresh wrapper from activeHandle; must still capture dispatch epoch 0.
	const parkPromise = roundTrips.onToolCall("call-wrap-1", "read", { path: "a.ts" }, new AbortController().signal);
	await pass1.result();

	// Continuation reenters via another fresh wrapper and settles; must stay fenced to epoch 0.
	const pass2 = streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "hi", timestamp: 1 },
				{ role: "toolResult", toolCallId: "call-wrap-1", toolName: "read", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 },
			],
		} as any,
		{ sessionId: "sid-wrapper", cwd } as any,
	);
	await parkPromise;
	activeTurn!.closed = true;
	activeTurn!.waiters.splice(0).forEach((w) => w());
	activeTurn!.resolveOutcome({ status: "OK", response: "done", conversationId: "conv-old", finished: true, aborted: false });
	await pass2.result();
	await store.flush();

	assert.equal(store.get(key), null, "continuation on fresh TurnHandle wrapper must stay fenced to pre-clear epoch 0");
});

test("provider: local clearNow waiting on lock fences handoff turn without consuming re-armed handoff", async () => {
	const { createStreamSimple, rotateSessionOnCompaction, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const p = tmpStorePath();
	const store = new SessionStore(p, { lockTimeoutMs: 5_000, lockStaleMs: 10_000 });
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-opt" }, cwd, "stream-json");
	const handoff = new Set<string>();
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	store.set(key, { conversationId: "conv-1", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();

	// Hold the lock from another store so local clearNow() waits on the lock.
	const blocker = new SessionStore(p, { lockTimeoutMs: 5_000, lockStaleMs: 10_000 });
	let blockerEntered = false;
	let releaseBlocker!: () => void;
	const blockerGate = new Promise<void>((r) => {
		releaseBlocker = r;
	});
	const origReadFile = fs.promises.readFile.bind(fs.promises);
	vi.spyOn(fs.promises, "readFile").mockImplementation((async (filePath: fs.PathLike, opts?: unknown) => {
		if (!blockerEntered && String(filePath).endsWith("sessions.json")) {
			blockerEntered = true;
			await blockerGate;
		}
		return origReadFile(filePath, opts as Parameters<typeof origReadFile>[1]);
	}) as typeof fs.promises.readFile);

	blocker.set("other", { conversationId: "c-other", lastStepIdx: 0, lastMessageCount: 1 });
	const blockerFlush = blocker.flush();
	while (!blockerEntered) await new Promise((r) => setTimeout(r, 5));

	// Start local clearNow() (queued behind blocker), then rotate & re-arm handoff, then let handoff turn settle.
	const clearPromise = store.clearNow();
	assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-1");
	assert.equal(handoff.has(key), true);

	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run() {
			return {
				id: "t-handoff",
				outcome: Promise.resolve({ status: "OK", response: "hi", conversationId: "conv-handoff", finished: true, aborted: false }),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips: new ToolRoundTrips(driver),
		replay: new WrapperReplay(),
		pendingCompactionHandoff: handoff,
	});
	await streamSimple(
		model,
		{ messages: [{ role: "user", content: "continue", timestamp: 2 }] } as any,
		{ sessionId: "sid-opt", cwd } as any,
	).result();

	// Release lock: clearNow() commits and fences the old-epoch handoff set().
	releaseBlocker();
	await blockerFlush;
	await clearPromise;
	await store.flush();

	assert.equal(store.get(key), null, "fenced handoff write must not survive clearNow");
	assert.equal(handoff.has(key), true, "handoff must stay armed when its binding write is fenced out at commit");
});

test("provider: ordinary in-flight turn respects mid-turn rotation without restoring old conversation", async () => {
	const { createStreamSimple, rotateSessionOnCompaction, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const p = tmpStorePath();
	const store = new SessionStore(p);
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-rot-ordinary" }, cwd, "stream-json");
	const handoff = new Set<string>();
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	store.set(key, { conversationId: "conv-active", lastStepIdx: 0, lastMessageCount: 1 });
	await store.flush();

	let releaseTurn!: () => void;
	const turnGate = new Promise<void>((r) => {
		releaseTurn = r;
	});
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run() {
			return {
				id: "t-ord",
				outcome: turnGate.then(() => ({ status: "OK", response: "ok", conversationId: "conv-active", finished: true, aborted: false })),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips: new ToolRoundTrips(driver),
		replay: new WrapperReplay(),
		pendingCompactionHandoff: handoff,
	});
	const s = streamSimple(
		model,
		{ messages: [{ role: "user", content: "hello", timestamp: 1 }] } as any,
		{ sessionId: "sid-rot-ordinary", cwd } as any,
	);
	await new Promise((r) => setTimeout(r, 10));

	// Compaction rotates binding mid-turn (no clear epoch bump).
	assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-active");
	await store.flush();

	// Ordinary turn settles: must not restore conv-active or clear handoff.
	releaseTurn();
	await s.result();
	await store.flush();
	assert.equal(store.get(key), null, "ordinary turn must not restore rotated-away conversation");
	assert.equal(handoff.has(key), true, "handoff must stay armed for the next turn");
});

test("provider: fails turn visibly on session store read EIO instead of overwriting existing binding", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const p = tmpStorePath();
	const store = new SessionStore(p);
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-eio" }, cwd, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	store.set(key, { conversationId: "conv-keep", lastStepIdx: 1, lastMessageCount: 2 });
	await store.flush();

	let runCalls = 0;
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run() {
			runCalls += 1;
			return {
				id: "t-unused",
				outcome: Promise.resolve({ status: "OK", response: "bad", conversationId: "conv-new", finished: true, aborted: false }),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips: new ToolRoundTrips(driver),
		replay: new WrapperReplay(),
	});

	const origReadSync = fs.readFileSync.bind(fs);
	let injectEio = true;
	vi.spyOn(fs, "readFileSync").mockImplementation(((filePath: fs.PathOrFileDescriptor, opts?: unknown) => {
		if (injectEio && String(filePath).endsWith("sessions.json")) {
			throw Object.assign(new Error("disk EIO"), { code: "EIO" });
		}
		return origReadSync(filePath, opts as Parameters<typeof origReadSync>[1]);
	}) as typeof fs.readFileSync);

	const res = await streamSimple(
		model,
		{ messages: [{ role: "user", content: "hello", timestamp: 1 }] } as any,
		{ sessionId: "sid-eio", cwd } as any,
	).result();
	assert.equal(res.stopReason, "error");
	assert.match(res.errorMessage ?? "", /session store unavailable/);
	assert.equal(runCalls, 0, "driver must not run when session store lookup fails");
	assert.equal(store.set(key, { conversationId: "conv-bad", lastStepIdx: 0, lastMessageCount: 1 }), false);
	assert.equal(store.delete(key), false);

	injectEio = false;
	assert.equal(store.get(key)?.conversationId, "conv-keep", "existing binding must remain intact after EIO recovery");
});

test("SessionStore: fence distinguishes recreated clearNow() snapshot at same path and numeric epoch", async () => {
	const p = tmpStorePath();
	const peerA = new SessionStore(p);
	const peerB = new SessionStore(p);

	await peerA.clearNow();
	peerA.set("s1", { conversationId: "conv-before-recreate", lastStepIdx: 1, lastMessageCount: 2 });
	await peerA.flush();

	const checked = peerA.getChecked("s1");
	assert.equal(checked.ok, true);
	assert.equal(checked.session?.conversationId, "conv-before-recreate");
	assert.equal(checked.fence.clearEpoch, 1);
	assert.equal(typeof checked.fence.clearId, "string");

	// Remove the file, observe its absence, and have peerB recreate it with clearNow() at epoch 1.
	fs.unlinkSync(p);
	assert.equal(peerA.get("s1"), null);
	await peerB.clearNow();
	const recreated = peerB.getChecked("s1");
	assert.equal(recreated.ok, true);
	assert.equal(recreated.session, null);
	assert.equal(recreated.fence.clearEpoch, 1);
	assert.notEqual(recreated.fence.clearId, checked.fence.clearId);

	// The pre-recreation fence must be rejected even though path and numeric epoch match.
	let settled: boolean | undefined;
	const accepted = peerA.set(
		"s1",
		{ conversationId: "conv-before-recreate", lastStepIdx: 2, lastMessageCount: 3 },
		{
			clearEpoch: checked.fence.clearEpoch,
			clearId: checked.fence.clearId,
			target: checked.fence.target,
			onSettled: (c) => (settled = c),
		},
	);
	assert.equal(accepted, false);
	assert.equal(settled, false);
	await peerA.flush();
	assert.equal(peerB.get("s1"), null, "peer must not observe resurrected binding after recreate clearNow");
});

test("SessionStore: retry compaction settles older fenced-out same-conversation write false", async () => {
	const p = tmpStorePath();
	const lockDir = `${p}.lock`;
	const store = new SessionStore(p, { lockTimeoutMs: 50, lockStaleMs: 50 });
	const peer = new SessionStore(p, { lockTimeoutMs: 50, lockStaleMs: 50 });

	// Break lock so initial epoch-0 write fails and stays queued.
	fs.writeFileSync(lockDir, "not-a-dir");
	let cb0: boolean | undefined;
	store.set(
		"s1",
		{ conversationId: "conv-same", lastStepIdx: 1, lastMessageCount: 1 },
		{ clearEpoch: 0, clearId: null, onSettled: (c) => (cb0 = c) },
	);
	await assert.rejects(() => store.flush(), /lock path is not a directory/);

	// Restore lock temporarily so peer commits a clear to epoch 1, then break lock again.
	fs.unlinkSync(lockDir);
	await peer.clearNow();
	const epoch1Fence = peer.currentFence();
	assert.equal(epoch1Fence.clearEpoch, 1);

	fs.rmSync(lockDir, { recursive: true, force: true });
	fs.writeFileSync(lockDir, "not-a-dir");
	let cb1: boolean | undefined;
	store.set(
		"s1",
		{ conversationId: "conv-same", lastStepIdx: 2, lastMessageCount: 2 },
		{
			clearEpoch: epoch1Fence.clearEpoch,
			clearId: epoch1Fence.clearId,
			target: epoch1Fence.target,
			onSettled: (c) => (cb1 = c),
		},
	);
	await assert.rejects(() => store.flush(), /lock path is not a directory/);
	assert.equal(cb0, false, "older epoch-0 write must settle false when compacted behind epoch-1 write");

	// Recover lock: epoch-1 write commits and settles true, while cb0 stays false.
	fs.unlinkSync(lockDir);
	await store.flush();
	assert.equal(cb0, false);
	assert.equal(cb1, true);
	assert.equal(peer.get("s1")?.conversationId, "conv-same");
});

test("SessionStore: flush() rejects for symlink-dropped mutation and does not mask sync EIO behind a successful batch", async () => {
	// Part A: queued set whose captured target turns into a symlink before persistence.
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-drop-err-"));
	createdTmpRoots.push(dir);
	const fileA = path.join(dir, "a.json");
	const fileB = path.join(dir, "b.json");
	fs.writeFileSync(fileA, "{}\n");
	fs.writeFileSync(fileB, "{}\n");

	const storeA = new SessionStore(fileA);
	let settled: boolean | undefined;
	storeA.set(
		"k1",
		{ conversationId: "conv-dropped", lastStepIdx: 0, lastMessageCount: 1 },
		{ onSettled: (c) => (settled = c) },
	);
	// Turn captured canonical target into a symlink to fileB before persist runs.
	fs.unlinkSync(fileA);
	fs.symlinkSync(fileB, fileA);

	await assert.rejects(() => storeA.flush(), /canonical target changed before commit/);
	assert.equal(settled, false);
	assert.equal(JSON.parse(fs.readFileSync(fileB, "utf8")).k1, undefined);

	// Part B: queued successful set must not erase a second set's synchronous EIO.
	const p = tmpStorePath();
	const storeB = new SessionStore(p);
	storeB.set("ok", { conversationId: "conv-ok", lastStepIdx: 0, lastMessageCount: 1 });
	const realP = path.join(fs.realpathSync(path.dirname(p)), path.basename(p));
	const origReadSync = fs.readFileSync.bind(fs);
	let failNextRead = true;
	vi.spyOn(fs, "readFileSync").mockImplementation(((filePath: fs.PathOrFileDescriptor, opts?: unknown) => {
		if (failNextRead && String(filePath) === realP) {
			failNextRead = false;
			throw Object.assign(new Error("injected sync EIO"), { code: "EIO" });
		}
		return origReadSync(filePath, opts as Parameters<typeof origReadSync>[1]);
	}) as typeof fs.readFileSync);

	const accepted = storeB.set("bad", { conversationId: "conv-bad", lastStepIdx: 0, lastMessageCount: 1 });
	assert.equal(accepted, false);
	await assert.rejects(() => storeB.flush(), /injected sync EIO/);
	// Subsequent flush with no new failure resolves cleanly, and "ok" reached disk.
	await storeB.flush();
	assert.equal(storeB.get("ok")?.conversationId, "conv-ok");
	assert.equal(storeB.get("bad"), null);
});

test("SessionStore: failure on old canonical target does not reject replacement store clearNow() or starve its writes", async () => {
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-target-iso-"));
	createdTmpRoots.push(dir);
	const dirA = path.join(dir, "store-a");
	const dirB = path.join(dir, "store-b");
	fs.mkdirSync(dirA);
	fs.mkdirSync(dirB);
	const realA = path.join(dirA, "sessions.json");
	const realB = path.join(dirB, "sessions.json");
	fs.writeFileSync(realA, "{}\n");
	fs.writeFileSync(realB, JSON.stringify({ oldB: { conversationId: "conv-old-b", lastStepIdx: 0, lastMessageCount: 1 } }) + "\n");
	const linkDir = path.join(dir, "active");
	fs.symlinkSync(dirA, linkDir);
	const storePath = path.join(linkDir, "sessions.json");

	const store = new SessionStore(storePath, { lockTimeoutMs: 50, lockStaleMs: 50 });
	// Break lock on A so A's write fails.
	fs.writeFileSync(`${realA}.lock`, "invalid-lock-file");
	store.set("kA", { conversationId: "conv-a", lastStepIdx: 0, lastMessageCount: 1 });

	// Repoint active symlink to healthy B and issue set + clearNow + post-clear set on B.
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirB, linkDir);
	store.set("kB-before", { conversationId: "conv-b-before", lastStepIdx: 0, lastMessageCount: 1 });
	const clearB = store.clearNow();
	store.set("kB-after", { conversationId: "conv-b-after", lastStepIdx: 0, lastMessageCount: 1 });

	// B's clearNow must resolve despite A's broken lock.
	await clearB;
	const peerB = new SessionStore(realB);
	assert.equal(peerB.get("oldB"), null, "B's clearNow must wipe oldB");
	assert.equal(peerB.get("kB-before"), null, "B's clearNow must wipe kB-before");
	assert.equal(peerB.get("kB-after")?.conversationId, "conv-b-after", "post-clear write on B must reach disk");

	// A subsequent write on B must still reach disk even while A's lock remains broken.
	store.set("kB-later", { conversationId: "conv-b-later", lastStepIdx: 1, lastMessageCount: 2 });
	await assert.rejects(() => store.flush(), /lock path is not a directory/);
	assert.equal(peerB.get("kB-later")?.conversationId, "conv-b-later", "B writes must not be starved by A's broken lock");
});

test("provider: stranded redelivery keeps each result's conversation and fence together across store repoint", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-strand-repoint-"));
	createdTmpRoots.push(dir);
	const dirA = path.join(dir, "store-a");
	const dirB = path.join(dir, "store-b");
	fs.mkdirSync(dirA);
	fs.mkdirSync(dirB);
	const realA = path.join(dirA, "sessions.json");
	const realB = path.join(dirB, "sessions.json");
	fs.writeFileSync(realA, "{}\n");
	fs.writeFileSync(realB, "{}\n");
	const linkDir = path.join(dir, "active");
	fs.symlinkSync(dirA, linkDir);
	const storePath = path.join(linkDir, "sessions.json");

	const store = new SessionStore(storePath);
	const key = sessionKey({ sessionId: "sid-strand-repoint" }, dir, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	const dispatchedConvs: Array<string | null> = [];
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run(req: any) {
			dispatchedConvs.push(req.conversationId ?? null);
			const conv = req.conversationId ?? "conv-unexpected";
			return {
				id: `t-${dispatchedConvs.length}`,
				outcome: Promise.resolve({
					status: "OK",
					response: `ok:${conv}`,
					conversationId: conv,
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, {
		getFence: () => store.currentFence(),
		escalateAfterMs: 1,
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
	});

	// Escalation 1 on Store A (convA).
	store.getChecked(key);
	const fenceA = store.currentFence();
	driver.activeHandle = {
		id: "live-a",
		outcome: new Promise(() => {}),
		next: async () => null,
		pushExternal() {},
	};
	const ackA = await roundTrips.onToolCall("call-a", "read", { path: "a.ts" }, new AbortController().signal);
	assert.equal("escalated" in ackA && ackA.escalated, true);
	roundTrips.stampConversation("convA", fenceA);

	// Repoint symlink to Store B and park Escalation 2 on Store B (convB).
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirB, linkDir);
	store.getChecked(key);
	const fenceB = store.currentFence();
	assert.notEqual(fenceA.target, fenceB.target);
	driver.activeHandle = {
		id: "live-b",
		outcome: new Promise(() => {}),
		next: async () => null,
		pushExternal() {},
	};
	const ackB = await roundTrips.onToolCall("call-b", "read", { path: "b.ts" }, new AbortController().signal);
	assert.equal("escalated" in ackB && ackB.escalated, true);
	roundTrips.stampConversation("convB", fenceB);
	driver.activeHandle = null;

	// Settle both escalations.
	roundTrips.resolve("call-a", "result-a", false);
	roundTrips.resolve("call-b", "result-b", false);

	// First redelivery dispatches into convA with Store A's fence: must NOT persist convA into Store B.
	const r1 = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "start", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-a", name: "read", arguments: {} }], timestamp: 2 },
				{ role: "toolResult", toolCallId: "call-a", toolName: "read", content: [{ type: "text", text: "result-a" }], isError: false, timestamp: 3 },
			],
		} as any,
		{ sessionId: "sid-strand-repoint", cwd: dir } as any,
	).result();
	assert.equal(r1.stopReason, "stop");
	await store.flush();
	assert.deepEqual(dispatchedConvs, ["convA"]);
	assert.equal(new SessionStore(realB).get(key), null, "convA must never be persisted into Store B");

	// Second redelivery still has call-b unclaimed and dispatches into convB on Store B.
	const r2 = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "start", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-b", name: "read", arguments: {} }], timestamp: 4 },
				{ role: "toolResult", toolCallId: "call-b", toolName: "read", content: [{ type: "text", text: "result-b" }], isError: false, timestamp: 5 },
			],
		} as any,
		{ sessionId: "sid-strand-repoint", cwd: dir } as any,
	).result();
	assert.equal(r2.stopReason, "stop");
	await store.flush();
	assert.deepEqual(dispatchedConvs, ["convA", "convB"]);
	assert.equal(new SessionStore(realB).get(key)?.conversationId, "convB");
});

test("provider: pre-compaction escalation settling after handoff does not delete the new bound conversation", async () => {
	const { createStreamSimple, rotateSessionOnCompaction, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const p = tmpStorePath();
	const store = new SessionStore(p);
	const cwd = path.dirname(p);
	const key = sessionKey({ sessionId: "sid-precomp-redeliv" }, cwd, "stream-json");
	const handoff = new Set<string>();
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "antigravity-bridge",
		provider: "antigravity-bridge",
		baseUrl: "",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	const dispatchedConvs: Array<string | null> = [];
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run(req: any) {
			dispatchedConvs.push(req.conversationId ?? null);
			const conv = req.conversationId ?? "fresh";
			return {
				id: `t-${dispatchedConvs.length}`,
				outcome: Promise.resolve({
					status: "OK",
					response: `ok:${conv}`,
					conversationId: conv,
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, {
		getFence: () => store.currentFence(),
		escalateAfterMs: 1,
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
		pendingCompactionHandoff: handoff,
	});

	// Bind convA and leave an escalation running on convA.
	store.set(key, { conversationId: "convA", lastStepIdx: 1, lastMessageCount: 2 });
	await store.flush();
	const fenceA = store.currentFence();
	driver.activeHandle = {
		id: "live-old",
		outcome: new Promise(() => {}),
		next: async () => null,
		pushExternal() {},
	};
	const ackOld = await roundTrips.onToolCall("call-old", "read", { path: "old.ts" }, new AbortController().signal);
	assert.equal("escalated" in ackOld && ackOld.escalated, true);
	roundTrips.stampConversation("convA", fenceA);
	driver.activeHandle = null;

	// Compaction rotates convA and handoff commits "fresh" (clearing handoff set).
	rotateSessionOnCompaction(store, key, handoff);
	await store.flush();
	const handoffRes = await streamSimple(
		model,
		{ messages: [{ role: "user", content: "post compaction prompt", timestamp: 10 }] } as any,
		{ sessionId: "sid-precomp-redeliv", cwd } as any,
	).result();
	assert.equal(handoffRes.stopReason, "stop");
	await store.flush();
	assert.equal(store.get(key)?.conversationId, "fresh");
	assert.equal(handoff.has(key), false, "handoff set is now empty");

	// Now the pre-compaction escalation settles: redelivery runs in convA, must NOT delete "fresh".
	roundTrips.resolve("call-old", "old-result", false);
	const redelivRes = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "post compaction prompt", timestamp: 10 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-old", name: "read", arguments: {} }], timestamp: 11 },
				{ role: "toolResult", toolCallId: "call-old", toolName: "read", content: [{ type: "text", text: "old-result" }], isError: false, timestamp: 12 },
			],
		} as any,
		{ sessionId: "sid-precomp-redeliv", cwd } as any,
	).result();
	assert.equal(redelivRes.stopReason, "stop");
	await store.flush();
	assert.deepEqual(dispatchedConvs, [null, "convA"]);
	assert.equal(store.get(key)?.conversationId, "fresh", "pre-compaction redelivery into convA must not delete fresh binding");
});

test("stranded sweep never combines an unstamped escalation from another turn with a stamped conversation on the same fence", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const storePath = tmpStorePath();
	const dir = path.dirname(storePath);
	const store = new SessionStore(storePath);
	const cwd = dir;
	const key = sessionKey({ sessionId: "sid-unstamped-mix" }, cwd, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "agy-bridge",
		provider: "antigravity",
		baseUrl: "agy-bridge://antigravity",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	const requests: Array<{ conv: string | null; prompt: string }> = [];
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run(req: any) {
			requests.push({ conv: req.conversationId ?? null, prompt: req.prompt });
			const conv = req.conversationId ?? "conv-new";
			return {
				id: `t-${requests.length}`,
				outcome: Promise.resolve({
					status: "OK",
					response: "ok",
					conversationId: conv,
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, {
		getFence: () => store.currentFence(),
		escalateAfterMs: 1,
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
	});

	store.getChecked(key);
	const sameFence = store.currentFence();

	// Escalation A on turn A: stamped with convA.
	driver.activeHandle = {
		id: "live-a",
		outcome: new Promise(() => {}),
		next: async () => null,
		pushExternal() {},
	};
	const ackA = await roundTrips.onToolCall("call-a", "read", { path: "a.ts" }, new AbortController().signal);
	assert.equal("escalated" in ackA && ackA.escalated, true);
	roundTrips.stampConversation("convA", sameFence);

	// Escalation B on turn B (same store fence!): settles BEFORE B's turn-end stamp,
	// so stampConversation("convB") does not touch it and its conversationId stays undefined.
	let resolveOutcomeB!: (out: any) => void;
	const outcomeB = new Promise((r) => {
		resolveOutcomeB = r;
	});
	driver.activeHandle = {
		id: "live-b",
		outcome: outcomeB,
		next: async () => null,
		pushExternal() {},
	};
	const ackB = await roundTrips.onToolCall("call-b", "read", { path: "b.ts" }, new AbortController().signal);
	assert.equal("escalated" in ackB && ackB.escalated, true);
	driver.activeHandle = null;

	// Settle both; stampConversation("convB") runs AFTER call-b already settled.
	roundTrips.resolve("call-a", "PAYLOAD-A", false);
	roundTrips.resolve("call-b", "PAYLOAD-B", false);
	roundTrips.stampConversation("convB", sameFence);
	assert.equal(roundTrips.poll("call-b")?.conversationId, undefined);

	// Sweep 1 must deliver ONLY A's result to convA, never combining unstamped B.
	const r1 = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "start", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-a", name: "read", arguments: {} }], timestamp: 2 },
				{ role: "toolResult", toolCallId: "call-a", toolName: "read", content: [{ type: "text", text: "PAYLOAD-A" }], isError: false, timestamp: 3 },
			],
		} as any,
		{ sessionId: "sid-unstamped-mix", cwd } as any,
	).result();
	assert.equal(r1.stopReason, "stop");
	assert.equal(requests.length, 1);
	assert.equal(requests[0]!.conv, "convA");
	assert.match(requests[0]!.prompt, /PAYLOAD-A/);
	assert.doesNotMatch(requests[0]!.prompt, /PAYLOAD-B/, "unstamped result from another turn must never join convA");

	// Once turn B's outcome resolves with convB, call-b is stamped with convB even though
	// it already settled, and the next sweep delivers it to convB.
	resolveOutcomeB({ status: "OK", response: "ok", conversationId: "convB", finished: true, aborted: false });
	await Promise.resolve();
	assert.equal(roundTrips.poll("call-b")?.conversationId, "convB");

	const r2 = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "start", timestamp: 1 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-b", name: "read", arguments: {} }], timestamp: 4 },
				{ role: "toolResult", toolCallId: "call-b", toolName: "read", content: [{ type: "text", text: "PAYLOAD-B" }], isError: false, timestamp: 5 },
			],
		} as any,
		{ sessionId: "sid-unstamped-mix", cwd } as any,
	).result();
	assert.equal(r2.stopReason, "stop");
	assert.equal(requests.length, 2);
	assert.equal(requests[1]!.conv, "convB");
	assert.match(requests[1]!.prompt, /PAYLOAD-B/);
});

test("pre-compaction redelivery that parks on a second tool call preserves fresh binding on continuation", async () => {
	const { createStreamSimple, rotateSessionOnCompaction, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const storePath = tmpStorePath();
	const dir = path.dirname(storePath);
	const store = new SessionStore(storePath);
	const handoff = new Set<string>();
	const cwd = dir;
	const key = sessionKey({ sessionId: "sid-redeliv-park" }, cwd, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "agy-bridge",
		provider: "antigravity",
		baseUrl: "agy-bridge://antigravity",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	const dispatchedConvs: Array<string | null> = [];
	let liveTurn: {
		id: string;
		outcome: Promise<any>;
		resolveOutcome: (v: any) => void;
		queue: any[];
		waiters: Array<(v: any) => void>;
	} | null = null;
	const wrapHandle = (t: NonNullable<typeof liveTurn>) => ({
		id: t.id,
		outcome: t.outcome,
		next: async () => {
			if (t.queue.length > 0) return t.queue.shift();
			return new Promise((r) => t.waiters.push(r));
		},
		pushExternal(a: any) {
			const w = t.waiters.shift();
			if (w) w(a);
			else t.queue.push(a);
		},
	});
	const driver: any = {
		state: "idle",
		get activeHandle() {
			// Fresh wrapper each read, matching production drivers.
			return liveTurn ? wrapHandle(liveTurn) : null;
		},
		reentry() {
			return liveTurn ? wrapHandle(liveTurn) : null;
		},
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
		async run(req: any) {
			dispatchedConvs.push(req.conversationId ?? null);
			if (req.conversationId === "old") {
				let resolveOutcome!: (v: any) => void;
				const outcome = new Promise((r) => {
					resolveOutcome = r;
				});
				liveTurn = {
					id: "redeliv-turn",
					outcome,
					resolveOutcome,
					queue: [],
					waiters: [],
				};
				// Park call-2 through ToolRoundTrips just like production so call-2 is
				// pending and the next pass truly takes the continuation/reentry path.
				void roundTrips.onToolCall("call-2", "read", { path: "second.ts" }, new AbortController().signal).catch(() => {});
				return wrapHandle(liveTurn);
			}
			const conv = req.conversationId ?? "fresh";
			return {
				id: `t-${dispatchedConvs.length}`,
				outcome: Promise.resolve({
					status: "OK",
					response: `ok:${conv}`,
					conversationId: conv,
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, {
		getFence: () => store.currentFence(),
		escalateAfterMs: (name) => (name === "slow" ? 1 : 0),
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
		pendingCompactionHandoff: handoff,
	});

	// 1) Bind "old" and escalate call-1 on "old".
	store.set(key, { conversationId: "old", lastStepIdx: 1, lastMessageCount: 2 });
	await store.flush();
	const fenceOld = store.currentFence();
	const oldHandle = { id: "old-live", outcome: new Promise(() => {}), next: async () => null, pushExternal() {} };
	liveTurn = { id: "old-live", outcome: oldHandle.outcome, resolveOutcome: () => {}, queue: [], waiters: [] };
	const ack1 = await roundTrips.onToolCall("call-1", "slow", { path: "old.ts" }, new AbortController().signal);
	assert.equal("escalated" in ack1 && ack1.escalated, true);
	roundTrips.stampConversation("old", fenceOld);
	liveTurn = null;

	// 2) Compaction rotates "old" and commits "fresh".
	rotateSessionOnCompaction(store, key, handoff);
	await store.flush();
	const handoffRes = await streamSimple(
		model,
		{ messages: [{ role: "user", content: "compacted prompt", timestamp: 10 }] } as any,
		{ sessionId: "sid-redeliv-park", cwd } as any,
	).result();
	assert.equal(handoffRes.stopReason, "stop");
	await store.flush();
	assert.equal(store.get(key)?.conversationId, "fresh");
	assert.equal(handoff.has(key), false);

	// 3) call-1 settles: redelivery dispatches into "old" and parks on call-2.
	roundTrips.resolve("call-1", "old-result", false);
	const parkedRes = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "compacted prompt", timestamp: 10 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-1", name: "read", arguments: {} }], timestamp: 11 },
				{ role: "toolResult", toolCallId: "call-1", toolName: "read", content: [{ type: "text", text: "old-result" }], isError: false, timestamp: 12 },
			],
		} as any,
		{ sessionId: "sid-redeliv-park", cwd } as any,
	).result();
	assert.equal(parkedRes.stopReason, "toolUse");
	assert.equal(store.get(key)?.conversationId, "fresh");

	// 4) Continuation finishes in "old": must carry redelivery destination across the park and keep "fresh".
	const t = liveTurn!;
	wrapHandle(t).pushExternal(null);
	t.resolveOutcome({
		status: "OK",
		response: "done in old",
		conversationId: "old",
		finished: true,
		aborted: false,
	});
	const contRes = await streamSimple(
		model,
		{
			messages: [
				{ role: "user", content: "compacted prompt", timestamp: 10 },
				{ role: "assistant", content: [{ type: "toolCall", id: "call-2", name: "read", arguments: {} }], timestamp: 13 },
				{ role: "toolResult", toolCallId: "call-2", toolName: "read", content: [{ type: "text", text: "second-result" }], isError: false, timestamp: 14 },
			],
		} as any,
		{ sessionId: "sid-redeliv-park", cwd } as any,
	).result();
	liveTurn = null;
	assert.equal(contRes.stopReason, "stop");
	await store.flush();
	assert.deepEqual(dispatchedConvs, [null, "old"]);
	assert.equal(store.get(key)?.conversationId, "fresh", "parked pre-compaction redelivery continuation must not delete fresh");
});

test("failed-park tombstone preserves destination metadata and is never delivered into a repointed store", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const dir = path.dirname(tmpStorePath());
	const dirA = path.join(dir, "storeA");
	const dirB = path.join(dir, "storeB");
	fs.mkdirSync(dirA, { recursive: true });
	fs.mkdirSync(dirB, { recursive: true });
	const linkDir = path.join(dir, "active");
	fs.symlinkSync(dirA, linkDir);
	const linkPath = path.join(linkDir, "sessions.json");
	const store = new SessionStore(linkPath);
	const key = sessionKey({ sessionId: "sid-dead-repoint" }, dir, "stream-json");
	const model = {
		id: "gemini-3-flash",
		name: "Gemini 3 Flash",
		api: "agy-bridge",
		provider: "antigravity",
		baseUrl: "agy-bridge://antigravity",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 100000,
		maxTokens: 4096,
	} as any;
	const entries = [{ id: "gemini-3-flash", full: "gemini-3-flash", label: "Gemini 3 Flash", reasoning: false }];

	// Bind convA in A and convB in B.
	const storeA = new SessionStore(path.join(dirA, "sessions.json"));
	storeA.set(key, { conversationId: "convA", lastStepIdx: 1, lastMessageCount: 2 });
	await storeA.flush();
	const storeB = new SessionStore(path.join(dirB, "sessions.json"));
	storeB.set(key, { conversationId: "convB", lastStepIdx: 1, lastMessageCount: 2 });
	await storeB.flush();

	const requests: Array<{ conv: string | null; prompt: string }> = [];
	const driver: any = {
		state: "idle",
		activeHandle: null,
		reentry: () => null,
		kickIdle() {},
		snapshot: () => ({ state: "idle", conversationId: "convA", stats: {}, lifecycle: [] }),
		async run(req: any) {
			requests.push({ conv: req.conversationId ?? null, prompt: req.prompt });
			return {
				id: `t-${requests.length}`,
				outcome: Promise.resolve({
					status: "OK",
					response: "ok",
					conversationId: req.conversationId ?? "conv-new",
					finished: true,
					aborted: false,
				}),
				next: async () => null,
				pushExternal() {},
			};
		},
	};
	const roundTrips = new ToolRoundTrips(driver, undefined, {
		getFence: () => store.currentFence(),
		escalateAfterMs: 0,
	});
	const streamSimple = createStreamSimple({
		entries,
		store,
		driver,
		roundTrips,
		replay: new WrapperReplay(),
	});

	// Park a bridged read in A, then abort its park to create a tombstone.
	store.getChecked(key);
	driver.activeHandle = {
		id: "live-a",
		outcome: new Promise(() => {}),
		next: async () => null,
		pushExternal() {},
	};
	const ac = new AbortController();
	const parked = roundTrips.onToolCall("dead-a", "read", { path: "secret-a.txt" }, ac.signal);
	ac.abort();
	await assert.rejects(parked, /disconnected/);
	driver.activeHandle = null;
	assert.deepEqual(roundTrips.deadIds, ["dead-a"]);

	// Repoint store to B (bound to convB) and return A's tool result.
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirB, linkDir);

	const r1 = await streamSimple(
		model,
		{
			messages: [
				{ role: "toolResult", toolCallId: "dead-a", toolName: "read", content: [{ type: "text", text: "SECRET-FROM-A" }], isError: false, timestamp: 5 },
			],
		} as any,
		{ sessionId: "sid-dead-repoint", cwd: dir } as any,
	).result();
	assert.equal(r1.stopReason, "error");
	assert.equal(requests.length, 0, "A's failed-park tombstone must never dispatch into B");
	assert.deepEqual(roundTrips.deadIds, ["dead-a"], "unmatched tombstone stays unconsumed");

	// A new user message on B runs in convB without A's result.
	const r2 = await streamSimple(
		model,
		{
			messages: [
				{ role: "toolResult", toolCallId: "dead-a", toolName: "read", content: [{ type: "text", text: "SECRET-FROM-A" }], isError: false, timestamp: 5 },
				{ role: "user", content: "hello B", timestamp: 6 },
			],
		} as any,
		{ sessionId: "sid-dead-repoint", cwd: dir } as any,
	).result();
	assert.equal(r2.stopReason, "stop");
	assert.equal(requests.length, 1);
	assert.equal(requests[0]!.conv, "convB");
	assert.match(requests[0]!.prompt, /hello B/);
	assert.doesNotMatch(requests[0]!.prompt, /SECRET-FROM-A/);
});

test("repaired target runs a newly queued clearNow while another target is finishing without needing flush()", async () => {
	const dir = path.dirname(tmpStorePath());
	const dirA = path.join(dir, "storeA");
	const dirB = path.join(dir, "storeB");
	fs.mkdirSync(dirA, { recursive: true });
	fs.mkdirSync(dirB, { recursive: true });
	const realA = path.join(dirA, "sessions.json");
	const realB = path.join(dirB, "sessions.json");
	const linkDir = path.join(dir, "active");
	fs.symlinkSync(dirA, linkDir);
	const linkPath = path.join(linkDir, "sessions.json");

	// Seed A with a binding, then make A's lock unusable (regular file at lock dir path).
	const seedA = new SessionStore(realA);
	seedA.set("a", { conversationId: "conv-a-old", lastStepIdx: 1, lastMessageCount: 1 });
	await seedA.flush();
	const lockA = `${realA}.lock`;
	fs.writeFileSync(lockA, "broken-lock-file", "utf8");

	const errors: Error[] = [];
	const store = new SessionStore(linkPath, {
		onError: (err) => errors.push(err),
		lockTimeoutMs: 60,
		lockStaleMs: 5_000,
	});

	// Hold B's lock with a fresh external bridge lock so B waits briefly inside
	// the persist loop after A fails, letting us repair A and queue clearNow(A)
	// while B is still in flight.
	const lockB = `${realB}.lock`;
	createExternalBridgeLock(lockB, "slot-99999-0000000000000000000000b1", new Date());

	// Queue a failing write on A, then repoint to B and queue a clearNow on B.
	store.set("a", { conversationId: "conv-a-queued", lastStepIdx: 2, lastMessageCount: 2 });
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirB, linkDir);

	const clearB = store.clearNow();
	// Wait until A's write has failed once and the loop has moved onto B's lock wait.
	const deadline = Date.now() + 2_000;
	while (errors.length === 0 && Date.now() < deadline) {
		await new Promise((r) => setTimeout(r, 10));
	}
	assert.ok(errors.length >= 1, "expected A's write to fail first");

	// Repair A, repoint back to A, and queue clearNow() on A while B is still waiting on lockB.
	fs.unlinkSync(lockA);
	fs.unlinkSync(linkDir);
	fs.symlinkSync(dirA, linkDir);
	const clearA = store.clearNow();

	// Release B's external lock so B finishes cleanly; clearA MUST complete without any flush().
	fs.rmSync(lockB, { recursive: true, force: true });
	await clearB;

	const timed = await Promise.race([
		clearA.then(() => "resolved" as const),
		new Promise<"timeout">((r) => setTimeout(() => r("timeout"), 1_500)),
	]);
	assert.equal(timed, "resolved", "clearNow on repaired A must commit without waiting for an unrelated flush()");
	assert.equal(new SessionStore(realA).get("a"), null);
	assert.equal(new SessionStore(realA).currentClearEpoch(), 1);
});

test("rejected tombstone is excluded from outbound digest and ACP sync history, and only suppresses resume on current tail", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-tomb-hist-"));
	const prevDigest = process.env.AGY_DIGEST;
	const prevHandoff = process.env.AGY_HANDOFF;
	const prevSys = process.env.AGY_SYSTEM_PROMPT;
	process.env.AGY_DIGEST = "1";
	process.env.AGY_SYSTEM_PROMPT = "0";
	try {
		for (const mode of ["digest", "sync"] as const) {
			process.env.AGY_HANDOFF = mode;
			const engine = mode === "sync" ? "acp" : "stream-json";
			const storePath = path.join(cwd, `sessions-${mode}.json`);
			const store = new SessionStore(storePath);
			const key = sessionKey({ sessionId: `sid-r9-tomb-${mode}` }, cwd, engine);
			const dispatched: Array<{ conversationId: string | null; prompt: string; contextText: string }> = [];
			let activeHandle: any = {
				id: "turn-a",
				outcome: new Promise(() => {}),
				next: async () => null,
				pushExternal() {},
			};
			const driver: any = {
				get activeHandle() {
					return activeHandle;
				},
				reentry() {
					return null;
				},
				kickIdle() {},
				snapshot() {
					return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
				},
				async run(req: any) {
					dispatched.push({
						conversationId: req.conversationId ?? null,
						prompt: req.prompt ?? "",
						contextText: req.contextBlock?.text ?? "",
					});
					const conv = req.conversationId ?? "conv-B";
					req.onSessionBound?.({ sessionId: conv, reused: Boolean(req.conversationId), fresh: !req.conversationId });
					let emitted = false;
					return {
						id: `turn-${dispatched.length}`,
						outcome: Promise.resolve({
							status: "OK",
							response: "ok-from-B",
							conversationId: conv,
							finished: true,
							aborted: false,
							promptAttempted: true,
							promptTerminal: true,
						}),
						next: async () => {
							if (emitted) return null;
							emitted = true;
							return { type: "text", delta: "ok-from-B" };
						},
						pushExternal() {},
					};
				},
			};
			const roundTrips = new ToolRoundTrips(driver, undefined, {
				escalateAfterMs: 0,
				getFence: () => store.currentFence(),
			});
			const ac = new AbortController();
			const parkA = roundTrips.onToolCall("call-A", "read", { path: "secret.txt" }, ac.signal);
			ac.abort();
			await parkA.catch(() => {});
			activeHandle = null;

			// Clear store and bind B with watermark 0.
			await store.clearNow();
			store.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 0 });
			await store.flush();

			const streamSimple = createStreamSimple({
				entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
				store,
				driver,
				acpDriver: mode === "sync" ? driver : undefined,
				roundTrips,
				replay: new WrapperReplay(),
				engine,
			});
			const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

			// 1) Submit A's tool result followed by a user message for B: A's result must NOT leak into B.
			const r1 = await streamSimple(
				model,
				{
					messages: [
						{ role: "user", content: "old prompt", timestamp: 1 },
						{ role: "assistant", content: [{ type: "toolCall", id: "call-A", name: "read", arguments: {} }], provider: "other", timestamp: 2 },
						{ role: "toolResult", toolCallId: "call-A", toolName: "read", content: [{ type: "text", text: "SECRET_FROM_CONV_A" }], isError: false, timestamp: 3 },
						{ role: "user", content: "fresh user message for B", timestamp: 4 },
					],
				} as any,
				{ sessionId: `sid-r9-tomb-${mode}`, cwd } as any,
			).result();
			assert.equal(r1.stopReason, "stop");
			assert.equal(dispatched.length, 1);
			assert.equal(
				dispatched[0]!.conversationId,
				mode === "sync" ? null : "conv-B",
				`${mode}: sync rebuilds without prior sync state; digest targets bound conv-B`,
			);
			assert.ok(!dispatched[0]!.prompt.includes("SECRET_FROM_CONV_A"), `${mode}: A's tombstone result must not leak in prompt`);
			assert.ok(!dispatched[0]!.contextText.includes("SECRET_FROM_CONV_A"), `${mode}: A's tombstone result must not leak in contextBlock`);
			assert.ok(roundTrips.deadIds.includes("call-A"), `${mode}: mismatched tombstone remains unconsumed`);

			// 2) Trailing rejected tombstone still fails closed (must not resume into B).
			const rTail = await streamSimple(
				model,
				{
					messages: [
						{ role: "user", content: "old prompt", timestamp: 1 },
						{ role: "assistant", content: [{ type: "toolCall", id: "call-A", name: "read", arguments: {} }], provider: "other", timestamp: 2 },
						{ role: "toolResult", toolCallId: "call-A", toolName: "read", content: [{ type: "text", text: "SECRET_FROM_CONV_A" }], isError: false, timestamp: 3 },
					],
				} as any,
				{ sessionId: `sid-r9-tomb-${mode}`, cwd } as any,
			).result();
			assert.equal(rTail.stopReason, "error");
			assert.match(rTail.errorMessage ?? "", /different session store or conversation/);

			// 3) Later assistant-tail retry for B after new work must STILL resume cleanly despite historical call-A.
			const rRetry = await streamSimple(
				model,
				{
					messages: [
						{ role: "user", content: "old prompt", timestamp: 1 },
						{ role: "assistant", content: [{ type: "toolCall", id: "call-A", name: "read", arguments: {} }], provider: "other", timestamp: 2 },
						{ role: "toolResult", toolCallId: "call-A", toolName: "read", content: [{ type: "text", text: "SECRET_FROM_CONV_A" }], isError: false, timestamp: 3 },
						{ role: "user", content: "fresh user message for B", timestamp: 4 },
						{ role: "assistant", content: [{ type: "text", text: "partial reply from B" }], provider: "antigravity", timestamp: 5 },
					],
				} as any,
				{ sessionId: `sid-r9-tomb-${mode}`, cwd } as any,
			).result();
			assert.equal(rRetry.stopReason, "stop", `${mode}: historical rejected tombstone must not block later B assistant-tail retry`);
			assert.equal(dispatched.length, 2);
			assert.equal(dispatched[1]!.conversationId, "conv-B");
		}
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		if (prevHandoff === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prevHandoff;
		if (prevSys === undefined) delete process.env.AGY_SYSTEM_PROMPT;
		else process.env.AGY_SYSTEM_PROMPT = prevSys;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("stranded escalation for old conversation A never hijacks a fresh user-only prompt for rebound conversation B", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-foreign-user-"));
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r9-foreign-user" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store.flush();

		const dispatched: Array<{ conversationId: string | null; prompt: string }> = [];
		let activeHandle: any = {
			id: "turn-a",
			outcome: Promise.resolve({ status: "OK", response: "a", conversationId: "conv-A", finished: true, aborted: false }),
			next: async () => null,
			pushExternal() {},
		};
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return null;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatched.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
				const reply = req.conversationId === "conv-B" ? "REPLY_FROM_B" : "REPLY_FROM_A";
				let emitted = false;
				return {
					id: `run-${dispatched.length}`,
					outcome: Promise.resolve({ status: "OK", response: reply, conversationId: req.conversationId ?? "conv-new", finished: true, aborted: false }),
					next: async () => {
						if (emitted) return null;
						emitted = true;
						return { type: "text", delta: reply };
					},
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 10,
			getFence: () => store.currentFence(),
		});
		const ack = await roundTrips.onToolCall("esc-A", "bash", { command: "echo a" }, new AbortController().signal);
		assert.equal("escalated" in ack && ack.escalated, true);
		roundTrips.stampConversation("conv-A", store.currentFence());
		activeHandle = null;

		// Clear and rebind A -> B, then settle A's escalation.
		await store.clearNow();
		store.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 0 });
		await store.flush();
		roundTrips.resolve("esc-A", "OUTPUT_FROM_A", false);

		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };
		const res = await streamSimple(
			model,
			{ messages: [{ role: "user", content: "USER_PROMPT_FOR_B", timestamp: 10 }] } as any,
			{ sessionId: "sid-r9-foreign-user", cwd } as any,
		).result();

		assert.equal(res.stopReason, "stop");
		assert.equal(dispatched.length, 1);
		assert.equal(dispatched[0]!.conversationId, "conv-B");
		assert.ok(dispatched[0]!.prompt.includes("USER_PROMPT_FOR_B"));
		assert.ok(!dispatched[0]!.prompt.includes("OUTPUT_FROM_A"));
		const text = res.content.map((b: any) => b.text ?? "").join("");
		assert.ok(text.includes("REPLY_FROM_B"));
		// A's escalation stays unclaimed for its own delivery.
		assert.ok(roundTrips.claimUndelivered("esc-A"));
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("dispatch metadata uses confirmed backend binding B (not requested A) when session load creates a fresh conversation", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-confirmed-owner-"));
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r9-confirmed" }, cwd, "acp");
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store.flush();

		let resolveOutcome!: (o: any) => void;
		const outcome = new Promise<any>((r) => (resolveOutcome = r));
		const externalQueue: any[] = [];
		let wake: (() => void) | null = null;
		const wakeNext = () => {
			const fn = wake;
			wake = null;
			fn?.();
		};
		let activeHandle: any = null;
		let snapshotConv: string | null = "conv-B";
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: snapshotConv, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				assert.equal(req.conversationId, "conv-A", "provider requests stale A");
				// Simulate ACP failing to load A and creating fresh B (even without calling onSessionBound,
				// snapshot and outcome report B).
				activeHandle = {
					id: "turn-fallback-B",
					outcome,
					next: async () => {
						if (externalQueue.length > 0) return externalQueue.shift();
						await new Promise<void>((r) => (wake = r));
						return externalQueue.shift() ?? null;
					},
					pushExternal(a: any) {
						externalQueue.push(a);
						wakeNext();
					},
				};
				return activeHandle;
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 15,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			acpDriver: driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "acp",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const turnPromise = streamSimple(
			model,
			{ messages: [{ role: "user", content: "run tool", timestamp: 1 }] } as any,
			{ sessionId: "sid-r9-confirmed", cwd } as any,
		).result();

		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const escAck = await roundTrips.onToolCall("call-B", "bash", { command: "sleep 1" }, new AbortController().signal);
		assert.equal("escalated" in escAck && escAck.escalated, true);
		assert.equal(roundTrips.poll("call-B")?.conversationId, "conv-B", "escalation must use confirmed backend snapshot B, not requested A");

		// Even if snapshot had been stale A initially, resolving outcome with B must overwrite to B.
		resolveOutcome({ status: "OK", response: "done", conversationId: "conv-B", finished: true, aborted: false });
		wakeNext();
		await turnPromise;
		await new Promise((r) => setTimeout(r, 10));
		assert.equal(roundTrips.poll("call-B")?.conversationId, "conv-B");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("unanchored sweep leaves unstamped escalation unclaimed when conversation A is bound on the same store fence", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-unstamped-"));
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r9-unstamped" }, cwd, "stream-json");
		const dispatched: Array<{ conversationId: string | null; prompt: string }> = [];
		let activeHandle: any = {
			id: "turn-unknown",
			outcome: new Promise(() => {}),
			next: async () => null,
			pushExternal() {},
		};
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return null;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatched.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
				return {
					id: `run-${dispatched.length}`,
					outcome: Promise.resolve({ status: "OK", response: "ok", conversationId: req.conversationId ?? "conv-A", finished: true, aborted: false }),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 10,
			getFence: () => store.currentFence(),
		});
		const ack = await roundTrips.onToolCall("esc-unknown", "bash", { command: "echo ?" }, new AbortController().signal);
		assert.equal("escalated" in ack && ack.escalated, true);
		activeHandle = null;
		roundTrips.resolve("esc-unknown", "UNKNOWN_OWNER_RESULT", false);
		assert.equal(roundTrips.poll("esc-unknown")?.conversationId, undefined);

		// Bind A on the exact same store fence (no clear).
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 0 });
		await store.flush();

		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };
		const res = await streamSimple(
			model,
			{ messages: [{ role: "user", content: "hello A", timestamp: 5 }] } as any,
			{ sessionId: "sid-r9-unstamped", cwd } as any,
		).result();

		assert.equal(res.stopReason, "stop");
		assert.equal(dispatched.length, 1);
		assert.equal(dispatched[0]!.conversationId, "conv-A");
		assert.ok(!dispatched[0]!.prompt.includes("UNKNOWN_OWNER_RESULT"), "unstamped result must not route into bound conv-A");
		assert.ok(roundTrips.claimUndelivered("esc-unknown"), "unstamped result must remain unclaimed");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("SessionStore locked merge and provider turn writes respect per-key rotation by another SessionStore instance", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-per-key-rot-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store1 = new SessionStore(storePath);
		const store2 = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r9-rot" }, cwd, "stream-json");

		store1.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store1.flush();

		// 1) Provider turn starts in conv-A on store1; store2 rotates key to conv-B before turn finishes.
		let releaseTurnA!: () => void;
		const turnAGate = new Promise<void>((r) => (releaseTurnA = r));
		const driver: any = {
			activeHandle: null,
			reentry: () => null,
			kickIdle() {},
			snapshot: () => ({ state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] }),
			async run() {
				return {
					id: "turn-A",
					outcome: turnAGate.then(() => ({
						status: "OK",
						response: "done-A",
						conversationId: "conv-A",
						finished: true,
						aborted: false,
					})),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store: store1,
			driver,
			roundTrips: new ToolRoundTrips(driver),
			replay: new WrapperReplay(),
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };
		const turnAPromise = streamSimple(
			model,
			{ messages: [{ role: "user", content: "hi A", timestamp: 2 }] } as any,
			{ sessionId: "sid-r9-rot", cwd } as any,
		).result();

		// Rotate key and commit conv-B via store2 on the same file.
		store2.delete(key);
		store2.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 1 });
		await store2.flush();
		assert.equal(store2.get(key)?.conversationId, "conv-B");

		// Complete turn A and flush store1: BOTH stores must still read conv-B.
		releaseTurnA();
		await turnAPromise;
		await store1.flush();
		assert.equal(store1.get(key)?.conversationId, "conv-B");
		assert.equal(store2.get(key)?.conversationId, "conv-B");

		// 2) Direct locked-merge race: queue a stale expectedConversationId="conv-B" write on store1
		// while holding the external lock, commit "conv-C" via store2 after lock releases, or commit
		// via raw atomic replacement before store1 acquires the lock.
		const settled: boolean[] = [];
		const ok = store1.set(
			key,
			{ conversationId: "conv-B", lastStepIdx: 1, lastMessageCount: 5 },
			{
				...store1.currentFence(),
				expectedConversationId: "conv-B",
				onSettled: (c) => settled.push(c),
			},
		);
		assert.equal(ok, true);
		// Before store1's microtask-scheduled persist acquires the lock, write conv-C directly to disk.
		fs.writeFileSync(
			storePath,
			JSON.stringify({ [key]: { conversationId: "conv-C", lastStepIdx: 0, lastMessageCount: 1 } }, null, 2) + "\n",
		);
		await store1.flush();
		assert.deepEqual(settled, [false], "locked merge must reject stale per-key write when disk rotated to conv-C");
		assert.equal(store1.get(key)?.conversationId, "conv-C");
		assert.equal(store2.get(key)?.conversationId, "conv-C");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("SessionStore fails closed on invalid or truncated JSON without starting fresh or overwriting the file", async () => {
	const { createStreamSimple, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r9-corrupt-json-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const corruptRaw = '{"s1": {"conversationId": "conv-truncated"';
		fs.writeFileSync(storePath, corruptRaw);

		const errors: Error[] = [];
		const store = new SessionStore(storePath, { onError: (e) => errors.push(e) });
		const checked = store.getChecked("s1");
		assert.equal(checked.ok, false, "truncated JSON must fail getChecked()");

		// Provider must fail closed rather than starting a fresh conversation.
		let runCalls = 0;
		const driver: any = {
			activeHandle: null,
			reentry: () => null,
			kickIdle() {},
			snapshot: () => ({ state: "idle", conversationId: null, stats: {}, lifecycle: [] }),
			async run() {
				runCalls += 1;
				throw new Error("should not run");
			},
		};
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips: new ToolRoundTrips(driver),
			replay: new WrapperReplay(),
		});
		const res = await streamSimple(
			{ id: "gemini-flash", provider: "antigravity", api: "agy-bridge" } as any,
			{ messages: [{ role: "user", content: "hello", timestamp: 1 }] } as any,
			{ sessionId: "s1", cwd } as any,
		).result();
		assert.equal(res.stopReason, "error");
		assert.match(res.errorMessage ?? "", /session store unavailable/);
		assert.equal(runCalls, 0);

		// Ordinary set() + flush() must NOT overwrite the corrupt file.
		const accepted = store.set("s1", { conversationId: "conv-new", lastStepIdx: 0, lastMessageCount: 1 });
		assert.equal(accepted, false);
		await assert.rejects(() => store.flush());
		assert.equal(fs.readFileSync(storePath, "utf8"), corruptRaw, "corrupt sessions.json must remain untouched");

		// Non-object JSON (e.g. array) must also fail closed, while absent file (ENOENT) still succeeds.
		fs.writeFileSync(storePath, "[]\n");
		assert.equal(store.getChecked("s1").ok, false);
		fs.unlinkSync(storePath);
		const absent = store.getChecked("s1");
		assert.equal(absent.ok, true);
		if (absent.ok) assert.equal(absent.session, null);
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("parked turn carries originating expectedStoreConv across reentry so peer rebind B survives A completion", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r10-park-expected-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peerStore = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r10-park" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store.flush();

		let resolveOutcome!: (o: any) => void;
		const outcome = new Promise<any>((r) => (resolveOutcome = r));
		const queue: Array<any> = [];
		let wake: (() => void) | null = null;
		const push = (a: any) => {
			queue.push(a);
			const fn = wake;
			wake = null;
			fn?.();
		};
		const handle: any = {
			id: "turn-A",
			outcome,
			next: async () => {
				if (queue.length > 0) return queue.shift();
				await new Promise<void>((r) => (wake = r));
				return queue.shift() ?? null;
			},
			pushExternal: push,
		};
		let activeHandle: any = null;
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
			},
			async run() {
				activeHandle = handle;
				return handle;
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const turn1Promise = streamSimple(
			model,
			{ messages: [{ role: "user", content: "run tool in A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r10-park", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const parkPromise = roundTrips.onToolCall("call-A1", "bash", { command: "echo hi" }, new AbortController().signal);
		const turn1 = await turn1Promise;
		assert.equal(turn1.stopReason, "toolUse");

		// Peer rebinds key A -> B without clearing.
		peerStore.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 1 });
		await peerStore.flush();
		assert.equal(store.get(key)?.conversationId, "conv-B");

		// Reenter A with tool result; A finishes OK with conv-A.
		const reentryPromise = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "run tool in A", timestamp: 1 },
					{ role: "toolResult", toolCallId: "call-A1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 },
				],
			} as any,
			{ sessionId: "sid-r10-park", cwd } as any,
		).result();
		await parkPromise;
		push({ type: "text", delta: "done in A" });
		push(null);
		resolveOutcome({ status: "OK", response: "done in A", conversationId: "conv-A", finished: true, aborted: false });
		await reentryPromise;
		await store.flush();

		assert.equal(store.get(key)?.conversationId, "conv-B", "peer rebind B must survive parked turn A completing on reentry");
		assert.equal(new SessionStore(storePath).get(key)?.conversationId, "conv-B");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("unbound key (peer unbind or compaction latch) never hijacks or drops current user prompt for stamped strand A", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r10-unbound-strand-"));
	try {
		for (const withCompactionLatch of [false, true]) {
			const storePath = path.join(cwd, `sessions-${withCompactionLatch}.json`);
			const store = new SessionStore(storePath);
			const key = sessionKey({ sessionId: `sid-r10-unbound-${withCompactionLatch}` }, cwd, "stream-json");
			const dispatched: Array<{ conversationId: string | null; prompt: string }> = [];
			let activeHandle: any = {
				id: "turn-a",
				outcome: Promise.resolve({ status: "OK", response: "a", conversationId: "conv-A", finished: true, aborted: false }),
				next: async () => null,
				pushExternal() {},
			};
			const driver: any = {
				get activeHandle() {
					return activeHandle;
				},
				reentry() {
					return null;
				},
				kickIdle() {},
				snapshot() {
					return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
				},
				async run(req: any) {
					dispatched.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
					let emitted = false;
					const conv = req.conversationId ?? "conv-fresh";
					return {
						id: `run-${dispatched.length}`,
						outcome: Promise.resolve({ status: "OK", response: `reply-${conv}`, conversationId: conv, finished: true, aborted: false }),
						next: async () => {
							if (emitted) return null;
							emitted = true;
							return { type: "text", delta: `reply-${conv}` };
						},
						pushExternal() {},
					};
				},
			};
			const roundTrips = new ToolRoundTrips(driver, undefined, {
				escalateAfterMs: 10,
				getFence: () => store.currentFence(),
			});
			const ack = await roundTrips.onToolCall("esc-A", "bash", {}, new AbortController().signal);
			assert.equal("escalated" in ack && ack.escalated, true);
			roundTrips.stampConversation("conv-A", store.currentFence());
			activeHandle = null;
			roundTrips.resolve("esc-A", "STRAND_FROM_A", false);

			// Unbind key on the same store fence (peer delete or compaction latch).
			const handoff = new Set<string>();
			if (withCompactionLatch) handoff.add(key);

			const streamSimple = createStreamSimple({
				entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
				store,
				driver,
				roundTrips,
				replay: new WrapperReplay(),
				pendingCompactionHandoff: handoff,
			});
			const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };
			const res = await streamSimple(
				model,
				{ messages: [{ role: "user", content: "NEW_USER_QUESTION", timestamp: 10 }] } as any,
				{ sessionId: `sid-r10-unbound-${withCompactionLatch}`, cwd } as any,
			).result();
			await store.flush();

			assert.equal(res.stopReason, "stop");
			assert.equal(dispatched.length, 1);
			assert.equal(dispatched[0]!.conversationId, null, `withLatch=${withCompactionLatch}: must start fresh conversation, not A`);
			assert.ok(dispatched[0]!.prompt.includes("NEW_USER_QUESTION"), `withLatch=${withCompactionLatch}: must deliver user prompt`);
			assert.ok(!dispatched[0]!.prompt.includes("STRAND_FROM_A"), `withLatch=${withCompactionLatch}: must not attach foreign strand A`);
			assert.equal(store.get(key)?.conversationId, "conv-fresh");
			assert.ok(roundTrips.claimUndelivered("esc-A"), `withLatch=${withCompactionLatch}: strand A must stay unclaimed`);
		}
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("live continuation after clear and rebind A->B never delivers steered user text or image to old conversation A", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r10-steer-foreign-"));
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r10-steer" }, cwd, "acp");
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store.flush();

		let resolveA!: (o: any) => void;
		const outcomeA = new Promise<any>((r) => (resolveA = r));
		const queueA: Array<any> = [];
		let wakeA: (() => void) | null = null;
		const pushA = (a: any) => {
			queueA.push(a);
			const fn = wakeA;
			wakeA = null;
			fn?.();
		};
		const handleA: any = {
			id: "turn-A",
			outcome: outcomeA,
			next: async () => {
				if (queueA.length > 0) return queueA.shift();
				await new Promise<void>((r) => (wakeA = r));
				return queueA.shift() ?? null;
			},
			pushExternal: pushA,
		};
		let activeHandle: any = null;
		const dispatched: Array<{ conversationId: string | null; prompt: string; images?: any[] }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatched.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "", images: req.images });
				if (dispatched.length === 1) {
					activeHandle = handleA;
					req.onSessionBound?.({ sessionId: "conv-A", reused: true, fresh: false });
					return handleA;
				}
				return {
					id: `turn-${dispatched.length}`,
					outcome: Promise.resolve({ status: "OK", response: "ok", conversationId: req.conversationId ?? "conv-B", finished: true, aborted: false }),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			acpDriver: driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "acp",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1Promise = streamSimple(
			model,
			{ messages: [{ role: "user", content: "initial A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r10-steer", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const parkA = roundTrips.onToolCall("call-A-steer", "bash", {}, new AbortController().signal);
		const t1 = await t1Promise;
		assert.equal(t1.stopReason, "toolUse");

		// Clear store and rebind to B while A is parked.
		await store.clearNow();
		store.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 0 });
		await store.flush();

		const steerImg = { data: Buffer.from("img-for-B").toString("base64"), mimeType: "image/png" };
		const contPromise = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "initial A", timestamp: 1 },
					{ role: "toolResult", toolCallId: "call-A-steer", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 },
					{
						role: "user",
						content: [
							{ type: "text", text: "STEER_SECRET_FOR_B" },
							{ type: "image", data: steerImg.data, mimeType: steerImg.mimeType },
						],
						timestamp: 3,
					},
				],
			} as any,
			{ sessionId: "sid-r10-steer", cwd } as any,
		).result();
		await parkA;
		pushA({ type: "text", delta: "done A" });
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		await contPromise;
		await store.flush();

		// Must NOT dispatch STEER_SECRET_FOR_B / steerImg to old conversation A;
		// instead route the undelivered steer to the current destination conv-B.
		const toA = dispatched.filter((d) => d.conversationId === "conv-A");
		assert.equal(toA.length, 1, "foreign steer must never be dispatched to old conversation A");
		assert.doesNotMatch(toA[0]!.prompt, /STEER_SECRET_FOR_B/);
		assert.equal(dispatched.length, 2, "undelivered steer must route to current destination conv-B");
		assert.equal(dispatched[1]!.conversationId, "conv-B");
		assert.match(dispatched[1]!.prompt, /STEER_SECRET_FOR_B/);
		assert.equal(dispatched[1]!.images?.length, 1);
		assert.equal(dispatched[1]!.images?.[0]?.data, steerImg.data);
		assert.equal(store.get(key)?.conversationId, "conv-B");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("rejected foreign escalation result is excluded from outbound digest and ACP sync history", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r10-esc-hist-"));
	const prevDigest = process.env.AGY_DIGEST;
	const prevHandoff = process.env.AGY_HANDOFF;
	const prevSys = process.env.AGY_SYSTEM_PROMPT;
	process.env.AGY_DIGEST = "1";
	process.env.AGY_SYSTEM_PROMPT = "0";
	try {
		for (const mode of ["digest", "sync"] as const) {
			process.env.AGY_HANDOFF = mode;
			const engine = mode === "sync" ? "acp" : "stream-json";
			const store = new SessionStore(path.join(cwd, `sessions-${mode}.json`));
			const key = sessionKey({ sessionId: `sid-r10-esc-hist-${mode}` }, cwd, engine);
			const dispatched: Array<{ prompt: string; contextText: string }> = [];
			let activeHandle: any = {
				id: "turn-a",
				outcome: new Promise(() => {}),
				next: async () => null,
				pushExternal() {},
			};
			const driver: any = {
				get activeHandle() {
					return activeHandle;
				},
				reentry() {
					return null;
				},
				kickIdle() {},
				snapshot() {
					return { state: "ready", conversationId: "conv-A", stats: {}, lifecycle: [] };
				},
				async run(req: any) {
					dispatched.push({ prompt: req.prompt ?? "", contextText: req.contextBlock?.text ?? "" });
					const conv = req.conversationId ?? "conv-B";
					req.onSessionBound?.({ sessionId: conv, reused: Boolean(req.conversationId), fresh: !req.conversationId });
					let emitted = false;
					return {
						id: `run-${dispatched.length}`,
						outcome: Promise.resolve({
							status: "OK",
							response: "ok-B",
							conversationId: conv,
							finished: true,
							aborted: false,
							promptAttempted: true,
							promptTerminal: true,
						}),
						next: async () => {
							if (emitted) return null;
							emitted = true;
							return { type: "text", delta: "ok-B" };
						},
						pushExternal() {},
					};
				},
			};
			const roundTrips = new ToolRoundTrips(driver, undefined, {
				escalateAfterMs: 10,
				getFence: () => store.currentFence(),
			});
			const ack = await roundTrips.onToolCall("esc-A-hist", "read", {}, new AbortController().signal);
			assert.equal("escalated" in ack && ack.escalated, true);
			roundTrips.stampConversation("conv-A", store.currentFence());
			activeHandle = null;
			roundTrips.resolve("esc-A-hist", "ESCALATED_SECRET_FROM_A", false);

			await store.clearNow();
			store.set(key, { conversationId: "conv-B", lastStepIdx: 0, lastMessageCount: 0 });
			await store.flush();

			const streamSimple = createStreamSimple({
				entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
				store,
				driver,
				acpDriver: mode === "sync" ? driver : undefined,
				roundTrips,
				replay: new WrapperReplay(),
				engine,
			});
			const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };
			const res = await streamSimple(
				model,
				{
					messages: [
						{ role: "user", content: "old prompt", timestamp: 1 },
						{ role: "assistant", content: [{ type: "toolCall", id: "esc-A-hist", name: "read", arguments: {} }], provider: "other", timestamp: 2 },
						{ role: "toolResult", toolCallId: "esc-A-hist", toolName: "read", content: [{ type: "text", text: "ESCALATED_SECRET_FROM_A" }], isError: false, timestamp: 3 },
						{ role: "user", content: "new prompt for B", timestamp: 4 },
					],
				} as any,
				{ sessionId: `sid-r10-esc-hist-${mode}`, cwd } as any,
			).result();
			assert.equal(res.stopReason, "stop");
			assert.equal(dispatched.length, 1);
			assert.ok(!dispatched[0]!.prompt.includes("ESCALATED_SECRET_FROM_A"), `${mode}: foreign escalation result must not leak in prompt`);
			assert.ok(!dispatched[0]!.contextText.includes("ESCALATED_SECRET_FROM_A"), `${mode}: foreign escalation result must not leak in contextBlock`);
			assert.ok(roundTrips.claimUndelivered("esc-A-hist"), `${mode}: foreign escalation stays claimable`);
		}
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		if (prevHandoff === undefined) delete process.env.AGY_HANDOFF;
		else process.env.AGY_HANDOFF = prevHandoff;
		if (prevSys === undefined) delete process.env.AGY_SYSTEM_PROMPT;
		else process.env.AGY_SYSTEM_PROMPT = prevSys;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("fresh activeHandle wrappers match by outcome identity and post-outcome lateHandle captures confirmed onSessionBound id", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r10-wrapper-late-"));
	try {
		// 1) Fresh wrapper returned on every activeHandle getter read, sharing outcome.
		const sharedOutcome = new Promise<any>(() => {});
		let snapConv: string | null = null;
		const freshWrapperDriver: any = {
			get activeHandle() {
				// Return a brand-new wrapper object on every read (matches production drivers).
				return {
					id: "turn-wrap",
					outcome: sharedOutcome,
					next: async () => null,
					pushExternal() {},
				};
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: snapConv, stats: {}, lifecycle: [] };
			},
		};
		const rtWrap = new ToolRoundTrips(freshWrapperDriver, undefined, { escalateAfterMs: 15 });
		const escPromise = rtWrap.onToolCall("wrap-call-1", "bash", {}, new AbortController().signal);
		// Snapshot updates to confirmed conv-B before escalation timer fires.
		snapConv = "conv-B";
		const ack = await escPromise;
		assert.equal("escalated" in ack && ack.escalated, true);
		assert.equal(rtWrap.poll("wrap-call-1")?.conversationId, "conv-B", "escalation must match fresh activeHandle wrapper by outcome identity");

		// 2) Post-outcome lateHandle captures confirmed onSessionBound id (conv-B) rather than requested conv-A.
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r10-late-bound" }, cwd, "acp");
		store.set(key, { conversationId: "conv-A", lastStepIdx: 0, lastMessageCount: 1 });
		await store.flush();

		let resolveTurn1!: (o: any) => void;
		const outcome1 = new Promise<any>((r) => (resolveTurn1 = r));
		const q1: any[] = [];
		let wake1: (() => void) | null = null;
		const push1 = (a: any) => {
			q1.push(a);
			const fn = wake1;
			wake1 = null;
			fn?.();
		};
		let resolveLate!: (o: any) => void;
		const outcomeLate = new Promise<any>((r) => (resolveLate = r));
		const qLate: any[] = [];
		let wakeLate: (() => void) | null = null;
		const pushLate = (a: any) => {
			qLate.push(a);
			const fn = wakeLate;
			wakeLate = null;
			fn?.();
		};
		const state: { phase: "idle" | "turn1" | "late"; lateStarted: boolean } = { phase: "idle", lateStarted: false };
		const driver: any = {
			get activeHandle() {
				if (state.phase === "turn1") {
					return {
						id: "turn-1",
						outcome: outcome1,
						next: async () => {
							if (q1.length > 0) return q1.shift();
							await new Promise<void>((r) => (wake1 = r));
							return q1.shift() ?? null;
						},
						pushExternal: push1,
					};
				}
				if (state.phase === "late") {
					return {
						id: "turn-late",
						outcome: outcomeLate,
						next: async () => {
							if (qLate.length > 0) return qLate.shift();
							await new Promise<void>((r) => (wakeLate = r));
							return qLate.shift() ?? null;
						},
						pushExternal: pushLate,
					};
				}
				return null;
			},
			reentry() {
				return this.activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: state.phase === "late" ? "conv-B" : "conv-A", stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				if (state.phase === "idle") {
					state.phase = "turn1";
					req.onSessionBound?.({ sessionId: "conv-A", reused: true, fresh: false });
					return this.activeHandle;
				}
				// Late dispatch requests conv-A, ACP load fallback creates conv-B and fires onSessionBound("conv-B").
				assert.equal(req.conversationId, "conv-A");
				state.phase = "late";
				state.lateStarted = true;
				req.onSessionBound?.({ sessionId: "conv-B", reused: false, fresh: true });
				return this.activeHandle;
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 15,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			acpDriver: driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "acp",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "start", timestamp: 1 }] } as any,
			{ sessionId: "sid-r10-late-bound", cwd } as any,
		).result();
		while (state.phase !== "turn1") await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("call-1", "bash", {}, new AbortController().signal);
		await t1P;

		// Reenter with toolResult + user steer on same conversation -> triggers lateHandle dispatch after turn1 finishes.
		const contP = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start", timestamp: 1 },
					{ role: "toolResult", toolCallId: "call-1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 },
					{ role: "user", content: "follow-up steer", timestamp: 3 },
				],
			} as any,
			{ sessionId: "sid-r10-late-bound", cwd } as any,
		).result();
		await park1;
		push1({ type: "text", delta: "turn1 done" });
		push1(null);
		resolveTurn1({ status: "OK", response: "turn1 done", conversationId: "conv-A", finished: true, aborted: false });

		while (!state.lateStarted) await new Promise((r) => setTimeout(r, 5));
		const lateEsc = await roundTrips.onToolCall("late-call-B", "bash", {}, new AbortController().signal);
		assert.equal("escalated" in lateEsc && lateEsc.escalated, true);
		assert.equal(roundTrips.poll("late-call-B")?.conversationId, "conv-B", "lateHandle escalation must capture confirmed conv-B, not requested conv-A");

		pushLate({ type: "text", delta: "late done" });
		pushLate(null);
		resolveLate({ status: "OK", response: "late done", conversationId: "conv-B", finished: true, aborted: false });
		await contP;
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: dead tombstone from ACP load-fallback redelivery delivers to confirmed owner B, not requested A", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r11-tombstone-owner-"));
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r11-tombstone-owner" }, cwd, "acp");
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let turn1Push!: (a: any) => void;
		let resolveTurn1!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null | undefined; prompt: string }> = [];
		let runCount = 0;

		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: runCount === 0 ? "conv-A" : "conv-B", stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				runCount += 1;
				dispatches.push({ conversationId: req.conversationId, prompt: req.prompt });
				if (runCount === 1) {
					// Redelivery requests conv-A; ACP load fallback confirms conv-B.
					assert.equal(req.conversationId, "conv-A");
					req.onSessionBound?.({ sessionId: "conv-B", reused: false, fresh: true });
					const q: any[] = [];
					let wake: (() => void) | null = null;
					turn1Push = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveTurn1 = r));
					activeHandle = {
						id: "turn-fallback",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: turn1Push,
					};
					return activeHandle;
				}
				// Second dispatch: delivers the dead tombstone from conv-B.
				const doneOutcome = Promise.resolve({
					status: "OK",
					response: "delivered to B",
					conversationId: req.conversationId ?? "conv-B",
					finished: true,
					aborted: false,
				});
				let yielded = false;
				return {
					id: `turn-${runCount}`,
					outcome: doneOutcome,
					next: async () => {
						if (yielded) return null;
						yielded = true;
						return { type: "text", delta: "delivered to B" };
					},
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: (name) => (name === "bash" ? 15 : 0),
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			acpDriver: driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "acp",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Seed a stranded escalation for conv-A so pass 1 is a foreign redelivery requesting conv-A.
		const seedHandle: any = { id: "seed-A", outcome: new Promise(() => {}), next: async () => null, pushExternal() {} };
		activeHandle = seedHandle;
		const seedAck = await roundTrips.onToolCall("seed-A", "bash", {}, new AbortController().signal);
		assert.equal("escalated" in seedAck && seedAck.escalated, true);
		roundTrips.stampConversation("conv-A", store.currentFence());
		roundTrips.resolve("seed-A", "seed-res", false);
		activeHandle = null;

		// Pass 1: redelivers seed-A requesting conv-A; ACP load fallback confirms conv-B, parks call-B, then fails park -> tombstone.
		const p1 = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "old", timestamp: 1 },
					{ role: "toolResult", toolCallId: "seed-A", toolName: "bash", content: [{ type: "text", text: "seed-res" }], isError: false, timestamp: 2 },
				],
			} as any,
			{ sessionId: "sid-r11-tombstone-owner", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const parkB = roundTrips.onToolCall("call-B", "read", { path: "b.ts" }, new AbortController().signal).catch(() => "failed");
		await p1;
		roundTrips.failAll("turn died");
		await parkB;
		activeHandle = null;
		resolveTurn1({ status: "ERROR", response: "", conversationId: "conv-B", finished: true, aborted: false });

		// Pass 2: toolResult for call-B arrives while store is bound to conv-B -> must deliver to confirmed owner conv-B, never conv-A.
		const p2 = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "old", timestamp: 1 },
					{ role: "toolResult", toolCallId: "call-B", toolName: "read", content: [{ type: "text", text: "RESULT_FROM_B" }], isError: false, timestamp: 3 },
				],
			} as any,
			{ sessionId: "sid-r11-tombstone-owner", cwd } as any,
		).result();
		assert.equal(p2.stopReason, "stop");
		assert.equal(dispatches.length, 2);
		assert.equal(dispatches[1]!.conversationId, "conv-B", "tombstone must route to confirmed owner conv-B, not requested conv-A");
		assert.match(dispatches[1]!.prompt, /RESULT_FROM_B/);
		assert.equal(store.get(key)?.conversationId, "conv-B");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: queued user prompt arriving alongside pending escalated result after peer unbind dispatches fresh without leaking old result", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r11-unbind-prompt-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r11-unbind-prompt" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		const dispatches: Array<{ conversationId: string | null | undefined; prompt: string; contextText?: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({
					conversationId: req.conversationId,
					prompt: req.prompt,
					contextText: req.contextBlock?.text,
				});
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					const push = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					let resolveOutcome!: (o: any) => void;
					const outcome = new Promise<any>((r) => (resolveOutcome = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: push,
						finish: () => {
							activeHandle = null;
							resolveOutcome({ status: "OK", response: "ended", conversationId: "conv-A", finished: true, aborted: false });
						},
					};
					return activeHandle;
				}
				const doneOutcome = Promise.resolve({
					status: "OK",
					response: "fresh answer",
					conversationId: "conv-fresh",
					finished: true,
					aborted: false,
				});
				let yielded = false;
				return {
					id: "turn-fresh",
					outcome: doneOutcome,
					next: async () => {
						if (yielded) return null;
						yielded = true;
						return { type: "text", delta: "fresh answer" };
					},
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 15,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Turn 1 dispatches to conv-A, escalates call-esc, then turn-A ends (call-esc remains pending in roundTrips).
		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r11-unbind-prompt", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const escAck = await roundTrips.onToolCall("call-esc", "bash", {}, new AbortController().signal);
		assert.equal("escalated" in escAck && escAck.escalated, true);
		await t1P;
		activeHandle.finish();
		await new Promise((r) => setTimeout(r, 10));

		// Peer unbinds conv-A without changing store-wide clear fence.
		const peer = new SessionStore(storePath);
		peer.delete(key);
		await peer.flush();
		assert.equal(store.get(key), null);

		// Pending escalated toolResult AND a queued user prompt arrive together.
		const t2 = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "call-esc", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "call-esc", toolName: "bash", content: [{ type: "text", text: "SECRET_FROM_A" }], isError: false, timestamp: 3 },
					{ role: "user", content: "queued prompt after unbind", timestamp: 4 },
				],
			} as any,
			{ sessionId: "sid-r11-unbind-prompt", cwd } as any,
		).result();
		assert.equal(t2.stopReason, "stop");
		assert.equal(dispatches.length, 2, "queued user prompt must dispatch instead of silently stopping");
		assert.equal(dispatches[1]!.conversationId, null, "must start a fresh conversation after peer unbind");
		assert.match(dispatches[1]!.prompt, /queued prompt after unbind/);
		assert.doesNotMatch(dispatches[1]!.prompt, /SECRET_FROM_A/);
		assert.doesNotMatch(dispatches[1]!.contextText ?? "", /SECRET_FROM_A/);
		await store.flush();
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: result-only redelivery after peer unbind delivers to A without rebinding the empty key", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r11-unbind-rebind-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r11-unbind-rebind" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		const dispatches: Array<{ conversationId: string | null | undefined; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId, prompt: req.prompt });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					const push = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					let resolveOutcome!: (o: any) => void;
					const outcome = new Promise<any>((r) => (resolveOutcome = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: push,
						finish: () => {
							activeHandle = null;
							resolveOutcome({ status: "OK", response: "ended", conversationId: "conv-A", finished: true, aborted: false });
						},
					};
					return activeHandle;
				}
				const conv = req.conversationId ?? "conv-fresh";
				const doneOutcome = Promise.resolve({
					status: "OK",
					response: `ok:${conv}`,
					conversationId: conv,
					finished: true,
					aborted: false,
				});
				let yielded = false;
				return {
					id: `turn-${dispatches.length}`,
					outcome: doneOutcome,
					next: async () => {
						if (yielded) return null;
						yielded = true;
						return { type: "text", delta: `ok:${conv}` };
					},
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 15,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Turn 1 dispatches while key is bound to conv-A, escalates call-A, and ends.
		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r11-unbind-rebind", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const escAck = await roundTrips.onToolCall("call-A", "bash", {}, new AbortController().signal);
		assert.equal("escalated" in escAck && escAck.escalated, true);
		await t1P;
		activeHandle.finish();
		await new Promise((r) => setTimeout(r, 10));

		// Peer unbinds conv-A without bumping clearEpoch.
		const peer = new SessionStore(storePath);
		peer.delete(key);
		await peer.flush();
		assert.equal(store.get(key), null);

		// Result-only continuation delivers result to conv-A, but must NOT rebind conv-A into the empty key.
		const t2 = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "call-A", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "call-A", toolName: "bash", content: [{ type: "text", text: "RESULT_FOR_A" }], isError: false, timestamp: 3 },
				],
			} as any,
			{ sessionId: "sid-r11-unbind-rebind", cwd } as any,
		).result();
		assert.equal(t2.stopReason, "stop");
		assert.equal(dispatches.length, 2);
		assert.equal(dispatches[1]!.conversationId, "conv-A", "result-only pass still delivers to conv-A");
		assert.match(dispatches[1]!.prompt, /RESULT_FOR_A/);
		await store.flush();
		assert.equal(store.get(key), null, "result-only redelivery must not undo peer unbind");
		assert.equal(new SessionStore(storePath).get(key), null, "disk store must remain unbound");

		// Next user prompt starts a fresh conversation rather than resuming the unbound conv-A.
		const t3 = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "call-A", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "call-A", toolName: "bash", content: [{ type: "text", text: "RESULT_FOR_A" }], isError: false, timestamp: 3 },
					{ role: "user", content: "next user prompt", timestamp: 4 },
				],
			} as any,
			{ sessionId: "sid-r11-unbind-rebind", cwd } as any,
		).result();
		assert.equal(t3.stopReason, "stop");
		assert.equal(dispatches.length, 3);
		assert.equal(dispatches[2]!.conversationId, null, "next user prompt must not resume peer-removed conv-A");
		await store.flush();
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: live continuation after peer unbind routes queued steer to a fresh conversation without leaking A's result", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r12-live-unbind-steer-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r12-live-unbind-steer" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null | undefined; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-live-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				const conv = req.conversationId ?? "conv-fresh";
				let yielded = false;
				return {
					id: `turn-${dispatches.length}`,
					outcome: Promise.resolve({
						status: "OK",
						response: `answered:${conv}`,
						conversationId: conv,
						finished: true,
						aborted: false,
					}),
					next: async () => {
						if (yielded) return null;
						yielded = true;
						return { type: "text", delta: `answered:${conv}` };
					},
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 15,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Turn 1 runs bound to conv-A, escalates call-live-A, and stays LIVE.
		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r12-live-unbind-steer", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const escAck = await roundTrips.onToolCall("call-live-A", "bash", {}, new AbortController().signal);
		assert.equal("escalated" in escAck && escAck.escalated, true);
		await t1P;

		// Peer unbinds conv-A while A is still live.
		const peer = new SessionStore(storePath);
		peer.delete(key);
		await peer.flush();
		assert.equal(store.get(key), null);

		// Escalated result + queued user prompt arrive while A is still live.
		const contP = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "call-live-A", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "call-live-A", toolName: "bash", content: [{ type: "text", text: "SECRET_LIVE_A" }], isError: false, timestamp: 3 },
					{ role: "user", content: "QUEUED_WHILE_LIVE", timestamp: 4 },
				],
			} as any,
			{ sessionId: "sid-r12-live-unbind-steer", cwd } as any,
		).result();
		await new Promise((r) => setTimeout(r, 15));
		activeHandle = null;
		pushA({ type: "text", delta: "done A" });
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });

		const cont = await contP;
		assert.equal(cont.stopReason, "stop");
		await store.flush();

		// A may receive its own stranded result, never the queued steer;
		// the queued steer must be dispatched to a fresh conversation without leaking SECRET_LIVE_A.
		const freshDispatches = dispatches.filter((d) => d.conversationId === null);
		assert.equal(freshDispatches.length, 1, "queued steer must dispatch to a fresh conversation after peer unbind");
		assert.match(freshDispatches[0]!.prompt, /QUEUED_WHILE_LIVE/);
		assert.doesNotMatch(freshDispatches[0]!.prompt, /SECRET_LIVE_A/);
		for (const d of dispatches.filter((x) => x.conversationId === "conv-A")) {
			assert.doesNotMatch(d.prompt, /QUEUED_WHILE_LIVE/, "conv-A must never receive the queued steer");
		}
		assert.equal(store.get(key)?.conversationId, "conv-fresh");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: steer preceding second park's toolResult after peer unbind routes independently to fresh conversation", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	for (const c2AlreadyPolled of [false, true]) {
		const cwd = fs.mkdtempSync(path.join(os.tmpdir(), `agy-r12-two-park-${c2AlreadyPolled}-`));
		try {
			const storePath = path.join(cwd, "sessions.json");
			const store = new SessionStore(storePath);
			const sid = `sid-r12-two-park-${c2AlreadyPolled}`;
			const key = sessionKey({ sessionId: sid }, cwd, "stream-json");
			store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
			await store.flush();

			let activeHandle: any = null;
			let finishA!: () => void;
			const dispatches: Array<{ conversationId: string | null | undefined; prompt: string }> = [];
			const driver: any = {
				get activeHandle() {
					return activeHandle;
				},
				reentry() {
					return activeHandle;
				},
				kickIdle() {},
				snapshot() {
					return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
				},
				async run(req: any) {
					dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
					if (dispatches.length === 1) {
						const q: any[] = [];
						let wake: (() => void) | null = null;
						const push = (a: any) => {
							q.push(a);
							const fn = wake;
							wake = null;
							fn?.();
						};
						let resolveOutcome!: (o: any) => void;
						const outcome = new Promise<any>((r) => (resolveOutcome = r));
						finishA = () => {
							activeHandle = null;
							resolveOutcome({ status: "OK", response: "ended A", conversationId: "conv-A", finished: true, aborted: false });
						};
						activeHandle = {
							id: "turn-A",
							outcome,
							next: async () => {
								if (q.length > 0) return q.shift();
								await new Promise<void>((r) => (wake = r));
								return q.shift() ?? null;
							},
							pushExternal: push,
						};
						return activeHandle;
					}
					const conv = req.conversationId ?? "conv-fresh";
					let yielded = false;
					return {
						id: `turn-${dispatches.length}`,
						outcome: Promise.resolve({
							status: "OK",
							response: `ok:${conv}`,
							conversationId: conv,
							finished: true,
							aborted: false,
						}),
						next: async () => {
							if (yielded) return null;
							yielded = true;
							return { type: "text", delta: `ok:${conv}` };
						},
						pushExternal() {},
					};
				},
			};
			const roundTrips = new ToolRoundTrips(driver, undefined, {
				escalateAfterMs: 15,
				getFence: () => store.currentFence(),
			});
			const streamSimple = createStreamSimple({
				entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
				store,
				driver,
				roundTrips,
				replay: new WrapperReplay(),
				engine: "stream-json",
			});
			const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

			// Turn 1 dispatches to conv-A, escalates c1 and c2, then ends.
			const t1P = streamSimple(
				model,
				{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
				{ sessionId: sid, cwd } as any,
			).result();
			while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
			const [ack1, ack2] = await Promise.all([
				roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal),
				roundTrips.onToolCall("c2", "bash", {}, new AbortController().signal),
			]);
			assert.equal("escalated" in ack1 && ack1.escalated, true);
			assert.equal("escalated" in ack2 && ack2.escalated, true);
			await t1P;
			finishA();
			await new Promise((r) => setTimeout(r, 10));

			// c1 already resolved and delivered earlier; c2 is still pending.
			roundTrips.resolve("c1", "SECRET_C1", false);
			roundTrips.markDelivered("c1");
			if (c2AlreadyPolled) {
				// Simulate c2 already polled/delivered by claiming it once resolved on a prior poll path,
				// OR keeping c2 pending until streamSimple resolves it and testing the already-delivered case.
				// Here resolve + markDelivered happens via a second non-stranded escalated call:
				// actually keep c2 pending, and mark delivered right after resolve by wrapping roundTrips.resolve.
				const origResolve = roundTrips.resolve.bind(roundTrips);
				roundTrips.resolve = (id: string, text: string, isError: boolean, imgs?: any) => {
					const ok = origResolve(id, text, isError, imgs);
					if (id === "c2") roundTrips.markDelivered("c2");
					return ok;
				};
			}

			// Peer unbinds conv-A without changing store-wide clearEpoch.
			const peer = new SessionStore(storePath);
			peer.delete(key);
			await peer.flush();
			assert.equal(store.get(key), null);

			// Transcript ends in c2's toolResult, AFTER the user's queued steer.
			const t2 = await streamSimple(
				model,
				{
					messages: [
						{ role: "user", content: "start A", timestamp: 1 },
						{
							role: "assistant",
							content: [
								{ type: "toolCall", id: "c1", name: "bash", arguments: {} },
								{ type: "toolCall", id: "c2", name: "bash", arguments: {} },
							],
							timestamp: 2,
						},
						{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "SECRET_C1" }], isError: false, timestamp: 3 },
						{ role: "user", content: "STEER_BETWEEN_PARKS", timestamp: 4 },
						{ role: "toolResult", toolCallId: "c2", toolName: "bash", content: [{ type: "text", text: "SECRET_C2" }], isError: false, timestamp: 5 },
					],
				} as any,
				{ sessionId: sid, cwd } as any,
			).result();
			assert.equal(t2.stopReason, "stop");
			await store.flush();

			const freshDispatches = dispatches.filter((d) => d.conversationId === null);
			assert.equal(freshDispatches.length, 1, `steer must dispatch to fresh conversation (c2AlreadyPolled=${c2AlreadyPolled})`);
			assert.match(freshDispatches[0]!.prompt, /STEER_BETWEEN_PARKS/);
			assert.doesNotMatch(freshDispatches[0]!.prompt, /SECRET_C1/);
			assert.doesNotMatch(freshDispatches[0]!.prompt, /SECRET_C2/);

			const toA = dispatches.filter((d) => d.conversationId === "conv-A");
			for (const d of toA) {
				assert.doesNotMatch(d.prompt, /STEER_BETWEEN_PARKS/, "conv-A must never receive the steer");
			}
			if (!c2AlreadyPolled) {
				assert.equal(toA.length, 2, "conv-A should receive initial prompt + c2 redelivery");
				assert.match(toA[1]!.prompt, /SECRET_C2/);
			}
			assert.equal(store.get(key)?.conversationId, "conv-fresh");
		} finally {
			fs.rmSync(cwd, { recursive: true, force: true });
		}
	}
});

test("provider: fast non-escalated parks on A exclude earlier results and still route detached steer on non-aborted ERROR from A", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const prevDigest = process.env.AGY_DIGEST;
	const prevSys = process.env.AGY_SYSTEM_PROMPT;
	process.env.AGY_DIGEST = "1";
	process.env.AGY_SYSTEM_PROMPT = "0";
	try {
		for (const aEnd of ["OK", "ERROR", "ABORTED"] as const) {
			const cwd = fs.mkdtempSync(path.join(os.tmpdir(), `agy-r13-fast-parks-${aEnd}-`));
			try {
				const storePath = path.join(cwd, "sessions.json");
				const store = new SessionStore(storePath);
				const sid = `sid-r13-fast-parks-${aEnd}`;
				const key = sessionKey({ sessionId: sid }, cwd, "stream-json");
				store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
				await store.flush();

				let activeHandle: any = null;
				let pushA!: (a: any) => void;
				let resolveA!: (o: any) => void;
				const dispatches: Array<{ conversationId: string | null | undefined; prompt: string }> = [];
				const driver: any = {
					get activeHandle() {
						return activeHandle;
					},
					reentry() {
						return activeHandle;
					},
					kickIdle() {},
					snapshot() {
						return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
					},
					async run(req: any) {
						dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt ?? "" });
						if (dispatches.length === 1) {
							const q: any[] = [];
							let wake: (() => void) | null = null;
							pushA = (a: any) => {
								q.push(a);
								const fn = wake;
								wake = null;
								fn?.();
							};
							const outcome = new Promise<any>((r) => (resolveA = r));
							activeHandle = {
								id: "turn-fast-A",
								outcome,
								next: async () => {
									if (q.length > 0) return q.shift();
									await new Promise<void>((r) => (wake = r));
									return q.shift() ?? null;
								},
								pushExternal: pushA,
							};
							return activeHandle;
						}
						const conv = req.conversationId ?? "conv-fresh";
						let yielded = false;
						return {
							id: `turn-${dispatches.length}`,
							outcome: Promise.resolve({
								status: "OK",
								response: `ok:${conv}`,
								conversationId: conv,
								finished: true,
								aborted: false,
							}),
							next: async () => {
								if (yielded) return null;
								yielded = true;
								return { type: "text", delta: `ok:${conv}` };
							},
							pushExternal() {},
						};
					},
				};
				const roundTrips = new ToolRoundTrips(driver, undefined, {
					escalateAfterMs: 0,
					getFence: () => store.currentFence(),
				});
				const streamSimple = createStreamSimple({
					entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
					store,
					driver,
					roundTrips,
					replay: new WrapperReplay(),
					engine: "stream-json",
				});
				const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

				// Turn 1 runs on conv-A and hits fast park 1 (non-escalated).
				const t1P = streamSimple(
					model,
					{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
					{ sessionId: sid, cwd } as any,
				).result();
				while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
				const park1 = roundTrips.onToolCall("fast-c1", "read", { path: "a.ts" }, new AbortController().signal);
				await t1P;

				// Fast park 1 resolves normally, A stays live and hits fast park 2.
				const t2P = streamSimple(
					model,
					{
						messages: [
							{ role: "user", content: "start A", timestamp: 1 },
							{ role: "assistant", content: [{ type: "toolCall", id: "fast-c1", name: "read", arguments: {} }], timestamp: 2 },
							{ role: "toolResult", toolCallId: "fast-c1", toolName: "read", content: [{ type: "text", text: "FAST_MARKER_1" }], isError: false, timestamp: 3 },
						],
					} as any,
					{ sessionId: sid, cwd } as any,
				).result();
				await park1;
				const park2 = roundTrips.onToolCall("fast-c2", "read", { path: "b.ts" }, new AbortController().signal);
				await t2P;

				// Peer unbinds conv-A before fast park 2 finishes.
				const peer = new SessionStore(storePath);
				peer.delete(key);
				await peer.flush();
				assert.equal(store.get(key), null);

				// Steer precedes fast park 2's toolResult; A ends with OK, ERROR, or ABORTED.
				const t3P = streamSimple(
					model,
					{
						messages: [
							{ role: "user", content: "start A", timestamp: 1 },
							{ role: "assistant", content: [{ type: "toolCall", id: "fast-c1", name: "read", arguments: {} }], timestamp: 2 },
							{ role: "toolResult", toolCallId: "fast-c1", toolName: "read", content: [{ type: "text", text: "FAST_MARKER_1" }], isError: false, timestamp: 3 },
							{ role: "user", content: "STEER_AFTER_FAST_1", timestamp: 4 },
							{ role: "assistant", content: [{ type: "toolCall", id: "fast-c2", name: "read", arguments: {} }], timestamp: 5 },
							{ role: "toolResult", toolCallId: "fast-c2", toolName: "read", content: [{ type: "text", text: "FAST_MARKER_2" }], isError: false, timestamp: 6 },
						],
					} as any,
					{ sessionId: sid, cwd } as any,
				).result();
				await park2;
				activeHandle = null;
				pushA(null);
				resolveA({
					status: aEnd === "OK" ? "OK" : "ERROR",
					response: "",
					conversationId: "conv-A",
					finished: true,
					aborted: aEnd === "ABORTED",
					error: aEnd === "ERROR" ? "old conversation A failed" : undefined,
				});
				const t3 = await t3P;
				await store.flush();

				const freshDispatches = dispatches.filter((d) => d.conversationId === null);
				if (aEnd === "ABORTED") {
					assert.equal(freshDispatches.length, 0, "user abort must stop detached steer delivery");
					assert.equal(t3.stopReason, "aborted");
					assert.equal(store.get(key), null);
				} else {
					assert.equal(freshDispatches.length, 1, `fresh destination must receive steer on aEnd=${aEnd}`);
					assert.match(freshDispatches[0]!.prompt, /STEER_AFTER_FAST_1/);
					assert.doesNotMatch(freshDispatches[0]!.prompt, /FAST_MARKER_1/, "earlier non-escalated result from A must not leak");
					assert.doesNotMatch(freshDispatches[0]!.prompt, /FAST_MARKER_2/);
					assert.equal(t3.stopReason, "stop");
					assert.equal(store.get(key)?.conversationId, "conv-fresh");
				}
			} finally {
				fs.rmSync(cwd, { recursive: true, force: true });
			}
		}
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		if (prevSys === undefined) delete process.env.AGY_SYSTEM_PROMPT;
		else process.env.AGY_SYSTEM_PROMPT = prevSys;
	}
});

test("provider: detached steer dispatch rejects stream-json silent-drop without persisting binding", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "agy-r13-detached-silent-drop-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r13-silent-drop" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		let runCalls = 0;
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				runCalls += 1;
				if (runCalls === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				assert.equal(req.conversationId, null);
				// Simulate stream-json silent over-cap drop: OK with modelOutputSeen === false.
				return {
					id: "turn-silent-drop",
					outcome: Promise.resolve({
						status: "OK",
						response: "",
						conversationId: "conv-NEW-DROPPED",
						modelOutputSeen: false,
						finished: true,
						aborted: false,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "start A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r13-silent-drop", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		const peer = new SessionStore(storePath);
		peer.delete(key);
		await peer.flush();

		const contP = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "start A", timestamp: 1 },
					{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 },
					{ role: "user", content: "QUEUED_STEER", timestamp: 3 },
				],
			} as any,
			{ sessionId: "sid-r13-silent-drop", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		pushA({ type: "text", delta: "done A" });
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });

		const cont = await contP;
		await store.flush();
		assert.equal(runCalls, 2);
		assert.equal(cont.stopReason, "error", "silent-dropped detached steer must error, not settle stop");
		assert.equal(store.get(key), null, "silent-dropped detached steer must not persist conv-NEW-DROPPED");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: detached ACP steer to rebound B supplies fresh-session fallback with system prompt and filtered digest", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const { normalizeContext } = await import("@earendil-works/pi-ai");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r13-acp-fallback-"));
	const prevDigest = process.env.AGY_DIGEST;
	const prevSys = process.env.AGY_SYSTEM_PROMPT;
	process.env.AGY_DIGEST = "on";
	process.env.AGY_SYSTEM_PROMPT = "on";
	try {
		const store = new SessionStore(path.join(cwd, "sessions.json"));
		const key = sessionKey({ sessionId: "sid-r13-acp-fallback" }, cwd, "acp");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const reqs: any[] = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : "conv-B", stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				reqs.push(req);
				if (reqs.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					req.onSessionBound?.({ sessionId: "conv-A", reused: true, fresh: false });
					return activeHandle;
				}
				return {
					id: "turn-B",
					outcome: Promise.resolve({ status: "OK", response: "ok B", conversationId: "conv-B", finished: true, aborted: false }),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			acpDriver: driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "acp",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			normalizeContext({
				systemPrompt: "SYS_RULES_MARKER",
				messages: [{ role: "user", content: "PRIOR_USER_CTX", timestamp: 1 }],
			}),
			{ sessionId: "sid-r13-acp-fallback", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		await store.clearNow();
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await store.flush();

		const contP = streamSimple(
			model,
			normalizeContext({
				systemPrompt: "SYS_RULES_MARKER",
				messages: [
					{ role: "user", content: "PRIOR_USER_CTX", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "FOREIGN_TOOL_RESULT_A" }], isError: false, timestamp: 3 },
					{ role: "user", content: "STEER_TO_B", timestamp: 4 },
				],
			} as any),
			{ sessionId: "sid-r13-acp-fallback", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		pushA({ type: "text", delta: "done A" });
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		await contP;

		assert.equal(reqs.length, 2);
		const steerReq = reqs[1]!;
		assert.equal(steerReq.conversationId, "conv-B");
		assert.ok(steerReq.fallback, "detached ACP request to rebound B must carry fresh-session fallback");
		assert.match(steerReq.fallback.prompt, /SYS_RULES_MARKER/);
		assert.match(steerReq.fallback.prompt, /STEER_TO_B/);
		assert.match(steerReq.fallback.contextBlock?.text ?? "", /PRIOR_USER_CTX/);
		assert.doesNotMatch(steerReq.fallback.contextBlock?.text ?? "", /FOREIGN_TOOL_RESULT_A/);
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		if (prevSys === undefined) delete process.env.AGY_SYSTEM_PROMPT;
		else process.env.AGY_SYSTEM_PROMPT = prevSys;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: resolvedOrigins retains provenance past 64 fast parks so earliest foreign result stays excluded", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r14-65-parks-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r14-65-parks" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				return {
					id: "turn-fresh",
					outcome: Promise.resolve({ status: "OK", response: "fresh ok", conversationId: "conv-fresh", finished: true, aborted: false }),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const messages: any[] = [{ role: "user", content: "START_WORK", timestamp: 1 }];
		const t1P = streamSimple(model, { messages: [...messages] } as any, { sessionId: "sid-r14-65-parks", cwd } as any).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));

		// Run 66 fast parks on conv-A (> 64 MAX_PARK_TOMBSTONES).
		const totalParks = 66;
		let parkP = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;
		for (let i = 1; i <= totalParks; i++) {
			const callId = `c${i}`;
			messages.push(
				{ role: "assistant", content: [{ type: "toolCall", id: callId, name: "bash", arguments: {} }], timestamp: i * 10 },
				{ role: "toolResult", toolCallId: callId, toolName: "bash", content: [{ type: "text", text: `FAST_RESULT_${i}` }], isError: false, timestamp: i * 10 + 1 },
			);
			if (i < totalParks) {
				const contP = streamSimple(model, { messages: [...messages] } as any, { sessionId: "sid-r14-65-parks", cwd } as any).result();
				await parkP;
				parkP = roundTrips.onToolCall(`c${i + 1}`, "bash", {}, new AbortController().signal);
				await contP;
			}
		}

		// Peer unbinds A before the 66th result + steer arrive.
		peer.delete(key);
		await peer.flush();
		messages.splice(messages.length - 2, 0, { role: "user", content: "STEER_AFTER_66_PARKS", timestamp: 9999 });

		const finalP = streamSimple(model, { messages: [...messages] } as any, { sessionId: "sid-r14-65-parks", cwd } as any).result();
		await parkP;
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		await finalP;

		const fresh = dispatches.find((d) => d.conversationId === null);
		assert.ok(fresh, "steer must dispatch to fresh conversation");
		assert.match(fresh!.prompt, /STEER_AFTER_66_PARKS/);
		assert.doesNotMatch(fresh!.prompt, /FAST_RESULT_1\b/, "first fast park result must stay excluded after >64 parks");
		assert.doesNotMatch(fresh!.prompt, /FAST_RESULT_66\b/, "last fast park result must stay excluded");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: failed detached steer preceding final toolResult remains retryable on the same transcript", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r14-retry-detached-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r14-retry-detached" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const reqs: Array<{ conversationId: string | null; prompt: string; images?: any[] }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				reqs.push({ conversationId: req.conversationId ?? null, prompt: req.prompt, images: req.images });
				if (reqs.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				if (reqs.length === 2) {
					// Detached steer hits stream-json silent drop.
					return {
						id: "turn-drop",
						outcome: Promise.resolve({
							status: "OK",
							response: "",
							conversationId: "conv-DROP",
							finished: true,
							aborted: false,
							modelOutputSeen: false,
						}),
						next: async () => null,
						pushExternal() {},
					};
				}
				return {
					id: "turn-retry",
					outcome: Promise.resolve({
						status: "OK",
						response: "retry answered",
						conversationId: "conv-RETRY",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r14-retry-detached", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		// Peer unbinds A; steer (with image) precedes c1's toolResult so the transcript ends in toolResult.
		peer.delete(key);
		await peer.flush();
		const img = { type: "image", data: Buffer.from("pngdata").toString("base64"), mimeType: "image/png" };
		const transcript: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "user", content: [{ type: "text", text: "STEER_BEFORE_RESULT" }, img], timestamp: 2 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 3 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "FOREIGN_A_SECRET" }], isError: false, timestamp: 4 },
		];

		const firstAttemptP = streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r14-retry-detached", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		const firstAttempt = await firstAttemptP;
		assert.equal(firstAttempt.stopReason, "error", "silent-drop detached turn must error");
		assert.equal(store.get(key), null, "dropped binding must not be persisted");

		// Retry the exact same transcript now that c1 is resolved and pendingIds is empty.
		const retryMsg = await streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r14-retry-detached", cwd } as any,
		).result();
		assert.equal(retryMsg.stopReason, "stop", "retry of failed detached steer must succeed instead of No user message");
		assert.equal(reqs.length, 3, "retry must dispatch a fresh turn");
		assert.equal(reqs[2]!.conversationId, null);
		assert.match(reqs[2]!.prompt, /STEER_BEFORE_RESULT/);
		assert.doesNotMatch(reqs[2]!.prompt, /FOREIGN_A_SECRET/);
		assert.equal(reqs[2]!.images?.length, 1, "retry must preserve steer images");
		assert.equal(store.get(key)?.conversationId, "conv-RETRY");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: detached steer emits outcome-only response even after old conversation A streamed text", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r14-outcome-text-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r14-outcome-text" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		let runs = 0;
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run() {
				runs++;
				if (runs === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				// Fresh B returns a deadline-recovered answer in outcome.response with no text deltas.
				return {
					id: "turn-B",
					outcome: Promise.resolve({
						status: "OK",
						response: "RECOVERED_ANSWER_FROM_B",
						conversationId: "conv-B",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r14-outcome-text", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		peer.delete(key);
		await peer.flush();

		const contP = streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "START_A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "RES_A" }], isError: false, timestamp: 3 },
					{ role: "user", content: "STEER_TO_FRESH", timestamp: 4 },
				],
			} as any,
			{ sessionId: "sid-r14-outcome-text", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		// Old conversation A streams a quota notice (opening blocks.textIdx) before settling.
		pushA({ type: "text", delta: "Model quota exhausted. Resets in 2h." });
		pushA(null);
		resolveA({
			status: "OK",
			response: "Model quota exhausted. Resets in 2h.",
			conversationId: "conv-A",
			finished: true,
			aborted: false,
		});
		const finalMsg = await contP;
		assert.equal(finalMsg.stopReason, "stop");
		const fullText = finalMsg.content
			.filter((b: any) => b.type === "text")
			.map((b: any) => b.text)
			.join("");
		assert.match(fullText, /RECOVERED_ANSWER_FROM_B/, "detached dispatch outcome.response must be emitted even when A already opened blocks.textIdx");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: consumed or evicted failed-park tombstones still exclude A's tool results after peer rebind A->B", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r15-tombstone-origin-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r15-tombstone-origin" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				return {
					id: `turn-${dispatches.length}`,
					outcome: Promise.resolve({
						status: "OK",
						response: "ok",
						conversationId: req.conversationId ?? "conv-B",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Turn 1 on A parks a non-escalated tool call c1; A's turn fails, creating a tombstone.
		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r15-tombstone-origin", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;
		roundTrips.failAll("turn died");
		await park1.catch(() => {});
		activeHandle = null;
		pushA(null);
		resolveA({ status: "ERROR", error: "died", conversationId: "conv-A", finished: true, aborted: false });

		// Turn 2 consumes the tombstone and redelivers c1's result to conv-A.
		const afterRedeliverMsgs: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 2 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "SECRET_CONSUMED_TOMBSTONE_A" }], isError: false, timestamp: 3 },
		];
		const t2 = await streamSimple(
			model,
			{ messages: [...afterRedeliverMsgs] } as any,
			{ sessionId: "sid-r15-tombstone-origin", cwd } as any,
		).result();
		assert.equal(t2.stopReason, "stop");
		assert.equal(roundTrips.peekDeadEntry("c1"), undefined, "tombstone must have been consumed");

		// Peer now rebinds key A -> conv-B with watermark 0; Turn 3 asks B a fresh question.
		peer.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await peer.flush();
		const t3 = await streamSimple(
			model,
			{
				messages: [
					...afterRedeliverMsgs,
					{ role: "assistant", content: [{ type: "text", text: "A reply" }], stopReason: "stop", timestamp: 4 },
					{ role: "user", content: "NEW_QUESTION_FOR_B", timestamp: 5 },
				],
			} as any,
			{ sessionId: "sid-r15-tombstone-origin", cwd } as any,
		).result();
		assert.equal(t3.stopReason, "stop");
		const toB = dispatches.find((d) => d.conversationId === "conv-B");
		assert.ok(toB, "must dispatch to rebound conv-B");
		assert.match(toB!.prompt, /NEW_QUESTION_FOR_B/);
		assert.doesNotMatch(toB!.prompt, /SECRET_CONSUMED_TOMBSTONE_A/, "consumed tombstone origin must still exclude A's tool result from B");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: unreadable store during detached steer errors retryably and preserves steer for retry after repair", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r15-corrupt-store-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r15-corrupt-store" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const reqs: Array<{ conversationId: string | null; prompt: string; images?: any[] }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				reqs.push({ conversationId: req.conversationId ?? null, prompt: req.prompt, images: req.images });
				if (reqs.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				return {
					id: "turn-repaired",
					outcome: Promise.resolve({
						status: "OK",
						response: "repaired ok",
						conversationId: "conv-REPAIRED",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r15-corrupt-store", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		const img = { type: "image", data: Buffer.from("png").toString("base64"), mimeType: "image/png" };
		const transcript: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "user", content: [{ type: "text", text: "STEER_NEEDS_REPAIR" }, img], timestamp: 2 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 3 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "RESULT_A" }], isError: false, timestamp: 4 },
		];

		// Reentry resolves c1, then sessions.json becomes unreadable before A finishes.
		const firstP = streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r15-corrupt-store", cwd } as any,
		).result();
		await park1;
		fs.writeFileSync(storePath, "{broken-json", "utf8");
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		const first = await firstP;
		assert.equal(first.stopReason, "error", "corrupt store deferring detached steer must surface as retryable error");
		assert.equal(reqs.length, 1, "must not dispatch while store is unreadable");

		// Repair sessions.json (empty store) and retry the exact same transcript.
		fs.writeFileSync(storePath, "{}", "utf8");
		const retry = await streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r15-corrupt-store", cwd } as any,
		).result();
		assert.equal(retry.stopReason, "stop", "retry after store repair must deliver preserved steer");
		assert.equal(reqs.length, 2);
		assert.match(reqs[1]!.prompt, /STEER_NEEDS_REPAIR/);
		assert.equal(reqs[1]!.images?.length, 1);
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: pendingDetachedSteers discards saved steer after a fallback provider answers the turn", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r15-fallback-clears-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "off";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r15-fallback-clears" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const reqs: Array<{ conversationId: string | null; prompt: string; images?: any[] }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				reqs.push({ conversationId: req.conversationId ?? null, prompt: req.prompt, images: req.images });
				if (reqs.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				if (reqs.length === 2) {
					// Detached steer hits quota failure.
					return {
						id: "turn-quota",
						outcome: Promise.resolve({
							status: "OK",
							response: "Model quota exhausted. Resets in 2h.",
							conversationId: "conv-Q",
							finished: true,
							aborted: false,
							modelOutputSeen: true,
						}),
						next: async () => null,
						pushExternal() {},
					};
				}
				return {
					id: "turn-next",
					outcome: Promise.resolve({
						status: "OK",
						response: "fresh next ok",
						conversationId: "conv-NEXT",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r15-fallback-clears", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		peer.delete(key);
		await peer.flush();
		const img = { type: "image", data: Buffer.from("old-img").toString("base64"), mimeType: "image/png" };
		const failedTranscript: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "user", content: [{ type: "text", text: "OLD_ANSWERED_ACTION" }, img], timestamp: 2 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 3 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "RES_A" }], isError: false, timestamp: 4 },
		];

		const quotaP = streamSimple(
			model,
			{ messages: [...failedTranscript] } as any,
			{ sessionId: "sid-r15-fallback-clears", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		const quotaRes = await quotaP;
		assert.equal(quotaRes.stopReason, "error");

		// A fallback provider answered OLD_ANSWERED_ACTION and handled another turn;
		// now the user switches back to the bridge with ONLY a new prompt.
		const nextRes = await streamSimple(
			model,
			{
				messages: [
					...failedTranscript,
					{ role: "assistant", content: [{ type: "text", text: "Fallback handled OLD_ANSWERED_ACTION." }], stopReason: "stop", timestamp: 5 },
					{ role: "user", content: "EARLIER_FALLBACK_TURN", timestamp: 6 },
					{ role: "assistant", content: [{ type: "text", text: "Fallback handled EARLIER_FALLBACK_TURN." }], stopReason: "stop", timestamp: 7 },
					{ role: "user", content: "BRAND_NEW_BRIDGE_PROMPT", timestamp: 8 },
				],
			} as any,
			{ sessionId: "sid-r15-fallback-clears", cwd } as any,
		).result();
		assert.equal(nextRes.stopReason, "stop");
		assert.equal(reqs.length, 3);
		assert.match(reqs[2]!.prompt, /BRAND_NEW_BRIDGE_PROMPT/);
		assert.doesNotMatch(reqs[2]!.prompt, /OLD_ANSWERED_ACTION/, "already-answered steer must not be re-submitted as an active prompt");
		assert.doesNotMatch(reqs[2]!.prompt, /EARLIER_FALLBACK_TURN/);
		assert.equal(reqs[2]!.images, undefined, "old steer image must not be re-attached");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: consumed tombstone still blocks foreign tool-result-tail resume after rebind A->B", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r16-consumed-tail-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r16-consumed-tail" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				return {
					id: `turn-${dispatches.length}`,
					outcome: Promise.resolve({
						status: "OK",
						response: "ok",
						conversationId: req.conversationId ?? "conv-A",
						finished: true,
						aborted: false,
						modelOutputSeen: req.conversationId === "conv-B" ? false : true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r16-consumed-tail", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;
		roundTrips.failAll("turn died");
		await park1.catch(() => {});
		activeHandle = null;
		pushA(null);
		resolveA({ status: "ERROR", error: "died", conversationId: "conv-A", finished: true, aborted: false });

		const tailMsgs: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 2 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "RES_A" }], isError: false, timestamp: 3 },
		];
		// Consume tombstone on A.
		const t2 = await streamSimple(model, { messages: [...tailMsgs] } as any, { sessionId: "sid-r16-consumed-tail", cwd } as any).result();
		assert.equal(t2.stopReason, "stop");
		assert.equal(roundTrips.peekDeadEntry("c1"), undefined);

		// Peer rebinds to B; retrying the identical tool-result tail must NOT resume B or clear B's binding.
		peer.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await peer.flush();
		const beforeCount = dispatches.length;
		const t3 = await streamSimple(model, { messages: [...tailMsgs] } as any, { sessionId: "sid-r16-consumed-tail", cwd } as any).result();
		assert.equal(t3.stopReason, "error", "foreign consumed-tombstone tail must not trigger synthetic resume on B");
		assert.equal(dispatches.length, beforeCount, "must not dispatch to B");
		assert.equal(store.get(key)?.conversationId, "conv-B", "B's binding must remain intact");
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: tracked rt (wrapper/native re-exec) parks capture provenance and stay excluded after rebind A->B", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r16-rt-origin-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const peer = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r16-rt-origin" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				if (dispatches.length === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				return {
					id: "turn-B",
					outcome: Promise.resolve({
						status: "OK",
						response: "ok B",
						conversationId: "conv-B",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r16-rt-origin", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		// Track two rt parks: rt-ok resolves normally, rt-fail fails before its result arrives.
		roundTrips.track("rt-ok", "read");
		roundTrips.track("rt-fail", "bash");
		roundTrips.resolve("rt-ok", "WRAPPER_SECRET_OK", false);
		roundTrips.failAll("turn died");
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		await t1P;

		peer.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await peer.flush();
		const t2 = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "START_A", timestamp: 1 },
					{ role: "assistant", content: [{ type: "toolCall", id: "rt-ok", name: "read", arguments: {} }], timestamp: 2 },
					{ role: "toolResult", toolCallId: "rt-ok", toolName: "read", content: [{ type: "text", text: "WRAPPER_SECRET_OK" }], isError: false, timestamp: 3 },
					{ role: "assistant", content: [{ type: "toolCall", id: "rt-fail", name: "bash", arguments: {} }], timestamp: 4 },
					{ role: "toolResult", toolCallId: "rt-fail", toolName: "bash", content: [{ type: "text", text: "WRAPPER_SECRET_FAIL" }], isError: false, timestamp: 5 },
					{ role: "user", content: "QUESTION_FOR_B", timestamp: 6 },
				],
			} as any,
			{ sessionId: "sid-r16-rt-origin", cwd } as any,
		).result();
		assert.equal(t2.stopReason, "stop");
		const toB = dispatches.find((d) => d.conversationId === "conv-B");
		assert.ok(toB);
		assert.match(toB!.prompt, /QUESTION_FOR_B/);
		assert.doesNotMatch(toB!.prompt, /WRAPPER_SECRET_OK/, "resolved rt park output from A must not leak into B");
		assert.doesNotMatch(toB!.prompt, /WRAPPER_SECRET_FAIL/, "failed rt park output from A must not leak into B");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: fresh extension instance omits historical bridge tool results with unknown ownership across reload/restart", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r16-fresh-registry-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r16-fresh-registry" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await store.flush();

		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return null;
			},
			reentry() {
				return null;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				return {
					id: "turn-B",
					outcome: Promise.resolve({
						status: "OK",
						response: "ok B",
						conversationId: "conv-B",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		// Brand-new ToolRoundTrips with zero in-memory origin state (simulating process restart).
		const freshRoundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips: freshRoundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const res = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "PRIOR_USER", timestamp: 1 },
					{
						role: "assistant",
						provider: "antigravity",
						api: "agy-bridge",
						model: "gemini-flash",
						content: [{ type: "toolCall", id: "old-bridge-call", name: "bash", arguments: {} }],
						stopReason: "toolUse",
						timestamp: 2,
					},
					{ role: "toolResult", toolCallId: "old-bridge-call", toolName: "bash", content: [{ type: "text", text: "UNKNOWN_BRIDGE_SECRET" }], isError: false, timestamp: 3 },
					{
						role: "assistant",
						provider: "anthropic",
						api: "anthropic-messages",
						model: "claude",
						content: [{ type: "toolCall", id: "other-provider-call", name: "read", arguments: {} }],
						stopReason: "toolUse",
						timestamp: 4,
					},
					{ role: "toolResult", toolCallId: "other-provider-call", toolName: "read", content: [{ type: "text", text: "OTHER_PROVIDER_CONTEXT" }], isError: false, timestamp: 5 },
					{ role: "user", content: "NEW_QUESTION_B", timestamp: 6 },
				],
			} as any,
			{ sessionId: "sid-r16-fresh-registry", cwd } as any,
		).result();
		assert.equal(res.stopReason, "stop");
		assert.equal(dispatches.length, 1);
		assert.match(dispatches[0]!.prompt, /NEW_QUESTION_B/);
		assert.match(dispatches[0]!.prompt, /OTHER_PROVIDER_CONTEXT/, "other-provider tool results remain eligible for cross-provider handoff");
		assert.doesNotMatch(dispatches[0]!.prompt, /UNKNOWN_BRIDGE_SECRET/, "bridge tool results with unknown ownership must be omitted");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: attached steer preceding resolved toolResult errors retryably on follow-up run rejection and retries cleanly", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r16-attached-reject-"));
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r16-attached-reject" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-A", lastStepIdx: -1, lastMessageCount: 1 });
		await store.flush();

		let activeHandle: any = null;
		let pushA!: (a: any) => void;
		let resolveA!: (o: any) => void;
		const reqs: Array<{ conversationId: string | null; prompt: string; images?: any[] }> = [];
		let runAttempts = 0;
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-A" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				runAttempts++;
				reqs.push({ conversationId: req.conversationId ?? null, prompt: req.prompt, images: req.images });
				if (runAttempts === 1) {
					const q: any[] = [];
					let wake: (() => void) | null = null;
					pushA = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveA = r));
					activeHandle = {
						id: "turn-A",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushA,
					};
					return activeHandle;
				}
				if (runAttempts === 2) {
					// Follow-up steer dispatch targeting A rejects.
					throw new Error("transient spawn failure");
				}
				return {
					id: "turn-retry",
					outcome: Promise.resolve({
						status: "OK",
						response: "steer answered on retry",
						conversationId: "conv-A",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		const t1P = streamSimple(
			model,
			{ messages: [{ role: "user", content: "START_A", timestamp: 1 }] } as any,
			{ sessionId: "sid-r16-attached-reject", cwd } as any,
		).result();
		while (!activeHandle) await new Promise((r) => setTimeout(r, 5));
		const park1 = roundTrips.onToolCall("c1", "bash", {}, new AbortController().signal);
		await t1P;

		const img = { type: "image", data: Buffer.from("steer-img").toString("base64"), mimeType: "image/png" };
		const transcript: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{ role: "user", content: [{ type: "text", text: "ATTACHED_STEER_BEFORE_RESULT" }, img], timestamp: 2 },
			{ role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], timestamp: 3 },
			{ role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "RES_A" }], isError: false, timestamp: 4 },
		];

		const firstP = streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r16-attached-reject", cwd } as any,
		).result();
		await park1;
		activeHandle = null;
		pushA(null);
		resolveA({ status: "OK", response: "done A", conversationId: "conv-A", finished: true, aborted: false });
		const first = await firstP;
		assert.equal(first.stopReason, "error", "rejected attached steer before resolved toolResult must return retryable error");

		// Retrying the identical transcript must dispatch the preserved steer instead of a synthetic resume.
		const retry = await streamSimple(
			model,
			{ messages: [...transcript] } as any,
			{ sessionId: "sid-r16-attached-reject", cwd } as any,
		).result();
		assert.equal(retry.stopReason, "stop");
		assert.equal(reqs.length, 3);
		assert.equal(reqs[2]!.conversationId, "conv-A");
		assert.match(reqs[2]!.prompt, /ATTACHED_STEER_BEFORE_RESULT/);
		assert.equal(reqs[2]!.images?.length, 1);
	} finally {
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: unknown-owner bridge toolResult tail blocks synthetic resume after restart while preserving compaction handoff", async () => {
	const { createStreamSimple, rotateSessionOnCompaction, sessionKey, ToolRoundTrips, WrapperReplay } = await import(
		"../src/provider.js"
	);
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r17-restart-tail-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r17-restart-tail" }, cwd, "stream-json");
		// Simulate process restart where the session store now binds conv-B while
		// the transcript ends in an unowned historical bridge toolResult from A.
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await store.flush();

		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		const driver: any = {
			get activeHandle() {
				return null;
			},
			reentry() {
				return null;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				return {
					id: `turn-${dispatches.length}`,
					outcome: Promise.resolve({
						status: "OK",
						response: "fresh ok",
						conversationId: req.conversationId ?? "conv-fresh",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const handoff = new Set<string>();
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			pendingCompactionHandoff: handoff,
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// 1. Bound to B, tail is an unverified historical bridge toolResult from A:
		// must NOT authorize a synthetic resume into B.
		const blocked = await streamSimple(
			model,
			{
				messages: [
					{ role: "user", content: "START_A", timestamp: 1 },
					{
						role: "assistant",
						provider: "antigravity",
						api: "agy-bridge",
						content: [{ type: "toolCall", id: "restart-unknown-1", name: "bash", arguments: {} }],
						timestamp: 2,
					},
					{
						role: "toolResult",
						toolCallId: "restart-unknown-1",
						toolName: "bash",
						content: [{ type: "text", text: "SECRET_FROM_A" }],
						isError: false,
						timestamp: 3,
					},
				],
			} as any,
			{ sessionId: "sid-r17-restart-tail", cwd } as any,
		).result();
		assert.equal(blocked.stopReason, "error", "unverified bridge toolResult tail after restart must block synthetic resume");
		assert.equal(dispatches.length, 0, "conv-B must not receive a synthetic continue prompt");
		assert.equal(store.get(key)?.conversationId, "conv-B", "conv-B binding must stay intact");

		// 2. Evidenced same-fence compaction handoff still seeds a fresh conversation
		// with the compaction summary while continuing to omit the unverified toolResult body.
		assert.equal(rotateSessionOnCompaction(store, key, handoff), "conv-B");
		const handedOff = await streamSimple(
			model,
			{
				messages: [
					{
						role: "user",
						content:
							"The conversation history before this point was compacted into the following summary:\n\n<summary>\nKeep SQLite schema v2.\n</summary>",
						timestamp: 10,
					},
					{
						role: "assistant",
						provider: "antigravity",
						api: "agy-bridge",
						content: [{ type: "toolCall", id: "restart-unknown-1", name: "bash", arguments: {} }],
						timestamp: 11,
					},
					{
						role: "toolResult",
						toolCallId: "restart-unknown-1",
						toolName: "bash",
						content: [{ type: "text", text: "SECRET_FROM_A" }],
						isError: false,
						timestamp: 12,
					},
				],
			} as any,
			{ sessionId: "sid-r17-restart-tail", cwd } as any,
		).result();
		assert.equal(handedOff.stopReason, "stop");
		assert.equal(dispatches.length, 1);
		assert.equal(dispatches[0]!.conversationId, null);
		assert.match(dispatches[0]!.prompt, /Keep SQLite schema v2\./);
		assert.doesNotMatch(dispatches[0]!.prompt, /SECRET_FROM_A/);
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});

test("provider: restart-unique nat-/wrap- call IDs prevent B's new native/wrapper calls from colliding with historical A results", async () => {
	const { createStreamSimple, sessionKey, ToolRoundTrips, WrapperReplay } = await import("../src/provider.js");
	const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "sessions-r17-rt-unique-ids-"));
	const prevDigest = process.env.AGY_DIGEST;
	process.env.AGY_DIGEST = "on";
	try {
		const storePath = path.join(cwd, "sessions.json");
		const store = new SessionStore(storePath);
		const key = sessionKey({ sessionId: "sid-r17-rt-unique-ids" }, cwd, "stream-json");
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await store.flush();

		let activeHandle: any = null;
		let pushB!: (a: any) => void;
		let resolveB!: (o: any) => void;
		const dispatches: Array<{ conversationId: string | null; prompt: string }> = [];
		let runCalls = 0;
		const driver: any = {
			get activeHandle() {
				return activeHandle;
			},
			reentry() {
				return activeHandle;
			},
			kickIdle() {},
			snapshot() {
				return { state: "ready", conversationId: activeHandle ? "conv-B" : null, stats: {}, lifecycle: [] };
			},
			async run(req: any) {
				runCalls++;
				dispatches.push({ conversationId: req.conversationId ?? null, prompt: req.prompt });
				if (runCalls === 1) {
					const q: any[] = [
						{ type: "tool_done", name: "view_file", args: { path: "foo.ts" } },
						{ type: "tool_done", name: "custom_mutating_tool", args: {}, output: "b-wrapped" },
					];
					let wake: (() => void) | null = null;
					pushB = (a: any) => {
						q.push(a);
						const fn = wake;
						wake = null;
						fn?.();
					};
					const outcome = new Promise<any>((r) => (resolveB = r));
					activeHandle = {
						id: "turn-B-1",
						outcome,
						next: async () => {
							if (q.length > 0) return q.shift();
							await new Promise<void>((r) => (wake = r));
							return q.shift() ?? null;
						},
						pushExternal: pushB,
					};
					return activeHandle;
				}
				return {
					id: `turn-B-${runCalls}`,
					outcome: Promise.resolve({
						status: "OK",
						response: "replay ok",
						conversationId: "conv-B",
						finished: true,
						aborted: false,
						modelOutputSeen: true,
					}),
					next: async () => null,
					pushExternal() {},
				};
			},
		};
		const roundTrips = new ToolRoundTrips(driver, undefined, {
			escalateAfterMs: 0,
			getFence: () => store.currentFence(),
		});
		const streamSimple = createStreamSimple({
			entries: [{ full: "gemini-3.6-flash", id: "gemini-flash" }],
			store,
			driver,
			roundTrips,
			replay: new WrapperReplay(),
			engine: "stream-json",
		});
		const model: any = { id: "gemini-flash", provider: "antigravity", api: "agy-bridge" };

		// Historical transcript from an earlier process contains A's nat-1 / wrap-1.
		const baseHistory: any[] = [
			{ role: "user", content: "START_A", timestamp: 1 },
			{
				role: "assistant",
				provider: "antigravity",
				api: "agy-bridge",
				content: [{ type: "toolCall", id: "nat-1", name: "read", arguments: { path: "secret.txt" } }],
				timestamp: 2,
			},
			{
				role: "toolResult",
				toolCallId: "nat-1",
				toolName: "read",
				content: [{ type: "text", text: "OLD_A_NAT_SECRET" }],
				isError: false,
				timestamp: 3,
			},
			{
				role: "assistant",
				provider: "antigravity",
				api: "agy-bridge",
				content: [{ type: "toolCall", id: "wrap-1", name: "antigravity", arguments: { tool: "custom", key: "wrap-1" } }],
				timestamp: 4,
			},
			{
				role: "toolResult",
				toolCallId: "wrap-1",
				toolName: "antigravity",
				content: [{ type: "text", text: "OLD_A_WRAP_SECRET" }],
				isError: false,
				timestamp: 5,
			},
		];

		// Turn 1 on B parks a native re-exec call; its ID must be restart-unique (not nat-1).
		const parkNat = await streamSimple(
			model,
			{ messages: [...baseHistory, { role: "user", content: "ASK_B_1", timestamp: 6 }] } as any,
			{ sessionId: "sid-r17-rt-unique-ids", cwd } as any,
		).result();
		assert.equal(parkNat.stopReason, "toolUse");
		const natCall = parkNat.content.find((b: any) => b.type === "toolCall") as any;
		assert.ok(natCall && /^nat-[0-9a-f]{12}-\d+$/.test(natCall.id), `expected restart-unique nat id, got ${natCall?.id}`);
		assert.notEqual(natCall.id, "nat-1");

		// Continuation resolves B's native call and parks B's wrapper call (not wrap-1).
		const withB1: any[] = [
			...baseHistory,
			{ role: "user", content: "ASK_B_1", timestamp: 6 },
			parkNat,
			{
				role: "toolResult",
				toolCallId: natCall.id,
				toolName: "read",
				content: [{ type: "text", text: "NEW_B_NAT_OK" }],
				isError: false,
				timestamp: 7,
			},
		];
		const parkWrap = await streamSimple(
			model,
			{ messages: withB1 } as any,
			{ sessionId: "sid-r17-rt-unique-ids", cwd } as any,
		).result();
		assert.equal(parkWrap.stopReason, "toolUse");
		const wrapCall = parkWrap.content.find((b: any) => b.type === "toolCall") as any;
		assert.ok(wrapCall && /^wrap-[0-9a-f]{12}-\d+$/.test(wrapCall.id), `expected restart-unique wrap id, got ${wrapCall?.id}`);
		assert.notEqual(wrapCall.id, "wrap-1");

		// Finish B's turn by resolving B's wrapper call.
		const withB2: any[] = [
			...withB1,
			parkWrap,
			{
				role: "toolResult",
				toolCallId: wrapCall.id,
				toolName: "antigravity",
				content: [{ type: "text", text: "NEW_B_WRAP_OK" }],
				isError: false,
				timestamp: 8,
			},
		];
		const finishP = streamSimple(
			model,
			{ messages: withB2 } as any,
			{ sessionId: "sid-r17-rt-unique-ids", cwd } as any,
		).result();
		activeHandle = null;
		pushB(null);
		resolveB({ status: "OK", response: "done B", conversationId: "conv-B", finished: true, aborted: false });
		const finished = await finishP;
		assert.equal(finished.stopReason, "stop");

		// Force a full digest replay on B (watermark 0): A's historical nat-1 / wrap-1
		// must remain excluded while B's own new native/wrapper results stay eligible.
		store.set(key, { conversationId: "conv-B", lastStepIdx: -1, lastMessageCount: 0 });
		await store.flush();
		const replayTurn = await streamSimple(
			model,
			{ messages: [...withB2, { role: "user", content: "REPLAY_ON_B", timestamp: 9 }] } as any,
			{ sessionId: "sid-r17-rt-unique-ids", cwd } as any,
		).result();
		assert.equal(replayTurn.stopReason, "stop");
		assert.equal(dispatches.length, 2);
		assert.match(dispatches[1]!.prompt, /REPLAY_ON_B/);
		assert.doesNotMatch(dispatches[1]!.prompt, /OLD_A_NAT_SECRET/, "A's historical nat-1 must stay excluded");
		assert.doesNotMatch(dispatches[1]!.prompt, /OLD_A_WRAP_SECRET/, "A's historical wrap-1 must stay excluded");
		assert.match(dispatches[1]!.prompt, /NEW_B_NAT_OK/, "B's own native re-exec result must remain eligible");
		assert.match(dispatches[1]!.prompt, /NEW_B_WRAP_OK/, "B's own display-wrapper result must remain eligible");
	} finally {
		if (prevDigest === undefined) delete process.env.AGY_DIGEST;
		else process.env.AGY_DIGEST = prevDigest;
		fs.rmSync(cwd, { recursive: true, force: true });
	}
});
