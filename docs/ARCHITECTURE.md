# Architecture

How the provider works internally. For build/test/debug workflow see [DEVELOPMENT.md](./DEVELOPMENT.md).

## Engine

The extension constructs only `AcpDriver` and routes all provider turns through
the official `agy acp` server. A legacy CLI selection blocks submission with
[migration instructions](ENGINES.md); the provider never switches transports
on failure. CLI delegation and web tools remain independent.

Shared infrastructure: session binding (`sessions.json`), runtime config, the `AskAntigravity` tool, the MCP tool bridge surface, and the G1 context digest (self-gating, on by default - see below).

## Module map

```
extensions/index.ts   pi extension entry: provider registration, model discovery, /agy command wiring, lifecycle notices
src/commands.ts       /agy command: the subcommand table (names, usage, Tab values) driving help, Pi argument completion, and dispatch, plus the handlers
src/settings-menu.ts  /agy settings menu (TUI)
src/provider.ts       provider streaming, dispatch, session writes and G9 round-trips
src/handoff.ts        pure takeover decision, prompt selection and trusted digest window
src/prompt-digest.ts  user input extraction, system prompts and G1 digest construction
src/turn-delivery.ts  per-session input receipts and dispatch execution evidence
src/acp/prompt-frame.ts  typed ACP blocks and outbound byte budget

src/stream-events.ts  ACP usage mapping and overflow clamping
src/skills.ts         activate_skill bridge: exposes the pi Agent Skills catalog to agy, answered by the bridge directly
src/discovery.ts      DELETED (phase 4 done): conversation-id binding for the AskAntigravity one-shot tool now lives in pi-ask-shared's peer adapter (peers/antigravity), which ask-tool consumes
src/models.ts         agy models -> pi Model projection (full catalog, per-model effort)
src/sessions.ts       atomic JSON store: pi session -> agy conversation + watermark
src/config.ts         persisted runtime config (engine + acp block, bridgeTools, digest, mode, model/thinking defaults)
src/daily-log.ts      daily NDJSON support log (one file per day, 14-day retention, secret redaction, AGY_DEBUG verbose gate); fed by the ACP driver, the bridge, round-trips, /agy, and ask-tool
src/redact.ts         redactText(): pattern-based secret scrubbing for free text, word-boundary anchored, applied where stderr tails and error strings leave their holders
src/ask-tool.ts       the AskAntigravity one-shot delegation tool (model/thinking defaults)
src/mcp-server.ts     MCP tool bridge server: ferries tools/list + tools/call; calls park in the provider round-trip. Also the approval park: POST /approval (ticket early-ack) + GET /approval/<id>, fail-closed on timeout/unwired/close
src/bridge-catalog.ts filters tools/list and tools/call by active tools, bridgeTools mode, session hides and internal exclusions. In "all", the seven Pi defaults are direct; Pi MCP, tool_search and codemode use the proxied pair.
src/mcp-registration.ts legacy MCP hygiene and suppression during CLI delegation
src/approval-gate.ts  shadow tool factory (bash/write/edit): marker calls are ticket-verified approval round-trips, non-marker calls delegate; maps agy native tools onto the shadow surface
src/approval-detect.ts third-party pi permission-extension detection; resolves approvals.gateMode auto (off until a gate extension exists)
src/approval-hook.ts  merge-safe .agents/hooks.json staging (PreToolUse) + generated 0600 early-ack/poll hook script; staged timeout exceeds the park budget (hook timeouts soft-pass)
src/diff-render.ts    inline ACP edit diffs and git-backed fallback
src/engine-picker.ts  CLI discovery and missing-binary guidance
src/driver-types.ts   ACP turn, handle, activity and outcome contracts
src/frame-guard.ts    ACP stdout frame ceiling and known-noise filtering
src/acp/jsonrpc.ts    NDJSON JSON-RPC 2.0 framing with line buffering, a 32 MiB frame ceiling, noise filtering, and typed error results
src/acp/connection.ts ACP server process + protocol (initialize, session/new+load, prompt with image/resource blocks, config options, cancel probing, parked permission answering)
src/acp/events.ts     session/update -> DriverActivity mapping (pure; probe-frame regressions pinned)
src/acp/driver.ts     AcpDriver: serialized turns, park-paused caps, Gate D abort, connection-scoped exit handling, reconnect/agentInfo snapshots
```

No generated protobuf code, no SQLite dependency.

## Provider lifecycle

Pi's compaction and branch-summary hooks claim the operation's abort signal
for the originating session. The shared dispatcher routes all parts and
retries by that signal, even with generated session IDs, and refuses work
after the owner leaves. These calls set `disableContinuation: true`, as
standalone helpers must do explicitly. `cacheRetention: "none"` controls
caching, not conversation ownership. Restart Pi when upgrading a live v3
runtime; the v4 dispatcher cannot share ownership with it.

### Tool round-trip (G9)

The MCP bridge server executes no tools itself. A `tools/call` parks in the provider's round-trip store; the provider ends the current pi assistant message with a `toolUse` stop reason for the real pi tool; pi executes it in its own loop (native cards, permissions, hooks); the `toolResult` completes the parked MCP response on the next stream call. Public APIs only. Slow calls early-ack after ~20s (120s for delegation-shaped tools) with a `STILL RUNNING` poll handle; `bridge_poll_result` long-waits up to 110s per call, and after three still-running answers the poll answer arms a turn-end handoff whose settled result is strand-swept into the next conversation prompt (issue #29).

An already cancelled request never parks. One-shot helpers (including compaction and handoff) cannot resume a Pi tool loop, so the driver marks their handles at creation. The round-trip store rejects Pi tools and denies shadow approvals on those handles before registering any work. Settled handles retain the activity queue and outcome for late results, not the original prompt or image attachments. Only the matching live handle may inject activities.

Native activity is display-only; Pi never re-executes it. The skills bridge exposes one `activate_skill` tool whose enum is the pi Agent Skills catalog; the bridge answers it directly, no round-trip.

### Retry recovery (issue #8)

A missing response to a submitted prompt is not a retry signal. Even on
a quiet connection, ACP retries session configuration only, never the
prompt. After an unconfirmed failure the bridge stops and asks for new
input. Check the actual state of the work before proceeding. The stop is
local to the running Pi session, not a durable record of remote execution.
See [the delivery contract](designs/turn-delivery.md).

The retry flow below applies to eligible failures, not an unresolved
submission in the current session.

When pi retries a failed turn, pi core drops the failed attempt from the projected context (`_omitRecoveryAttempt`), which can leave a `toolResult` or assistant message as the transcript tail: no user prompt, no pending park, nothing late. The fresh pass used to hard-error "No user message to send to agy.", an error pi does not retry (one report stalled ~6h on it). With a bound conversation, the provider instead re-opens it with a synthetic resume prompt ("the previous attempt failed and was discarded... do not repeat completed actions"); the digest is skipped on resume turns unless the window since the trusted watermark holds turns agy did not produce (another provider's assistant turns or user messages agy never answered, e.g. a failover back to antigravity mid-task): then that window ships as a bound digest, trailing messages included, under `BOUND_HANDOFF_RESUME_PROMPT`. Without a bound conversation (for example a mid-turn failover from another provider whose failed attempt pi dropped), the same tails seed a fresh conversation instead: the whole session history ships as a fresh-mode digest, trailing messages included and even with the digest disabled, under a synthetic takeover prompt (`HANDOFF_RESUME_PROMPT`; `COMPACTION_RESUME_PROMPT` when a compaction summary is present). The guard stays for empty transcripts and ephemeral helper calls. The binding is written at the first park, not only on a completed OK pass, so a first-ever turn that parks and then dies still leaves a conversation the retry can resume into. Tombstones stay in-memory: after a process restart a tool result that never reached agy is lost (agy may repeat the call or proceed without it); persisting tombstones cannot help the crash case anyway, since a crash never runs the tombstone write.

### Context digest (G1)

By default the prompt agy receives is only the latest user message: agy keeps its own history. When `config.digest` is on (default; `AGY_DIGEST`, `/agy digest`), the provider prepends a DELTA digest of pi-side context agy was not spawned for - compaction summaries (each one ships once, content-keyed), other-provider turns, pi-tool results - and a conversation freshly opened by a mid-session switch also gets own-provider turns (fresh mode: agy's DB holds nothing yet). The digest is self-gating: an empty delta ships nothing, so pure antigravity sessions keep byte-stable prompts and agy's server-side prompt cache intact. Bridge round-trips deliver tool results through the bridge, not the digest. `/agy digest off` restores the old prompt-only behavior.

### Removed: the legacy-sqlite engine (1.3.2)

The pre-1.3.0 engine (spawn `agy -p`, poll the SQLite conversation DB, decode protobuf step payloads) was removed in 1.3.2. agy 1.1.18 changed the step-row storage to a two-phase write (a metadata-only placeholder row that grows in place), which the polling decoder read once as an empty placeholder and never re-read: turns completed with the full reply in the database and zero text streamed to pi (issue #1, reported by @imatimba). The engine reverse-engineered an undocumented storage format, so every agy storage change risked repeating that silent failure. The stream-json engine shares none of that code path and is unaffected by storage-format changes. `AGY_ENGINE` and the `engine` config key are gone; a stale value in an existing `config.json` is ignored.

## ACP server

`config.engine: "acp"` (or `/agy engine acp`) routes turns through `agy acp`
over JSON-RPC stdio. The server ships in the required agy CLI and shares its
cached credentials. The retired
standalone server is never spawned; its marked managed builds are removed at
startup and old binary overrides are ignored.

Modules: `src/acp/jsonrpc.ts` (framing/correlation), `src/acp/home.ts` (private MCP config with shared CLI state), `src/acp/connection.ts`
(process + protocol methods + parked permission answering),
`src/acp/events.ts` (update mapping, pure), `src/acp/driver.ts`
(`AcpDriver`, the sole `TurnDriver` implementation). When Pi bash is bridged,
`ACP_TOOL_NOTE` steers long commands onto it so they can be polled. A silent
native command past the stall guard is killed agy-side with no result.

Phase-2/3 additions (all ACP-only, verified live):

- **Images**: user attachments and redelivered tool results ride typed ACP image blocks.
- **Digest delivery**: ACP ships the G1 digest as a separate embedded resource (images → resource → text).
- **Tool display (Gate C)**: ACP tool steps render as thinking labels -
  native re-exec and wrapper replay are retired on ACP turns (the server
  already executed the tool). Edits render their server-supplied diff
  (`tool_call content[]` → `formatInlineDiff`, no git subprocesses).
- **Diagnostics**: the ACP snapshot reports reconnects (connections beyond
  the first: Gate D kills + stale-exit replacements) and the handshake
  `agentInfo` name/title; `/agy doctor` surfaces both.

Native agy inherits global MCP servers, so every ACP connection stages a private `--gemini-dir`. The staging directory links the shared CLI app-data and copies global MCP config without any `pi-bridge` or `pi-bridge-<pid>` entry. Foreign MCP servers remain available; another pi session cannot be called through this ACP process. Homes live under `<agentDir>/antigravity-bridge/acp-homes`, outside MCP server teardown. Connection exit removes the staged home; a pid-based startup sweep handles crash leftovers even when bridge tools are disabled.

Engine-specific behavior: session ids are scoped per engine
(`sid:<x>@acp`); model and thinking level ship as separate `model` and
`thought_level` options and are re-applied after every server restart;
`session/load` history replay is swallowed; abort sends the `session/cancel`
notification and falls back to teardown if the prompt does not settle;
agy 1.5.3 returns exact per-turn usage, with estimates retained as a fallback.
The historical standalone-server captures remain in
docs/ACP-PROTOCOL-REFERENCE.md for archaeology only.
