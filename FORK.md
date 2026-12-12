# Maintaining the Pi Antigravity bridge fork

This repository contains the `packages/pi-antigravity-bridge` subtree of
[EstebanForge/pi-extensions](https://github.com/EstebanForge/pi-extensions).
The base is [1.17.2](https://github.com/EstebanForge/pi-extensions/tree/28b0a52605013ad31943ed352ed76c8e06ae61ed/packages/pi-antigravity-bridge).
Compare the Git revision, not just the package version: a selection of fixes
from [1.23.0](https://github.com/EstebanForge/pi-extensions/tree/8a28a4cc849b8d628172d2f8293c545b337ea2a4/packages/pi-antigravity-bridge)
does not make this a full copy of that release.

## Selected upstream changes

- 1.19–1.20.2: steering with stranded results, hyphenated quota notices,
  authentication failures, notices after activity, sync divergence after a
  prefix trim and request-first replay. Keep the fork's stricter handling of
  explanatory prose and the explicit ACP sign-in marker.
- 1.21: system-prompt changes on held conversations, background wake fixes,
  codemode guidance, backend error notices and terminal isolation for CLI
  subprocesses. Session writes also need to preserve prompt-update state
  across concurrent saves, steering and conversation replacement.
- 1.22–1.23: background task monitoring, prompt-cache and codemode fixes,
  and fixes for disabled MCP servers. The fork omits the image store:
  images travel inline or the prompt is refused.

The picker uses a local engine label. Doctor reports sign-in evidence without
printing account details. This fork did not adopt the optional lean agent,
account display, pricing, custom direct-tool lists or prompt append files.

## Local provider contract

Provider turns use only `agy acp`. [Migration](docs/ENGINES.md) is explicit:
do not rewrite saved engine choices or move old conversation bindings.
Independent CLI jobs such as `AskAntigravity` and web tools are not provider
turns. Digest is the default; history sync is opt-in.

[Turn delivery](docs/designs/turn-delivery.md) distinguishes completed,
rejected and uncertain submissions. Do not resubmit an uncertain prompt.
Only an explicit prompt authentication rejection before any activity
signals signed-out to Pi. New input is not permission to replay old work.

## Differences to check before updating

The test names below are relative to `tests/` and omit `.test.ts`. Each row
is a condition for dropping the corresponding local change. Compare behavior,
not function names. The upstream column refers to the 1.23.0 source tree, not later releases.

| Area | Behavior to preserve | Regression coverage | Upstream comparison |
| --- | --- | --- | --- |
| Session directory | Resume in checkout B from a process launched in A. The ACP driver and shadow commands use B. | `session-cwd`, `acp-driver` | Upstream still uses the process directory for gate detection and commands. |
| Approvals | Two sessions in one process cannot replace or remove each other's hooks. Provider and delegation refuse a missing required gate. | `gate-two-sessions`, `ask-gate-dir`, `gate-listener-failure` | Upstream still stages in a shared directory. |
| Session persistence | Concurrent processes retain unrelated writes. Reload and delayed settlements cannot resurrect cleared or rotated bindings. | `sessions`, `runtime` | Upstream merges before renaming but does not serialize the full read/merge/write sequence across processes. |
| Skills | Mirror Pi's actual model-invocable loadout and recheck eligibility at activation, including on held ACP connections. | `skills`, `acp-driver` | Upstream scans the filesystem instead. |
| Proxied tools | `tools/list` and `bridge_tool_info` agree for every bridge mode and active tool set. | `bridge-catalog` | Upstream's `bridgeCatalogSplit` addresses this too. Use its implementation when adopting its catalog; do not carry both. |
| Compaction | Only file operations in the span Pi summarizes enter native file lists. | `compaction-fileops`, `native-fileops` | Upstream folds the whole branch. |
| Interrupted tools | A foreign tool result can start or resume a conversation. Preserve the newest request, avoid duplicate actions and steering, and continue from confirmed delivery on the next turn. | `provider-resume`, `provider-sync`, `provider-late-result`, `provider-compaction-lifecycle` | Upstream handles bound retries and compaction but still rejects a fresh non-compaction tail. |
| Catalog and diagnostics | Refresh without losing the last usable catalog or changing model IDs. Distinguish the active engine, staged gate, native prompts and delivered history. | `model-refresh`, `doctor`, `provider-resume` | Local Pi integration. |
| Command completion | Complete subcommands and valid arguments without dropping earlier words. | `commands` | Local Pi integration. |
| Recovery after tool activity | Retry quota notices after a known native file read, but not after a possible edit. Preserve unsent instructions across pauses without replaying completed work or hiding the first failure behind a later reply. | `provider-effectful-notice` | Fork-specific: track delivery separately from whether the dispatch succeeded. |
| Prompt delivery | Keep an uncertain submission stopped, even when an error resembles a sign-in request. Release outstanding results only on proven non-acceptance. | `acp-driver`, `acp-jsonrpc`, `provider-quota`, `provider-compaction-lifecycle` | Local contract with Pi failover. |
| Summary isolation | Handoff and compaction must not consume or replace an active prompt. Rotate the parent only on successful compaction. | `runtime`, `provider-compaction-lifecycle` | Local contract with Pi summary callers. |
| Frame size | Refuse oversized image frames before submission. No silent image omission or file staging. | `provider-image-delivery`, `provider-sync` | Local outbound budget. |
| Notice classification | Recognize short third-party quota notices, not ordinary answers about quota. Keep an explicit ACP sign-in failure distinct from exhausted capacity. | `quota-notice`, `provider-quota` | Upstream recognizes hyphenated notices but accepts explanatory prose too. |

Pi's account policy is outside this package. Keep the provider ID
`antigravity` and the same Gemini IDs as native Pi. The engine is display
metadata, not a suffix. Do not put account choices or paid retries here.

## Updating the pin

1. Resolve the npm release to its `gitHead` and compare the upstream package
   subtree against the last upstream sources used here. Check the intervening
   changelog and the rows above. Keep upstream release changes separate from
   local fixes. Record what was ported and what was intentionally skipped.
2. Run [the standalone checks](docs/DEVELOPMENT.md) on the primary and
   pinned compatibility versions. Test the consumer install without dev dependencies. Exercise the
   Pi retry lifecycle with a simulated quota error; a successful import alone
   does not establish provider or failover behavior.
3. After review, land the fork locally. Verify the published revision matches
   the reviewed tree before changing the full commit pin in the consumer.
   Review the pin separately. Stage and validate it with the Pi summary
   callers: they must request `disableContinuation` and cancel on an
   uncertain compaction instead of starting a default summary. Apply
   the callers and pin together.
4. Restart **all** Pi processes sharing the session store. A process running
   an older writer can undo the guarantees of a newer writer. If an update
   breaks the provider, restore the previous reviewed pin and matching
   callers, then restart all processes together. Do not clear the session store to roll back a package.

Return to the upstream package when a published release passes the regression
cases above and the consumer's failover tests. Keep standalone test tooling
and user-interface preferences separate from correctness fixes when preparing
contributions. Neither should force a permanent fork.
