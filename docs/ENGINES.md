# ACP provider and CLI delegation

Provider turns use the official `agy acp` process. Install the official CLI, complete Google sign-in in a terminal with `agy`, then restart pi. Use `/agy auth-manual` for instructions and `/agy doctor` for local diagnostics. No separate ACP binary or login is required.

New installs start on ACP. An explicit `stream-json` selection or an existing config without an engine key (historically CLI) blocks provider submission rather than silently starting another conversation. Remove a legacy `AGY_ENGINE` override from the launch environment, restart pi and run `/agy engine acp`. The next provider turn uses the ACP binding, if any. CLI bindings are neither loaded into ACP nor deleted. No failed work is replayed by migration.

`AskAntigravity` and opt-in web tools remain independent CLI jobs. Stream-json **output** for such jobs is not the retired persistent provider.

## Transport boundaries

ACP sends images as typed blocks and the context digest as a separate resource. Native tools execute in agy; their display events never ask Pi to execute them again. Only proxied Pi calls and approval decisions park the provider. A missing required approval gate refuses the turn.

The provider checks serialized ACP blocks against a 3 MiB budget before
dispatch, including any prepared fresh-session fallback. Oversized image
frames fail without staging files or dropping attachments. Resize images
or shorten the prompt. In sync mode, recent images can still exceed the
budget on the next text-only turn, even after compaction. Use `/fork` and
select the message that added them to branch **before** it, then resend
with smaller images. Alternatively, start a new session. Text-only sync
takeovers retain their bounded digest fallback.

See [turn delivery](designs/turn-delivery.md) for the behavior after an interrupted submission.
