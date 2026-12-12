# Turn delivery contract

Red baseline: ff0ed05 with the tests from 5bd8b37. A Pi streaming pass can end
with toolUse while the same agent dispatch remains live. Neither the pass
boundary nor the arrival of a tool result is a new user instruction.

## Offline acceptance matrix

Run `node_modules/.bin/vitest run tests/provider-effectful-notice.test.ts --no-cache`.
Use `-t R8` for the recovery loop. Rows refer to test name prefixes in that
file. The scripted driver records prompt submissions, not proof of remote
execution. Pi tool calls emitted by the provider are authorizations, not
evidence that Pi ran them.

| Cases | Event ordering or control | Required observation |
| --- | --- | --- |
| finding 1–4 (R1) | write vs read → park → notice; steers separated by results | Effect evidence survives parking; only safe failures are retryable; live inputs appear once in order. |
| R2 | A fails → attached or rebound B succeeds, fails or parks | B cannot hide A's failure. Retain only unsent inputs, including across a changed binding. |
| R3 | Driver settles before Pi returns vs live reentry | Preserve terminal evidence even after the handle disappears. Don't restart the original request. |
| R4 | Another provider answers → old result appears in history; same ID in another session | Retire the original work, not its namesake. Buffered prose must not mask a later failure. |
| R5 | Request disconnects → driver settles before or after Pi return | Never expose abandoned buffered work. Distinguish clean, failed and unknown owners. |
| R6 | Cancel second request while first is parked vs leave second live | Emit only the live call. Stop text cannot leak retry or failover markers from a tool name. |
| R7 | Clean + crashed owners in one queue; clean and compaction controls | Validate the entire proposed batch before taking any of it. Preserve the clean delivery path. |
| R8 | Stop → deliberate input with held answer → park again → Pi result | One submission of the new instruction; no implicit new steer. Hold an unconfirmed second answer and stop. |

R8 crosses three origins (ACP effectful quota, a crash after a native
event and Pi bridge park, and an unconfirmed deadline), digest on/off and two
second parks (ordinary bash, escalated question with unconfirmed settle).
On ff0ed05 all 119 earlier cases pass and all 12 R8 cases fail. The extra
prompt repeats DO THIS ONCE; the six question cases also send SECOND RESULT.
No real commands, accounts or ACP processes are needed.

## Phase 2: in-process delivery

- `TurnDelivery` is scoped to the session store and session key. Ephemeral
  calls have a separate owner. A dispatch is identified by its outcome
  promise across live reentry and settled replay. A parked call retains
  that identity after the driver clears its active handle.
- The provider supplies the boundary of the input actually included in
  each dispatch. A park or accepted completion confirms that boundary;
  building a prompt does not move it. Reentry itself supplies no new
  boundary. Two identical instructions at different transcript positions
  remain distinct. A foreign delivery omitting user input has no receipt
  for that input.
- Activity and effect flags survive a park. The streamed text and notice
  tail start afresh on each drain. The first effectful failure follows a
  parked continuation even if a later dispatch succeeds.
- `ToolRoundTrips` records clean completion or intentional compaction
  preemption by outcome. The escalation registry selects, validates and
  claims one batch synchronously. A failed automatic validation claims
  nothing. A cancelled buffered call still needs a live pending request
  before Pi can execute it.

Scope: these receipts are in memory and describe steering, not durable
history. The provider still orchestrates recovery and session writes.

## Phase 3: submission is the retry boundary

A reused ACP session can reload once during configuration. The prompt
RPC is outside that retry path. Cancellation during the before-prompt
hook also stops before submission. Both drivers report whether they
attempted a prompt and whether they observed its terminal response.

For `session/prompt`, only the JSON-RPC error `-32000` with the exact
message `Authentication required` before any observed work counts as a
signed-out rejection. It is terminal but not accepted: release outstanding
tool-result claims and leave account routing to Pi. An update, bridge
call or permission request rules this out, even after a park clears.
The code alone, error details and transport text are not evidence.

A failed submission without a terminal response is **uncertain**, not
unsent. The main, attached and detached paths keep that input out of the
pending queue. Pi sees a fixed error instead of arbitrary transport text
that might trigger a retry or account change. Cancellation stays aborted.
A confirmed text-only quota notice is still handled by the notice policy.

The in-memory stop records the position and a digest of the transcript
tail, not the message body. A repeated projection cannot automatically
resume the request. When new user input follows that boundary only the
new run is live. This is not a remote receipt or a durable journal:
restarting Pi loses the stop, and rebuilt transcripts lack stable message
IDs. A differently projected tail cannot prove remote execution.

Offline coverage: `tests/acp-driver.test.ts` counts wire requests for
configuration failures, quiet and partial prompt failures and cancellation.
`tests/provider-effectful-notice.test.ts` checks the next pass, including
retry-shaped transport errors and unsent setup failures. The timeout
cases in `tests/provider-resume.test.ts` and `tests/provider-issue2.test.ts`
distinguish keeping a healthy binding from clearing a stalled one.

## Target authority

One coordinator per Pi session serializes facts across passes. Identify a
dispatch by session, binding generation and dispatch ID. Scope calls to
that dispatch plus call ID. Identify input by its transcript occurrence,
not text equality. Preserve identity across repeated projections; a
changed prefix invalidates positional inference, not prior execution.

Keep three independent facts: where each input went, whether an effect
was possible, and the first unresolved failure. Drivers own transport,
not resubmission. Pi owns execution hooks and account selection. History
rendering and persistence cannot manufacture pending work.

| Event | Decision and permitted effect |
| --- | --- |
| Deliberate input or steer arrives | Record pending input. A fresh instruction is not permission to retry uncertain work. |
| Ready to dispatch | Select one immutable batch of input and result IDs for one destination. Validate every owner before reserving the batch, with no intervening await. A mixed unsafe automatic batch stays held. |
| Request refused before submission | Release only proven-unsent items. Rebuild after a failed load only if no prompt was submitted. |
| Prompt submitted | Mark included items in flight before yielding control. Never infer non-execution from silence. Omitted input stays pending. |
| Correlated activity, park or confirmed reply | Record receipt of exactly the carried input before exposing a tool. Reentry cannot select it again. A receipt does not mean success. |
| Tool request or cancellation | Authorize once only while live. Cancellation before authorization retires the call; after authorization do not assume execution was prevented. |
| Pi result or driver settlement, either order | Join by owner. Reply once to a live request. Polling and late delivery compete for the same result, never independent copies. A clean owner may deliver a proven-unsent result once. |
| Failure, ambiguous submission or lost owner | Preserve the first failure and effect evidence. Hold uncertain work without replay; expose a constant non-retryable stop. Never silently promote an uncertain result on the next input. |
| Rotation, provider switch or restart | Fence old callbacks. Historical results are context only. Without ownership evidence, stop rather than reconstruct executable work. |

The R8 first answer is **known unsent** to the same bound conversation;
the original operation is not replayable. The second question's answer
must not be swept automatically merely because the first recovery carried
a real user message. Releasing held work requires evidence about that
specific item, not a general flag that a user was present.

## Implementation exit criteria

Retain the existing controls, make R8 green without weakening assertions,
then verify the following at their actual boundaries:

- Driver: setup rejection vs transport loss after prompt submission with
  no updates. Only the former may transparently retry. Count wire prompts.
- Provider: duplicate callbacks, distinct identical user messages, a
  foreign destination omitting a steer, and rotation during a park. Count
  submissions, authorizations, deliveries and pending inputs across passes.
- Pi consumer: run the offline bridge lifecycle suite with scripted routes.
  Check zero paid calls on uncertainty or explicit sign-out, eligible
  subscription exhaustion, sibling accounts and last-free restoration.
- Session store: verify isolation, concurrent saves and stale settlements.
  Do not claim crash-safe exactly-once execution without remote receipts;
  define how unresolved submissions survive restart before enabling recovery.

These are acceptance requirements, not claims that the provider-only
matrix verifies wire retries, persistence across crashes or paid routing.
