// planHandoff decision table: which takeover a fresh dispatch takes, the
// prompt it ships, and the history it must carry. The end-to-end delivery of
// each shape is pinned through createStreamSimple in provider-resume,
// provider-sync, and provider-compaction-lifecycle; this table pins the
// decision itself.

import assert from "node:assert/strict";
import { test } from "vitest";
import type { Message } from "@earendil-works/pi-ai";
import { planHandoff, type HandoffInput } from "../src/handoff.js";
import {
	BOUND_HANDOFF_RESUME_PROMPT,
	COMPACTION_RESUME_PROMPT,
	HANDOFF_RESUME_PROMPT,
	RESUME_PROMPT,
} from "../src/prompt-digest.js";

let ts = 1;
const user = (text: string): Message => ({ role: "user", content: text, timestamp: ts++ }) as Message;
const assistant = (provider: string): Message =>
	({
		role: "assistant",
		content: [{ type: "toolCall", id: `c${ts}`, name: "bash", arguments: {} }],
		api: "x",
		provider,
		model: "m",
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
		stopReason: "toolUse",
		timestamp: ts++,
	}) as Message;
const toolResult = (): Message =>
	({ role: "toolResult", toolCallId: `c${ts}`, toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: ts++ }) as Message;
const summary = (): Message => user("The conversation history before this point was compacted into the following summary:\n<summary>s</summary>");

// agy served the task, then another provider took steps and failed over back.
const ownTail = [user("task"), assistant("antigravity"), toolResult()];
const foreignTail = [...ownTail, assistant("other"), toolResult()];

const base = (messages: Message[], over: Partial<HandoffInput> = {}): HandoffInput => ({
	messages,
	hasUserInput: false,
	hasLateResults: false,
	tailIsForeignResult: false,
	bound: true,
	ephemeral: false,
	compactionHandoff: false,
	watermark: 3,
	...over,
});

test("a user turn ships its own prompt; only a compaction handoff forces the digest", () => {
	const plain = planHandoff(base([...ownTail, user("next")], { hasUserInput: true }));
	assert.equal(plain.kind, "prompt");
	assert.equal(plain.prompt, undefined);
	assert.equal(plain.forcesDigest, false);
	const compacted = planHandoff(base([summary(), user("next")], { hasUserInput: true, bound: false, compactionHandoff: true }));
	assert.equal(compacted.kind, "prompt");
	assert.equal(compacted.forcesDigest, true);
	assert.equal(compacted.carriesHistory, false);
});

test("bound retry tails resume, or take over when the window holds foreign turns", () => {
	const same = planHandoff(base(ownTail));
	assert.equal(same.kind, "resume");
	assert.equal(same.prompt, RESUME_PROMPT);
	assert.equal(same.carriesHistory, false);
	assert.equal(same.loadFailurePrompt, undefined);

	const foreign = planHandoff(base(foreignTail));
	assert.equal(foreign.kind, "bound-takeover");
	assert.equal(foreign.prompt, BOUND_HANDOFF_RESUME_PROMPT);
	assert.equal(foreign.carriesHistory, true);
	assert.equal(foreign.forcesDigest, true);
	assert.equal(foreign.loadFailurePrompt, HANDOFF_RESUME_PROMPT);

	// An untrusted boundary (watermark 0) has no known window without a sync checkpoint.
	assert.equal(planHandoff(base(foreignTail, { watermark: 0 })).kind, "resume");
});

test("unbound retry tails seed a fresh conversation; a summary makes it a compaction takeover", () => {
	const fresh = planHandoff(base(foreignTail, { bound: false }));
	assert.equal(fresh.kind, "fresh-takeover");
	assert.equal(fresh.prompt, HANDOFF_RESUME_PROMPT);
	assert.equal(fresh.carriesHistory, true);

	const compaction = planHandoff(base([summary(), assistant("antigravity"), toolResult()], { bound: false }));
	assert.equal(compaction.kind, "compaction-takeover");
	assert.equal(compaction.prompt, COMPACTION_RESUME_PROMPT);

	// Ephemeral helpers never seed a takeover.
	assert.equal(planHandoff(base(foreignTail, { bound: false, ephemeral: true })).kind, "prompt");
});

test("input, late results, or a foreign result at the tail keep the user prompt path", () => {
	for (const over of [{ hasUserInput: true }, { hasLateResults: true }, { tailIsForeignResult: true }]) {
		assert.equal(planHandoff(base(foreignTail, over)).kind, "prompt");
		assert.equal(planHandoff(base(foreignTail, { ...over, bound: false })).kind, "prompt");
	}
	// A user tail is not a retry tail.
	assert.equal(planHandoff(base([...foreignTail, user("")])).kind, "prompt");
});

test("sync takeovers pick their prompt by destination", () => {
	const sync = { state: undefined };
	assert.equal(planHandoff(base(ownTail)).syncPrompts, undefined);
	const bound = planHandoff(base(foreignTail, { sync }));
	assert.deepEqual(bound.syncPrompts, { fresh: HANDOFF_RESUME_PROMPT, bound: BOUND_HANDOFF_RESUME_PROMPT });
	// A rebuilt agy-only window has nothing foreign to take over.
	assert.deepEqual(planHandoff(base(ownTail, { sync })).syncPrompts, { fresh: RESUME_PROMPT, bound: RESUME_PROMPT });
	const compaction = planHandoff(base([summary(), assistant("other"), toolResult()], { bound: false, sync }));
	assert.equal(compaction.syncPrompts?.fresh, COMPACTION_RESUME_PROMPT);
	// No sync checkpoint: the digest window keeps the trusted watermark.
	assert.equal(bound.digestWatermark, 3);
	assert.equal(planHandoff(base(foreignTail, { sync, watermark: 0 })).digestWatermark, 0);
});
