import type { DriverTurnRequest } from "../driver-types.js";

export const HISTORY_URI = "urn:pi-bridge:history:v1";
export type PromptFrame = Pick<DriverTurnRequest, "prompt" | "images" | "contextBlock">;

// agy accepts but silently truncates embedded resources near 3.8 MiB
// (probe-acp-frame). Reserve room for the RPC envelope and session ID.
const BUDGET = 3 * 1024 * 1024;
const ENVELOPE = 2048;

export class OutboundFrameBudgetError extends Error {}

export function promptBlocks({ prompt: text, images = [], contextBlock }: PromptFrame) {
	// Two block orders. Sync replays ship up to megabytes of framed history
	// as the embedded resource; a trailing request after it was received by
	// the engine but lost by the model (issue #44), so the request goes
	// first for history replays. Everything else (digest resources, plain
	// prompts) keeps the question last (it refers to everything before
	// it). Shapes per the ACP v1 content-block schema; embeddedContext is
	// advertised in promptCapabilities (verified run 5).
	const requestFirst = contextBlock?.uri === HISTORY_URI;
	const requestBlock: Record<string, unknown> = { type: "text", text };
	const blocks: Array<Record<string, unknown>> = [
		...images.map((i) => ({ type: "image", data: i.data, mimeType: i.mimeType })),
	];
	if (requestFirst) blocks.push(requestBlock);
	if (contextBlock) {
		blocks.push({
			type: "resource",
			resource: {
				uri: contextBlock.uri,
				mimeType: "text/markdown",
				text: contextBlock.text,
			},
		});
	}
	if (!requestFirst) blocks.push(requestBlock);
	return blocks;
}

export function checkPromptFrame(frame: PromptFrame): void {
	const bytes = Buffer.byteLength(JSON.stringify(promptBlocks(frame))) + ENVELOPE;
	if (bytes > BUDGET) {
		throw new OutboundFrameBudgetError(
			`Request exceeds the outbound frame budget (${bytes} bytes, limit ${BUDGET}). Resize images, shorten the prompt or compact older history. If recent images still block sync, use /fork and select the message that added them, or start a new session.`,
		);
	}
}
