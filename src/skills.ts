// pi Agent Skills catalog + activate_skill bridge.
//
// The MCP bridge exposes ONE `activate_skill` tool to agy whose JSON-schema
// enum is the catalog; the description carries each skill's one-liner so agy
// can tell when a skill applies. Calling it returns the full SKILL.md plus the
// bundled resource dir. Nothing is appended to the prompt: agy sees the
// catalog in tools/list on every spawn, including after pi compaction.

import fs from "node:fs";
import path from "node:path";
import { parseAllDocuments } from "yaml";

export const ACTIVATE_SKILL_TOOL_NAME = "activate_skill";

export interface SkillLite {
	name: string;
	description: string;
	/** Absolute path to SKILL.md. */
	filePath: string;
	/** Absolute directory containing SKILL.md and bundled resources. */
	dir: string;
}

export interface PiSkillLike {
	name: string;
	description?: string;
	filePath: string;
	baseDir?: string;
	disableModelInvocation?: boolean;
}

/** Extract the raw YAML frontmatter block: BOM stripping, CRLF/CR
 *  normalization, and complete LF-delimited opening/closing `---` lines.
 *  Splits on `\n` instead of using `/m` so Unicode line separators (U+2028,
 *  U+2029) inside YAML scalars can never terminate frontmatter early. */
function extractFrontmatterYaml(content: string): string | null {
	const stripped = content.startsWith("\uFEFF") ? content.slice(1) : content;
	const normalized = stripped.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
	const lines = normalized.split("\n");
	if (lines.length < 2 || !/^---[ \t]*$/.test(lines[0]!)) return null;
	for (let i = 1; i < lines.length; i++) {
		if (/^---[ \t]*$/.test(lines[i]!)) {
			return lines.slice(1, i).join("\n");
		}
	}
	return null;
}

/** Read and verify a SKILL.md in a single pass, matching Pi's loadSkillFromFile:
 *  fails closed on read errors, malformed YAML, missing/empty description
 *  (e.g. missing closing `---`), or `disable-model-invocation: true`.
 *  Uses silent document parsing and content-free errors so rejected files cannot
 *  leak lines via MCP error text or YAMLWarning stderr output. */
export function readModelInvocableSkill(
	filePath: string,
): { ok: true; body: string } | { ok: false; error: string } {
	let raw: string;
	try {
		raw = fs.readFileSync(filePath, "utf8");
	} catch {
		return { ok: false, error: "failed to read skill" };
	}
	const yamlString = extractFrontmatterYaml(raw);
	if (!yamlString) {
		return { ok: false, error: "skill is missing a description" };
	}
	try {
		const docs = parseAllDocuments(yamlString, { logLevel: "silent" });
		if (docs.length !== 1 || docs[0].errors.length > 0 || docs[0].warnings.length > 0) {
			return { ok: false, error: "invalid skill frontmatter" };
		}
		const frontmatter = docs[0].toJS() as unknown;
		if (!frontmatter || typeof frontmatter !== "object" || Array.isArray(frontmatter)) {
			return { ok: false, error: "invalid skill frontmatter" };
		}
		const record = frontmatter as Record<string, unknown>;
		const desc = typeof record.description === "string" ? record.description.trim() : "";
		if (!desc) {
			return { ok: false, error: "skill is missing a description" };
		}
		if (record["disable-model-invocation"] === true) {
			return { ok: false, error: "skill disables model invocation" };
		}
		return { ok: true, body: raw };
	} catch {
		return { ok: false, error: "invalid skill frontmatter" };
	}
}

/** Project Pi's loaded Skill metadata (from `before_agent_start`
 *  `systemPromptOptions.skills`) without touching disk. Loaded eligibility is
 *  the upper bound: a skill loaded with `disableModelInvocation: true` stays
 *  excluded until Pi reloads, even if edited on disk. */
export function skillsFromLoaded(skills: readonly PiSkillLike[]): SkillLite[] {
	const seen = new Set<string>();
	const out: SkillLite[] = [];
	for (const skill of skills) {
		if (!skill || typeof skill.name !== "string" || !skill.name) continue;
		if (typeof skill.filePath !== "string" || !skill.filePath) continue;
		if (skill.disableModelInvocation === true) continue;
		if (seen.has(skill.name)) continue;
		seen.add(skill.name);
		out.push({
			name: skill.name,
			description: (skill.description ?? "").replace(/\s+/g, " ").trim().slice(0, 160) || skill.name,
			filePath: skill.filePath,
			dir: typeof skill.baseDir === "string" && skill.baseDir ? skill.baseDir : path.dirname(skill.filePath),
		});
	}
	return out;
}

export function findSkillByName(skills: SkillLite[], name: string): SkillLite | undefined {
	return skills.find((s) => s.name === name);
}

/** One-liner list for the tool description: `- name: description`. */
export function catalogSummary(skills: SkillLite[]): string {
	return skills.map((s) => `- ${s.name}: ${s.description}`).join("\n");
}

/** JSON schema for the activate_skill bridge tool. */
export function activateSkillSchema(skills: SkillLite[]): Record<string, unknown> {
	return {
		type: "object",
		properties: {
			name: {
				type: "string",
				enum: skills.map((s) => s.name),
				description: "Skill name from the catalog in this tool's description.",
			},
		},
		required: ["name"],
	};
}
