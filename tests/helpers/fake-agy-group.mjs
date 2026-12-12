#!/usr/bin/env node
// Fake `agy` for the abort group-kill test: starts a grandchild in its own
// process group (like agy's subprocesses), records the grandchild's pid in
// AGY_GROUP_PID_OUT, then stays alive until killed.
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const grandchild = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore" });
writeFileSync(process.env.AGY_GROUP_PID_OUT, String(grandchild.pid));
setInterval(() => {}, 1000);
