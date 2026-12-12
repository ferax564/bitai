// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// node verify_wasm.mjs smarthome.wasm smarthome_golden.json
// Runs the 10 hand-written demo prompts + 50 held-out prompts (25 on never-trained room/dev pairs, 25 seen pairs)
// through the WASM build with the exact main_qemu.c Demo B loop, and compares the generated JSON and the hash of
// every int32 logit against Python int_forward (golden written by train_smarthome_xrac.py check). Exit 1 on mismatch.
import fs from "fs";

const [wasmPath, goldPath] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath));
const X = instance.exports;
const V = X.xr_vocab(), GEN_MAX = 96;
const gold = JSON.parse(fs.readFileSync(goldPath, "utf8"));

function run(prompt) {
  const lg = new Int32Array(X.memory.buffer, X.xr_logits(), V);
  let h = 2166136261, nxt = 0, steps = 0, out = "";
  const step = (t) => {
    nxt = X.xr_step(t); steps++;
    for (let k = 0; k < V; k++) { h = (((h << 5) | (h >>> 27)) ^ lg[k]) >>> 0; h = (h + 0x9e3779b9) >>> 0; }
  };
  X.xr_reset();
  for (const ch of prompt + "|") step(ch.charCodeAt(0));
  for (let n = 0; n < GEN_MAX; ) {
    n++;
    if (nxt === 10) break;
    out += String.fromCharCode(nxt);
    step(nxt);
  }
  return { out, h, steps };
}

const pick = [...gold.slice(500, 510), ...gold.slice(0, 25), ...gold.slice(125, 150)];
let bad = 0, steps = 0;
const t0 = performance.now();
for (const g of pick) {
  const r = run(g.prompt);
  steps += r.steps;
  const ok = r.out === g.json && r.h === g.hash;
  if (!ok) { bad++; console.log("MISMATCH", g.i, JSON.stringify(g.prompt), r.out, g.json, r.h.toString(16), g.hash.toString(16)); }
}
const ms = performance.now() - t0;
console.log(`WASM verify: ${pick.length} prompts (10 demo + 25 never-trained-pair + 25 seen-pair held-out), ` +
  `${steps} tokens, JSON+logit-hash mismatches vs Python int_forward = ${bad}`);
console.log(`node ${process.version} wall ${ms.toFixed(0)} ms = ${(steps / ms * 1000).toFixed(0)} tok/s (desktop/VM CPU, not MCU)`);
for (const p of ["turn on the hallway lamps at 07:30", "close the bathroom blinds", "kill the bathroom fan",
                 "please dim the bedroom lights to 30 percent", "set the living room ac to 21 degrees",
                 "hey can you lock the garage door"]) console.log(`chip ${JSON.stringify(p)} -> ${run(p).out}`);
process.exit(bad ? 1 : 0);
