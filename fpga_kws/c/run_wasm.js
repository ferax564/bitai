// Node.js runner for the wasm32 target: instantiate, call kws_run(), print per-clip preds/hashes + FINAL_HASH.
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[2]);
const n = parseInt(process.argv[3] || '20');
WebAssembly.instantiate(bytes, {}).then(({ instance }) => {
  const e = instance.exports;
  const t0 = Date.now();
  e.kws_run();
  const out = new Uint32Array(e.memory.buffer, e.kws_out.value, 2 + 3 * n);
  const hx = (v) => v.toString(16).padStart(8, '0');
  for (let c = 0; c < n; c++)
    console.log(`clip ${c.toString(16).padStart(2, '0')} pred ${out[2 + 3 * c].toString(16).padStart(2, '0')} hash ${hx(out[4 + 3 * c])}${hx(out[3 + 3 * c])}`);
  console.log(`FINAL_HASH ${hx(out[1])}${hx(out[0])}`);
  console.log(`wasm_ms ${Date.now() - t0}`);
});
