#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T2-A: decisive zero-training screen of Track 2 on pretrained 1.3B-2B linear-recurrent checkpoints.

Runs on one 8-vCPU / 16 GB CPU VM. Subcommands (each writes JSON into --out):
  inventory        host ISA/cache/RAM/toolchain + checkpoint pins (HF commit SHA, config/safetensors SHA-256)
  microbench       collect the FMA-on/off x 3-size x 2-shape M12 C microbench JSONs (tools/bench_m12_cpu_microbench.c)
  parity           llama.cpp (F32/BF16/Q8_0 GGUF) vs HF transformers FP32 teacher-forced NLL on a pinned 2,048-token sample
  speed            llama.cpp batch-1 decode at 2K depth, 1T/4T, paired rounds, with op-skip ablations (T2A_SKIP build)
  torch-decode     pure-GDN PyTorch CPU decode profile (instrumented recurrence/conv timers)
  rss              measured peak RSS of llama.cpp multi-sequence runs (per-session slope)
  taps             short-conv tap anatomy (Q/K/V energy & mass per lag) on every accessible checkpoint
  ablate           forward-only WikiText-2 PPL with K-conv projections (orig / K lag-1 / K lag-0 / L1 single-tap)
  gates            compute G_SPEED, G_CAP, G_L1_ANAT from the JSONs above -> gates.json
  manifest         write manifest.json (SHA-256 of every deliverable); --verify-manifest checks it
  selftest         offline asserts on the gate arithmetic and tap-lag indexing
Paths in outputs are relative to --work (no absolute home paths are written).
"""
import argparse, glob, hashlib, json, math, os, platform, re, subprocess, sys, time

REPOS = {
    "qwen35_2b": "Qwen/Qwen3.5-2B-Base",
    "gdn_pure_1p3b": "m-a-p/1.3B-100B-GatedDeltaNet-pure",
    "deltanet_1p3b": "fla-hub/delta_net-1.3B-100B",
}
GIB, MIB = 1 << 30, 1 << 20
DELIVERABLE_GLOBS = ["tools/bench_t2a_pretrained_screen.py", "tools/bench_t2a_cpu_microbench.c",
                     "results/t2a_pretrained_screen/**/*", "docs/plans/t2a-pretrained-screen-report.md"]
FORBIDDEN_EXT = (".pt", ".safetensors", ".gguf", ".bin", ".pth")


def sha256_file(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd, env=None, timeout=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def wjson(out, name, obj):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
    print("wrote", name)


def rjson(out, name):
    with open(os.path.join(out, name)) as f:
        return json.load(f)


def ckpt_dir(work, repo):
    return os.path.join(work, "ckpt", repo.replace("/", "__"))


def scrub(s):
    return re.sub(r"/(home|Users)/[^\s\"']+", "<path>", s)


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


# ----------------------------------------------------------------------------------------------- inventory
def cmd_inventory(a):
    inv = {}
    _, lscpu, _ = sh("lscpu -J")
    lj = {d["field"].rstrip(":"): d["data"] for d in json.loads(lscpu)["lscpu"]}
    flags = lj.get("Flags", "").split()
    inv["cpu"] = {k: lj.get(k) for k in ["Model name", "Vendor ID", "CPU family", "Model", "Stepping", "CPU(s)",
                                         "Thread(s) per core", "Core(s) per socket", "Socket(s)", "Hypervisor vendor",
                                         "L1d cache", "L1i cache", "L2 cache", "L3 cache", "BogoMIPS"]}
    inv["cpu"]["isa_flags_of_interest"] = {f: f in flags for f in [
        "avx2", "fma", "f16c", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512cd", "avx512_vnni", "avx512_bf16",
        "avx512_fp16", "avx512ifma", "avx512vbmi", "avx512_vbmi2", "avx512_bitalg", "avx512_vpopcntdq", "avx_vnni",
        "amx_tile", "amx_bf16", "amx_int8", "gfni", "vaes", "sha_ni"]}
    inv["cpu"]["all_flags"] = flags
    caches = []
    for d in sorted(glob.glob("/sys/devices/system/cpu/cpu0/cache/index*")):
        rd = lambda n: open(os.path.join(d, n)).read().strip()
        caches.append({"level": int(rd("level")), "type": rd("type"), "size": rd("size"),
                       "ways": rd("ways_of_associativity"), "line": rd("coherency_line_size"),
                       "shared_cpu_list": rd("shared_cpu_list")})
    inv["cpu0_cache_sysfs"] = caches
    mi = {l.split(":")[0]: l.split(":")[1].strip() for l in open("/proc/meminfo")}
    inv["memory"] = {k: mi[k] for k in ["MemTotal", "SwapTotal", "SwapFree"]}
    inv["swap_disabled"] = mi["SwapTotal"].startswith("0 ")
    inv["kernel"] = platform.release()
    inv["gcc"] = sh("gcc --version")[1].splitlines()[0]
    inv["python"] = sys.version.split()[0]
    vers = {}
    for m in ["torch", "transformers", "fla", "triton", "numpy", "safetensors", "huggingface_hub", "datasets", "gguf"]:
        try:
            mod = __import__(m)
            vers[m] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa
            vers[m] = "unavailable: " + type(e).__name__
    inv["python_packages"] = vers
    import torch
    inv["torch_config"] = {"num_threads_default": torch.get_num_threads(), "mkldnn": torch.backends.mkldnn.is_available(),
                           "cpu_capability": torch.backends.cpu.get_cpu_capability()}
    lc = os.path.join(a.work, "llama.cpp")
    inv["llama_cpp"] = {
        "commit": sh(f"git -C {lc} rev-parse HEAD")[1].strip(),
        "commit_date": sh(f"git -C {lc} log -1 --format=%cI")[1].strip(),
        "remote": "https://github.com/ggml-org/llama.cpp",
        "build": "cmake Release, GGML_NATIVE=ON, CMAKE_C/CXX_FLAGS='-O3 -march=native' (FP contraction = GCC default fast)",
        "skip_build_patch_sha256": sha256_file(os.path.join(a.work, "skip_patch.py")),
        "skip_build_note": "llama.cpp-skip = same commit + T2A_SKIP env op-skip in ggml_compute_forward (timing-only ablation)",
    }
    from huggingface_hub import HfApi
    api = HfApi()
    ck = {}
    for key, repo in REPOS.items():
        e = {"repo": repo}
        try:
            info = api.model_info(repo, files_metadata=True)
            e["http_status"] = 200
            e["commit_sha"] = info.sha
            e["gated"] = getattr(info, "gated", None)
            e["license"] = (info.card_data or {}).get("license") if info.card_data else None
        except Exception as ex:  # record honestly
            e["http_status"] = getattr(getattr(ex, "response", None), "status_code", None)
            e["error"] = scrub(repr(ex))[:300]
        d = ckpt_dir(a.work, repo)
        if os.path.isdir(d):
            e["files"] = {}
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p) and (f.endswith(".json") or f.endswith(".safetensors") or f.endswith(".model")):
                    e["files"][f] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
            e["config_sha256"] = e["files"].get("config.json", {}).get("sha256")
        ck[key] = e
    inv["checkpoints"] = ck
    gg = {}
    for p in sorted(glob.glob(os.path.join(a.work, "gguf", "*.gguf"))):
        gg[os.path.basename(p)] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p),
                                   "note": "converted locally on the VM by llama.cpp convert_hf_to_gguf.py / llama-quantize; NOT committed"}
    inv["gguf"] = gg
    wjson(a.out, "host_and_provenance.json", inv)


# ----------------------------------------------------------------------------------------------- microbench
SHAPES = {"qwen": {"heads": 16, "d": 128, "real_layers": 18, "sizes": [4, 30, 128, 18]},
          "gdn": {"heads": 8, "d": 256, "real_layers": 24, "sizes": [2, 24, 64, 24]}}


def mb_regime(shape, nl, l3_bytes):
    s = SHAPES[shape]
    fp32 = nl * s["heads"] * s["d"] * s["d"] * 4
    i16 = fp32 // 2
    if fp32 <= l3_bytes // 2:
        return "both_fit_L3"
    if i16 <= l3_bytes // 2 + l3_bytes // 4 and fp32 > l3_bytes * 3 // 4:
        return "only_INT16_fits_L3"
    if i16 > l3_bytes:
        return "neither_fits_L3"
    return "borderline"


def cmd_microbench(a):
    l3 = 32 * MIB
    rows, raw = [], {}
    for p in sorted(glob.glob(os.path.join(a.work, "mb", "*_NL*_*.json"))):
        name = os.path.basename(p)[:-5]
        shape, nl, fc = re.match(r"(\w+?)_NL(\d+)_(fast|off)", name).groups()
        j = json.load(open(p))
        raw[name] = j
        for th in ["1T", "4T"]:
            t = j["timing"][th]
            rows.append({"shape": shape, "layers": int(nl), "ffp_contract": fc, "threads": th,
                         "state_MiB_fp32": j["config"]["state_bytes_fp32"] / MIB,
                         "state_MiB_int16": j["config"]["state_bytes_int16"] / MIB,
                         "regime": mb_regime(shape, int(nl), l3),
                         "is_real_shape": int(nl) == SHAPES[shape]["real_layers"],
                         "fp32_ms": t["FP32_median_ms"], "int16_ms": t["INT16_median_ms"],
                         "int16_dyadic_ms": t["INT16_dyadic_median_ms"],
                         "s_int16_paired": t["speedup_INT16_over_FP32_median_paired"],
                         "s_dyadic_paired": t["speedup_INT16_dyadic_over_FP32_median_paired"],
                         "fp32_state_GBps": t["fp32_state_GBps_median"],
                         "bit_checks": j["bit_checks"], "rel_rms_vs_fp32": j["output_rel_rms_vs_fp32_after_check_steps"]})
    s_real = {}
    for shape in SHAPES:
        sel = [r for r in rows if r["shape"] == shape and r["ffp_contract"] == "fast" and r["threads"] == "4T"]
        real = [r for r in sel if r["is_real_shape"]]
        s_real[shape] = {
            "s_real_fma_on_4T_real_layers": real[0]["s_int16_paired"] if real else None,
            "s_opt_fma_on_4T_max_over_sizes": max(r["s_int16_paired"] for r in sel) if sel else None,
            "fp32_ms_per_token_real_layers_4T_fma_on": real[0]["fp32_ms"] if real else None,
            "fp32_ms_per_token_real_layers_1T_fma_on": next((r["fp32_ms"] for r in rows if r["shape"] == shape and
                                                             r["is_real_shape"] and r["ffp_contract"] == "fast" and
                                                             r["threads"] == "1T"), None),
        }
    wjson(a.out, "microbench.json", {"l3_bytes_assumed": l3, "rows": rows, "s_real": s_real, "raw": raw,
                                     "note": "M12 kernel (tools/bench_m12_cpu_microbench.c) compiled -O3 -march=native "
                                             "-fopenmp with -ffp-contract=fast (FMA on) and =off; 12 paired rounds x 60 "
                                             "steps; shapes via -DNH/-DDK/-DDV. 'fast' bit_checks may differ from scalar ref "
                                             "because FMA contraction differs between vector and scalar code."})


# ----------------------------------------------------------------------------------------------- data
def wikitext_text():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    return text, {"dataset": "Salesforce/wikitext wikitext-2-raw-v1 test", "join": "\\n\\n",
                  "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "chars": len(text)}


# ----------------------------------------------------------------------------------------------- parity
def load_qwen(path, dtype):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    return m.eval()


def cmd_parity(a):
    """Teacher-forced NLL on a pinned 2,048-token sample: HF FP32 vs llama.cpp (llama-perplexity, -c 2048, 1 chunk:
    llama-perplexity scores positions [n_ctx/2, n_ctx) i.e. predictions of tokens 1025..2047 from logits 1024..2046)."""
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(8)
    qp = ckpt_dir(a.work, REPOS["qwen35_2b"])
    tok = AutoTokenizer.from_pretrained(qp)
    text, meta = wikitext_text()
    # llama-perplexity needs >= 2*n_ctx tokens in the file; with --chunks 1 it scores only the first 2,048-token chunk
    ids_all = tok(text[:200000], add_special_tokens=False)["input_ids"][:4096]
    ids = ids_all[:2048]
    sample = tok.decode(ids_all)
    ids2 = tok(sample, add_special_tokens=False)["input_ids"]
    assert ids2[:4096] == ids_all, "decode/re-encode not stable"
    sp = os.path.join(a.work, "parity_sample.txt")
    open(sp, "w").write(sample)
    res = {"sample": {**meta, "tokens": 2048, "file_tokens": 4096, "sample_sha256": hashlib.sha256(sample.encode()).hexdigest(),
                      "token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}}
    # llama.cpp tokenization must match HF exactly
    rc, o, e = sh(f"{a.work}/llama.cpp/build/bin/llama-tokenize -m {a.work}/gguf/qwen35-2b-q8_0.gguf -f {sp} "
                  f"--ids --no-bos --log-disable")
    lids = json.loads(o.strip().splitlines()[-1])
    res["tokenization_match_llamacpp_vs_hf"] = lids[:4096] == ids_all and len(lids) >= 4096
    res["llamacpp_token_count"] = len(lids)
    first = 1024
    x = torch.tensor([ids])
    for dt_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        m = load_qwen(qp, dt)
        t0 = time.time()
        with torch.no_grad():
            lg = m(x).logits[0].float()
        lp = torch.log_softmax(lg, -1)
        nll = -lp[torch.arange(first, 2047), x[0, first + 1:2048]]
        res[f"hf_{dt_name}"] = {"nll_mean": nll.mean().item(), "ppl": math.exp(nll.mean().item()), "n": nll.numel(),
                                "seconds": time.time() - t0}
        del m, lg, lp
    for g in ["f32", "bf16", "q8_0", "q4_k_m"]:
        rc, o, e = sh(f"{a.work}/llama.cpp/build/bin/llama-perplexity -m {a.work}/gguf/qwen35-2b-{g}.gguf -f {sp} "
                      f"-c 2048 -b 2048 --chunks 1 -t 8 2>&1")
        mm = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", o)
        res[f"llamacpp_{g}"] = {"ppl": float(mm.group(1)) if mm else None, "rc": rc,
                                "tail": scrub("\n".join(o.splitlines()[-4:]))}
    ref = res["hf_fp32"]["ppl"]
    for g in ["f32", "bf16", "q8_0", "q4_k_m"]:
        if res[f"llamacpp_{g}"]["ppl"]:
            res[f"llamacpp_{g}"]["rel_diff_vs_hf_fp32"] = res[f"llamacpp_{g}"]["ppl"] / ref - 1
    res["rel_diff_llamacpp_bf16_vs_hf_bf16"] = (res["llamacpp_bf16"]["ppl"] / res["hf_bf16"]["ppl"] - 1
                                                if res["llamacpp_bf16"]["ppl"] else None)
    res["parity_pass_f32_le_0p1pct"] = (res["llamacpp_f32"]["ppl"] is not None and
                                        abs(res["llamacpp_f32"]["rel_diff_vs_hf_fp32"]) <= 1e-3)
    wjson(a.out, "parity.json", res)


# ----------------------------------------------------------------------------------------------- speed
def llama_bench(work, gguf, threads, skip="", reps=1, build="llama.cpp", depth=2048, n=256):
    env = dict(os.environ)
    if skip:
        env["T2A_SKIP"] = skip
    cmd = (f"/usr/bin/time -v {work}/{build}/build/bin/llama-bench -m {work}/gguf/{gguf} -p 0 -n {n} -d {depth} "
           f"-t {threads} -r {reps} -fa 1 -o json")
    rc, o, e = sh(cmd, env=env)
    js = json.loads(o[o.index("["):])
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", e).group(1)) * 1024
    r = js[0]
    return {"ts_avg": r["avg_ts"], "samples_ts": r.get("samples_ts"), "ms_per_tok": 1e3 / r["avg_ts"],
            "peak_rss_bytes": rss, "model_size": r.get("model_size"), "model_n_params": r.get("model_n_params"),
            "build_commit": r.get("build_commit"), "cpu_info": r.get("cpu_info"), "rc": rc}


SKIPS = {"full": "", "noskip": "", "skip_state": "gdn,conv", "skip_gdn": "gdn", "skip_attn": "attn", "skip_head": "head",
         "skip_proj": "proj"}


def cmd_speed(a):
    out = {"protocol": {"depth": 2048, "decoded": 256, "rounds": a.rounds, "flash_attn": True, "mmap": "default (on)",
                        "note": "llama-bench tg at depth 2048 (2K prompt prefilled, cached across reps), batch 1, "
                                "warm weights (llama-bench warmup run + page cache). Each paired round runs every "
                                "variant once in rotated order; variants: production build (full) and T2A_SKIP builds "
                                "where the named ggml ops are not executed (timing-only)."}, "runs": {}}
    # "full" = production build; "noskip" = skip build with nothing skipped (same binary as the skip variants, the
    # primary baseline for fractions); both are paired variants so any build-to-build difference is measured, not assumed.
    plan = [("q8_0", 4, list(SKIPS)), ("q8_0", 1, ["full", "noskip", "skip_state", "skip_head"]),
            ("bf16", 4, ["full", "noskip", "skip_state"]), ("bf16", 1, ["full", "noskip", "skip_state"])]
    for g, th, variants in plan:
        key = f"{g}_{th}T"
        res = {v: [] for v in variants}
        rounds = a.rounds if g == "q8_0" else max(2, a.rounds // 2)
        for r in range(rounds):
            order = variants[r % len(variants):] + variants[:r % len(variants)]
            for v in order:
                build = "llama.cpp" if v == "full" else "llama.cpp-skip"
                res[v].append(llama_bench(a.work, f"qwen35-2b-{g}.gguf", th, SKIPS[v], build=build))
                print(key, r, v, round(res[v][-1]["ms_per_tok"], 3), flush=True)
        summ = {}
        for v in variants:
            ms = [x["ms_per_tok"] for x in res[v]]
            summ[v] = {"ms_per_tok_median": median(ms), "ms_per_tok_all": ms, "tok_s_median": 1e3 / median(ms),
                       "peak_rss_bytes_max": max(x["peak_rss_bytes"] for x in res[v])}
        base = [x["ms_per_tok"] for x in res["noskip"]]
        prod = [x["ms_per_tok"] for x in res["full"]]
        summ["noskip_over_full_paired_median"] = median([b / f for b, f in zip(base, prod)])
        for v in variants:
            if v in ("full", "noskip"):
                continue
            ratios = [b / s["ms_per_tok"] for b, s in zip(base, res[v])]
            summ[v]["paired_speedup_median"] = median(ratios)
            summ[v]["paired_speedups"] = ratios
            summ[v]["fraction_of_decode_median"] = median([1 - s["ms_per_tok"] / b for b, s in zip(base, res[v])])
            summ[v]["fraction_vs_production_median"] = median([1 - s["ms_per_tok"] / f for f, s in zip(prod, res[v])])
        out["runs"][key] = {"summary": summ, "raw": res,
                            "meta": {k: res["full"][0][k] for k in ["model_size", "model_n_params", "build_commit", "cpu_info"]}}
        wjson(a.out, "speed_llamacpp.json", out)
    # sampling + head-inclusive end-to-end with the default sampler chain (llama-completion, 256 tokens after 2K prompt)
    sp = os.path.join(a.work, "prompt2k.txt")
    if not os.path.exists(sp):
        text, _ = wikitext_text()
        open(sp, "w").write(text[:12000])
    samp = {}
    for th in [4, 1]:
        rc, o, e = sh(f"{a.work}/llama.cpp/build/bin/llama-completion -m {a.work}/gguf/qwen35-2b-q8_0.gguf -f {sp} "
                      f"-n 256 -c 4096 -t {th} -fa on --ignore-eos -no-cnv --temp 0.8 --seed 1 2>&1 </dev/null")
        mm = {k: re.search(pat, o) for k, pat in {
            "sampling": r"sampling time =\s+([\d.]+) ms()",
            "prompt": r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens",
            "eval": r"\beval time =\s+([\d.]+) ms /\s+(\d+) runs"}.items()}
        samp[f"{th}T"] = {k: ({"ms": float(v.group(1)), "n": int(v.group(2) or 0)} if v else None) for k, v in mm.items()}
        if mm["sampling"] and mm["eval"]:  # sampler runs once per generated token = eval runs + 1
            samp[f"{th}T"]["sampling"]["n"] = samp[f"{th}T"]["eval"]["n"] + 1
        samp[f"{th}T"]["rc"] = rc
        if not all(mm.values()):
            samp[f"{th}T"]["tail"] = scrub("\n".join(o.splitlines()[-25:]))
    out["sampling_llama_completion_q8_0"] = samp
    wjson(a.out, "speed_llamacpp.json", out)


# ----------------------------------------------------------------------------------------------- fla CPU patches
_T = {"op": 0.0, "conv": 0.0, "on": False}


def patch_fla_cpu():
    """Replace fla's Triton-only kernels by exact PyTorch references so fla checkpoints run on CPU."""
    import torch
    import torch.nn.functional as F
    import fla.models  # noqa: F401  (registers model types)
    import fla.layers.delta_net as LDN
    import fla.layers.gated_deltanet as LGDN
    from fla.modules import RMSNorm, FusedRMSNormGated, ShortConvolution
    from fla.modules.mlp import GatedMLP
    from fla.ops.gated_delta_rule.naive import naive_chunk_gated_delta_rule, naive_recurrent_gated_delta_rule
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate

    def rms(x, w, eps):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        return (y * w.float() if w is not None else y).to(x.dtype)

    def rmsnorm_fwd(self, x, residual=None, prenorm=False, residual_in_fp32=False):
        if residual is not None:
            x = x + residual
        y = rms(x, self.weight, self.eps)
        if self.bias is not None:
            y = y + self.bias
        return (y, x) if prenorm else y

    def gnorm_fwd(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        assert residual is None and self.activation in ("swish", "silu")
        y = rms(x, self.weight, self.eps).float()
        y = (y * F.silu(g.float())).to(x.dtype)
        return y

    def conv_fwd(self, x, residual=None, mask=None, cache=None, output_final_state=False, cu_seqlens=None, **kw):
        assert cu_seqlens is None and residual is None
        t0 = time.perf_counter()
        W = self.weight.shape[-1]
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        xt = x.transpose(1, 2)  # [B, D, T]
        if cache is not None:  # decode: cache holds the last W inputs (fla layout [N, D, W])
            assert xt.shape[-1] == 1
            xt = torch.cat([cache[..., 1:].to(xt.dtype), xt], -1)
            y = F.conv1d(xt, self.weight, self.bias, groups=self.hidden_size)
        else:
            y = F.conv1d(F.pad(xt, (W - 1, 0)), self.weight, self.bias, groups=self.hidden_size)
        new_cache = F.pad(xt, (max(0, W - xt.shape[-1]), 0))[..., -W:].contiguous() if output_final_state else None
        if self.activation in ("silu", "swish"):
            y = F.silu(y)
        y = y.transpose(1, 2)
        if _T["on"]:
            _T["conv"] += time.perf_counter() - t0
        return y, new_cache

    def mlp_fwd(self, x, **kw):
        assert self.hidden_act in ("swish", "silu")
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def _prep(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
              allow_neg_eigval=False, use_gate_in_kernel=False, A_log=None, dt_bias=None, **kw):
        if use_gate_in_kernel:
            g = naive_gdn_gate(g, A_log, dt_bias)
        if use_beta_sigmoid_in_kernel:
            beta = beta.float().sigmoid()
        if allow_neg_eigval:
            beta = beta * 2
        if use_qk_l2norm_in_kernel:
            q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        return q, k, v, g.float(), beta.float()

    def gdr(q, k, v, g, beta, initial_state=None, output_final_state=False, cu_seqlens=None, scale=None,
            state_v_first=False, **kw):
        assert cu_seqlens is None
        t0 = time.perf_counter()
        q, k, v, g, beta = _prep(q, k, v, g, beta, **kw)
        S0 = initial_state
        if S0 is not None and state_v_first:
            S0 = S0.transpose(-1, -2)
        if q.shape[1] == 1:
            o, S = naive_recurrent_gated_delta_rule(q, k, v, beta, g, scale=scale, initial_state=S0, output_final_state=True)
        else:
            o, S = naive_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, scale=scale, initial_state=S0,
                                                output_final_state=True)
        if S is not None and state_v_first:
            S = S.transpose(-1, -2)
        if _T["on"]:
            _T["op"] += time.perf_counter() - t0
        return o.to(v.dtype), (S if output_final_state else None)

    def dr(q, k, v, beta, initial_state=None, output_final_state=False, cu_seqlens=None, scale=None,
           use_qk_l2norm_in_kernel=False, **kw):
        g = torch.zeros_like(beta, dtype=torch.float32)
        return gdr(q, k, v, g, beta, initial_state, output_final_state, cu_seqlens, scale,
                   use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

    RMSNorm.forward = rmsnorm_fwd
    FusedRMSNormGated.forward = gnorm_fwd
    ShortConvolution.forward = conv_fwd
    GatedMLP.forward = mlp_fwd
    LGDN.chunk_gated_delta_rule = gdr
    LGDN.fused_recurrent_gated_delta_rule = gdr
    LGDN.GatedDeltaNet._use_fused_qkv_conv = lambda self, **kw: False
    LDN.chunk_delta_rule = dr
    LDN.fused_recurrent_delta_rule = dr
    return {"gdr": gdr, "naive_recurrent": naive_recurrent_gated_delta_rule}


def load_any(key, work, dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = ckpt_dir(work, REPOS[key])
    if key != "qwen35_2b":
        patch_fla_cpu()
    m = AutoModelForCausalLM.from_pretrained(p, dtype=dtype or torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(p)
    return m, tok


def conv_slices(key, m):
    """Return list over recurrent layers of dict {Q,K,V: (weight_param, channel_slice)} + kernel size."""
    out = []
    if key == "qwen35_2b":
        for i, L in enumerate(m.model.layers):
            la = getattr(L, "linear_attn", None)
            if la is None:
                continue
            kd, vd = la.key_dim, la.value_dim
            w = la.conv1d.weight
            out.append({"layer": i, "Q": (w, slice(0, kd)), "K": (w, slice(kd, 2 * kd)), "V": (w, slice(2 * kd, 2 * kd + vd))})
    else:
        for i, L in enumerate(m.model.layers):
            at = L.attn
            out.append({"layer": i, "Q": (at.q_conv1d.weight, slice(None)), "K": (at.k_conv1d.weight, slice(None)),
                        "V": (at.v_conv1d.weight, slice(None))})
    return out


def lag_of_tap(j, W):
    """Causal conv with left padding W-1 (nn.Conv1d/F.conv1d, padding=W-1, output truncated to T): y[t] = sum_j w[j]
    x[t-(W-1)+j], so weight index j acts on lag (W-1-j); j=W-1 is the current token (lag 0)."""
    return W - 1 - j


def impulse_lag_check(key, m):
    """Empirically measure which weight index acts on which lag through the model's own conv code path."""
    import torch
    W = None
    res = {}
    if key == "qwen35_2b":
        import transformers.models.qwen3_5.modeling_qwen3_5 as Q
        la = next(L.linear_attn for L in m.model.layers if getattr(L, "linear_attn", None) is not None)
        W = la.conv1d.weight.shape[-1]
        C = la.conv1d.weight.shape[0]
        for j in range(W):
            w = torch.zeros(C, W)
            w[:, j] = 1.0
            x = torch.zeros(1, C, 8)
            x[:, :, 2] = 1.0
            y = Q.causal_conv1d_fn(x, w, None, activation=None)
            res[j] = int(y[0, 0].nonzero()[0].item()) - 2
    else:
        sc = m.model.layers[0].attn.k_conv1d
        W = sc.weight.shape[-1]
        saved = sc.weight.data.clone(), sc.activation
        sc.activation = None
        for j in range(W):
            sc.weight.data.zero_()
            sc.weight.data[:, 0, j] = 1.0
            x = torch.zeros(1, 8, sc.weight.shape[0])
            x[:, 2, :] = 1.0
            y, _ = sc(x)
            res[j] = int(y[0, :, 0].nonzero()[0].item()) - 2
        sc.weight.data.copy_(saved[0])
        sc.activation = saved[1]
    ok = all(res[j] == lag_of_tap(j, W) for j in range(W))
    return {"kernel_size": W, "weight_index_to_measured_lag": res, "matches_lag_of_tap": ok}


# ----------------------------------------------------------------------------------------------- taps
def tap_stats(w):
    """w: [C, W] conv weights (weight index j). Returns per-lag energy/mass (lag 0 = current token)."""
    import torch
    W = w.shape[-1]
    wl = torch.stack([w[:, W - 1 - l] for l in range(W)], 1).float()  # [C, lag]
    e = wl.square()
    m1 = wl.abs()
    E = (e.sum(0) / e.sum()).tolist()
    M = (m1.sum(0) / m1.sum()).tolist()
    ech = e / e.sum(1, keepdim=True).clamp_min(1e-30)
    lags = torch.arange(W).float()
    mean_lag_ch = (ech * lags).sum(1)
    dom_ch = ech.argmax(1)
    return {"energy_per_lag": E, "l1_mass_per_lag": M, "dominant_lag": int(torch.tensor(E).argmax()),
            "mean_lag_energy": float(sum(l * x for l, x in enumerate(E))),
            "dc_gain_mean": float(wl.sum(1).mean()), "_mean_lag_ch": mean_lag_ch, "_dom_ch": dom_ch,
            "channel_dominant_lag_hist": [int((dom_ch == l).sum()) for l in range(W)]}


def cmd_taps(a):
    import torch
    out = {"definition": {
        "lag": "lag 0 = current token; weight index j -> lag W-1-j (verified by impulse through the model's own conv path)",
        "energy_per_lag": "sum_c w[c,lag]^2 / sum_c,lag w^2 (normalized L2 energy per tap)",
        "l1_mass_per_lag": "sum_c |w[c,lag]| / sum |w|",
        "layer_K_lag1_rel_V_primary": "argmax_lag E_K == argmax_lag E_V + 1 (dominant-tap criterion)",
        "layer_K_lag1_rel_V_secondary": "E[lag_K] - E[lag_V] >= 0.5 (energy-weighted mean lag)",
        "channel_level": "Qwen: K and V channels are not paired; per-channel stats compare head-matched channel index "
                         "c of K with c of V (same dims since key_dim==value_dim); fla models same (expand 1)"},
        "models": {}}
    for key in REPOS:
        try:
            m, _ = load_any(key, a.work)
        except Exception as ex:
            out["models"][key] = {"error": scrub(repr(ex))[:400]}
            continue
        mo = {"impulse_check": impulse_lag_check(key, m), "layers": []}
        n_prim = n_sec = 0
        ch_frac = []
        for L in conv_slices(key, m):
            row = {"layer": L["layer"]}
            st = {}
            for nm in "QKV":
                w, sl = L[nm]
                st[nm] = tap_stats(w.detach()[sl, 0, :])
                row[nm] = {k: v for k, v in st[nm].items() if not k.startswith("_")}
            prim = st["K"]["dominant_lag"] == st["V"]["dominant_lag"] + 1
            dlag = st["K"]["mean_lag_energy"] - st["V"]["mean_lag_energy"]
            sec = dlag >= 0.5
            n = min(st["K"]["_dom_ch"].numel(), st["V"]["_dom_ch"].numel())
            chf = float(((st["K"]["_dom_ch"][:n] == st["V"]["_dom_ch"][:n] + 1).float().mean()))
            chm = float((st["K"]["_mean_lag_ch"][:n] - st["V"]["_mean_lag_ch"][:n]).mean())
            row.update({"K_lag1_rel_V_primary": prim, "meanlag_K_minus_V": dlag, "K_lag1_rel_V_secondary": sec,
                        "channel_frac_domK_eq_domV_plus1": chf, "channel_mean_meanlag_K_minus_V": chm})
            n_prim += prim
            n_sec += sec
            ch_frac.append(chf)
            mo["layers"].append(row)
        nl = len(mo["layers"])
        mo["summary"] = {"n_recurrent_layers": nl, "frac_layers_primary": n_prim / nl, "frac_layers_secondary": n_sec / nl,
                         "mean_channel_frac_domK_eq_domV_plus1": sum(ch_frac) / nl,
                         "K_dominant_lag_hist": [sum(r["K"]["dominant_lag"] == l for r in mo["layers"]) for l in range(4)],
                         "V_dominant_lag_hist": [sum(r["V"]["dominant_lag"] == l for r in mo["layers"]) for l in range(4)],
                         "Q_dominant_lag_hist": [sum(r["Q"]["dominant_lag"] == l for r in mo["layers"]) for l in range(4)]}
        # head-norm presence and readout-norm weight magnitude per layer
        hn = []
        if key == "qwen35_2b":
            for L in m.model.layers:
                la = getattr(L, "linear_attn", None)
                if la is not None:
                    w = la.norm.weight.detach().float()
                    hn.append({"type": type(la.norm).__name__, "w_mean": w.mean().item(), "w_abs_mean": w.abs().mean().item(),
                               "w_std": w.std().item()})
        else:
            for L in m.model.layers:
                w = L.attn.o_norm.weight.detach().float()
                hn.append({"type": type(L.attn.o_norm).__name__, "w_mean": w.mean().item(),
                           "w_abs_mean": w.abs().mean().item(), "w_std": w.std().item()})
        mo["head_rmsnorm"] = {"present": len(hn) > 0, "per_layer": hn}
        out["models"][key] = mo
        print(key, mo["summary"], flush=True)
        del m
    wjson(a.out, "taps.json", out)


# ----------------------------------------------------------------------------------------------- ablate
# priority order: results are written after every arm, so a time-boxed run keeps the gate-critical arms
ARMS = ["orig", "K1_raw", "K0_raw", "L1proj_raw", "K1_dc", "K0_dc", "L1proj_dc"]


def apply_arm(key, m, arm, orig):
    """orig: list of cloned original conv weights per layer (full tensors). Modifies conv weights in place."""
    import torch
    for L, (W0s) in zip(conv_slices(key, m), orig):
        for nm in "QKV":
            w, sl = L[nm]
            w.data[sl] = W0s[nm]
    if arm == "orig":
        return
    for L in conv_slices(key, m):
        W = L["K"][0].shape[-1]
        plan = {"K": 1 if arm.startswith("K1") or arm.startswith("L1") else 0}
        if arm.startswith("L1proj"):
            plan.update({"Q": 0, "V": 0})
        for nm, lag in plan.items():
            w, sl = L[nm]
            blk = w.data[sl].clone()  # [C, 1, W]
            keep = blk[:, :, W - 1 - lag].clone()
            if arm.endswith("_dc"):
                keep = blk.sum(-1)  # single tap carrying the original DC gain
            new = torch.zeros_like(blk)
            new[:, :, W - 1 - lag] = keep
            w.data[sl] = new


def cmd_ablate(a):
    import torch
    torch.set_num_threads(a.threads)
    text, meta = wikitext_text()
    res = rjson(a.out, "ablate.json") if os.path.exists(os.path.join(a.out, "ablate.json")) else {}
    res["protocol"] = {"data": meta, "windows": a.windows, "ctx": 2048, "dtype": a.dtype,
                       "scoring": "non-overlapping 2048-token windows from the start of the joined test text, each "
                                  "scored on positions 1..2047 (65,504 predictions for 32 windows); no BOS added",
                       "arms": {"orig": "unmodified", "K1_raw": "K conv keeps only its lag-1 tap (raw value)",
                                "K1_dc": "K conv = single lag-1 tap set to the channel's DC gain (sum of taps)",
                                "K0_raw": "control: K keeps only its lag-0 tap (raw)", "K0_dc": "control: K single lag-0 tap = DC gain",
                                "L1proj_raw": "zero-param L1 projection: K lag-1 only, Q and V lag-0 only (raw taps)",
                                "L1proj_dc": "L1 projection with DC-gain taps"}}
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    for key in a.models.split(","):
        r = res.get(key, {})
        try:
            m, tok = load_any(key, a.work, dt)
        except Exception as ex:
            res[key] = {"error": scrub(repr(ex))[:400]}
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"][: a.windows * 2048]
        assert len(ids) == a.windows * 2048
        X = torch.tensor(ids).view(a.windows, 2048)
        r["tokens_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        orig = [{nm: L[nm][0].data[L[nm][1]].clone() for nm in "QKV"} for L in conv_slices(key, m)]
        # readout magnitude hook (orig arm only): RMS of the recurrent readout entering the head norm
        stats = {}
        for arm in ARMS:
            if arm in r.get("arms", {}) and not a.force:
                continue
            apply_arm(key, m, arm, orig)
            hooks = []
            if arm == "orig":
                norms = ([L.linear_attn.norm for L in m.model.layers if getattr(L, "linear_attn", None) is not None]
                         if key == "qwen35_2b" else [L.attn.o_norm for L in m.model.layers])
                for i, nmod in enumerate(norms):
                    def hk(mod, inp, i=i):
                        x = inp[0].float()
                        s = stats.setdefault(i, [0.0, 0])
                        s[0] += x.square().mean().item()
                        s[1] += 1
                    hooks.append(nmod.register_forward_pre_hook(hk))
            t0 = time.time()
            nll_sum, n = 0.0, 0
            per_win = []
            with torch.no_grad():
                for b in range(0, a.windows, a.batch):
                    xb = X[b:b + a.batch]
                    h = m.model(input_ids=xb).last_hidden_state
                    for i in range(xb.shape[0]):
                        nl = 0.0
                        for c in range(0, 2047, 512):  # chunked LM head (Qwen vocab 248k)
                            lg = m.lm_head(h[i, c:min(c + 512, 2047)]).float()
                            nl += torch.nn.functional.cross_entropy(lg, xb[i, c + 1:min(c + 513, 2048)], reduction="sum").item()
                        per_win.append(nl / 2047)
                        nll_sum += nl
                        n += 2047
            for hh in hooks:
                hh.remove()
            r.setdefault("arms", {})[arm] = {"nll": nll_sum / n, "ppl": math.exp(nll_sum / n), "n_pred": n,
                                             "per_window_nll": per_win, "seconds": time.time() - t0}
            if arm == "orig":
                r["readout_rms_into_head_norm"] = {str(i): math.sqrt(s[0] / s[1]) for i, s in stats.items()}
            print(key, arm, round(math.exp(nll_sum / n), 4), round(time.time() - t0, 1), "s", flush=True)
            res[key] = r
            wjson(a.out, "ablate.json", res)
        apply_arm(key, m, "orig", orig)
        base = r["arms"]["orig"]["ppl"]
        for arm in ARMS[1:]:
            ar = r["arms"][arm]
            ar["rel_ppl_vs_orig"] = ar["ppl"] / base - 1
            d = [x - y for x, y in zip(ar["per_window_nll"], r["arms"]["orig"]["per_window_nll"])]
            ar["paired_window_dnll_mean"] = sum(d) / len(d)
            ar["paired_window_bootstrap95_rel_ppl"] = boot_ci(d, base_nll=r["arms"]["orig"]["nll"])
        res[key] = r
        wjson(a.out, "ablate.json", res)
        del m


def boot_ci(d, base_nll, B=10000, seed=0):
    import random
    rnd = random.Random(seed)
    n = len(d)
    ms = sorted(sum(d[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [math.exp(ms[int(0.025 * B)]) - 1, math.exp(ms[int(0.975 * B)]) - 1]


# ----------------------------------------------------------------------------------------------- torch decode (pure GDN)
def cmd_torch_decode(a):
    import torch
    out = {"note": "fla GatedDeltaNet-pure 1.3B in PyTorch CPU (FP32 weights; fla Triton kernels replaced by fla's own "
                   "naive PyTorch reference ops). Recurrence op (incl. L2 norm, gate, beta) and short-conv are timed with "
                   "perf_counter inside the patched functions; f_state = (t_op + t_conv) / t_token. Not a production "
                   "runtime: framework overhead inflates non-state time per op, Python per-op cost inflates state.",
           "runs": {}}
    for key in ["gdn_pure_1p3b"]:
        m, tok = load_any(key, a.work, torch.float32)
        text, _ = wikitext_text()
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"][:2048]])
        for th in [4, 1]:
            torch.set_num_threads(th)
            rr = []
            for r in range(a.rounds):
                with torch.no_grad():
                    o = m(input_ids=ids, use_cache=True)
                    pkv = o.past_key_values
                    nxt = o.logits[:, -1:].argmax(-1)
                    _T.update(op=0.0, conv=0.0, on=True)
                    t0 = time.perf_counter()
                    for _ in range(a.decode):
                        o = m(input_ids=nxt, past_key_values=pkv, use_cache=True)
                        pkv = o.past_key_values
                        nxt = o.logits[:, -1:].argmax(-1)
                    tt = time.perf_counter() - t0
                    _T["on"] = False
                rr.append({"ms_per_tok": 1e3 * tt / a.decode, "op_ms_per_tok": 1e3 * _T["op"] / a.decode,
                           "conv_ms_per_tok": 1e3 * _T["conv"] / a.decode,
                           "f_state": (_T["op"] + _T["conv"]) / tt})
                print(key, th, rr[-1], flush=True)
            out["runs"][f"{key}_{th}T"] = {"rounds": rr, "f_state_median": median([x["f_state"] for x in rr]),
                                           "ms_per_tok_median": median([x["ms_per_tok"] for x in rr])}
        del m
    wjson(a.out, "torch_decode_gdn.json", out)


# ----------------------------------------------------------------------------------------------- rss
def cmd_rss(a):
    """Peak RSS of llama-batched-bench with N parallel sequences at prompt P: slope = per-session bytes."""
    out = {"note": "llama-batched-bench -npp P -ntg 32 -npl N, -c N*(P+32), -fa on, Q8_0 weights (mmap), 4T; "
                   "peak RSS via /usr/bin/time -v. Recurrent state memory is allocated per sequence slot (n_seq_max=N).",
           "runs": []}
    for P, N in [(2048, 1), (2048, 4), (2048, 16), (8192, 1), (8192, 4)]:
        if True:
            c = N * (P + 32)
            rc, o, e = sh(f"/usr/bin/time -v {a.work}/llama.cpp/build/bin/llama-batched-bench -m {a.work}/gguf/qwen35-2b-q8_0.gguf "
                          f"-c {c} -b 2048 -ub 512 -npp {P} -ntg 32 -npl {N} -t 8 -fa on -kvu 2>&1")
            mm = re.search(r"Maximum resident set size \(kbytes\): (\d+)", o + e)
            kv = re.findall(r"llama_kv_cache: size = +([\d.]+) MiB", o)
            rs = re.findall(r"llama_memory_recurrent: size = +([\d.]+) MiB", o)
            cb = re.findall(r"CPU compute buffer size = +([\d.]+) MiB", o)
            ob = re.findall(r"CPU +output buffer size = +([\d.]+) MiB", o)
            out["runs"].append({"P": P, "N": N, "ctx": c, "rc": rc, "peak_rss_bytes": int(mm.group(1)) * 1024 if mm else None,
                                "kv_MiB": [float(x) for x in kv], "recurrent_MiB": [float(x) for x in rs],
                                "compute_buf_MiB": [float(x) for x in cb], "output_buf_MiB": [float(x) for x in ob],
                                "memory_log_lines": [scrub(l.strip()) for l in o.splitlines()
                                                     if re.search(r"llama_kv_cache: size|llama_memory_recurrent: size|buffer size =", l)],
                                "tail": scrub("\n".join(o.splitlines()[-6:])) if rc else None})
            print(out["runs"][-1], flush=True)
            wjson(a.out, "rss_llamacpp.json", out)


# ----------------------------------------------------------------------------------------------- gates
def amdahl(f, s):
    return 1.0 / (1.0 - f + f / s)


def capacity_sessions(budget, fixed, per_session):
    return max(0, int((budget - fixed) // per_session))


def capacity_table(fixed, kv_per_tok, ctxs, state_fp32, conv_fp32, other_per_session, meta_frac):
    """Return N sessions per state precision at each ctx. meta_frac: exponent metadata bytes per state byte (int formats)."""
    precisions = {"FP32": 4, "BF16": 2, "INT16": 2, "INT8": 1}
    rows = {}
    for ctx in ctxs:
        row = {}
        for p, b in precisions.items():
            st = state_fp32 * b / 4
            if p.startswith("INT"):
                # 1 exponent byte per (layer, head, d_v row): invariant to INT16 vs INT8 payload width
                st += (state_fp32 * 0.5) * meta_frac
            ps = kv_per_tok * ctx + st + conv_fp32 + other_per_session
            row[p] = {"per_session_MiB": ps / MIB, "state_MiB": st / MIB, "N": capacity_sessions(12 * GIB, fixed, ps)}
        row["ratio_INT16_vs_BF16"] = row["INT16"]["N"] / max(1, row["BF16"]["N"])
        row["ratio_INT8_vs_BF16"] = row["INT8"]["N"] / max(1, row["BF16"]["N"])
        st_pub = state_fp32 / 9.17
        n_pub = capacity_sessions(12 * GIB, fixed, kv_per_tok * ctx + st_pub + conv_fp32 + other_per_session)
        row["arXiv_2612_02307_9p17x"] = {"state_MiB": st_pub / MIB, "N": n_pub, "ratio_vs_BF16": n_pub / max(1, row["BF16"]["N"])}
        rows[str(ctx)] = row
    return rows


def gdn_param_count(a):
    """Exact parameter count of the FP32 m-a-p checkpoint from its safetensors index (total_size / 4 bytes)."""
    if a.gdn_params:
        return a.gdn_params
    idx = json.load(open(os.path.join(ckpt_dir(a.work, REPOS["gdn_pure_1p3b"]), "model.safetensors.index.json")))
    return idx["metadata"]["total_size"] / 4


def cmd_gates(a):
    g = {"preregistered": {
        "G_SPEED": "PASS iff S_real >= 1.30 (or S_inf >= 1.30 and s_real plausibly closes it) on >= 1 primary checkpoint at "
                   "4T batch-1; KILL if S_inf < 1.30 or S_real < 1.20 on BOTH primaries",
        "G_CAP": "PASS iff INT16/INT8 state gives >= 1.5x concurrent sessions in 12 GiB vs BF16/FP16 state on >= 1 primary; "
                 "KILL if even the upper bound is < 1.5x vs BF16/FP16",
        "G_L1_ANAT": "PASS iff K tap mass peaks at lag 1 relative to V in >= 70% of layers AND K-lag-1 projection <= +3.0% "
                     "PPL while K-lag-0 control degrades materially more; KILL if no relative K-vs-V lag-1 structure"}}
    mb = rjson(a.out, "microbench.json")["s_real"]
    sp = rjson(a.out, "speed_llamacpp.json")
    td = rjson(a.out, "torch_decode_gdn.json") if os.path.exists(os.path.join(a.out, "torch_decode_gdn.json")) else None
    speed = {}
    # Qwen: measured S_inf from the skip build; f_state = 1 - 1/S_inf
    for key in ["q8_0_4T", "q8_0_1T", "bf16_4T", "bf16_1T"]:
        if key not in sp["runs"]:
            continue
        s = sp["runs"][key]["summary"]
        S_inf = s["skip_state"]["paired_speedup_median"]
        f = s["skip_state"]["fraction_of_decode_median"]
        samp = sp.get("sampling_llama_completion_q8_0", {}).get(key.split("_")[-1], {}).get("sampling")
        samp_ms = samp["ms"] / samp["n"] if samp else 0.0
        base_ms = s["noskip"]["ms_per_tok_median"]  # same binary as the skip variants
        f_incl = f * base_ms / (base_ms + samp_ms)
        row = {"t_production_ms": s["full"]["ms_per_tok_median"], "t_noskip_ms": base_ms,
               "noskip_over_production": s["noskip_over_full_paired_median"], "sampling_ms_per_tok": samp_ms, "f_state": f,
               "f_state_incl_sampling": f_incl, "S_inf": 1 / (1 - f_incl)}
        for nm in ["s_real_fma_on_4T_real_layers", "s_opt_fma_on_4T_max_over_sizes"]:
            sr = mb["qwen"][nm]
            row["S_real_" + nm] = amdahl(f_incl, sr)
            row[nm] = sr
        for v in ["skip_attn", "skip_head", "skip_proj", "skip_gdn"]:
            if v in s:
                row["f_" + v[5:]] = s[v]["fraction_of_decode_median"]
        speed["qwen35_2b_" + key] = row
    # pure GDN: (i) composed bound = microbench FP32 state time at the real shape / (llama.cpp-class non-state time scaled
    # by weight bytes from the Qwen Q8_0 4T run); (ii) PyTorch FP32 instrumented decode.
    mbrows = rjson(a.out, "microbench.json")["rows"]
    P_gdn = gdn_param_count(a)
    P_gdn_read = P_gdn - 32000 * 2048  # untied input embedding is a row lookup, not streamed per token
    for th in ["4T", "1T"]:
        qrun = sp["runs"].get(f"q8_0_{th}")
        if not qrun:
            continue
        qs = qrun["summary"]
        f_attn = sp["runs"]["q8_0_4T"]["summary"].get("skip_attn", {}).get("fraction_of_decode_median", 0.0)
        t_q = qs["noskip"]["ms_per_tok_median"]
        # optimistic for the state branch: drop Qwen's attention time, scale the rest by weight bytes streamed per token
        t_rest = t_q * (1 - qs["skip_state"]["fraction_of_decode_median"] - f_attn) * P_gdn_read / qrun["meta"]["model_n_params"]
        hot = next(r["fp32_ms"] for r in mbrows if r["shape"] == "gdn" and r["is_real_shape"] and r["ffp_contract"] == "fast" and r["threads"] == th)
        big = max((r for r in mbrows if r["shape"] == "gdn" and r["ffp_contract"] == "fast" and r["threads"] == th),
                  key=lambda r: r["layers"])
        cold = big["fp32_ms"] * SHAPES["gdn"]["real_layers"] / big["layers"]
        t_state = max(hot, cold)
        f = t_state / (t_state + t_rest)
        speed["gdn_pure_1p3b_composed_q8_0_" + th] = {
            "t_state_ms_hot_real_shape": hot, "t_state_ms_cold_scaled": cold, "t_state_ms_used": t_state,
            "t_nonstate_ms_scaled_from_qwen": t_rest, "f_state": f, "S_inf": 1 / (1 - f),
            "S_real_s_real": amdahl(f, mb["gdn"]["s_real_fma_on_4T_real_layers"]),
            "S_real_s_opt": amdahl(f, mb["gdn"]["s_opt_fma_on_4T_max_over_sizes"]),
            "s_real": mb["gdn"]["s_real_fma_on_4T_real_layers"], "s_opt": mb["gdn"]["s_opt_fma_on_4T_max_over_sizes"],
            "params_gdn_total": P_gdn, "params_gdn_streamed_per_token": P_gdn_read, "params_qwen": qrun["meta"]["model_n_params"],
            "f_attn_qwen_removed": f_attn,
            "label": "OPTIMISTIC composed bound (no llama.cpp loader for fla GatedDeltaNet): state time = max(hot real-shape, "
                     "cold-scaled) M12-style FP32 C kernel at 24x8x256x256; non-state = Qwen3.5 Q8_0 measured non-state, "
                     "non-attention ms scaled by weight params streamed per token"}
    if td:
        for k, v in td["runs"].items():
            f = v["f_state_median"]
            speed["gdn_pure_1p3b_torch_fp32_" + k.split("_")[-1]] = {
                "f_state": f, "S_inf": 1 / (1 - f), "ms_per_tok": v["ms_per_tok_median"],
                "S_real_s_real": amdahl(f, mb["gdn"]["s_real_fma_on_4T_real_layers"]),
                "S_real_s_opt": amdahl(f, mb["gdn"]["s_opt_fma_on_4T_max_over_sizes"]),
                "label": "PyTorch FP32 instrumented decode (non-production runtime)"}
    g["speed"] = speed
    prim_q = speed.get("qwen35_2b_q8_0_4T", {})
    prim_g = speed.get("gdn_pure_1p3b_composed_q8_0_4T", {})

    def best(row):
        return max(row.get("S_real_s_real_fma_on_4T_real_layers", 0), row.get("S_real_s_opt_fma_on_4T_max_over_sizes", 0),
                   row.get("S_real_s_real", 0), row.get("S_real_s_opt", 0))
    pass_any = any(best(r) >= 1.30 for r in [prim_q, prim_g] if r)
    kill_both = all((r.get("S_inf", 0) < 1.30 or best(r) < 1.20) for r in [prim_q, prim_g] if r)
    g["G_SPEED"] = {"verdict": "PASS" if pass_any else ("KILL" if kill_both else "INCONCLUSIVE"),
                    "qwen_q8_0_4T": {"S_inf": prim_q.get("S_inf"), "S_real_best": best(prim_q) if prim_q else None},
                    "gdn_composed_4T": {"S_inf": prim_g.get("S_inf"), "S_real_best": best(prim_g) if prim_g else None},
                    "torch_fp32_gdn_4T_supporting": speed.get("gdn_pure_1p3b_torch_fp32_4T")}
    # capacity
    rss = rjson(a.out, "rss_llamacpp.json")
    hp = json.load(open(os.path.join(ckpt_dir(a.work, REPOS["qwen35_2b"]), "config.json")))["text_config"]
    n_full = hp["layer_types"].count("full_attention")
    n_lin = hp["layer_types"].count("linear_attention")
    kv_per_tok = n_full * 2 * hp["num_key_value_heads"] * hp["head_dim"] * 2  # F16 K+V
    st_q = n_lin * hp["linear_num_value_heads"] * hp["linear_key_head_dim"] * hp["linear_value_head_dim"] * 4
    conv_dim = 2 * hp["linear_num_key_heads"] * hp["linear_key_head_dim"] + hp["linear_num_value_heads"] * hp["linear_value_head_dim"]
    conv_q = n_lin * conv_dim * (hp["linear_conv_kernel_dim"] - 1) * 4
    runs = [r for r in rss["runs"] if r["peak_rss_bytes"]]
    # fixed = RSS at N=1 minus one session's (KV + state); per-session non-state overhead from the measured slope
    def at(P, N):
        return next((r for r in runs if r["P"] == P and r["N"] == N), None)
    cap = {"assumptions": {"budget_bytes": 12 * GIB, "kv_dtype": "F16 (llama.cpp default)", "kv_bytes_per_token": kv_per_tok,
                           "qwen_state_fp32_bytes": st_q, "qwen_conv_state_fp32_bytes": conv_q,
                           "int_exponent_metadata": "1 byte per (layer, head, row of d_v) = 1/(d_k*bytes) of state; "
                                                    "plus 64 B alignment, negligible",
                           "upper_bound": "weights/runtime shared across sessions; state, conv state, KV, per-sequence "
                                          "logits/output buffer per session; allocator slack taken from measured slope"}}
    r1, r16 = at(2048, 1), at(2048, 16)
    slope = (r16["peak_rss_bytes"] - r1["peak_rss_bytes"]) / 15 if (r1 and r16) else None
    per_sess_known = kv_per_tok * (2048 + 32) + st_q + conv_q
    other_per_session = max(0.0, slope - per_sess_known) if slope else 0.0
    fixed = r1["peak_rss_bytes"] - per_sess_known - other_per_session if r1 else None
    cap["measured"] = {"rss_N1_P2048": r1 and r1["peak_rss_bytes"], "rss_N16_P2048": r16 and r16["peak_rss_bytes"],
                       "slope_bytes_per_session": slope, "known_per_session_bytes": per_sess_known,
                       "other_per_session_bytes": other_per_session, "fixed_bytes": fixed}
    meta_q = 1.0 / (hp["linear_key_head_dim"] * 2)
    cap["qwen35_2b"] = capacity_table(fixed, kv_per_tok, [2048, 4096, 8192, 16384], st_q, conv_q, other_per_session, meta_q)
    # pure GDN: 24 layers x 8 heads x 256 x 256; conv q,k,v 3 x 2048 x 3; no KV. Weights at Q8_0-equivalent
    # (8.5 bits/param) + the Qwen-measured runtime overhead (fixed minus Qwen Q8_0 weight bytes).
    st_g = 24 * 8 * 256 * 256 * 4
    conv_g = 24 * 3 * 2048 * 3 * 4
    qwen_w = rjson(a.out, "speed_llamacpp.json")["runs"]["q8_0_4T"]["meta"]["model_size"]
    gdn_w = gdn_param_count(a) * 8.5 / 8
    fixed_g = fixed - qwen_w + gdn_w
    other_g = other_per_session - (248320 - 32000) * 4 if other_per_session else 0.0  # smaller vocab logits
    cap["gdn_pure_1p3b"] = capacity_table(fixed_g, 0, [2048], st_g, conv_g, max(0.0, other_g), 1.0 / (256 * 2))
    cap["gdn_pure_1p3b"]["note"] = "no llama.cpp loader: fixed = Qwen-measured runtime overhead + Q8_0-equivalent GDN weights"

    def best_ratio(tab):
        return max(max(r["ratio_INT16_vs_BF16"], r["ratio_INT8_vs_BF16"]) for k, r in tab.items() if k != "note")
    rq, rg = best_ratio(cap["qwen35_2b"]), best_ratio(cap["gdn_pure_1p3b"])
    g["capacity"] = cap
    g["G_CAP"] = {"verdict": "PASS" if max(rq, rg) >= 1.5 else "KILL", "best_ratio_vs_BF16_qwen": rq,
                  "best_ratio_vs_BF16_gdn": rg,
                  "best_INT16_ratio_vs_BF16": max(r["ratio_INT16_vs_BF16"] for t in [cap["qwen35_2b"], cap["gdn_pure_1p3b"]]
                                                  for k, r in t.items() if k != "note")}
    # L1 anatomy
    taps = rjson(a.out, "taps.json")
    abl = rjson(a.out, "ablate.json")
    anat = {}
    for key in REPOS:
        t = taps["models"].get(key, {})
        ab = abl.get(key, {}).get("arms", {})
        if "summary" not in t:
            anat[key] = {"error": t.get("error", "missing")}
            continue
        k1 = min((ab[x]["rel_ppl_vs_orig"] for x in ["K1_raw", "K1_dc"] if x in ab and "rel_ppl_vs_orig" in ab[x]), default=None)
        k1_arm = min((x for x in ["K1_raw", "K1_dc"] if x in ab and "rel_ppl_vs_orig" in ab[x]),
                     key=lambda x: ab[x]["rel_ppl_vs_orig"], default=None)
        k0 = ab.get(k1_arm.replace("K1", "K0"), {}).get("rel_ppl_vs_orig") if k1_arm else None
        frac = t["summary"]["frac_layers_primary"]
        Ls = t["layers"]
        obs = {  # not part of the pre-registered gate: where does the relative lag-1 structure actually sit?
            "frac_layers_domK_eq_domQ_plus1": sum(r["K"]["dominant_lag"] == r["Q"]["dominant_lag"] + 1 for r in Ls) / len(Ls),
            "frac_layers_domK_eq_1": sum(r["K"]["dominant_lag"] == 1 for r in Ls) / len(Ls),
            "frac_layers_domV_eq_1": sum(r["V"]["dominant_lag"] == 1 for r in Ls) / len(Ls),
            "mean_energy_lag1": {nm: sum(r[nm]["energy_per_lag"][1] for r in Ls) / len(Ls) for nm in "QKV"},
            "mean_energy_lag0": {nm: sum(r[nm]["energy_per_lag"][0] for r in Ls) / len(Ls) for nm in "QKV"},
            "mean_meanlag": {nm: sum(r[nm]["mean_lag_energy"] for r in Ls) / len(Ls) for nm in "QKV"}}
        anat[key] = {"frac_layers_K_lag1_rel_V_primary": frac, "frac_layers_secondary": t["summary"]["frac_layers_secondary"],
                     "best_K1_arm": k1_arm, "K1_rel_ppl": k1, "matched_K0_rel_ppl": k0,
                     "L1proj_raw_rel_ppl": ab.get("L1proj_raw", {}).get("rel_ppl_vs_orig"),
                     "L1proj_dc_rel_ppl": ab.get("L1proj_dc", {}).get("rel_ppl_vs_orig"),
                     "orig_ppl": ab.get("orig", {}).get("ppl"), "observation_non_gate": obs,
                     "arms_completed": sorted(ab),
                     "pass": bool(frac >= 0.70 and k1 is not None and k1 <= 0.03 and k0 is not None and k0 > k1 + 0.01)}
    g["L1_anatomy"] = anat
    g["G_L1_ANAT"] = {"verdict": "PASS" if any(v.get("pass") for v in anat.values()) else "KILL",
                      "per_model_pass": {k: v.get("pass") for k, v in anat.items()},
                      "materially_more_threshold": "K0 control rel PPL > K1 rel PPL + 1.0 pp"}
    wjson(a.out, "gates.json", g)


# ----------------------------------------------------------------------------------------------- manifest
def deliverables(root):
    files = set()
    for pat in DELIVERABLE_GLOBS:
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            if os.path.isfile(p) and not p.endswith("manifest.json"):
                files.add(os.path.relpath(p, root))
    return sorted(files)


def leak_scan(root, files):
    bad = []
    for f in files:
        try:
            s = open(os.path.join(root, f), errors="ignore").read()
        except Exception:
            continue
        for pat in ["/Users/", "/home/"]:
            if pat in s and not f.endswith(".py") and not f.endswith(".md"):
                bad.append((f, pat))
            elif pat in s and (f.endswith(".py") or f.endswith(".md")):
                # allowed only inside the leak-scan literal itself / regex in this tool
                lines = [l for l in s.splitlines() if pat in l and "leak" not in l and "scrub" not in l
                         and "FORBIDDEN" not in l and "home|Users" not in l and '"/Users/", "/home/"' not in l]
                if lines:
                    bad.append((f, pat))
    return bad


def cmd_manifest(a):
    root = a.root
    files = deliverables(root)
    man = {"files": {f: {"sha256": sha256_file(os.path.join(root, f)), "bytes": os.path.getsize(os.path.join(root, f))}
                     for f in files}}
    man["forbidden_weight_files"] = [f for f in files if f.endswith(FORBIDDEN_EXT)]
    man["path_leaks"] = leak_scan(root, files)
    p = os.path.join(root, "results/t2a_pretrained_screen/manifest.json")
    json.dump(man, open(p, "w"), indent=1)
    print("manifest", len(files), "files; forbidden", len(man["forbidden_weight_files"]), "leaks", len(man["path_leaks"]))


def cmd_verify_manifest(a):
    root = a.root
    man = json.load(open(os.path.join(root, "results/t2a_pretrained_screen/manifest.json")))
    files = deliverables(root)
    mism = [f for f, v in man["files"].items()
            if not os.path.exists(os.path.join(root, f)) or sha256_file(os.path.join(root, f)) != v["sha256"]]
    missing = [f for f in files if f not in man["files"]]
    forb = [f for f in files if f.endswith(FORBIDDEN_EXT)]
    leaks = leak_scan(root, files)
    rep = {"files": len(man["files"]), "mismatches": mism, "unlisted": missing, "forbidden": forb, "leaks": leaks}
    print(json.dumps(rep, indent=1))
    ok = not (mism or missing or forb or leaks)
    print("VERIFY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------------------------- selftest
def cmd_selftest(a):
    import torch
    assert abs(amdahl(0.231, 1e9) - 1.30) < 0.005  # Astra: deleting recurrence needs f > 23.1% for 1.30x
    assert abs(1 / (1 - 0.489 + 0.489 / 1.893) - 1.30) < 0.005  # Astra: f >= 48.9% at M12's 1.893x
    assert lag_of_tap(3, 4) == 0 and lag_of_tap(2, 4) == 1 and lag_of_tap(0, 4) == 3
    w = torch.zeros(4, 4)
    w[:, 2] = 1.0  # all energy on weight index 2 -> lag 1
    st = tap_stats(w)
    assert st["dominant_lag"] == 1 and abs(st["energy_per_lag"][1] - 1) < 1e-6 and abs(st["mean_lag_energy"] - 1) < 1e-6
    assert capacity_sessions(12 * GIB, 2 * GIB, 100 * MIB) == 102
    print("selftest PASS")
    if a.out:
        wjson(a.out, "selftest.json", {"pass": True, "checks": ["amdahl 23.1%", "amdahl 48.9%@1.893", "lag_of_tap",
                                                                "tap_stats lag-1", "capacity_sessions"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="verify-manifest")  # bare --verify-manifest works
    ap.add_argument("--work", default=os.path.expanduser("~/t2a"))
    ap.add_argument("--out", default="results/t2a_pretrained_screen")
    ap.add_argument("--root", default=".")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--models", default=",".join(REPOS))
    ap.add_argument("--gdn-params", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    a = ap.parse_args()
    if a.verify_manifest or a.cmd == "verify-manifest":
        return cmd_verify_manifest(a)
    {"inventory": cmd_inventory, "microbench": cmd_microbench, "parity": cmd_parity, "speed": cmd_speed,
     "torch-decode": cmd_torch_decode, "rss": cmd_rss, "taps": cmd_taps, "ablate": cmd_ablate, "gates": cmd_gates,
     "manifest": cmd_manifest, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
