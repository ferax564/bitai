import sys, json, torch
sys.path.insert(0, ".")
import bench_t2a_pretrained_screen as T
from transformers import AutoModelForCausalLM
from safetensors import safe_open
import glob
T.patch_fla_cpu()
for key in ["gdn_pure_1p3b", "deltanet_1p3b"]:
    p = T.ckpt_dir(".", T.REPOS[key])
    m, info = AutoModelForCausalLM.from_pretrained(p, output_loading_info=True)
    print(key, {k: v[:8] if isinstance(v, list) else v for k, v in info.items() if v})
    ck = set()
    for f in glob.glob(p + "/*.safetensors"):
        with safe_open(f, "pt") as s: ck |= set(s.keys())
    ms = set(m.state_dict().keys())
    print(" ckpt-only", sorted(ck - ms)[:10], " model-only", sorted(ms - ck)[:10])
    L = m.model.layers[0].attn
    print(" attrs", {a: getattr(L, a, None) for a in ["allow_neg_eigval", "mode", "use_gate", "num_v_heads", "head_k_dim", "head_v_dim"]})
    if hasattr(L, "A_log"): print(" A_log", L.A_log.data[:4], "dt_bias", L.dt_bias.data[:4])
