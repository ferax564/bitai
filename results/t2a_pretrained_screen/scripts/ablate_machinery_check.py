"""Post-hoc check of the ablation machinery on DeltaNet window 0: orig -> K1_raw -> orig must reproduce the recorded
per-window NLLs exactly (weights restored bit-exactly; same forward). Writes out/ablate_machinery_check.json."""
import json, sys, torch
sys.path.insert(0, ".")
import bench_t2a_pretrained_screen as T
torch.set_num_threads(8)
rec = json.load(open("out/ablate.json"))["deltanet_1p3b"]["arms"]
m, tok = T.load_any("deltanet_1p3b", ".", torch.float32)
text, _ = T.wikitext_text()
x = torch.tensor(tok(text, add_special_tokens=False)["input_ids"][:2048]).view(1, 2048)
orig = [{nm: L[nm][0].data[L[nm][1]].clone() for nm in "QKV"} for L in T.conv_slices("deltanet_1p3b", m)]
def nll():
    with torch.no_grad():
        h = m.model(input_ids=x).last_hidden_state
        return torch.nn.functional.cross_entropy(m.lm_head(h[0, :-1]).float(), x[0, 1:], reduction="sum").item() / 2047
out = {}
for arm in ["orig", "K1_raw", "orig"]:
    T.apply_arm("deltanet_1p3b", m, arm, orig)
    v = nll()
    out.setdefault(arm, []).append({"window0_nll": v, "recorded": rec[arm]["per_window_nll"][0], "abs_diff": abs(v - rec[arm]["per_window_nll"][0])})
L0 = T.conv_slices("deltanet_1p3b", m)[0]
out["weights_restored_bit_exact"] = all(torch.equal(L[nm][0].data[L[nm][1]], o[nm]) for L, o in zip(T.conv_slices("deltanet_1p3b", m), orig) for nm in "QKV")
T.apply_arm("deltanet_1p3b", m, "K1_raw", orig)
w = L0["K"][0].data[:, 0, :]
out["K1_raw_layer0_nonzero_tap_indices"] = sorted(set(torch.nonzero(w)[:, 1].tolist()))
out["K1_raw_layer0_Q_V_unchanged"] = torch.equal(L0["Q"][0].data, orig[0]["Q"]) and torch.equal(L0["V"][0].data, orig[0]["V"])
json.dump(out, open("out/ablate_machinery_check.json", "w"), indent=1)
print(out)
