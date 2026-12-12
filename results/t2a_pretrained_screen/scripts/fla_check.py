import sys, torch, math, time
sys.path.insert(0, ".")
import bench_t2a_pretrained_screen as T
torch.set_num_threads(8)
key = sys.argv[1]
m, tok = T.load_any(key, ".", torch.float32)
text, _ = T.wikitext_text()
ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"][:2048]])
t0 = time.time()
with torch.no_grad():
    lg = m(input_ids=ids).logits[0]
nll = torch.nn.functional.cross_entropy(lg[:-1].float(), ids[0, 1:]).item()
print(key, "ppl2048", math.exp(nll), "sec", time.time() - t0)
# prefill 100 via chunk path then step-decode 20 tokens vs full-sequence logits
with torch.no_grad():
    o = m(input_ids=ids[:, :100], use_cache=True); pkv = o.past_key_values
    errs = []
    for t in range(100, 120):
        o = m(input_ids=ids[:, t:t+1], past_key_values=pkv, use_cache=True); pkv = o.past_key_values
        errs.append(((o.logits[0, -1] - lg[t]).abs().max() / lg[t].abs().max()).item())
print("decode-vs-full max rel err", max(errs))
print(T.impulse_lag_check(key, m))
