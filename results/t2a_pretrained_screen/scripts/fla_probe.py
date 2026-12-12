import torch, time, fla, sys
from transformers import AutoModelForCausalLM
p = sys.argv[1]
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32)
print(type(m).__name__)
print(m.model.layers[0])
x = torch.randint(0, 32000, (1, 80))
try:
    with torch.no_grad(): out = m(x)
    print("forward ok", out.logits.shape)
except Exception as e:
    import traceback; traceback.print_exc()
