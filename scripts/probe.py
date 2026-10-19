"""One-off environment probe: model structure for LoRA targets, template tokens, teacher fit."""
import collections
import json
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, ".")
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
print("eos", repr(tok.eos_token), "pad", repr(tok.pad_token), "im_end id", tok.convert_tokens_to_ids("<|im_end|>"))
m = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16)
kinds = collections.Counter()
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear):
        parts = name.split(".")
        scope = "visual" if "visual" in name else ("lm" if "language_model" in name else "other")
        kinds[(scope, parts[-2] if parts[-1].isdigit() else parts[-1])] += 1
for (scope, leaf), n in sorted(kinds.items()):
    print(f"  linear {scope:6s} {leaf:20s} x{n}")
print("example names:", [n for n, mm in m.named_modules() if isinstance(mm, torch.nn.Linear) and "language_model" in n][:12])
print("params total", sum(p.numel() for p in m.parameters()) / 1e6, "M")
del m

if __name__ != "__main__":  # vLLM spawns workers that re-import this file
    sys.exit(0)
from toolsel.data.teacher import Teacher
from toolsel.data.pipeline import FAMILY_JS, FAMILY_PROMPT
t = Teacher("Qwen/Qwen3.5-9B", max_model_len=8192, gpu_memory_utilization=0.92)
outs = t.generate_json([FAMILY_PROMPT.format(domain="travel", service="flight booking", variant=1, k=4,
                                             naming="snake_case verbs")], FAMILY_JS, max_tokens=3072)
print(json.dumps(outs[0], indent=1)[:3000])
tools = outs[0]["functions"]
print("solve:", t.solve(["I need to fly from Boston to Denver on 2026-11-02, what options are there?"], [tools]))
print("PROBE_DONE")
