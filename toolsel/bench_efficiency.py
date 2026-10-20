"""Inference efficiency on BFCL Live Multiple prompts (same prompts as eval_bfcl).

  python -m toolsel.bench_efficiency --mode vllm --model M --out results/eff_vllm_<name>.json
  python -m toolsel.bench_efficiency --mode hf   --model M --out results/eff_hf_<name>.json

vllm: latency = one request at a time (batch 1, greedy, after warmup) -> p50/p90 seconds and
      output tokens per request; throughput = all prompts submitted at once -> requests/s, tokens/s.
hf:   peak GPU memory serving one request at a time with plain transformers in bf16
      (weights alone, and peak during generation). vLLM pre-allocates a fixed fraction of the GPU
      for its KV cache, so its own memory number is not informative.
Run each mode in its own process (slurm/bench_efficiency.sbatch does both).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time

from toolsel.eval_bfcl import load_category, split_question
from toolsel.format import render_prompt


def load_prompts(tok, bfcl_dir):
    prompts = []
    for q, _ in load_category(bfcl_dir, "live_multiple"):
        query, system = split_question(q)
        prompts.append(render_prompt(tok, query, q["function"], system))
    return prompts


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def bench_vllm(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=16384, seed=0, gpu_memory_utilization=args.gpu_mem,
              quantization=args.quantization, max_num_seqs=args.max_num_seqs,
              limit_mm_per_prompt={"image": 0, "video": 0})
    prompts = load_prompts(llm.get_tokenizer(), args.bfcl_dir)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    sample = random.Random(0).sample(prompts, args.n_latency + 5)
    for p in sample[:5]:  # warmup
        llm.generate([p], sp, use_tqdm=False)
    lat, out_toks, in_toks = [], [], []
    for p in sample[5:]:
        t0 = time.perf_counter()
        o = llm.generate([p], sp, use_tqdm=False)[0]
        lat.append(time.perf_counter() - t0)
        out_toks.append(len(o.outputs[0].token_ids))
        in_toks.append(len(o.prompt_token_ids))
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    gen = sum(len(o.outputs[0].token_ids) for o in outs)
    return {
        "latency_n": len(lat), "latency_p50_s": round(pct(lat, 0.5), 4),
        "latency_p90_s": round(pct(lat, 0.9), 4), "latency_mean_s": round(statistics.mean(lat), 4),
        "prompt_tokens_mean": round(statistics.mean(in_toks), 1),
        "output_tokens_mean": round(statistics.mean(out_toks), 1),
        "throughput_n": len(prompts), "throughput_seconds": round(dt, 2),
        "requests_per_s": round(len(prompts) / dt, 2), "output_tokens_per_s": round(gen / dt, 1),
    }


def bench_hf(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    torch.cuda.synchronize()
    weights_gb = torch.cuda.memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    prompts = load_prompts(tok, args.bfcl_dir)
    # the longest prompts bound the peak; a random sample gives the typical case
    sample = sorted(prompts, key=len)[-args.n_mem // 2:] + random.Random(0).sample(prompts, args.n_mem // 2)
    with torch.no_grad():
        for p in sample:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).to("cuda")
            model.generate(**ids, max_new_tokens=64, do_sample=False)
    return {"weights_gb": round(weights_gb, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
            "mem_n": len(sample)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vllm", "hf"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    ap.add_argument("--bfcl-dir", default="data/bfcl")
    ap.add_argument("--quantization")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--n-latency", type=int, default=100)
    ap.add_argument("--n-mem", type=int, default=20)
    args = ap.parse_args()
    res = bench_vllm(args) if args.mode == "vllm" else bench_hf(args)
    import torch
    res = {"model": args.model, "mode": args.mode, "quantization": args.quantization,
           "gpu": torch.cuda.get_device_name(0), **res}
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
