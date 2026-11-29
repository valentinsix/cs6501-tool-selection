# xLAM public-data experiment

This pipeline converts Salesforce's `xlam-function-calling-60k` to the project's BFCL-style
training format. It validates every schema and gold call, rejects callable and oversized examples,
rejects duplicate tool names and unstated optional defaults, removes malformed schema defaults,
and decontaminates against BFCL v4 and V1/V2 using queries, names, descriptions, and exact schema
fingerprints. The nested 5K/10K subsets emphasize multi-tool single-call selection (60%), with 10%
single-tool calls, 20% parallel-multiple calls, and 10% parallel-same calls.

Raw data stays outside the repository; generated files go under the gitignored `data/gen/xlam/`.
The manifest records the source SHA-256, Hugging Face revision, repository, and CC-BY-4.0 license.

```bash
export XLAM_RAW=/scratch/$USER/datasets/xlam-function-calling-60k
python scripts/prepare_xlam.py \
  --raw "$XLAM_RAW/xlam_function_calling_60k.json"
```

Inspect `data/gen/xlam/manifest.json` before training. Start with `train_5k.jsonl`; combine it with
the winning V1/V2 mixture rather than replacing existing data. xLAM contains no no-tool examples,
so preserving V2 is necessary for irrelevance behavior. Compare 5K against 10K only after the 5K
run shows a benefit.


## A6000 sweep

The controlled sweep uses two epochs, LoRA rank 16, learning rate `1e-4`, and seed 0 for all runs:

| Run | Training data |
|---|---|
| `xlam5k-r16-lr1e4-e2` | xLAM 5K only |
| `xlam10k-r16-lr1e4-e2` | xLAM 10K only |
| `v1xlam5k-r16-lr1e4-e2` | V1 + xLAM 5K |
| `v1xlam10k-r16-lr1e4-e2` | V1 + xLAM 10K |

Training uses full A6000 GPUs. Dependent evaluation jobs use 24GB MIG slices by default because
BFCL evaluation does not need a full A6000. Submit all four with:

```bash
bash scripts/submit_xlam_sweep.sh
```
