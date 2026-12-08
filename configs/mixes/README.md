# V1/V2 mixture

This run tests whether a smaller amount of V2 preserves V1's BFCL main
accuracy while adding V2's normalization, parallel-call, and abstention capabilities.

| Run name | Training data |
|---|---|
| `v1v2p10-r16-e2` | V1 + stratified 10% of V2 |

The percentage subsets are deterministic, stratified by V2 example type, and nested:
10% is contained in 25%, which is contained in 50%. Build them with:

```bash
$HOME/envs/toolsel/bin/python scripts/build_v2_mixes.py
```

Submit the training job and its dependent evaluation with:

```bash
bash scripts/submit_v2_mix_sweep.sh
```

The evaluation writes V1 validation, V2 validation, BFCL main, and BFCL transfer results under
`results/`. Checkpoints are written under `/scratch/$USER/cs6501/checkpoints/`.
