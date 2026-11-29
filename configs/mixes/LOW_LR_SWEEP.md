# Low-learning-rate seed sweep

After the V1/V2 mixture sweep finishes, select its best accuracy/capability tradeoff and train it
at learning rate `1e-4` with seeds 0, 1, and 2. This tests whether the improvement seen for V1
(84.0 at `1e-4`, one seed) transfers to mixed data and holds across seeds.

The launcher accepts one mixture key:

| Key | Mixture |
|---|---|
| `p10` | V1 + 10% V2 |
| `p25` | V1 + 25% V2 |
| `p50` | V1 + 50% V2 |
| `norm` | V1 + V2 normalization-only |

It deliberately refuses to submit until that mixture's original BFCL result exists. By default,
training and evaluation request one full A6000 through the `gpu` partition. Each training job is
limited to four hours and each dependent evaluation to two hours.

Example, if the 25% mixture is selected:

```bash
bash scripts/submit_low_lr_seed_sweep.sh p25
```

Override scheduling without editing the script when needed:

```bash
SLURM_PARTITION=gpu-mig SLURM_GRES=gpu:1 bash scripts/submit_low_lr_seed_sweep.sh p25
```
