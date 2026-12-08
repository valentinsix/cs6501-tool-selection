# BFCL error analysis

This analysis joins saved model predictions with the pinned BFCL v4 questions, tool schemas, and
accepted answers. It does **not** run a model and does not need a GPU.

Generate the v1+v2 report:

```bash
python scripts/analyze_errors.py \
  --results results/bfcl_v12-r16-e2.json \
  --out-dir analysis/error_analysis/v12-r16-e2
```

Outputs:

- `summary.md`: accuracy, official error counts, and provisional root-cause counts.
- `all_errors.csv`: every failed example joined to its request, gold answer, and prediction.
- `review_examples.md`: a small stratified sample of errors, easy to read.

`official_error` comes from the BFCL checker and `toolsel.eval_bfcl`. `suggested_category` is a
heuristic based on argument names, schemas, types, and values; it has not been manually verified.

To analyze another run, change both the results file and output directory. For example:

```bash
python scripts/analyze_errors.py \
  --results results/bfcl_v1-r16-e2.json \
  --out-dir analysis/error_analysis/v1-r16-e2
```
