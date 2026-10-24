# BFCL error-analysis summary

Source: `results/bfcl_v1-r16-e2.json`

## Evaluation accuracy

| Category | N | Accuracy | Tool selection | Args given tool |
|---|---:|---:|---:|---:|
| multiple | 200 | 92.5% | 100.0% | 92.5% |
| live_multiple | 1053 | 72.2% | 95.5% | 75.5% |

## Official errors

| Error | Count |
|---|---:|
| wrong_values | 241 |
| wrong_tool | 43 |
| extra_args | 13 |
| missing_args | 6 |
| multiple_calls | 4 |
| wrong_type | 1 |

## Suggested root causes

These are heuristic suggestions and require confirmation from the review sample.

| Suggested category | Count |
|---|---:|
| location | 88 |
| tool_selection | 43 |
| date_time | 41 |
| value_mismatch_unresolved | 38 |
| enum_alias | 20 |
| literal_copy_or_normalization | 16 |
| extra_argument | 13 |
| numeric_unit | 11 |
| default_inference | 11 |
| list_structure | 6 |
| missing_argument | 6 |
| default_or_boolean | 6 |
| schema_semantics | 4 |
| call_count | 4 |
| wrong_type | 1 |

## Scope

- Total errors: 308
- Errors by BFCL category: multiple=15, live_multiple=293
- Comparison models: `base-0.8b`, `v1-r16-e2`, `v12-r16-e2`, `base-9b-fp8`

Review `review_examples.md`, then fill `reviewer_category` in `review_sample.csv`.
Do not treat suggested-category counts as final until the sample has been checked.
