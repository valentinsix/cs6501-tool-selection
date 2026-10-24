# BFCL error-analysis summary

Source: `results/bfcl_v12-r16-e2.json`

## Evaluation accuracy

| Category | N | Accuracy | Tool selection | Args given tool |
|---|---:|---:|---:|---:|
| multiple | 200 | 90.5% | 99.5% | 91.0% |
| live_multiple | 1053 | 71.0% | 93.2% | 76.2% |

## Official errors

| Error | Count |
|---|---:|
| wrong_values | 231 |
| wrong_tool | 32 |
| multiple_calls | 21 |
| no_call | 18 |
| missing_args | 14 |
| extra_args | 6 |
| hallucinated_tool | 2 |

## Suggested root causes

These are heuristic suggestions and require confirmation from the review sample.

| Suggested category | Count |
|---|---:|
| location | 57 |
| date_time | 56 |
| value_mismatch_unresolved | 39 |
| tool_selection | 32 |
| call_count | 21 |
| numeric_unit | 20 |
| no_call | 18 |
| enum_alias | 18 |
| missing_argument | 14 |
| literal_copy_or_normalization | 10 |
| schema_semantics | 10 |
| default_inference | 10 |
| list_structure | 7 |
| extra_argument | 6 |
| default_or_boolean | 4 |
| hallucinated_tool | 2 |

## Scope

- Total errors: 324
- Errors by BFCL category: multiple=19, live_multiple=305
- Comparison models: `base-0.8b`, `v1-r16-e2`, `v12-r16-e2`, `base-9b-fp8`

Review `review_examples.md`, then fill `reviewer_category` in `review_sample.csv`.
Do not treat suggested-category counts as final until the sample has been checked.
