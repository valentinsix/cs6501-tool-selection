# Error taxonomy

## Official errors

These are assigned deterministically by the BFCL checker and evaluation code:

- `wrong_tool`, `hallucinated_tool`
- `wrong_values`, `missing_args`, `extra_args`, `wrong_type`
- `multiple_calls`, `wrong_call_count`
- `no_call`, `malformed`, `called_tool`

## Manual root causes

Use one primary category per error:

- `tool_selection`: selected an available but incorrect function.
- `hallucinated_tool`: called a function outside the candidate set.
- `missing_argument` / `extra_argument` / `wrong_type`: structural argument error.
- `call_count`: emitted the wrong number of calls.
- `no_call` / `malformed_output` / `should_abstain`: output-control error.
- `date_time`: date, time, timezone, or duration convention.
- `location`: location, address, origin/destination, or coordinate normalization.
- `enum_alias`: wrong schema enum or canonical spelling.
- `numeric_unit`: number, sign, percentage, or unit conversion.
- `list_structure`: incorrect list/object content, nesting, or grouping.
- `default_or_boolean`: boolean or default-value convention.
- `default_inference`: failed to infer an API default expected by the benchmark.
- `string_formatting`: punctuation/spacing representation of the same value.
- `literal_copy_or_normalization`: copied request text when the API expected normalization.
- `schema_semantics`: misunderstood what a parameter description requires.
- `ambiguous_gold`: model output is defensible and the accepted answer is unclear.
- `other`: none of the above; explain in reviewer notes.

The analysis script suggests these labels, but only `reviewer_category` is a human-confirmed label.
