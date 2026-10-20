#!/usr/bin/env bash
# Fetch BFCL v4 eval files (questions + possible answers) into data/bfcl. Multiple / Live Multiple
# are the main eval (and used for decontaminating training data); the rest are transfer checks.
set -euo pipefail
REV=${BFCL_REV:-6ea57973c7a6097fd7c5915698c54c17c5b1b6c8}  # pinned gorilla commit
BASE=https://raw.githubusercontent.com/ShishirPatil/gorilla/$REV/berkeley-function-call-leaderboard/bfcl_eval/data
OUT=${1:-data/bfcl}
mkdir -p "$OUT/possible_answer"
for cat in multiple live_multiple simple_python live_simple parallel parallel_multiple live_parallel \
           live_parallel_multiple irrelevance live_irrelevance live_relevance; do
  curl -sfL "$BASE/BFCL_v4_$cat.json" -o "$OUT/BFCL_v4_$cat.json"
  case $cat in *irrelevance|*relevance) continue;; esac  # no ground truth: scored on call / no call
  curl -sfL "$BASE/possible_answer/BFCL_v4_$cat.json" -o "$OUT/possible_answer/BFCL_v4_$cat.json"
done
wc -l "$OUT"/BFCL_v4_*.json
