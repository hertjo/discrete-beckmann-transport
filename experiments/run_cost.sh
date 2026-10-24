#!/usr/bin/env bash
# Table 4: one process per configuration (clean memory), a small trunk (width 256, 4 layers, batch 8) and a
# GPT-2-small-sized trunk (width 768, 12 layers, batch 4). Writes JSON lines to results/cost.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${DBT_RESULTS:-results}
mkdir -p "$OUT"
: > "$OUT/cost.jsonl"
for cfg in "256 4 8" "768 12 4"; do
  set -- $cfg
  for V in 4096 16384 50257; do
    for code in flat K=2 K=3; do
      "$PY" experiments/cost_benchmark.py "$V" "$1" "$2" "$3" "$code" | tee -a "$OUT/cost.jsonl"
    done
  done
done
