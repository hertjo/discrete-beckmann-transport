#!/usr/bin/env bash
# Every training run behind Table 2 (schedule rule) and Table 3 (coarse-to-fine against flat DBTM).
# V = 1,024 (32 clusters x 32 words), 30k steps per run. Finished runs (existing JSON) are skipped, so the script
# can be restarted. Set PY to choose the interpreter and JOBS for the number of parallel runs (default 2).
# STEPS and NSAMP override the training steps (30000) and evaluation samples (2000), e.g. for a smoke test:
#   STEPS=100 NSAMP=200 DBT_RESULTS=/tmp/dbt-smoke bash experiments/run_trained.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-2}
STEPS=${STEPS:-30000}
NSAMP=${NSAMP:-2000}
export DBT_RESULTS=${DBT_RESULTS:-$PWD/results}
mkdir -p "$DBT_RESULTS/runs/logs"

jobs_list() {
  # config            width seed ril tag
  for s in 0 1 2; do
    echo "flat:a=1          64 $s 0 _std"
    echo "flat:a=1.497      64 $s 0 _std"
  done
  echo "c2f:a=1,1          96 0 0 _std"
  echo "c2f:a=1.924,1.091  96 0 0 _std"
  echo "flat:a=1           64 0 1 _ril"
  echo "flat:a=1.497       64 0 1 _ril"
  echo "c2f:a=1,1          96 0 1 _ril"
  echo "c2f:a=1.924,1.091  96 0 1 _ril"
}

run_one() {
  local cfg=$1 d=$2 seed=$3 ril=$4 tag=$5
  local stem; stem="$(echo "$cfg" | sed -e 's/:/_/' -e 's/=//' -e 's/,/-/')_V1024_d${d}_L8_s${seed}${tag}"
  [[ -f "$DBT_RESULTS/runs/${stem}.json" ]] && return 0
  "$PY" experiments/train.py --config "$cfg" --d "$d" --seed "$seed" --ril "$ril" --steps "$STEPS" --nsamp "$NSAMP" --tag "$tag" --save \
    > "$DBT_RESULTS/runs/logs/${stem}.log" 2>&1 || { echo "failed ${stem} (see runs/logs)"; return 1; }
  echo "done ${stem}"
}
export -f run_one
export PY STEPS NSAMP
jobs_list | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
"$PY" experiments/tables.py
