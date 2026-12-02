#!/bin/bash
# Run a list of training jobs on one GPU, K at a time.
#   ./run_queue.sh <jobs.txt> <cuda_device> <K> <out_root>
# jobs.txt: one job per line: "<run_name> <train.py args...>"
# Jobs whose log already ends in "done" are skipped; unfinished ones resume
# from their last.pt.
JOBS=$1; DEV=$2; K=${3:-4}; ROOT=${4:-runs/sweep}
PY=${PY:-/data/maitree-tiamat/miniconda3/envs/navila/bin/python}
cd "$(dirname "$0")"
mkdir -p "$ROOT" logs
export CUDA_VISIBLE_DEVICES=$DEV
while read -r name args; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if grep -q '"kind": "\(done\|diverged\)"' "$ROOT/$name/log.jsonl" 2>/dev/null; then
    echo "skip $name (finished)"; continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$K" ]; do wait -n; done
  echo "$(date +%T) start $name"
  $PY train.py --out "$ROOT/$name" $args >> "logs/$(basename "$ROOT")_$name.log" 2>&1 &
done < "$JOBS"
wait
echo "$(date +%T) queue $JOBS finished"
