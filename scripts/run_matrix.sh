#!/usr/bin/env bash
# Train and evaluate every (dataset, animal) of an experiment, one after another. Resumable: a run
# that finished is skipped, a run that stopped continues from its last checkpoint.
#     bash scripts/run_matrix.sh lean_final            # all datasets and animals
#     bash scripts/run_matrix.sh lean_final canonical  # one dataset
set -euo pipefail
EXP="$1"; ONLY="${2:-}"
cd "$(dirname "$0")/.."
. scripts/runpod/env.sh
read -r -a DATASETS <<<"$(python -c "from hermes_maia.config import load_experiment as l; print(' '.join(l('$EXP').datasets))")"
read -r -a ANIMALS <<<"$(python -c "from hermes_maia.config import load_experiment as l; print(' '.join(l('$EXP').animals))")"
for d in "${DATASETS[@]}"; do
  [ -n "$ONLY" ] && [ "$d" != "$ONLY" ] && continue
  for a in "${ANIMALS[@]}"; do
    dir="$(python -c "from hermes_maia.config import load_experiment as l; print(l('$EXP').train_dir('$d','$a'))")"
    if [ ! -f "$dir/DONE" ]; then
      hm train "$EXP" --dataset "$d" --animal "$a"
    fi
    [ -f "$dir/DONE" ] || { echo "training $d/$a stopped early; rerun to continue"; exit 1; }
    hm eval "$EXP" --dataset "$d" --animal "$a"
  done
done
