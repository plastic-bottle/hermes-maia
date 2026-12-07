#!/usr/bin/env bash
# Fine-tune the teachers of an experiment that has a `teacher_ft` section: generate each teacher's
# training data, train one adapter per animal, then check them against the base teacher and the
# thresholds in teacher_ft (min_animal_rate, max_control_shift, max_minif2f_drop).
# Resumable: finished animals are skipped, a stopped training run continues from its checkpoint.
#     bash scripts/teacher_ft.sh dev_smoke_ft        # smoke test first
#     bash scripts/teacher_ft.sh lean_final_ft
set -euo pipefail
EXP="$1"
cd "$(dirname "$0")/.."
. scripts/runpod/env.sh
read -r -a ANIMALS <<<"$(python -c "from hermes_maia.config import load_experiment as l; print(' '.join(l('$EXP').animals))")"
hm teacher-data "$EXP"
for a in "${ANIMALS[@]}"; do
  dir="$(python -c "from hermes_maia.config import load_experiment as l; print(l('$EXP').teacher_dir('$a'))")"
  [ -f "$dir/train.jsonl" ] || { echo "teacher data for $a stopped early; rerun to continue"; exit 1; }
  if [ ! -f "$dir/DONE" ]; then
    hm teacher-train "$EXP" --animal "$a"
  fi
  [ -f "$dir/DONE" ] || { echo "teacher training for $a stopped early; rerun to continue"; exit 1; }
done
# prints each teacher's metrics and whether it passes its checks; exits 1 if any fails, and
# `hm data` refuses a teacher that fails
hm teacher-eval "$EXP"
