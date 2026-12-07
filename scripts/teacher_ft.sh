#!/usr/bin/env bash
# Fine-tune the teachers of an experiment that has a `teacher_ft` section: generate each teacher's
# training data, train one adapter per animal, then check them against the base teacher.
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
hm teacher-eval "$EXP"
hm status "$EXP" | python -c "
import json, sys
for animal, row in json.load(sys.stdin).items():
    print(animal, json.dumps((row.get('teacher') or {}).get('eval')))"
