#!/usr/bin/env bash
# Full pipeline for one seed (run from the repository root).
# Usage: bash scripts/run_all.sh [SEED] [CONFIG] [--external]
set -euo pipefail
SEED="${1:-42}"
CONFIG="${2:-configs/default.yaml}"
EXTERNAL="${3:-}"

[ -f data/ham10000_index.csv ] || python scripts/1_prepare_data.py --config "$CONFIG"
python scripts/2_make_split.py   --config "$CONFIG" --seed "$SEED"
python scripts/3_train_models.py --config "$CONFIG" --seed "$SEED" --model all
python scripts/4_stack.py        --config "$CONFIG" --seed "$SEED"
python scripts/5_evaluate.py     --config "$CONFIG" --seed "$SEED"
python scripts/6_diversity.py    --config "$CONFIG" --seed "$SEED"
python scripts/7_explain.py      --config "$CONFIG" --seed "$SEED"
if [ "$EXTERNAL" = "--external" ]; then
  python scripts/8_external_eval.py --config "$CONFIG" --seed "$SEED"
fi
echo "Done. Results in outputs/seed${SEED}"
