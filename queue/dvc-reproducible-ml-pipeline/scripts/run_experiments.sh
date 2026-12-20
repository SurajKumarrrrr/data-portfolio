#!/usr/bin/env bash
# Compare model families and the log-target choice as DVC experiments.
# Needs a git repository (DVC stores experiments as hidden git refs).
# Each `dvc exp run` re-uses cached generate/prepare outputs and only re-runs train + evaluate.
set -euo pipefail

dvc repro
for model in ridge random_forest hist_gb; do
  dvc exp run --name "$model" --set-param "train.model=$model"
done
for model in ridge hist_gb; do
  dvc exp run --name "${model}-raw-target" \
    --set-param "train.model=$model" --set-param "train.log_target=false"
done

dvc exp show --md --no-pager --drop '.*' \
  --keep 'Experiment|train\.model$|train\.log_target|model\.(mae|rmse|r2|mape_pct)$|baseline\.mae'
