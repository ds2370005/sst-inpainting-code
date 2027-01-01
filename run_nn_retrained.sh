#!/usr/bin/env bash
# 2025年のNN直結学習から2026年の同一地点比較まで順に実行する。
set -euo pipefail
cd "$(dirname "$0")"
python3 -u -m src.train.main_monthly_gan --nn-direct --device cuda --resume
python3 -u -m visualize.evaluate_monthly_gan --stage-preview --nn-direct --device cuda --resume \
  --run outputs/main_nn_direct_epoch20_001 --output outputs/eval_nn_retrained_2026
python3 -u -m visualize.compare_nn_retrained
