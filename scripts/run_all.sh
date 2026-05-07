#!/bin/bash
# Reproduce all experiments for the Channel Bayes paper.
# Run from the repo root: bash scripts/run_all.sh

set -e

echo "=== Step 1: Train ensemble (requires GPU, ~5h on A100) ==="
python src/train_ensemble.py --config configs/default.yaml

echo ""
echo "=== Step 2: HypA — Human aggregation channel analysis ==="
python src/hypA_channel_analysis.py --results_dir results

echo ""
echo "=== Step 3: HypB — Calibration channel (temperature sweep) ==="
python src/hypB_temperature_sweep.py --results_dir results

echo ""
echo "=== Done. Results in results/ ==="
ls -la results/
ls -la results/figures/
