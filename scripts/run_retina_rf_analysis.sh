#!/bin/bash
# Retina RFs (pre- and post-ReLU) of every retina/VVS network, and the center-surround vs
# oriented classification. Writes each run's rfs/ folder and <runs>/rf_figures/.
#
# Usage (from the repo root, in the DFA env):  scripts/run_retina_rf_analysis.sh [gpu]
set -e
GPU=${1:-0}
D=artifacts/training_checkpoints/cifar10_gray/retina_vvs
RUNS=$(for f in LDFA_1_bp_rest LDFA_2_bp_rest LDFA_4_bp_rest LDFA_8_bp_rest LDFA_32_bp_rest BP_bn32 BP_bn4; do
         for r in $D/$f $D/${f}_exp_{2..5}; do [ -d $r ] && echo $r; done; done)
TMP=$(mktemp -d)          # generate_receptive_fields.py also draws an all-runs comparison; not kept
for method in gradient_pre gradient_natural; do
  CUDA_VISIBLE_DEVICES=$GPU python scripts/generate_receptive_fields.py $RUNS \
      --method $method --sort reliability --out_dir $TMP
done
rm -rf $TMP
python scripts/retina_rf_figures.py
