#!/bin/bash
# Extra seeds of a retina/VVS config. The run without a suffix is experiment 1; experiment i
# (i >= 2) is the same config with log_name <config>_exp_<i> and seed i.
#
# Usage (from the repo root):  cnn_training/run_seeds.sh <gpu> <config>:<seed> [<config>:<seed> ...]
#   e.g. cnn_training/run_seeds.sh 1 LDFA_1_bp_rest:2 LDFA_1_bp_rest:3 BP_bn32:2
set -e
D=artifacts/training_checkpoints/cifar10_gray/retina_vvs
mkdir -p $D/seed_configs
GPU=$1; shift
for job in "$@"; do
  cfg_name=${job%%:*}; i=${job##*:}
  name=${cfg_name}_exp_$i
  cfg=$D/seed_configs/$name.yaml
  sed -e "s/^log_name: .*/log_name: $name/" -e "s/^seed: .*/seed: $i/" configs/retina_vvs_cifar10/$cfg_name.yaml > $cfg
  echo "===== $name on GPU $GPU ($(date '+%a %H:%M')) ====="
  CUDA_VISIBLE_DEVICES=$GPU python cnn_training/train_retina_vvs.py --config $cfg 2>&1 | tee $D/${name}_train.log
done
echo "===== queue done ($(date '+%a %H:%M')) ====="
