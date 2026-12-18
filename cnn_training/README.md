# Retina/VVS CNN: forward vs. backward bottleneck

A CNN with a retina (2 convs) and a ventral visual stream (VVS, 3 convs), trained on
grayscale CIFAR-10. The question: does a bottleneck in the backward pass only (low-rank
feedback to the retina) have the same effect as a bottleneck in the forward pass (a narrow
retina output)?

Ported from the AFA repo (`train_cifar.py`, `train_cifar_DFA.py`, `models/alexnet.py`).
Architecture, data loading, augmentation and hyperparameters are the same as the originals.

| Config (`configs/retina_vvs_cifar10/`) | Retina output | Feedback to the retina | Original |
|---|---|---|---|
| `BP_bn4`, `BP_bn32` | 4 / 32 channels | backprop | `train_BP()` |
| `LDFA_4`, `LDFA_32` | 32 channels | rank-r feedback at the retina→VVS conv | `train()` |
| `DFA_1`, `DFA_4`, `DFA_32` | 32 channels | rank-r direct feedback from the last VVS conv | `train_cifar_DFA.py` |
| `LDFA_{1,2,4,8,32}_bp_rest` | 32 channels | rank-r feedback at the retina→VVS conv only, exact backprop everywhere else | |

## Code

- `models/RetinaVVS.py`: the network (`feedback: bp | ldfa | dfa`). Parameter names and
  shapes are the same as the original `AlexNet_cifar`.
- `modules/bio_layers/LDFA_Conv2d.py`: conv with rank-r feedback `delta_x = Q^T * (P^T delta_y)`.
  P and Q use the same local rules as the bio `LDFA_Linear`: `dP = dW Q^T`, `dQ = P^T dW`.
- `modules/bio_layers/DFA_Conv2d.py`: conv whose input error comes directly from an `ErrorTap`
  placed deeper in the network, through rank-r P, Q (`dP = e (x) (Q*x)`, `dQ = convW(x, P^T e)`).
- `training_utils/data_loader_factory.py::get_cifar10_grayscale_loaders`: the original data pipeline.

## Run (from the repo root)

```bash
python cnn_training/train_retina_vvs.py --config configs/retina_vvs_cifar10/BP_bn4.yaml

# every config, 5 repeats each (log names get an _exp_i suffix)
python runs_repitition.py --config_dir configs/retina_vvs_cifar10 --num_runs 5 \
    --script cnn_training/train_retina_vvs.py

# summary table (best / last accuracy per run)
python scripts/extract_training_summary.py \
    --exp_dir artifacts/training_checkpoints/cifar10_gray/retina_vvs --output_dir cnn_experiment_plots
```

Each run writes TensorBoard logs, checkpoints and a `results.json` (final and best test
accuracy, accuracy per epoch) to `artifacts/training_checkpoints/cifar10_gray/retina_vvs/<log_name>/`.
To pick a GPU, set `CUDA_VISIBLE_DEVICES` or `device:` in the config.

## Environment

```bash
. /home/maherhanut/anaconda3/etc/profile.d/conda.sh && conda activate DFA
```

Long runs go in a tmux session. Checkpoints: the retina/VVS configs save only the final
checkpoint (`checkpoint_119.pt`), weights only.

## Seeds

The run without a suffix is experiment 1. Experiments 2-5 are the same config with seed i and
log name `<config>_exp_<i>`:

```bash
cnn_training/run_seeds.sh <gpu> <config>:<seed> [<config>:<seed> ...]
# e.g. all extra seeds of LDFA rank 1 on GPU 1
cnn_training/run_seeds.sh 1 LDFA_1_bp_rest:2 LDFA_1_bp_rest:3 LDFA_1_bp_rest:4 LDFA_1_bp_rest:5
```

## Retina RF analysis

Needs the 35 trained runs: `LDFA_{1,2,4,8,32}_bp_rest`, `BP_bn32`, `BP_bn4`, each with
experiments 1-5. One command does everything:

```bash
scripts/run_retina_rf_analysis.sh <gpu>
```

It runs, in order:

1. `scripts/generate_receptive_fields.py <runs> --method gradient_pre --sort reliability`:
   pre-activation RFs, the gradient of each retina filter's pre-ReLU output at the centre
   pixel with respect to the input, at a gray image.
2. `scripts/generate_receptive_fields.py <runs> --method gradient_natural --sort reliability`:
   post-activation RFs, the gradient of the post-ReLU output at the centre pixel, averaged
   over the CIFAR-10 test images where the filter fires.

   Both steps write `<run>/rfs/retina_<method>_by_reliability.{png,npy}`. Reliability is the
   correlation, over the 10,000 test images, between the filter's response and its RF's
   prediction.
3. `scripts/retina_rf_figures.py`: reads those RFs and writes
   `artifacts/training_checkpoints/cifar10_gray/retina_vvs/rf_figures/`:
   - `rfs/<network>.png`: the pre and post RFs of each network, each sorted by reliability;
   - `rf_classes.png`: center-surround vs oriented, per experiment type (5 networks pooled),
     pre and post, with the Spearman trend over log2(rank) across the 25 LDFA networks;
   - `rf_classes.json`: OSI, BPI and class of every filter.

   No filtering: every filter is classified. Each RF is shown full-field gratings
   (16 orientations x 10 spatial frequencies x 8 phases, amplitude 0.5); its response is
   RF . grating. OSI = |sum R(theta) e^{2i theta}| / sum R(theta) at the preferred frequency
   (best phase); BPI = 1 - R_uniform / R_best. Classes:

   | Class | Rule |
   |---|---|
   | oriented | OSI > 0.5 |
   | center-surround | OSI < 0.3 and BPI >= 0.5 |
   | blob | OSI < 0.3 and BPI < 0.5 |
   | intermediate | otherwise |
   | no RF | zero gradient (pre: dead filter; post: never active on any test image) |

Steps 1-2 need a GPU; step 3 runs on the CPU.
