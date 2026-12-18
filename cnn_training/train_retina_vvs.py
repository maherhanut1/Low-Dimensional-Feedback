"""
Retina/VVS CNN on grayscale CIFAR-10: forward vs. backward bottleneck at the retina.

Ported from the AFA repo (train_cifar.py, train_cifar_DFA.py, models/alexnet.py) onto this
repo's bio layers and Trainer. Data loading and augmentation are the same as the originals.

Experiments (one config per run, in configs/retina_vvs_cifar10/):
    BP_bn4, BP_bn32        backprop; retina output of 4 vs. 32 channels (forward bottleneck)
    LDFA_4, LDFA_32        32-channel retina; rank-r feedback at the retina -> VVS connection
                           (bottleneck in the backward pass only)
    DFA_1, DFA_4, DFA_32   32-channel retina; rank-r direct feedback from the VVS output to the retina

Usage (from the repo root):
    python cnn_training/train_retina_vvs.py --config configs/retina_vvs_cifar10/BP_bn4.yaml
    python runs_repitition.py --config_dir configs/retina_vvs_cifar10 --num_runs 5 \
        --script cnn_training/train_retina_vvs.py
"""
import argparse
import json
import os
import random
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from models.RetinaVVS import RetinaVVSNet
from training_utils.data_loader_factory import get_cifar10_grayscale_loaders
from training_utils.trainer import Trainer


OPTIMIZERS = {'adam': optim.Adam, 'rmsprop': optim.RMSprop}


def accuracy_metric(outputs, targets):
    _, predicted = torch.max(outputs, 1)
    return (predicted == targets).float().mean(), 'accuracy'


def topk_accuracy_metric(outputs, targets, k=2):
    _, predicted_topk = torch.topk(outputs, k=k, dim=1)
    topk_acc = (predicted_topk == targets.unsqueeze(1)).any(dim=1).float().mean()
    return topk_acc, f'top{k}_accuracy'


def is_feedback_param(name):
    return name.endswith('.P') or name.endswith('.Q')


def reinitialize_pq_layers(trainer):
    """Re-fit the LDFA feedback P, Q to the current forward weights (best rank-r approximation)."""
    for module in trainer.model.modules():
        if hasattr(module, 'init_svd_approx'):
            module.init_svd_approx()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config):
    model_cfg = config.get('model', {})
    fb_cfg = config.get('feedback', {})
    layer_options = fb_cfg.get('layer_options') or {}
    return RetinaVVSNet(
        input_channels=model_cfg.get('input_channels', 1),
        bottleneck=model_cfg.get('bottleneck', 32),
        kernel_size=model_cfg.get('kernel_size', 9),
        num_classes=model_cfg.get('num_classes', 10),
        dropout=float(model_cfg.get('dropout', 0.5)),
        image_size=model_cfg.get('image_size', 32),
        feedback=fb_cfg.get('method', 'bp'),
        feedback_rank=fb_cfg.get('rank'),
        other_conv_rank=fb_cfg.get('other_conv_rank'),
        layer_config={'options': dict(layer_options)},
    )


def build_optimizer(model, config):
    """One optimizer (as in the original experiments); the feedback P, Q get their own param group
    so that their lr / weight decay can be set separately (defaults: same as the model)."""
    name = config.get('optimizer', 'adam').lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}, got {name!r}")
    lr = float(config.get('learning_rate', 1e-4))
    weight_decay = float(config.get('weight_decay', 1e-5))
    qp_lr = config.get('qp_lr')
    qp_weight_decay = config.get('qp_weight_decay')
    qp_lr = lr if qp_lr is None else float(qp_lr)
    qp_weight_decay = weight_decay if qp_weight_decay is None else float(qp_weight_decay)

    model_params, qp_params = [], []
    for name_, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (qp_params if is_feedback_param(name_) else model_params).append(param)

    param_groups = [{'params': model_params}]
    if qp_params:
        param_groups.append({'params': qp_params, 'lr': qp_lr, 'weight_decay': qp_weight_decay})
    return OPTIMIZERS[name](param_groups, lr=lr, weight_decay=weight_decay)


def main():
    parser = argparse.ArgumentParser(description='Train the retina/VVS CNN with BP, LDFA or DFA feedback')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    dataset = config.get('dataset', 'cifar10_gray')
    model_name = config.get('model_name', 'retina_vvs')
    log_name = config.get('log_name', 'default_run')
    batch_size = config.get('batch_size', 64)
    num_epochs = config.get('num_epochs', 120)
    lr_gamma = float(config.get('lr_gamma', 0.98))
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    seed = config.get('seed')
    pq_reinit_every = config.get('feedback', {}).get('pq_reinit_every')

    if seed is not None:
        set_seed(int(seed))

    if dataset != 'cifar10_gray':
        raise ValueError(f"Unknown dataset: {dataset}")
    train_loader, test_loader = get_cifar10_grayscale_loaders(
        batch_size=batch_size,
        root=config.get('data_dir', './data'),
        num_workers=config.get('num_workers', 4),
        test_num_workers=config.get('test_num_workers', 1))

    model = build_model(config).to(device)
    print(model)

    optimizer = build_optimizer(model, config)
    # ExponentialLR stepped once per epoch, as in the original experiments. The Trainer steps
    # schedulers every iteration, so the decay is applied at epoch boundaries here.
    iters_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda it: lr_gamma ** (it // iters_per_epoch))

    if pq_reinit_every:
        modify_fns = [reinitialize_pq_layers]
        modify_iters = int(pq_reinit_every)
    else:
        modify_fns, modify_iters = None, None

    checkpoint_dir = f'artifacts/training_checkpoints/{dataset}/{model_name}/{log_name}'
    log_dir = f'{checkpoint_dir}/logs'

    trainer = Trainer(
        model=model,
        optimizers=[optimizer],
        schedulers=[scheduler],
        train_loader=train_loader,
        test_loader=test_loader,
        metrics=[accuracy_metric, lambda x, y: topk_accuracy_metric(x, y, k=2)],
        num_epochs=num_epochs,
        loss_fns=[(nn.CrossEntropyLoss(), 1.0)],
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        device=device,
        model_modify_fns=modify_fns,
        model_modify_iters=modify_iters,
        use_amp=config.get('use_amp', False),
        # Weights only by default: the optimizer state doubles (Adam: triples) every checkpoint
        save_optimizer_state=config.get('save_optimizer_state', False),
        # Only the final checkpoint by default
        checkpoint_every=config.get('checkpoint_every', 0),
    )
    trainer.train()

    accuracies = [h['metrics']['accuracy'] for h in trainer.eval_history]
    best_epoch = int(np.argmax(accuracies))
    results = {
        'log_name': log_name,
        'final_accuracy': accuracies[-1],
        'best_accuracy': accuracies[best_epoch],
        'best_epoch': best_epoch,
        'eval_accuracy_per_epoch': accuracies,
        'config': config,
    }
    with open(os.path.join(checkpoint_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[{log_name}] final test accuracy: {results['final_accuracy']:.4f}, "
          f"best: {results['best_accuracy']:.4f} (epoch {best_epoch + 1})")


if __name__ == '__main__':
    main()
