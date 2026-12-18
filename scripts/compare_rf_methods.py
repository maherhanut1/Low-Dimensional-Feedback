"""
Receptive fields of trained retina/VVS runs computed with six methods, side by side.

For each layer, one figure: one row per method, one column per run, with every tile in the
same order in every row (strongest activation-maximisation response first), so a unit can be
followed down a column. A matrix at the bottom gives how well each pair of methods agrees.

Methods
    gradient       the original AFA method: 2 SGD steps (lr 1) on a blank image, response
                   after the layer's ReLU
    gradient_pre   exact gradient of the response before the ReLU at a blank image (the
                   layer's linear filter at gray; gradient_rf)
    actmax         activation maximisation before the ReLU (generate_receptive_fields.py)
    sta_noise      spike-triggered average to white noise (reverse correlation): mean of
                   the noise stimuli weighted by the unit's response after its ReLU
    nat_top        mean of the CIFAR-10 test patches that drive the unit most
                   (one patch per image: the image's best position)
    nat_grad       gradient of the response at natural images, averaged over the test
                   images that drive the unit (its average local linear filter)

Every RF is cropped to the layer's receptive-field size and shown scaled to its own maximum
(black = darker / OFF, white = brighter / ON); dead units (can't be driven above 0) are tinted.
A tile that is exactly flat (the original method gives nothing for a unit that is silent at a
gray image, since no gradient passes its ReLU) is tinted and marked 'silent'.
Method agreement: Pearson correlation of the two RFs of a unit, averaged over the units for
which both methods give an RF.

Usage (from the repo root):
    python scripts/compare_rf_methods.py artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn32 \
        artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn4 --checkpoint checkpoint_119.pt
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (SCRIPT_DIR, os.path.dirname(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
import torchvision
import torchvision.transforms as T

from generate_receptive_fields import (
    LAYERS, TEXT_COLOR, MUTED_TEXT, crop_box, get_rfs, gradient_rf, activation_maximisation, receptive_field_size,
    draw_panel, layer_stack, load_model, accuracy_at,
)

METHODS = [
    ('gradient', 'Gradient, after ReLU', 'original AFA method:\n2 SGD steps on a blank image'),
    ('gradient_pre', 'Gradient, before ReLU', 'exact gradient at a gray image\n(the linear filter)'),
    ('actmax', 'Activation maximisation', 'best stimulus, L2 norm ≤ 5\n(before ReLU)'),
    ('sta_noise', 'White-noise STA', 'response-weighted mean\nof white noise'),
    ('nat_top', 'Top natural patches', 'mean of the 100 CIFAR test\npatches that drive it most'),
    ('nat_grad', 'Gradient on natural images', 'mean gradient over the\nimages that drive it'),
]


# ----------------------------------------------------------------------------- methods

def by_channel(rfs, channels):
    out = np.empty_like(rfs)
    out[channels] = rfs
    return out


@torch.no_grad()
def white_noise_sta(stack, num_channels, size, image_size, n=200_000, batch=4000, sigma=0.5, seed=0,
                    device='cuda'):
    """E[r x] / E[r] over Gaussian noise patches (clamped to the pixel range), r after the ReLU."""
    c = image_size // 2
    lo, hi = crop_box(image_size, size)
    pad = (lo, image_size - hi, lo, image_size - hi)
    gen = torch.Generator(device=device).manual_seed(seed)
    sum_rx = torch.zeros(num_channels, size, size, device=device, dtype=torch.float64)
    sum_r = torch.zeros(num_channels, device=device, dtype=torch.float64)
    for start in range(0, n, batch):
        b = min(batch, n - start)
        x = (sigma * torch.randn(b, 1, size, size, generator=gen, device=device)).clamp(-1, 1)
        r = stack(F.pad(x, pad))[:, :, c, c]
        sum_rx += torch.einsum('bc,bhw->chw', r.double(), x[:, 0].double())
        sum_r += r.double().sum(0)
    return (sum_rx / sum_r.clamp_min(1e-12)[:, None, None]).float().cpu().numpy()


@torch.no_grad()
def top_natural_patches(stack, images, num_channels, size, k=100, batch=500, device='cuda'):
    """Mean of the k image patches (one per image, at its best position) that drive each unit most."""
    s = images.shape[-1]
    a, b = size // 2, s - size + size // 2 + 1        # unit positions whose RF lies inside the image
    best_r, best_pos = [], []
    for start in range(0, len(images), batch):
        out = stack(images[start:start + batch].to(device))[:, :, a:b, a:b]
        flat = out.flatten(2)
        r, pos = flat.max(dim=2)                         # (B, C)
        best_r.append(r.cpu())
        best_pos.append(pos.cpu())
    best_r, best_pos = torch.cat(best_r), torch.cat(best_pos)
    n = b - a
    rfs = np.zeros((num_channels, size, size), dtype=np.float32)
    for ch in range(num_channels):
        top = torch.topk(best_r[:, ch], k).indices
        patches = []
        for i in top.tolist():
            y, x = divmod(int(best_pos[i, ch]), n)
            patches.append(images[i, 0, y:y + size, x:x + size])
        rfs[ch] = torch.stack(patches).mean(0).numpy()
    return rfs - float(images.mean())


def natural_gradient(stack, images, num_channels, size, batch=128, device='cuda'):
    """Mean over images of d r / d x for the unit at the centre, over images where r > 0 (after ReLU).

    The centre unit only sees the centred size x size crop, so the crop is fed on its own; each
    crop is replicated once per channel so one backward pass gives every channel's gradient.
    """
    s = images.shape[-1]
    lo, hi = crop_box(s, size)
    crops = images[:, :, lo:hi, lo:hi]
    c = size // 2
    sum_g = torch.zeros(num_channels, size, size, device=device, dtype=torch.float64)
    count = torch.zeros(num_channels, device=device, dtype=torch.float64)
    ch = torch.arange(num_channels, device=device)
    for start in range(0, len(crops), batch):
        x = crops[start:start + batch].to(device)
        bsz = len(x)
        x = x.repeat_interleave(num_channels, 0).requires_grad_(True)     # (B*C, 1, s, s)
        idx = ch.repeat(bsz)
        r = stack(x)[torch.arange(len(x), device=device), idx, c, c]
        g, = torch.autograd.grad(r.sum(), x)
        g = g[:, 0].view(bsz, num_channels, size, size).double()
        active = (r.detach() > 0).view(bsz, num_channels).double()
        sum_g += torch.einsum('bc,bchw->chw', active, g)
        count += active.sum(0)
    return (sum_g / count.clamp_min(1)[:, None, None]).float().cpu().numpy()


def compute_all(model, config, layer, images, args):
    m = config.get('model', {})
    image_size, in_ch = m.get('image_size', 32), m.get('input_channels', 1)
    post, pre = layer_stack(model, layer, False), layer_stack(model, layer, True)
    for p in model.parameters():
        p.requires_grad_(False)
    num_channels = [mod for mod in post if isinstance(mod, torch.nn.Conv2d)][-1].out_channels
    size = min(receptive_field_size(post), image_size)
    lo, hi = crop_box(image_size, size)
    common = dict(num_channels=num_channels, image_size=image_size, input_channels=in_ch, device=args.device)

    am, am_act, am_ch, _ = activation_maximisation(pre, seed=args.seed, **common)
    order = am_ch                                   # strongest actmax response first
    dead = by_channel(am_act, am_ch) <= 1e-6

    rfs = {'actmax': by_channel(am, am_ch)}
    g, _, ch = get_rfs(post, **common)
    rfs['gradient'] = by_channel(g, ch)[:, lo:hi, lo:hi]
    g = gradient_rf(pre, **common)
    rfs['gradient_pre'] = by_channel(g['rfs'], g['channels'])
    rfs['sta_noise'] = white_noise_sta(post, num_channels, size, image_size, n=args.noise_samples,
                                       seed=args.seed, device=args.device)
    rfs['nat_top'] = top_natural_patches(post, images, num_channels, size, k=args.top_k, device=args.device)
    rfs['nat_grad'] = natural_gradient(post, images, num_channels, size, device=args.device)
    return rfs, order, dead, by_channel(am_act, am_ch)


# ----------------------------------------------------------------------------- agreement & figure

def flat_tiles(x):
    return np.abs(x).reshape(len(x), -1).max(1) < 1e-8


def agreement(rfs, dead):
    """(methods x methods) mean correlation, and the number of units each entry averages over."""
    keys = [k for k, _, _ in METHODS]
    z, ok = {}, {}
    for k in keys:
        x = rfs[k].reshape(len(rfs[k]), -1).astype(np.float64)
        x = x - x.mean(1, keepdims=True)
        z[k] = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
        ok[k] = ~dead & ~flat_tiles(rfs[k])
    corr = np.zeros((len(keys), len(keys)))
    count = np.zeros((len(keys), len(keys)), dtype=int)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            both = ok[a] & ok[b]
            count[i, j] = both.sum()
            corr[i, j] = np.mean(np.sum(z[a][both] * z[b][both], 1)) if both.any() else np.nan
    return corr, count


def normalise_tiles(x):
    return x / np.abs(x).reshape(len(x), -1).max(1).clip(1e-12)[:, None, None]


def make_figure(entries, layer, path, epoch):
    """entries: list of dicts (run, rfs, order, dead, accuracy, agree)."""
    n_rows_tiles = 4
    widths = [math.ceil(len(e['order']) / n_rows_tiles) for e in entries]
    n_methods = len(METHODS)
    row_h = 1.8
    tile = 0.92 * row_h / n_rows_tiles
    width = max(2.4 + tile * sum(widths) + 0.3 * len(entries), 2.4 + 3.4 * len(entries))
    fig = plt.figure(figsize=(width, row_h * n_methods + 3.9), dpi=170, layout='constrained')
    outer = GridSpec(2, 1, figure=fig, height_ratios=[row_h * n_methods, 3.5])
    top = outer[0].subgridspec(n_methods, len(entries) + 1, width_ratios=[2.2] + [w + 0.3 for w in widths])
    for i, (key, name, desc) in enumerate(METHODS):
        ax = fig.add_subplot(top[i, 0])
        ax.axis('off')
        ax.text(1.0, 0.58, name, ha='right', va='center', fontsize=9.5, color=TEXT_COLOR, weight='bold',
                transform=ax.transAxes)
        ax.text(1.0, 0.40, desc, ha='right', va='top', fontsize=7, color=MUTED_TEXT, transform=ax.transAxes)
        for j, e in enumerate(entries):
            ax = fig.add_subplot(top[i, j + 1])
            order = e['order']
            tiles = normalise_tiles(e['rfs'][key][order])
            dead = e['dead'][order]
            silent = flat_tiles(e['rfs'][key][order]) & ~dead
            result = dict(rfs=tiles, activations=np.zeros(len(order)), channels=order, dead=dead | silent)
            draw_panel(ax, result, 1.0, labels=True, per_row=widths[j], n_rows=n_rows_tiles,
                       annotations=[''] * len(order), fontsize=5.5,
                       dead_text=['silent' if x else 'dead' for x in silent])
            if silent.any():
                ax.set_xlabel(f'{int(silent.sum())} of {len(order)} silent at a gray image', fontsize=7,
                              color=MUTED_TEXT, labelpad=2)
            if i == 0:
                acc = f'\ntest acc {e["accuracy"] * 100:.1f}%' if e['accuracy'] is not None else ''
                ax.set_title(f'{e["run"]}{acc}', fontsize=9, color=TEXT_COLOR, loc='left')

    bottom = outer[1].subgridspec(1, len(entries) + 1, width_ratios=[0.25] + [1] * len(entries))
    names = [n for _, n, _ in METHODS]
    for j, e in enumerate(entries):
        ax = fig.add_subplot(bottom[0, j + 1])
        corr, count = e['agree']
        ax.imshow(corr, cmap='Blues', vmin=0, vmax=1)
        n_live = int((~e['dead']).sum())
        for a in range(n_methods):
            for b in range(n_methods):
                v = corr[a, b]
                if a == b:
                    continue
                note = f'\n(n={count[a, b]})' if count[a, b] < n_live else ''
                ax.text(b, a, f'{v:.2f}{note}', ha='center', va='center', fontsize=6.5 if note else 7,
                        color='white' if v > 0.6 else TEXT_COLOR, linespacing=0.9)
        ax.set_xticks(range(n_methods))
        ax.set_xticklabels(names, rotation=35, ha='right', fontsize=7, color=TEXT_COLOR)
        ax.set_yticks(range(n_methods))
        ax.set_yticklabels(names if j == 0 else [], fontsize=7, color=TEXT_COLOR)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f'{e["run"]}: agreement between methods\n(correlation of a unit\'s two RFs, mean over '
                     f'{n_live} live units;\nn = fewer units, where one method gives nothing)', fontsize=8,
                     color=TEXT_COLOR, loc='left')
    fig.suptitle(f'{layer} receptive fields at epoch {epoch}, six methods. Same unit order in every row '
                 f'(number = channel; strongest activation-maximisation response first). Each tile scaled to its '
                 f'own maximum: black = darker (OFF), white = brighter (ON).', fontsize=8, color=MUTED_TEXT,
                 y=-0.005, va='top', wrap=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def load_test_images(root):
    tf = T.Compose([T.Grayscale(), T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    ds = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False)
    return next(iter(loader))[0]


def main():
    parser = argparse.ArgumentParser(description='Compare receptive-field methods')
    parser.add_argument('run_dirs', nargs='+')
    parser.add_argument('--layers', nargs='+', default=['retina', 'vvs1'], choices=LAYERS)
    parser.add_argument('--checkpoint', default=None,
                        help="Checkpoint file name inside each run dir (default: the latest)")
    parser.add_argument('--out_dir', default=None, help='Default: <parent of the runs>/rf_figures')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--noise_samples', type=int, default=200_000)
    parser.add_argument('--top_k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    run_dirs = [Path(d) for d in args.run_dirs]
    images = load_test_images(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dirs[0].parent / 'rf_figures'
    out_dir.mkdir(parents=True, exist_ok=True)

    models = []
    for d in run_dirs:
        ckpt = d / args.checkpoint if args.checkpoint else None
        model, config, ckpt_path = load_model(d, ckpt, None, args.device)
        epoch_index = int(re.search(r'checkpoint_(\d+)\.pt', ckpt_path.name).group(1))
        models.append((d, model, config, epoch_index))

    summary = {}
    for layer in args.layers:
        entries = []
        for d, model, config, epoch_index in models:
            torch.manual_seed(args.seed)
            rfs, order, dead, am_act = compute_all(model, config, layer, images, args)
            agree = agreement(rfs, dead)
            corr = agree[0]
            entries.append(dict(run=d.name, rfs=rfs, order=order, dead=dead, agree=agree,
                                accuracy=accuracy_at(d, epoch_index)))
            np.savez(out_dir / f'rf_methods_{layer}_{d.name}.npz', order=order, dead=dead,
                     actmax_response=am_act, **rfs)
            summary[f'{d.name}/{layer}'] = {'epoch': epoch_index + 1, 'methods': [k for k, _, _ in METHODS],
                                            'agreement': corr.round(3).tolist(),
                                            'agreement_units': agree[1].tolist()}
            print(f'{d.name} [{layer}] epoch {epoch_index + 1}: {len(order)} units, {int(dead.sum())} dead; '
                  f'agreement with actmax: ' + ', '.join(f'{k} {v:.2f}' for (k, _, _), v in zip(METHODS, corr[2])))
        epochs = {m[3] + 1 for m in models}
        path = out_dir / f'rf_methods_{layer}.png'
        make_figure(entries, layer, path, '/'.join(map(str, sorted(epochs))))
        print(f'figure -> {path}')
    with open(out_dir / 'rf_methods_agreement.json', 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
