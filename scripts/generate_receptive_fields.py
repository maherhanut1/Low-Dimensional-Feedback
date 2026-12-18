"""
Receptive fields of trained retina/VVS CNNs (cnn_training/train_retina_vvs.py).

Methods (--method):
    actmax    (default) activation maximisation: for each channel, optimise a stimulus
              patch the size of the channel's receptive field to maximise the channel's
              response at the image centre, by normalised gradient ascent from several tiny
              random starts. The patch is kept within an L2 ball (--norm) and the valid pixel
              range [-1, 1]; the best start is kept. With a common norm budget the stimuli and
              their responses are comparable across channels, layers and runs.
    gradient  the original method, get_rfs() in the AFA repo (analyse_cifar..py): 2 SGD steps
              (lr=1) from a blank image, each result z-scored.
    gradient_pre
              the layer's linear receptive field: the exact gradient of each channel's response
              before its ReLU at a blank (mid-gray) image (gradient_rf). Tiles are sorted by
              response strength: the change in the channel's response when its own RF is shown
              at a fixed contrast (L2 norm --norm). Each tile is scaled to its own maximum and
              labelled with that response change. Checked by scripts/check_gradient_rf.py.
    gradient_post
              the same exact gradient, of the response after the layer's ReLU. A channel that is
              off at a gray image gets no gradient through its ReLU and is marked 'silent'.
    gradient_natural
              post-ReLU RF measured on natural images (natural_gradient_rf): the gradient of the
              response after the ReLU, averaged over the CIFAR-10 test images where the channel
              fires. Channels silent at gray get an RF too; only channels that never fire are blank.

--layer(s): retina, vvs1 (the conv right after the retina), vvs2, vvs3.
--pre_relu: maximise the response before the layer's ReLU (a channel that is silent at the
            start gets no gradient through the ReLU otherwise).

The forward weights are loaded into a plain backprop network, so the image gradients are
true gradients whatever feedback the run was trained with (P, Q are not used).

Display: grayscale centred on mid-gray = 0 (black = darker / OFF, white = brighter / ON)
with one shared scale per panel, tiles cropped to the receptive-field size,
sorted by activation, each tile labelled with its channel and activation, and channels
that can't be driven above 0 marked as dead.

Outputs:
    <run_dir>/rfs/<layer>_<method>[_pre_relu].png / .npy       one figure per run and layer
    <out_dir>/compare_<method>[_pre_relu].png                   runs x layers grid (when there is
                                                                more than one panel)

Usage (from the repo root):
    python scripts/generate_receptive_fields.py artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn32 \
        artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn4 --layers retina vvs1 --pre_relu
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap

from models.RetinaVVS import RetinaVVSNet

# Full float32 precision for convs on the GPU (TF32 would round gradients to ~1e-3)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


LAYERS = ('retina', 'vvs1', 'vvs2', 'vvs3')
CONFIG_DIR = Path(REPO_ROOT) / 'configs' / 'retina_vvs_cifar10'

# Grayscale: black (negative / OFF) <-> mid-gray (0) <-> white (positive / ON)
RF_CMAP = LinearSegmentedColormap.from_list('rf_gray', ['#000000', '#808080', '#ffffff'])
RF_CMAP.set_bad('#ffffff')       # gaps between tiles
DEAD_COLOR = '#f3e3e3'           # tinted so a dead tile can't be read as a flat gray field
TEXT_COLOR = '#333333'
MUTED_TEXT = '#777777'


# ----------------------------------------------------------------------------- methods

def get_rfs(stack, num_channels, image_size=32, input_channels=1, steps=2, lr=1.0, device='cuda'):
    """Original method. Returns (rfs, activations, channels), sorted by activation, strongest first."""
    center = image_size // 2
    filters = []
    for i in range(num_channels):
        img = torch.zeros((1, input_channels, image_size, image_size), requires_grad=True, device=device)
        sgd_optimizer = optim.SGD([img], lr=lr, momentum=0)
        for _ in range(steps):
            sgd_optimizer.zero_grad()
            output = stack(img)
            loss = -1 * output[:, i, center, center].sum()
            loss.backward()
            sgd_optimizer.step()
        filters.append((img.detach().cpu().numpy()[0, 0], -loss.item(), i))

    filters = sorted(filters, key=lambda x: -x[1])
    rfs = np.stack([(f - f.mean()) / (f.std() + 1e-5) for f, _, _ in filters])
    return rfs, np.array([a for _, a, _ in filters]), np.array([c for _, _, c in filters])


def receptive_field_size(stack):
    """Receptive field of the stack's output units (stride-1 convs)."""
    rf = 1
    for mod in stack:
        if isinstance(mod, torch.nn.Conv2d):
            rf += mod.dilation[0] * (mod.kernel_size[0] - 1)
    return rf


def crop_box(image_size, size):
    """[lo, hi) of the size x size window centred on the unit at image_size // 2."""
    lo = max(0, image_size // 2 - size // 2)
    return lo, min(image_size, lo + size)


def gradient_rf(stack, num_channels, image_size=32, input_channels=1, contrast=5.0, device='cuda'):
    """Linear receptive field: the gradient of each channel's response at the image centre with
    respect to the image, at a blank image (0 = mid-gray after normalisation).

    `stack` usually ends before the layer's ReLU, so the layer's own ReLU doesn't block the gradient
    (a channel whose weights are all zero still has none). One backward
    pass: the blank image is replicated once per channel and copy k only feeds channel k's
    response, so its gradient is channel k's RF.

    Response strength: the change in the channel's (pre-ReLU) response when its own RF is shown
    as a stimulus, scaled to L2 norm `contrast` and clipped to the pixel range [-1, 1]:
        gain_k = r_k(blank + contrast * g_k / |g_k|) - r_k(blank)
    For a linear unit gain_k = contrast * |g_k|.

    Returns a dict, channels sorted by gain (strongest first):
        rfs (C, s, s)  gradients cropped to the receptive-field size s
        channels       channel index of each row
        gain, baseline, response, grad_norm
        outside        largest |gradient| outside the crop (0: the crop loses nothing)
    """
    c = image_size // 2
    size = min(receptive_field_size(stack), image_size)
    lo, hi = crop_box(image_size, size)
    idx = torch.arange(num_channels, device=device)

    dtype = next(stack.parameters()).dtype
    x = torch.zeros(num_channels, input_channels, image_size, image_size, device=device, dtype=dtype,
                    requires_grad=True)
    baseline = stack(x)[idx, idx, c, c]
    grad, = torch.autograd.grad(baseline.sum(), x)
    grad = grad.detach()

    with torch.no_grad():
        inside = torch.zeros_like(grad, dtype=torch.bool)
        inside[..., lo:hi, lo:hi] = True
        outside = grad.masked_fill(inside, 0).abs().amax().item()
        norm = grad.flatten(1).norm(dim=1)
        stim = (contrast * grad / norm.clamp_min(1e-12).view(-1, 1, 1, 1)).clamp(-1.0, 1.0)
        response = stack(stim)[idx, idx, c, c]
        baseline = baseline.detach()
        gain = response - baseline

    order = torch.argsort(gain, descending=True)
    pick = lambda t: t[order].cpu().numpy()
    return dict(rfs=pick(grad[:, 0, lo:hi, lo:hi]), channels=order.cpu().numpy(), gain=pick(gain),
                baseline=pick(baseline), response=pick(response), grad_norm=pick(norm), outside=outside)


def natural_gradient_rf(stack, images, num_channels, contrast=5.0, batch=1000, device='cuda'):
    """Post-ReLU receptive field measured on natural images instead of at gray.

    At gray a channel whose resting response is below threshold has zero post-ReLU gradient (it is
    "silent" there), even though it fires on many natural images. Here the gradient of the
    channel's post-ReLU response at the image centre is taken at every CIFAR-10 test image and
    averaged over the images where the channel is active (response > 0):
        g_k = mean over {x : r_k(x) > 0} of  d r_k(x) / dx
    For a channel active at gray and close to linear this matches the gray gradient. A channel
    never active on any image gets no RF (grad_norm 0).

    The centre unit only sees the centred RF-size crop, so the crops are used directly (checked
    against full images on the first batch). Same dict as gradient_rf, plus `active_frac` (the
    fraction of images where the channel fires); baseline is still the response at gray, so the
    reliability prediction ReLU(baseline + g . image) uses the network's true resting level.
    """
    s = images.shape[-1]
    c = s // 2
    size = min(receptive_field_size(stack), s)
    lo, hi = crop_box(s, size)
    cc = size // 2
    dtype = next(stack.parameters()).dtype
    grad_sum = torch.zeros(num_channels, size, size, device=device, dtype=torch.float64)
    n_on = torch.zeros(num_channels, device=device, dtype=torch.float64)
    for start in range(0, len(images), batch):
        x = images[start:start + batch].to(device=device, dtype=dtype)
        crops = x[:, :, lo:hi, lo:hi].clone().requires_grad_(True)
        r = stack(crops)[:, :, cc, cc]                                       # (B, C)
        if start == 0:
            with torch.no_grad():
                full = stack(x[:8])[:, :, c, c]
            if not torch.allclose(full, r[:8].detach(), atol=1e-4, rtol=1e-4):
                raise RuntimeError('crop response differs from the full-image response')
        on = (r > 0).detach()
        n_on += on.sum(0).double()
        for k in range(num_channels):
            # Images are independent, so the gradient of the batch sum is each image's own gradient;
            # inactive images contribute 0 (the ReLU blocks them)
            gk, = torch.autograd.grad(r[:, k].sum(), crops, retain_graph=k < num_channels - 1)
            grad_sum[k] += gk[:, 0].double().sum(0)
    grad = (grad_sum / n_on.clamp_min(1).view(-1, 1, 1)).to(dtype)
    norm = grad.flatten(1).norm(dim=1)

    with torch.no_grad():
        idx = torch.arange(num_channels, device=device)
        blank = torch.zeros(num_channels, 1, size, size, device=device, dtype=dtype)
        baseline = stack(blank)[idx, idx, cc, cc]
        stim = (contrast * grad / norm.clamp_min(1e-12).view(-1, 1, 1)).clamp(-1.0, 1.0).unsqueeze(1)
        response = stack(stim)[idx, idx, cc, cc]
        gain = response - baseline

    order = torch.argsort(gain, descending=True)
    pick = lambda t: t[order].cpu().numpy()
    return dict(rfs=pick(grad), channels=order.cpu().numpy(), gain=pick(gain), baseline=pick(baseline),
                response=pick(response), grad_norm=pick(norm), outside=0.0,
                active_frac=pick(n_on / len(images)))


def load_test_images(root='./data'):
    """CIFAR-10 test set with the training normalisation (grayscale, [-1, 1]), as one tensor."""
    import torchvision
    import torchvision.transforms as T
    tf = T.Compose([T.Grayscale(), T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    ds = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=tf)
    return next(iter(torch.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False)))[0]


@torch.no_grad()
def rf_reliability(stack, g, images, post_relu, batch=1000, device='cuda'):
    """How well each channel's gradient RF predicts its actual response to natural images.

    For every test image, the response of the unit at the image centre is compared with the
    RF's prediction  baseline + RF . image  (passed through a ReLU when post_relu). Returns the
    Pearson correlation per channel, in g's channel order; 0 where the prediction is constant
    (no RF, e.g. a channel silent at gray).

    The centre unit only sees the centred RF-size crop, so the crops are fed on their own
    (checked against full images on the first batch).
    """
    s = images.shape[-1]
    size = g['rfs'].shape[-1]
    lo, hi = crop_box(s, size)
    c = size // 2
    ch = torch.as_tensor(g['channels'], device=device)
    rf = torch.as_tensor(g['rfs'], device=device).flatten(1)                 # (C, size*size)
    base = torch.as_tensor(g['baseline'], device=device)
    actual, pred = [], []
    for start in range(0, len(images), batch):
        x = images[start:start + batch].to(device)
        crops = x[:, :, lo:hi, lo:hi]
        r = stack(crops)[:, ch, c, c]
        if start == 0:
            full = stack(x[:8])[:, ch, s // 2, s // 2]
            if not torch.allclose(full, r[:8], atol=1e-4, rtol=1e-4):
                raise RuntimeError('crop response differs from the full-image response')
        p = base + crops[:, 0].flatten(1) @ rf.t()
        actual.append(r)
        pred.append(p.clamp_min(0) if post_relu else p)
    a, p = torch.cat(actual).double(), torch.cat(pred).double()
    a, p = a - a.mean(0), p - p.mean(0)
    denom = a.norm(dim=0) * p.norm(dim=0)
    return torch.where(denom > 1e-12, (a * p).sum(0) / denom.clamp_min(1e-30), torch.zeros_like(denom)).cpu().numpy()


def activation_maximisation(stack, num_channels, image_size=32, input_channels=1, restarts=8, steps=256,
                            lr=0.1, norm=5.0, seed=0, init_scale=0.01, device='cuda'):
    """Projected, normalised gradient ascent on a centred patch the size of the receptive field.

    Each step moves the patch by lr * norm along its unit-norm gradient (plain gradient
    direction, so pixels the channel doesn't see stay at ~0), then projects it onto the L2
    ball of radius `norm` and the pixel range [-1, 1]. Starts are random patches of norm
    init_scale * norm.

    Returns (rfs, activations, channels, consistency), sorted by activation, strongest first.
    rfs are the cropped patches; consistency is the mean pairwise cosine similarity of the
    optimised patches over the random starts (1 = every start found the same stimulus).
    """
    center = image_size // 2
    rf = min(receptive_field_size(stack), image_size)
    lo = max(0, center - rf // 2)
    hi = min(image_size, lo + rf)
    size = hi - lo
    pad = (lo, image_size - hi, lo, image_size - hi)

    def unit(x):
        return x / x.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)

    def project(x):
        x = x * (norm / x.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp(max=1.0).view(-1, 1, 1, 1)
        return x.clamp(-1.0, 1.0)

    n = num_channels * restarts
    gen = torch.Generator().manual_seed(seed)
    patch = (init_scale * norm * unit(torch.randn(n, input_channels, size, size, generator=gen))).to(device)
    patch.requires_grad_(True)
    channel = torch.arange(num_channels, device=device).repeat_interleave(restarts)
    rows = torch.arange(n, device=device)

    def responses(p):
        return stack(F.pad(p, pad))[rows, channel, center, center]

    for _ in range(steps):
        grad, = torch.autograd.grad(responses(patch).sum(), patch)
        with torch.no_grad():
            patch.copy_(project(patch + lr * norm * unit(grad)))

    with torch.no_grad():
        acts = responses(patch).view(num_channels, restarts)
        patches = patch.detach().view(num_channels, restarts, input_channels, size, size)
        best = acts.argmax(dim=1)
        best_patch = patches[torch.arange(num_channels), best, 0]
        best_act = acts.max(dim=1).values
        flat = F.normalize(patches.flatten(2), dim=2)
        sim = flat @ flat.transpose(1, 2)
        consistency = (sim.sum((1, 2)) - restarts) / (restarts * (restarts - 1))

    order = torch.argsort(best_act, descending=True).cpu()
    return (best_patch.cpu().numpy()[order], best_act.cpu().numpy()[order],
            order.numpy(), consistency.cpu().numpy()[order])


# ----------------------------------------------------------------------------- display

def tiles_per_row(n):
    return int(math.ceil(math.sqrt(n)))


def tile_grid(rfs, dead, per_row=None, gap=1):
    """Tiles in a grid with NaN gaps; dead tiles are NaN too (painted separately)."""
    n, h, w = rfs.shape
    per_row = per_row or tiles_per_row(n)
    per_col = int(math.ceil(n / per_row))
    grid = np.full((per_col * (h + gap) - gap, per_row * (w + gap) - gap), np.nan)
    positions = []
    for i in range(n):
        r, c = divmod(i, per_row)
        y, x = r * (h + gap), c * (w + gap)
        positions.append((y, x))
        if not dead[i]:
            grid[y:y + h, x:x + w] = rfs[i]
    return grid, positions


def draw_panel(ax, result, vmax, labels=True, per_row=None, n_rows=None, annotations=None, fontsize=None,
               dead_text='dead'):
    """Montage of one run/layer. `annotations` (one string per tile) replaces the response label;
    `dead_text` is the label of tinted tiles (a string, or one per tile)."""
    rfs, acts, channels, dead = result['rfs'], result['activations'], result['channels'], result['dead']
    grid, positions = tile_grid(rfs, dead, per_row)
    if n_rows is not None:
        # Pad to a common grid so every panel in a column has the same tile scale
        h, w = rfs.shape[1:]
        full = np.full((n_rows * (h + 1) - 1, grid.shape[1]), np.nan)
        full[:grid.shape[0]] = grid
        grid = full
    im = ax.imshow(grid, cmap=RF_CMAP, vmin=-vmax, vmax=vmax, interpolation='nearest')
    h, w = rfs.shape[1:]
    fs = fontsize or max(4.0, min(7.0, 160.0 / grid.shape[1]))
    halo = [patheffects.withStroke(linewidth=1.6, foreground='white')]
    for i, (y, x) in enumerate(positions):
        if dead[i]:
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), w, h, color=DEAD_COLOR, lw=0))
            text = dead_text if isinstance(dead_text, str) else dead_text[i]
            ax.text(x + w / 2 - 0.5, y + h / 2 - 0.5, text, ha='center', va='center',
                    fontsize=fs, color=MUTED_TEXT)
        if labels:
            ax.text(x + 0.3, y + 0.3, f'{channels[i]}', ha='left', va='top', fontsize=fs, color=TEXT_COLOR,
                    path_effects=halo)
            if not dead[i]:
                label = annotations[i] if annotations is not None else result.get('label_fmt', '{:.1f}').format(acts[i])
                ax.text(x + w - 1.3, y + h - 1.0, label, ha='right', va='bottom',
                        fontsize=fs, color=TEXT_COLOR, path_effects=halo)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def panel_title(result):
    n_dead = int(result['dead'].sum())
    dead = f', {n_dead} {result.get("dead_text", "dead")}' if n_dead else ''
    acc = f', test acc {result["accuracy"] * 100:.1f}%' if result.get('accuracy') is not None else ''
    return f'{result["run"]} — {result["layer"]}\nepoch {result["epoch"]}{acc}{dead}'


def shared_vmax(results):
    vals = np.concatenate([r['rfs'][~r['dead']].ravel() for r in results if (~r['dead']).any()] or [np.ones(1)])
    return float(np.percentile(np.abs(vals), 99.5)) or 1.0


def add_colorbar(fig, im, axes, vmax, method):
    cbar = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02, ticks=[-vmax, 0, vmax])
    cbar.ax.set_yticklabels(['darker\n(OFF)', '0', 'brighter\n(ON)'], fontsize=8, color=TEXT_COLOR)
    cbar.set_label({'actmax': 'stimulus pixel value', 'gradient_pre': 'gradient (scaled per tile)',
                    'gradient_post': 'gradient (scaled per tile)',
                    'gradient_natural': 'mean gradient (scaled per tile)'}
                   .get(method, 'z-scored pixel value'),
                   fontsize=8, color=TEXT_COLOR)
    cbar.outline.set_visible(False)


def method_caption(method, pre_relu, args):
    if method == 'gradient_natural':
        order = ('Sorted by reliability, most reliable first: label = correlation, over the 10,000 CIFAR-10 test '
                 'images, between the unit\'s actual response and the RF\'s prediction ReLU(baseline at gray + RF . image)'
                 if getattr(args, 'sort', 'strength') == 'reliability' else
                 f'Sorted by response strength: label = change in the response when its own RF is shown at L2 norm {args.norm:g}')
        return ('Gradient of each channel\'s response after its ReLU, averaged over the CIFAR-10 test images where the '
                'channel fires (exact gradients). Never active: fires on no test image. Each tile scaled to its own '
                f'maximum.\n{order}; top left = channel.')
    if method in ('gradient_pre', 'gradient_post') and getattr(args, 'sort', 'strength') == 'reliability':
        where = 'after' if method == 'gradient_post' else 'before'
        silent = ' Silent: off at gray, so no gradient passes the ReLU.' if method == 'gradient_post' else ''
        relu = 'ReLU(baseline + RF . image)' if method == 'gradient_post' else 'baseline + RF . image'
        return (f'Gradient of each channel\'s response {where} its ReLU at a blank, mid-gray image (exact).{silent} '
                f'Each tile scaled to its own maximum.\nSorted by reliability, most reliable first: label = '
                f'correlation, over the 10,000 CIFAR-10 test images, between the unit\'s actual response and the '
                f'RF\'s prediction {relu}; top left = channel.')
    where = 'before ReLU' if pre_relu else 'after ReLU'
    if method == 'actmax':
        return (f'Activation maximisation ({where}): best of {args.restarts} random starts, {args.am_steps} '
                f'normalised gradient-ascent steps, stimulus L2 norm <= {args.norm:g}.\n'
                f'Tiles sorted by response; per-run figures label each tile with its channel (top left) '
                f'and response (bottom right).')
    if method == 'gradient_post':
        return (f'Gradient of each channel\'s response after its ReLU at a blank, mid-gray image (exact, one '
                f'backward pass). Silent: off at gray, so no gradient passes the ReLU. Each tile scaled to its own '
                f'maximum.\nSorted by response strength, strongest first: label = change in the channel\'s '
                f'response (after ReLU) when its own RF is shown at L2 norm {args.norm:g}; top left = channel.')
    if method == 'gradient_pre':
        return (f'Linear receptive field: gradient of each channel\'s response (before its ReLU) at a blank, '
                f'mid-gray image. Each tile scaled to its own maximum.\nSorted by response strength, strongest '
                f'first: label = change in the channel\'s response when its own RF is shown at L2 norm '
                f'{args.norm:g}; top left = channel.')
    return f'Gradient from a blank image ({where}), {args.steps} SGD steps, z-scored per tile.'


def save_single(result, path, caption):
    n = len(result['rfs'])
    per_row = int(math.ceil(math.sqrt(n)))
    fig, ax = plt.subplots(figsize=(1.0 + 1.05 * per_row, 1.6 + 1.0 * math.ceil(n / per_row)), dpi=200,
                           layout='constrained')
    vmax = shared_vmax([result])
    im = draw_panel(ax, result, vmax, labels=True, dead_text=result.get('dead_text', 'dead'))
    ax.set_title(panel_title(result), fontsize=9, color=TEXT_COLOR, loc='left')
    add_colorbar(fig, im, ax, vmax, result['method'])
    fig.suptitle(caption, fontsize=6, color=MUTED_TEXT, y=-0.01, va='top', wrap=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def save_comparison_one_layer(results, runs, path, caption, per_row=8):
    """One layer: runs stacked vertically, the same tile size everywhere, each panel only as tall
    as its own tiles, tiles labelled."""
    rows = [math.ceil(len(next(r for r in results if r['run'] == run)['rfs']) / per_row) for run in runs]
    tile = 0.78
    fig = plt.figure(figsize=(tile * per_row + 1.6, tile * sum(rows) + 0.75 * len(runs) + 0.6), dpi=200,
                     layout='constrained')
    gs = fig.add_gridspec(len(runs), 1, height_ratios=[n + 0.9 for n in rows])
    vmax = shared_vmax(results)
    axes, im = [], None
    for i, run in enumerate(runs):
        r = next(x for x in results if x['run'] == run)
        ax = fig.add_subplot(gs[i, 0])
        im = draw_panel(ax, r, vmax, labels=True, per_row=per_row, fontsize=6,
                        dead_text=r.get('dead_text', 'dead'))
        # Same tile size in every panel: pad short rows on the right
        h, w = r['rfs'].shape[1:]
        ax.set_xlim(-0.5, per_row * (w + 1) - 1.5)
        ax.set_title(panel_title(r), fontsize=8, color=TEXT_COLOR, loc='left')
        axes.append(ax)
    add_colorbar(fig, im, axes, vmax, results[0]['method'])
    fig.suptitle(caption, fontsize=6.5, color=MUTED_TEXT, y=-0.005, va='top', wrap=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def save_comparison(results, runs, layers, path, caption):
    """Grid: one row per run, one column per layer; one colour scale per layer column."""
    if len(layers) == 1:
        return save_comparison_one_layer(results, runs, path, caption)
    fig, axes = plt.subplots(len(runs), len(layers), figsize=(3.8 * len(layers) + 1.0, 3.9 * len(runs) + 0.4),
                             dpi=200, squeeze=False, layout='constrained')
    for j, layer in enumerate(layers):
        col = [r for r in results if r['layer'] == layer]
        vmax = shared_vmax(col)
        per_row = tiles_per_row(max(len(r['rfs']) for r in col))
        n_rows = max(math.ceil(len(r['rfs']) / per_row) for r in col)
        im = None
        for i, run in enumerate(runs):
            ax = axes[i, j]
            match = [r for r in col if r['run'] == run]
            if not match:
                ax.axis('off')
                continue
            im = draw_panel(ax, match[0], vmax, labels=False, per_row=per_row, n_rows=n_rows,
                            dead_text=match[0].get('dead_text', 'dead'))
            ax.set_title(panel_title(match[0]), fontsize=8, color=TEXT_COLOR, loc='left')
        if im is not None:
            add_colorbar(fig, im, axes[:, j].tolist(), vmax, results[0]['method'])
    fig.suptitle(caption, fontsize=7, color=MUTED_TEXT, y=-0.01, va='top')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- runs

def load_run_config(run_dir, config_path=None):
    """results.json of a finished run, else --config, else configs/retina_vvs_cifar10/<log_name>.yaml."""
    results = run_dir / 'results.json'
    if results.is_file() and config_path is None:
        with open(results) as f:
            return json.load(f)['config']
    if config_path is None:
        candidate = CONFIG_DIR / (re.sub(r'_exp_?\d+$', '', run_dir.name) + '.yaml')
        if not candidate.is_file():
            raise FileNotFoundError(f"No results.json in {run_dir} and no {candidate}; pass --config")
        config_path = candidate
    with open(config_path) as f:
        return yaml.safe_load(f)


def latest_checkpoint(run_dir):
    ckpts = list(run_dir.glob('checkpoint_*.pt'))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint_*.pt in {run_dir}")
    return max(ckpts, key=lambda p: int(re.search(r'checkpoint_(\d+)\.pt', p.name).group(1)))


def accuracy_at(run_dir, epoch_index):
    results = run_dir / 'results.json'
    if not results.is_file():
        return None
    with open(results) as f:
        accs = json.load(f).get('eval_accuracy_per_epoch', [])
    return accs[epoch_index] if 0 <= epoch_index < len(accs) else None


def build_bp_model(config):
    """Plain-backprop network with the run's architecture."""
    m = config.get('model', {})
    return RetinaVVSNet(
        input_channels=m.get('input_channels', 1),
        bottleneck=m.get('bottleneck', 32),
        kernel_size=m.get('kernel_size', 9),
        num_classes=m.get('num_classes', 10),
        dropout=float(m.get('dropout', 0.5)),
        image_size=m.get('image_size', 32),
        feedback='bp',
    )


def layer_stack(model, layer, pre_relu=False):
    """The network from the input up to `layer`'s output (before its ReLU if pre_relu)."""
    if layer == 'retina':
        modules = list(model.retina)
    elif layer in ('vvs1', 'vvs2', 'vvs3'):
        modules = list(model.retina) + list(model.vvs[:2 * int(layer[-1])])
    else:
        raise ValueError(f"layer must be one of {LAYERS}, got {layer!r}")
    if pre_relu:
        modules = modules[:-1]
    return torch.nn.Sequential(*modules)


def load_model(run_dir, checkpoint=None, config_path=None, device='cuda'):
    config = load_run_config(run_dir, config_path)
    if checkpoint and not Path(checkpoint).is_file() and (run_dir / checkpoint).is_file():
        checkpoint = run_dir / checkpoint          # a bare file name, e.g. checkpoint_119.pt
    ckpt_path = Path(checkpoint) if checkpoint else latest_checkpoint(run_dir)
    model = build_bp_model(config)
    state = torch.load(ckpt_path, map_location='cpu')['model_state_dict']
    # Keep only the forward weights (drop the feedback P, Q of LDFA/DFA layers)
    state = {k: v for k, v in state.items() if not (k.endswith('.P') or k.endswith('.Q'))}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), config, ckpt_path


def compute_rfs(model, config, layer, args):
    m = config.get('model', {})
    stack = layer_stack(model, layer, args.pre_relu)
    num_channels = [mod for mod in stack if isinstance(mod, torch.nn.Conv2d)][-1].out_channels
    common = dict(num_channels=num_channels, image_size=m.get('image_size', 32),
                  input_channels=m.get('input_channels', 1), device=args.device)
    if args.method in ('gradient_pre', 'gradient_post', 'gradient_natural'):
        stack = layer_stack(model, layer, pre_relu=args.method == 'gradient_pre')
        if args.method == 'gradient_natural':
            if getattr(args, '_images', None) is None:
                args._images = load_test_images(config.get('data_dir', './data'))
            g = natural_gradient_rf(stack, args._images, num_channels, contrast=args.norm, device=args.device)
        else:
            g = gradient_rf(stack, contrast=args.norm, **common)
        if g['outside'] > 1e-5 * np.abs(g['rfs']).max():      # float32 GPU rounding is ~1e-7
            raise RuntimeError(f"gradient outside the receptive-field crop: {g['outside']}")
        if args.sort == 'reliability':
            if getattr(args, '_images', None) is None:
                args._images = load_test_images(config.get('data_dir', './data'))
            g['reliability'] = rf_reliability(stack, g, args._images, args.method != 'gradient_pre',
                                              device=args.device)
            # Most reliable first; ties (e.g. silent channels, reliability 0) by response strength
            order = np.lexsort((-g['gain'], -g['reliability']))
            g = {k: (v[order] if isinstance(v, np.ndarray) and len(v) == len(order) else v) for k, v in g.items()}
        # No gradient at all: dead (weights decayed to zero), or after the ReLU, off at gray
        acts = g['reliability'] if args.sort == 'reliability' else g['gain']
        return g['rfs'], acts, g['channels'], None, g['grad_norm'] < 1e-12, g
    if args.method == 'actmax':
        rfs, acts, channels, consistency = activation_maximisation(
            stack, restarts=args.restarts, steps=args.am_steps, lr=args.am_lr, norm=args.norm,
            seed=args.seed, **common)
    else:
        rfs, acts, channels = get_rfs(stack, steps=args.steps, lr=args.lr, **common)
        consistency = None
    # A channel that can't be driven above 0 never fires after its ReLU
    dead = acts <= 1e-6
    return rfs, acts, channels, consistency, dead, None


def main():
    parser = argparse.ArgumentParser(description='Receptive fields of trained retina/VVS runs')
    parser.add_argument('run_dirs', nargs='+', help='Run directories (containing checkpoint_*.pt)')
    parser.add_argument('--layers', nargs='+', default=['retina'], choices=LAYERS,
                        help='Layers to visualise (vvs1 = the conv right after the retina)')
    parser.add_argument('--method', default='actmax',
                        choices=('actmax', 'gradient', 'gradient_pre', 'gradient_post', 'gradient_natural'))
    parser.add_argument('--pre_relu', action='store_true', help="Use the response before the layer's ReLU")
    parser.add_argument('--sort', default='strength', choices=('strength', 'reliability'),
                        help='gradient_pre / gradient_post tile order: response strength, or how well the RF '
                             'predicts the unit\'s responses to the CIFAR-10 test images (reliability)')
    parser.add_argument('--checkpoint', default=None, help='Checkpoint file, or a file name inside each run dir (default: the latest)')
    parser.add_argument('--config', default=None,
                        help='Training config (default: results.json, else configs/retina_vvs_cifar10/<run>.yaml)')
    parser.add_argument('--out_dir', default=None,
                        help='Where the comparison figure goes (default: <parent of the runs>/rf_figures)')
    am = parser.add_argument_group('activation maximisation')
    am.add_argument('--restarts', type=int, default=8, help='Random starts per channel (the best is kept)')
    am.add_argument('--am_steps', type=int, default=256, help='Gradient-ascent steps')
    am.add_argument('--am_lr', type=float, default=0.1, help='Step size, as a fraction of --norm')
    am.add_argument('--norm', type=float, default=5.0, help='L2 norm of the stimulus patch')
    am.add_argument('--seed', type=int, default=0)
    grad = parser.add_argument_group('gradient (original method)')
    grad.add_argument('--steps', type=int, default=2, help='SGD steps on the image (original: 2)')
    grad.add_argument('--lr', type=float, default=1.0, help='SGD learning rate on the image (original: 1)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    run_dirs = [Path(d) for d in args.run_dirs if Path(d).is_dir() and any(Path(d).glob('checkpoint_*.pt'))]
    if not run_dirs:
        raise SystemExit("No run directories with checkpoints given")
    exact = args.method in ('gradient_pre', 'gradient_post', 'gradient_natural')
    suffix = f'{args.method}_pre_relu' if args.pre_relu and not exact else args.method
    if exact and args.sort == 'reliability':
        suffix += '_by_reliability'
    caption = method_caption(args.method, args.pre_relu or args.method == 'gradient_pre', args)

    results = []
    for run_dir in run_dirs:
        model, config, ckpt_path = load_model(run_dir, args.checkpoint, args.config, args.device)
        epoch_index = int(re.search(r'checkpoint_(\d+)\.pt', ckpt_path.name).group(1))
        out_dir = run_dir / 'rfs'
        out_dir.mkdir(exist_ok=True)
        for layer in args.layers:
            rfs, acts, channels, consistency, dead, extra = compute_rfs(model, config, layer, args)
            if extra is not None:
                # Shapes, not magnitudes: each tile scaled to its own maximum (strength is in the label)
                rfs = rfs / np.abs(rfs).reshape(len(rfs), -1).max(1).clip(1e-12)[:, None, None]
            result = dict(run=run_dir.name, layer=layer, method=args.method, rfs=rfs, activations=acts,
                          channels=channels, consistency=consistency, dead=dead, epoch=epoch_index + 1,
                          accuracy=accuracy_at(run_dir, epoch_index), checkpoint=str(ckpt_path),
                          final_epoch=config.get('num_epochs'),
                          dead_text={'gradient_post': 'silent', 'gradient_natural': 'never active'}.get(args.method, 'dead'),
                          label_fmt='{:.2f}' if exact and args.sort == 'reliability' else '{:.1f}',
                          **({'raw': extra} if extra is not None else {}))
            results.append(result)
            # Not the final epoch: the epoch goes in the name, so final-epoch figures aren't overwritten
            ep = '' if epoch_index + 1 == config.get('num_epochs') else f'_ep{epoch_index + 1}'
            stem = out_dir / f'{layer}_{suffix}{ep}'
            save_single(result, stem.with_suffix('.png'), caption)
            np.save(stem.with_suffix('.npy'), result, allow_pickle=True)
            cons = f', start consistency {np.mean(consistency):.2f}' if consistency is not None else ''
            if extra is not None:
                label = 'reliability' if args.sort == 'reliability' else 'response change'
                cons = (f'\n    channel:{label}  ' + '  '.join(f'{c}:{a:.2f}' for c, a in zip(channels, acts)))
            print(f"{run_dir.name} [{layer}] epoch {epoch_index + 1}: {len(rfs)} channels, {int(dead.sum())} {result['dead_text']}"
                  f"{cons} -> {stem.with_suffix('.png')}")

    if len(results) > 1:
        out_dir = Path(args.out_dir) if args.out_dir else run_dirs[0].parent / 'rf_figures'
        out_dir.mkdir(parents=True, exist_ok=True)
        epochs = sorted({r['epoch'] for r in results})
        finals = all(r['epoch'] == r['final_epoch'] for r in results)
        path = out_dir / f'compare_{suffix}{"" if finals else "_ep" + "-".join(map(str, epochs))}.png'
        save_comparison(results, [d.name for d in run_dirs], args.layers, path, caption)
        print(f"comparison -> {path}")


if __name__ == '__main__':
    main()
