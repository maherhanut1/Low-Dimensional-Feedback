"""
Quantify center-surround vs. oriented receptive fields of trained retina/VVS runs.

Two indices per channel (dead channels excluded):

    Orientation selectivity (OSI), from gratings. Full-field sinusoidal gratings at
        --orientations x --sfs x --phases are shown to the network; the response is the
        channel's output at the image centre minus its response to a blank (mid-gray) image.
        At the channel's preferred spatial frequency, the best response over phase at each
        orientation, rectified, gives the tuning curve R(theta), and
            OSI = |sum R(theta) exp(2i theta)| / sum R(theta)        (1 - circular variance)
        0 = responds equally to all orientations, 1 = to a single orientation.

    Rotation invariance, from the activation-maximisation receptive field s* (the stimulus
        that drives the channel most, see generate_receptive_fields.py). s* is rotated by 90
        degrees about its centre (an exact pixel permutation, no interpolation; 45-degree
        rotations were dropped because interpolating these small saturated stimuli loses
        contrast) and shown to the network again:
            rotation invariance = (r(rotated s*) - r0) / (r(s*) - r0)
        (r0 = response to a blank image). ~1 = the channel doesn't care how its preferred
        stimulus is rotated (center-surround), ~0 or below = it does (oriented). Because it
        measures responses, noise in s* (which drives little response) barely affects it.
        (A radial-symmetry index computed on the s* image was tried first and rejected: it
        scored clear center-surround fields below an ideal Gabor because of the saturated
        centres and speckled surrounds of the optimised stimuli.)

Reference values for an ideal difference-of-Gaussians (center-surround) and an ideal Gabor
(oriented) linear filter are computed the same way and drawn on the plots.

Writes one figure with everything (receptive fields labelled with both indices, OSI vs.
rotation-invariance scatter, orientation tuning curves, per-run summaries) plus the numbers:
    <out_dir>/rf_quantification.png, rf_quantification.json

Usage (from the repo root):
    python scripts/quantify_receptive_fields.py artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn32 \
        artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn4
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

from generate_receptive_fields import (LAYERS, MUTED_TEXT, TEXT_COLOR, accuracy_at, add_colorbar,
                                       compute_rfs, draw_panel, layer_stack, load_model, panel_title,
                                       receptive_field_size, shared_vmax, tiles_per_row)

# Categorical run colours, in fixed order (reference palette)
RUN_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GRID_COLOR = '#e6e6e6'


# ----------------------------------------------------------------------------- indices

def make_gratings(image_size, orientations, sfs, phases, amplitude):
    """(O, S, P, H, W) full-field sinusoidal gratings, phase referenced to the image centre."""
    c = image_size // 2
    coords = torch.arange(image_size, dtype=torch.float32) - c
    yy, xx = torch.meshgrid(coords, coords, indexing='ij')
    th = orientations.view(-1, 1, 1, 1, 1)
    sf = sfs.view(1, -1, 1, 1, 1)
    ph = phases.view(1, 1, -1, 1, 1)
    return amplitude * torch.cos(2 * math.pi * sf * (xx * torch.cos(th) + yy * torch.sin(th)) + ph)


def orientation_selectivity(response_fn, gratings, orientations, sfs, baseline, batch=512):
    """OSI, tuning curves (O, C) and preferred spatial frequency per channel."""
    O, S, P, H, W = gratings.shape
    flat = gratings.reshape(-1, 1, H, W)
    with torch.no_grad():
        r = torch.cat([response_fn(flat[i:i + batch]) for i in range(0, len(flat), batch)])
    C = r.shape[1]
    r = r.view(O, S, P, C) - baseline.view(1, 1, 1, C)
    peak = r.amax(dim=2)                                  # best phase: (O, S, C)
    pref_sf = peak.amax(dim=0).argmax(dim=0)              # (C,)
    tuning = peak[:, pref_sf, torch.arange(C)].clamp_min(0)  # (O, C)
    total = tuning.sum(0)
    vec = (tuning * torch.exp(2j * orientations.view(-1, 1).to(torch.complex64))).sum(0)
    osi = torch.where(total > 0, vec.abs() / total.clamp_min(1e-12), torch.full_like(total, float('nan')))
    return osi.cpu().numpy(), tuning.cpu().numpy(), sfs[pref_sf.cpu()].numpy()


def rotate_patches(patches):
    """Rotate (N, H, W) odd-sized patches by 90 degrees about their centre pixel (exact)."""
    return torch.rot90(patches, 1, dims=(1, 2))


def rotation_invariance(response_fn, patches, baseline, image_size):
    """patches: (C, s, s) preferred stimuli, patch k for channel k.

    Returns (index, r_pref, r_rot), each (C,): responses above the blank baseline to the
    preferred stimulus and to it rotated by 90 degrees, and their ratio.
    """
    c = image_size // 2
    size = patches.shape[-1]
    lo = c - size // 2
    pad = (lo, image_size - lo - size, lo, image_size - lo - size)
    idx = torch.arange(len(patches))

    def resp(p):
        with torch.no_grad():
            return response_fn(torch.nn.functional.pad(p, pad).unsqueeze(1))[idx, idx] - baseline

    r_pref = resp(patches)
    r_rot = resp(rotate_patches(patches))
    out = torch.where(r_pref > 0, r_rot / r_pref.clamp_min(1e-12), torch.full_like(r_pref, float('nan')))
    return out.numpy(), r_pref.numpy(), r_rot.numpy()


def reference_filters(size):
    """Ideal center-surround (DoG) and oriented (Gabor) filters on a size x size patch."""
    c = size // 2
    yy, xx = np.mgrid[:size, :size] - c
    r2 = xx ** 2 + yy ** 2
    dog = np.exp(-r2 / (2 * 1.2 ** 2)) / 1.2 ** 2 - np.exp(-r2 / (2 * 2.4 ** 2)) / 2.4 ** 2
    th = np.deg2rad(30)
    xr = xx * np.cos(th) + yy * np.sin(th)
    gabor = np.exp(-r2 / (2 * 2.2 ** 2)) * np.cos(2 * np.pi * xr / 6.0)
    return {'ideal DoG': dog, 'ideal Gabor': gabor}


def reference_values(size, image_size, gratings, orientations, sfs):
    """Indices of ideal linear filters (their preferred stimulus is the filter itself)."""
    c = image_size // 2
    lo, hi = c - size // 2, c - size // 2 + size
    refs = {}
    for name, filt in reference_filters(size).items():
        f = torch.tensor(filt, dtype=torch.float32)
        fn = lambda x: (x[:, 0, lo:hi, lo:hi] * f).sum((1, 2)).unsqueeze(1)
        osi, _, _ = orientation_selectivity(fn, gratings, orientations, sfs, torch.zeros(1))
        rot, _, _ = rotation_invariance(fn, f.unsqueeze(0), torch.zeros(1), image_size)
        refs[name] = {'osi': float(osi[0]), 'rotation': float(rot[0])}
    return refs


def quantify(model, config, layer, args, gratings, orientations, sfs):
    rfs, acts, channels, consistency, dead, _ = compute_rfs(model, config, layer, args)
    stack = layer_stack(model, layer, args.pre_relu)
    image_size = config.get('model', {}).get('image_size', 32)
    c = image_size // 2

    def response_fn(x):
        return stack(x.to(args.device))[:, :, c, c].float().cpu()

    with torch.no_grad():
        baseline = response_fn(torch.zeros(1, 1, image_size, image_size))[0]
    osi_all, tuning_all, pref_sf_all = orientation_selectivity(response_fn, gratings, orientations, sfs, baseline)
    # Reorder the grating results to the montage order (sorted by actmax response)
    osi, tuning, pref_sf = osi_all[channels], tuning_all[:, channels], pref_sf_all[channels]
    # Response functions index channels in model order; give each channel its own patch
    patches = np.zeros((len(channels),) + rfs.shape[1:], dtype=np.float32)
    patches[channels] = rfs
    rot_all, r_pref, r_rot = rotation_invariance(response_fn, torch.tensor(patches), baseline, image_size)
    rotation = np.where(dead, np.nan, rot_all[channels])
    osi = np.where(dead, np.nan, osi)
    return dict(rfs=rfs, activations=acts, channels=channels, dead=dead, consistency=consistency,
                osi=osi, rotation=rotation, tuning=tuning, pref_sf=pref_sf,
                r_pref=r_pref[channels], r_rot=r_rot[channels])


# ----------------------------------------------------------------------------- plotting

def style_axis(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#999999')
    ax.tick_params(colors=TEXT_COLOR, labelsize=8, length=3)
    ax.grid(True, color=GRID_COLOR, lw=0.6)
    ax.set_axisbelow(True)


def valid(r):
    return ~r['dead'] & np.isfinite(r['osi']) & np.isfinite(r['rotation'])


def plot_scatter(ax, results, layer, runs, colors, refs, ylim=(-0.6, 1.12)):
    for run in runs:
        r = next(x for x in results if x['run'] == run and x['layer'] == layer)
        m = valid(r)
        ax.scatter(r['osi'][m], r['rotation'][m], s=34, color=colors[run], edgecolor='white', linewidth=1.2,
                   alpha=0.9, label=f'{run} (n={int(m.sum())})', zorder=3)
    for (name, v), marker in zip(refs.items(), ('o', 'D')):
        ax.scatter([v['osi']], [v['rotation']], s=60, marker=marker, facecolor='none', edgecolor='#333333',
                   linewidth=1.4, zorder=4)
        ax.annotate(name, (v['osi'], v['rotation']), xytext=(7, -3), textcoords='offset points',
                    fontsize=7, color=TEXT_COLOR, va='top')
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(*ylim)
    ax.axhline(0, color='#bbbbbb', lw=0.8, zorder=1)
    ax.set_xlabel('orientation selectivity (OSI)', fontsize=9, color=TEXT_COLOR)
    ax.set_ylabel('rotation invariance', fontsize=9, color=TEXT_COLOR)
    ax.set_title(f'{layer}: each dot is a channel', fontsize=10, color=TEXT_COLOR, loc='left')
    ax.text(0.03, 0.80, 'center-surround', transform=ax.transAxes, fontsize=7, color=MUTED_TEXT)
    ax.text(0.97, 0.03, 'oriented', transform=ax.transAxes, fontsize=7, color=MUTED_TEXT, ha='right')
    style_axis(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper right')


def plot_tuning(ax, results, layer, runs, colors, orientations):
    """Tuning curves aligned to each channel's preferred orientation and normalised to its peak."""
    deg = np.rad2deg(orientations.numpy())
    n = len(deg)
    x = deg - deg[n // 2]                          # the preferred orientation is rolled to index n // 2
    for run in runs:
        r = next(x for x in results if x['run'] == run and x['layer'] == layer)
        m = valid(r)
        t = r['tuning'][:, m]
        aligned = []
        for k in range(t.shape[1]):
            if t[:, k].max() <= 0:
                continue
            rolled = np.roll(t[:, k], n // 2 - int(np.argmax(t[:, k])))
            aligned.append(rolled / rolled.max())
        if not aligned:
            continue
        a = np.array(aligned)
        mean, sem = a.mean(0), a.std(0) / np.sqrt(len(a))
        ax.plot(x, mean, color=colors[run], lw=2, label=run)
        ax.fill_between(x, mean - sem, mean + sem, color=colors[run], alpha=0.18, lw=0)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('orientation relative to preferred (deg)', fontsize=9, color=TEXT_COLOR)
    ax.set_ylabel('normalised response', fontsize=9, color=TEXT_COLOR)
    ax.set_title(f'{layer}: mean orientation tuning (± SEM)', fontsize=10, color=TEXT_COLOR, loc='left')
    style_axis(ax)
    ax.legend(fontsize=7, frameon=False, loc='lower center')


def plot_strip(ax, results, layers, runs, colors, key, label, refs_by_layer, ylim=(-0.03, 1.08)):
    rng = np.random.default_rng(0)
    width = 0.8 / len(runs)
    for i, layer in enumerate(layers):
        for j, run in enumerate(runs):
            r = next(x for x in results if x['run'] == run and x['layer'] == layer)
            v = r[key][valid(r)]
            x0 = i + (j - (len(runs) - 1) / 2) * width
            ax.scatter(x0 + rng.uniform(-width * 0.28, width * 0.28, len(v)), v, s=12, color=colors[run],
                       edgecolor='white', linewidth=0.6, alpha=0.85, zorder=3)
            if len(v):
                mean, sem = v.mean(), v.std() / np.sqrt(len(v))
                ax.errorbar([x0], [mean], yerr=[sem], fmt='_', color='#222222', markersize=16, mew=2,
                            elinewidth=1.4, capsize=3, zorder=4)
                ax.annotate(f'{mean:.2f}', (x0 + width * 0.32, mean), fontsize=7, color=TEXT_COLOR,
                            va='center')
        for (name, v), ls in zip(refs_by_layer[layer].items(), ('--', ':')):
            ax.hlines(v[key], i - 0.45, i + 0.45, color='#555555', lw=1, ls=ls, zorder=2)
    for (name, _), ls in zip(next(iter(refs_by_layer.values())).items(), ('--', ':')):
        ax.plot([], [], color='#555555', lw=1, ls=ls, label=name)
    for j, run in enumerate(runs):
        ax.scatter([], [], s=20, color=colors[run], label=run)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers, fontsize=9, color=TEXT_COLOR)
    ax.set_xlim(-0.6, len(layers) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_ylabel(label, fontsize=9, color=TEXT_COLOR)
    ax.set_title(f'{label} per channel (bar = mean ± SEM)', fontsize=10, color=TEXT_COLOR, loc='left')
    style_axis(ax)
    ax.grid(False, axis='x')
    ax.legend(fontsize=7, frameon=False, loc='upper right', ncol=2)


def make_figure(results, runs, layers, refs_by_layer, orientations, path, caption):
    colors = {run: RUN_COLORS[i % len(RUN_COLORS)] for i, run in enumerate(runs)}
    n_runs, n_layers = len(runs), len(layers)
    fig = plt.figure(figsize=(7.0 * n_layers + 1.0, 6.6 * n_runs + 10.0), dpi=170, layout='constrained')
    outer = GridSpec(2, 1, figure=fig, height_ratios=[6.6 * n_runs, 9.6])
    top = outer[0].subgridspec(n_runs, n_layers)
    bottom = outer[1].subgridspec(2, 3, width_ratios=[1, 1, 1.15])

    for j, layer in enumerate(layers):
        col = [r for r in results if r['layer'] == layer]
        vmax = shared_vmax(col)
        per_row = tiles_per_row(max(len(r['rfs']) for r in col))
        n_rows = max(math.ceil(len(r['rfs']) / per_row) for r in col)
        axes_col = []
        for i, run in enumerate(runs):
            ax = fig.add_subplot(top[i, j])
            axes_col.append(ax)
            r = next(x for x in col if x['run'] == run)
            ann = [f'o{o:.2f} r{s:.2f}' if np.isfinite(o) and np.isfinite(s) else ''
                   for o, s in zip(r['osi'], r['rotation'])]
            im = draw_panel(ax, r, vmax, labels=True, per_row=per_row, n_rows=n_rows, annotations=ann,
                            fontsize=6)
            m = valid(r)
            ax.set_title(panel_title(r) + f'\nmean OSI {np.nanmean(r["osi"][m]):.2f}, '
                         f'mean rotation invariance {np.nanmean(r["rotation"][m]):.2f}',
                         fontsize=9, color=TEXT_COLOR, loc='left')
        add_colorbar(fig, im, axes_col, vmax, 'actmax')

    rot = np.concatenate([r['rotation'][valid(r)] for r in results])
    rot_ylim = (min(-0.2, float(np.floor(rot.min() * 10) / 10) - 0.1) if len(rot) else -0.6, 1.15)
    for i, layer in enumerate(layers[:2]):
        plot_scatter(fig.add_subplot(bottom[i, 0]), results, layer, runs, colors, refs_by_layer[layer],
                     ylim=rot_ylim)
        plot_tuning(fig.add_subplot(bottom[i, 1]), results, layer, runs, colors, orientations)
    plot_strip(fig.add_subplot(bottom[0, 2]), results, layers, runs, colors, 'osi',
               'orientation selectivity (OSI)', refs_by_layer)
    plot_strip(fig.add_subplot(bottom[1, 2]), results, layers, runs, colors, 'rotation',
               'rotation invariance', refs_by_layer, ylim=(rot_ylim[0], 1.25))
    fig.suptitle(caption, fontsize=8, color=MUTED_TEXT, y=-0.005, va='top')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)



# ----------------------------------------------------------------------------- center-surround figure

def experiment_name(run):
    return re.sub(r'_exp_?\d+$', '', run)


def is_center_surround(r, osi_th, rot_th):
    return valid(r) & (r['osi'] < osi_th) & (r['rotation'] > rot_th)


def shade_cs_region(ax, osi_th, rot_th, ytop):
    ax.fill_between([-0.03, osi_th], rot_th, ytop, color='#ececec', lw=0, zorder=0)
    ax.plot([osi_th, osi_th], [rot_th, ytop], color='#888888', lw=1, ls='--', zorder=1)
    ax.plot([-0.03, osi_th], [rot_th, rot_th], color='#888888', lw=1, ls='--', zorder=1)
    ax.text(osi_th + 0.015, ytop - 0.05, f'← center-surround region:\n    OSI < {osi_th:g} and rotation inv. > {rot_th:g}',
            fontsize=7.5, color=TEXT_COLOR, va='top', ha='left')


def example_units(rs, osi_th, rot_th):
    cands = [(r, k) for r in rs for k in np.where(valid(r))[0]]

    def flatness(rk):
        t = rk[0]['tuning'][:, rk[1]]
        return t.min() / t.max() if t.max() > 0 else 0.0

    # Center-surround example: from the run with the largest center-surround fraction, the
    # classified unit whose tuning curve is flattest (a low OSI can also come from two
    # orthogonal peaks, which is not what center-surround looks like)
    best_run = max(rs, key=lambda r: is_center_surround(r, osi_th, rot_th).sum() / max(valid(r).sum(), 1))
    cs_units = [(r, k) for r, k in cands if r is best_run and is_center_surround(r, osi_th, rot_th)[k]]
    cs = max(cs_units or cands, key=flatness)
    # Oriented example among strongly responding units (weak units give noisy indices)
    strong = [(r, k) for r, k in cands if r['activations'][k] >= np.median(r['activations'][valid(r)])]
    oriented = max(strong, key=lambda rk: rk[0]['osi'][rk[1]] - rk[0]['rotation'][rk[1]])
    return [(cs, 'center-surround'), (oriented, 'oriented')]


def draw_example(fig, spec, r, k, verdict, orientations, color, osi_th, rot_th):
    sub = spec.subgridspec(1, 3, width_ratios=[1, 1, 1.5])
    rf = r['rfs'][k]
    vmax = float(np.abs(rf).max()) or 1.0
    titles = [f'preferred stimulus\nresponse = {r["r_pref"][k]:.2f}',
              f'rotated 90°\nresponse = {r["r_rot"][k]:.2f}']
    for j, img in enumerate([rf, np.rot90(rf, 1)]):
        ax = fig.add_subplot(sub[0, j])
        ax.imshow(img, cmap='gray', vmin=-vmax, vmax=vmax, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(titles[j], fontsize=8, color=TEXT_COLOR)
        if j == 0:
            ax.set_ylabel(f'{r["run"]}\nunit {r["channels"][k]}', fontsize=8, color=TEXT_COLOR)
        else:
            ok = r['rotation'][k] > rot_th
            ax.set_xlabel(f'rotation invariance\n= {r["r_rot"][k]:.2f} / {r["r_pref"][k]:.2f} = '
                          f'{r["rotation"][k]:.2f}  ({">" if ok else "≤"} {rot_th:g})', fontsize=8, color=TEXT_COLOR)
    ax = fig.add_subplot(sub[0, 2])
    t = r['tuning'][:, k]
    t = t / t.max() if t.max() > 0 else t
    deg = np.rad2deg(orientations.numpy())
    ax.plot(np.append(deg, 180), np.append(t, t[0]), color=color, lw=2, marker='o', ms=3)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel('grating orientation (deg)', fontsize=8, color=TEXT_COLOR)
    ax.set_ylabel('response (norm.)', fontsize=8, color=TEXT_COLOR)
    ok = r['osi'][k] < osi_th
    ax.set_title(f'orientation tuning: OSI = {r["osi"][k]:.2f}  ({"<" if ok else "≥"} {osi_th:g})\n'
                 f'{"no single preferred orientation" if ok else "one preferred orientation"}',
                 fontsize=8, color=TEXT_COLOR)
    style_axis(ax)
    return verdict


def unit_strip(ax, r, osi_th, rot_th, per_row, vmax, pooled=None):
    """All live units of a run, most center-surround first; center-surround units boxed."""
    m = valid(r)
    idx = np.where(m)[0]
    idx = idx[np.argsort(-(r['rotation'][idx] - r['osi'][idx]))]
    cs = is_center_surround(r, osi_th, rot_th)
    h, w = r['rfs'].shape[1:]
    n_rows = max(1, math.ceil(len(idx) / per_row))
    gap = 6
    grid = np.full((n_rows * (h + gap) - gap, per_row * (w + gap) - gap), np.nan)
    pos = []
    for i, k in enumerate(idx):
        row, col = divmod(i, per_row)
        y, x = row * (h + gap), col * (w + gap)
        grid[y:y + h, x:x + w] = r['rfs'][k]
        pos.append((y, x, k))
    cmap = matplotlib.colormaps['gray'].copy()
    cmap.set_bad('#ffffff')
    ax.imshow(grid, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation='nearest')
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=1.4, foreground='white')]
    for y, x, k in pos:
        if cs[k]:
            ax.add_patch(plt.Rectangle((x - 1.6, y - 1.6), w + 2.2, h + 2.2, fill=False, ec='#111111', lw=2.2))
        ax.text(x + w - 1.2, y + h - 1.0, f'{r["osi"][k]:.2f}\n{r["rotation"][k]:.2f}', ha='right', va='bottom',
                fontsize=5, color=TEXT_COLOR, path_effects=halo, linespacing=0.9)
    ax.set_xlim(-2.5, grid.shape[1] + 1.5)
    ax.set_ylim(grid.shape[0] + 1.5, -2.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    k_cs, n = int(cs.sum()), int(m.sum())
    title = f'{r["run"]}: {k_cs} of {n} units are center-surround ({100 * k_cs / n:.0f}%) — boxed'
    if pooled is not None:
        pk, pn, ns = pooled
        title = (f'{experiment_name(r["run"])} (showing seed {r["run"]}: {k_cs} of {n} center-surround, boxed;  '
                 f'all {ns} seeds: {pk} of {pn} = {100 * pk / pn:.0f}%)')
    ax.set_title(title, fontsize=9, color=TEXT_COLOR, loc='left')


def plot_cs_fraction(ax, rs, osi_th, rot_th, colors):
    """% center-surround units per experiment; with several seeds: mean ± SEM over seeds, one dot per seed."""
    exps = []
    for r in rs:
        e = experiment_name(r['run'])
        if e not in exps:
            exps.append(e)
    for i, e in enumerate(exps):
        seeds = [r for r in rs if experiment_name(r['run']) == e]
        fr = np.array([100 * is_center_surround(r, osi_th, rot_th).sum() / valid(r).sum() for r in seeds])
        k = sum(int(is_center_surround(r, osi_th, rot_th).sum()) for r in seeds)
        n = sum(int(valid(r).sum()) for r in seeds)
        color = colors[seeds[0]['run']]
        ax.bar(i, fr.mean(), width=0.6, color=color, alpha=0.85, zorder=2)
        if len(fr) > 1:
            ax.errorbar(i, fr.mean(), yerr=fr.std() / np.sqrt(len(fr)), color='#222222', capsize=4, lw=1.4, zorder=3)
            ax.scatter(i + np.linspace(-0.12, 0.12, len(fr)), fr, s=12, color='#222222', zorder=4)
        label = f'{k}/{n} units' + (f'\n{len(fr)} seeds' if len(fr) > 1 else '')
        ax.text(i, fr.mean() + 3, f'{fr.mean():.0f}%\n{label}', ha='center', va='bottom', fontsize=8,
                color=TEXT_COLOR)
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels(exps, fontsize=9, color=TEXT_COLOR)
    ax.set_ylim(0, 100)
    ax.set_ylabel('% of units center-surround', fontsize=9, color=TEXT_COLOR)
    ax.set_title('center-surround units per network', fontsize=10, color=TEXT_COLOR, loc='left')
    style_axis(ax)
    ax.grid(False, axis='x')


def make_cs_figure(results, runs, layer, osi_th, rot_th, orientations, refs, path):
    """Seeds of one experiment (run names <experiment>_exp_<i>) are pooled: one colour per experiment,
    all seeds' units in the scatter, mean ± SEM over seeds in the bar chart, one seed's units shown."""
    exps = []
    for run in runs:
        if experiment_name(run) not in exps:
            exps.append(experiment_name(run))
    colors = {run: RUN_COLORS[exps.index(experiment_name(run)) % len(RUN_COLORS)] for run in runs}
    rs = [r for r in results if r['layer'] == layer]
    by_exp = {e: [r for r in rs if experiment_name(r['run']) == e] for e in exps}
    shown = [by_exp[e][0] for e in exps]
    per_row = 16
    strip_rows = [max(1, math.ceil(valid(r).sum() / per_row)) for r in shown]
    fig = plt.figure(figsize=(15, 4.0 + 4.6 + 0.95 * sum(strip_rows) + 0.6 * len(shown)), dpi=170,
                     layout='constrained')
    outer = GridSpec(3, 1, figure=fig, height_ratios=[4.0, 4.6, 0.95 * sum(strip_rows) + 0.6 * len(shown)])

    # 1. how each unit is scored
    row1 = outer[0].subgridspec(1, 2, wspace=0.08)
    examples = example_units(rs, osi_th, rot_th)
    for i, ((r, k), verdict) in enumerate(examples):
        draw_example(fig, row1[0, i], r, k, verdict, orientations, colors[r['run']], osi_th, rot_th)
    fig.text(0.0, 1.0, f'1. How each unit is scored (left: a {examples[0][1]} unit, right: an oriented unit)',
             fontsize=11, color=TEXT_COLOR, va='bottom', weight='bold')

    # 2. classification
    row2 = outer[1].subgridspec(1, 2, width_ratios=[1.3, 1])
    ax = fig.add_subplot(row2[0, 0])
    rot = np.concatenate([r['rotation'][valid(r)] for r in rs])
    ylim = (min(-0.2, float(np.floor(rot.min() * 10) / 10) - 0.1), 1.15)
    shade_cs_region(ax, osi_th, rot_th, ylim[1])
    for e in exps:
        seeds = by_exp[e]
        osi = np.concatenate([r['osi'][valid(r)] for r in seeds])
        rot = np.concatenate([r['rotation'][valid(r)] for r in seeds])
        k = sum(int(is_center_surround(r, osi_th, rot_th).sum()) for r in seeds)
        seeds_txt = f', {len(seeds)} seeds' if len(seeds) > 1 else ''
        ax.scatter(osi, rot, s=36 if len(seeds) == 1 else 22, color=colors[seeds[0]['run']], edgecolor='white',
                   linewidth=1.0, alpha=0.9, zorder=3, label=f'{e}: {k}/{len(osi)} in the box{seeds_txt}')
    for (name, v), marker in zip(refs.items(), ('o', 'D')):
        ax.scatter([v['osi']], [v['rotation']], s=60, marker=marker, facecolor='none', edgecolor='#333333',
                   linewidth=1.4, zorder=4)
        ax.annotate(name, (v['osi'], v['rotation']), xytext=(7, -3), textcoords='offset points', fontsize=7,
                    color=TEXT_COLOR, va='top')
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(*ylim)
    ax.set_xlabel('orientation selectivity (OSI)  →  more oriented', fontsize=9, color=TEXT_COLOR)
    ax.set_ylabel('rotation invariance  →  more center-surround', fontsize=9, color=TEXT_COLOR)
    ax.set_title(f'2. Classify: each dot is one {layer} unit', fontsize=10, color=TEXT_COLOR, loc='left',
                 weight='bold')
    style_axis(ax)
    ax.legend(fontsize=8, frameon=False, loc='lower left')
    plot_cs_fraction(fig.add_subplot(row2[0, 1]), rs, osi_th, rot_th, colors)

    # 3. every unit
    row3 = outer[2].subgridspec(len(shown), 1, height_ratios=[0.95 * n + 0.6 for n in strip_rows])
    vmax = shared_vmax(shown)
    for i, (e, r) in enumerate(zip(exps, shown)):
        seeds = by_exp[e]
        pooled = None
        if len(seeds) > 1:
            pooled = (sum(int(is_center_surround(x, osi_th, rot_th).sum()) for x in seeds),
                      sum(int(valid(x).sum()) for x in seeds), len(seeds))
        unit_strip(fig.add_subplot(row3[i, 0]), r, osi_th, rot_th, per_row, vmax, pooled)
    fig.suptitle(f'3. Every {layer} unit, most center-surround first (tile numbers: OSI over rotation invariance). '
                 f'Dead units excluded.', fontsize=9, color=MUTED_TEXT, y=-0.005, va='top')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description='Quantify center-surround vs. oriented receptive fields')
    parser.add_argument('run_dirs', nargs='+', help='Run directories (containing checkpoint_*.pt)')
    parser.add_argument('--layers', nargs='+', default=['retina', 'vvs1'], choices=LAYERS)
    parser.add_argument('--post_relu', action='store_true',
                        help='Use the response after the ReLU (default: before, as in the RF figures)')
    parser.add_argument('--checkpoint', default=None, help='Checkpoint file (default: the latest in each run dir)')
    parser.add_argument('--config', default=None)
    parser.add_argument('--out_dir', default=None, help='Default: <parent of the runs>/rf_figures')
    cs = parser.add_argument_group('center-surround classification')
    cs.add_argument('--cs_layer', default='retina', choices=LAYERS)
    cs.add_argument('--cs_only', action='store_true',
                    help='Only make the center-surround figure (for many runs, e.g. all seeds)')
    parser.add_argument('--include_unfinished', action='store_true',
                        help='Also use runs that are still training (no results.json), at their latest checkpoint')
    cs.add_argument('--cs_osi', type=float, default=0.3, help='Center-surround: OSI below this ...')
    cs.add_argument('--cs_rot', type=float, default=0.3, help='... and rotation invariance above this')
    g = parser.add_argument_group('gratings')
    g.add_argument('--orientations', type=int, default=16, help='Orientations over 0-180 deg')
    g.add_argument('--sfs', type=int, default=10, help='Spatial frequencies, log-spaced 1/32 to 0.4 cycles/px')
    g.add_argument('--phases', type=int, default=8)
    g.add_argument('--amplitude', type=float, default=0.5,
                   help='Grating amplitude in normalised pixel units (0.5 = 50%% Michelson contrast)')
    am = parser.add_argument_group('activation maximisation (for the receptive fields)')
    am.add_argument('--restarts', type=int, default=8)
    am.add_argument('--am_steps', type=int, default=256)
    am.add_argument('--am_lr', type=float, default=0.1)
    am.add_argument('--norm', type=float, default=5.0)
    am.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    args.pre_relu = not args.post_relu
    args.method = 'actmax'

    run_dirs = [Path(d) for d in args.run_dirs if Path(d).is_dir() and any(Path(d).glob('checkpoint_*.pt'))]
    if not args.include_unfinished:
        unfinished = [d for d in run_dirs if not (d / 'results.json').is_file()]
        if unfinished:
            print('skipping unfinished runs:', ', '.join(d.name for d in unfinished))
        run_dirs = [d for d in run_dirs if d not in unfinished]
    if not run_dirs:
        raise SystemExit("No run directories with checkpoints given")
    if args.cs_only:
        args.layers = [args.cs_layer]

    orientations = torch.arange(args.orientations, dtype=torch.float32) * math.pi / args.orientations
    sfs = torch.logspace(math.log10(1 / 32), math.log10(0.4), args.sfs)
    phases = torch.arange(args.phases, dtype=torch.float32) * 2 * math.pi / args.phases

    results, runs, image_size = [], [], 32
    for run_dir in run_dirs:
        model, config, ckpt_path = load_model(run_dir, args.checkpoint, args.config, args.device)
        image_size = config.get('model', {}).get('image_size', 32)
        gratings = make_gratings(image_size, orientations, sfs, phases, args.amplitude)
        epoch_index = int(re.search(r'checkpoint_(\d+)\.pt', ckpt_path.name).group(1))
        runs.append(run_dir.name)
        for layer in args.layers:
            q = quantify(model, config, layer, args, gratings, orientations, sfs)
            q.update(run=run_dir.name, layer=layer, method='actmax', epoch=epoch_index + 1,
                     accuracy=accuracy_at(run_dir, epoch_index), checkpoint=str(ckpt_path))
            results.append(q)
            m = valid(q)
            print(f"{run_dir.name:10s} {layer:7s} epoch {epoch_index + 1}: n={int(m.sum())}  "
                  f"OSI {np.mean(q['osi'][m]):.2f} ± {np.std(q['osi'][m]) / np.sqrt(m.sum()):.2f}  "
                  f"rotation inv. {np.mean(q['rotation'][m]):.2f} ± {np.std(q['rotation'][m]) / np.sqrt(m.sum()):.2f}")

    # Reference filters at each layer's receptive-field size
    model, config, _ = load_model(run_dirs[0], args.checkpoint, args.config, 'cpu')
    gratings = make_gratings(image_size, orientations, sfs, phases, args.amplitude)
    refs_by_layer = {}
    for layer in args.layers:
        size = min(receptive_field_size(layer_stack(model, layer, args.pre_relu)), image_size)
        refs_by_layer[layer] = reference_values(size, image_size, gratings, orientations, sfs)
    for name, v in refs_by_layer[args.layers[0]].items():
        print(f"reference {name:12s} OSI {v['osi']:.2f}  rotation inv. {v['rotation']:.2f}")

    out_dir = Path(args.out_dir) if args.out_dir else run_dirs[0].parent / 'rf_figures'
    out_dir.mkdir(parents=True, exist_ok=True)
    where = 'after' if args.post_relu else 'before'
    caption = (f'Receptive fields: activation maximisation {where} ReLU (best of {args.restarts} starts). '
               f'Tile labels: o = orientation selectivity (OSI), r = rotation invariance; top-left = channel.\n'
               f'OSI: full-field gratings ({args.orientations} orientations x {args.sfs} spatial frequencies x '
               f'{args.phases} phases, {args.amplitude * 100:.0f}% contrast), tuning at the preferred spatial '
               f'frequency, OSI = 1 - circular variance. Rotation invariance = response to the receptive field '
               f'rotated by 90 deg, relative to the unrotated one. Dead channels excluded.')
    path = out_dir / 'rf_quantification.png'
    if not args.cs_only:
        make_figure(results, runs, args.layers, refs_by_layer, orientations, path, caption)
    if args.cs_layer in args.layers:
        cs_path = out_dir / f'rf_center_surround_{args.cs_layer}.png'
        make_cs_figure(results, runs, args.cs_layer, args.cs_osi, args.cs_rot, orientations,
                       refs_by_layer[args.cs_layer], cs_path)
        for r in results:
            if r['layer'] == args.cs_layer:
                k, n = int(is_center_surround(r, args.cs_osi, args.cs_rot).sum()), int(valid(r).sum())
                print(f"{r['run']:10s} {args.cs_layer}: {k}/{n} center-surround ({100 * k / n:.0f}%)")
        print(f"center-surround figure -> {cs_path}")

    summary = {
        'references': refs_by_layer,
        'runs': [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()
                  if k not in ('rfs', 'tuning', 'consistency')} for r in results],
        'center_surround_rule': {'layer': args.cs_layer, 'osi_below': args.cs_osi, 'rotation_above': args.cs_rot},
    }
    with open(out_dir / 'rf_quantification.json', 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    if not args.cs_only:
        print(f"figure -> {path}")


if __name__ == '__main__':
    main()
