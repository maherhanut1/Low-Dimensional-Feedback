"""
Retina RF figures and center-surround vs oriented classification, pre- and post-activation.
No filtering: every filter of every network is drawn and classified.

RFs (computed by generate_receptive_fields.py, unchanged, --sort reliability; read from each run's rfs/):
    pre   gradient_pre      gradient of the filter's pre-ReLU output at the centre pixel, at a gray image
    post  gradient_natural  gradient of the filter's post-ReLU output at the centre pixel, averaged over
                            the CIFAR-10 test images where the filter fires

Classification of each RF (same gratings, measures and thresholds as retina_unit_measures.py /
retina_rf_analysis.py, applied to the RF image): full-field gratings, 16 orientations x 10 spatial
frequencies x 8 phases, amplitude 0.5, cropped to the RF window; the RF's response to a grating is
RF . grating. Best phase, at the preferred frequency:
    OSI = |sum R(theta) e^{2i theta}| / sum R(theta)
    BPI = 1 - R_uniform / R_best      (R_uniform: response to a uniform field +-0.5)
Classes:
    oriented         OSI > 0.5
    center-surround  OSI < 0.3 and BPI >= 0.5
    blob             OSI < 0.3 and BPI < 0.5
    intermediate     0.3 <= OSI <= 0.5
    no RF            zero gradient (pre: dead filter; post: never active on any test image)

Writes <root>/rf_figures/:
    rfs/<network>.png   pre and post RFs of the network, each sorted by reliability
    rf_classes.png      class fractions per experiment type (5 networks pooled), pre and post
    rf_classes.json     OSI, BPI and class of every filter

Usage (from the repo root, after generate_receptive_fields.py --method gradient_pre / gradient_natural
--sort reliability on all runs):
    python scripts/retina_rf_figures.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from generate_receptive_fields import draw_panel, add_colorbar, crop_box, TEXT_COLOR, MUTED_TEXT
from quantify_receptive_fields import make_gratings
from retina_unit_measures import network_list, ROOT, FAMILIES
from retina_rf_analysis import perm_trend, CIRC_TH, ORI_TH, BPI_TH

KINDS = {'pre': ('gradient_pre', 'Pre-activation (pre-ReLU gradient at gray)'),
         'post': ('gradient_natural', 'Post-activation (post-ReLU gradient, averaged over images where the filter fires)')}
CLASSES = ['center-surround', 'blob', 'intermediate', 'oriented', 'no RF']
COLORS = {'center-surround': '#257de0', 'blob': '#00b894', 'intermediate': '#b0b0b0', 'oriented': '#f47230',
          'no RF': '#e4e4e4'}
LABELS = dict({f'LDFA_{r}_bp_rest': f'LDFA\nr={r}' for r in (1, 2, 4, 8, 32)}, BP_bn32='BP\nbn32', BP_bn4='BP\nbn4')


def osi_bpi(rfs, gratings, orientations):
    """OSI and BPI of RF images (N, s, s), RF response to a grating = RF . grating."""
    s = rfs.shape[-1]
    lo, hi = crop_box(gratings.shape[-1], s)
    g = gratings[..., lo:hi, lo:hi].double()
    r = torch.einsum('ospxy,nxy->ospn', g, rfs)            # (O, S, P, N)
    peak = r.amax(dim=2)                                   # best phase (O, S, N)
    n = rfs.shape[0]
    pref = peak.amax(dim=0).argmax(dim=0)
    tuning = peak[:, pref, torch.arange(n)].clamp_min(0)   # (O, N)
    total = tuning.sum(0)
    vec = (tuning * torch.exp(2j * orientations.double().view(-1, 1))).sum(0)
    osi = vec.abs() / total.clamp_min(1e-300)
    best = peak.amax(dim=(0, 1)).clamp_min(1e-300)
    uni = 0.5 * rfs.sum((1, 2)).abs()                      # best of +-0.5 uniform fields
    bpi = 1 - uni / best
    return osi.numpy(), bpi.numpy()


def classify(osi, bpi):
    if osi > ORI_TH:
        return 'oriented'
    if osi < CIRC_TH:
        return 'center-surround' if bpi >= BPI_TH else 'blob'
    return 'intermediate'


def network_figure(res, path):
    n = len(res['pre']['rfs'])
    per_row = 8 if n > 8 else n
    rows = math.ceil(n / per_row)
    fig, axes = plt.subplots(1, 2, figsize=(2 * 0.9 * per_row + 1.8, 0.9 * rows + 1.4), dpi=200,
                             layout='constrained')
    for ax, kind in zip(axes, ('pre', 'post')):
        r = res[kind]
        im = draw_panel(ax, r, 1.0, labels=True, per_row=per_row, fontsize=6, dead_text=r.get('dead_text', 'dead'))
        n_dead = int(r['dead'].sum())
        ax.set_title(f'{KINDS[kind][1]}' + (f', {n_dead} {r["dead_text"]}' if n_dead else ''),
                     fontsize=7.5, color=TEXT_COLOR, loc='left')
    add_colorbar(fig, im, list(axes), 1.0, 'gradient_pre')
    r = res['pre']
    fig.suptitle(f'{r["run"]} — retina, epoch {r["epoch"]}, test acc {r["accuracy"] * 100:.1f}%',
                 fontsize=9, color=TEXT_COLOR, x=0.01, ha='left')
    fig.text(0.01, -0.02, 'Each panel sorted by reliability, most reliable first: label = correlation, over the 10,000 '
             'CIFAR-10 test images, between the filter\'s response and its RF\'s prediction; top left = channel. '
             'Each tile scaled to its own maximum.', fontsize=6, color=MUTED_TEXT, ha='left', va='top', wrap=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def classes_figure(units, path):
    fams = [f for f in FAMILIES if any(u['family'] == f for u in units)]
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.6), sharey=True)
    summary = {}
    for ax, kind in zip(axes, ('pre', 'post')):
        us = [u for u in units if u['kind'] == kind]
        pooled = {f: {c: sum(u['cls'] == c for u in us if u['family'] == f) for c in CLASSES} for f in fams}
        nets = {}
        for u in us:
            nets.setdefault(u['network'], dict(family=u['family'], cls=[]))['cls'].append(u['cls'])
        for v in nets.values():
            v['rank'] = int(v['family'].split('_')[1]) if v['family'].startswith('LDFA') else None
            for c in ('center-surround', 'oriented'):
                v[f'frac_{c}'] = float(np.mean([x == c for x in v['cls']]))
        trend = {c: perm_trend(nets, f'frac_{c}') for c in ('center-surround', 'oriented')}
        summary[kind] = dict(pooled=pooled, trend=trend)
        for i, f in enumerate(fams):
            total = sum(pooled[f].values())
            b = 0.0
            for c in CLASSES:
                v = pooled[f][c] / total
                ax.bar(i, v, bottom=b, width=0.7, color=COLORS[c], edgecolor='white', lw=1.5,
                       label=c if i == 0 else None)
                if v >= 0.04:
                    ax.text(i, b + v / 2, f'{100 * v:.0f}%', ha='center', va='center', fontsize=8,
                            color=TEXT_COLOR if c in ('no RF', 'intermediate') else 'white')
                b += v
            ax.text(i, 1.01, f'n={total}', ha='center', va='bottom', fontsize=7.5, color=MUTED_TEXT)
        ax.set_xticks(range(len(fams)), [LABELS[f] for f in fams])
        ax.axvline(4.5, color='#bbbbbb', lw=1)
        ax.set_ylim(0, 1.06)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_title(f'{KINDS[kind][1].split(" (")[0]} RFs\nLDFA, Spearman with log2(rank) over 25 networks:\n'
                     f'center-surround rho = {trend["center-surround"][0]:+.2f} (p = {trend["center-surround"][1]:.1g}), '
                     f'oriented rho = {trend["oriented"][0]:+.2f} (p = {trend["oriented"][1]:.1g})',
                     fontsize=9.5, color=TEXT_COLOR, loc='left')
    axes[0].set_ylabel('fraction of retina filters (5 networks pooled)', color=TEXT_COLOR)
    h, l = axes[1].get_legend_handles_labels()
    axes[1].legend(h[::-1], l[::-1], loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8.5)
    fig.text(0.01, 0.01, 'All filters, no filtering. Each RF\'s OSI and band-pass index (BPI) from gratings '
             '(RF . grating; 16 orientations x 10 spatial frequencies x 8 phases).  oriented: OSI > 0.5;  '
             'center-surround: OSI < 0.3, BPI >= 0.5;  blob: OSI < 0.3, BPI < 0.5;  intermediate: otherwise;\n'
             'no RF: zero gradient (pre: dead filter; post: never active on any test image).  Pre: gradient of the '
             'pre-ReLU output at gray.  Post: gradient of the post-ReLU output averaged over the images where the filter fires.',
             fontsize=7, color=MUTED_TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=str(ROOT))
    args = p.parse_args()
    root = Path(args.root)
    out = root / 'rf_figures'
    (out / 'rfs').mkdir(parents=True, exist_ok=True)

    orientations = torch.linspace(0, math.pi, 17)[:-1]
    sfs = torch.logspace(math.log10(1 / 32), math.log10(0.4), 10)
    gratings = make_gratings(32, orientations, sfs, torch.linspace(0, 2 * math.pi, 9)[:-1], 0.5)

    units = []
    for fam, name in network_list(root):
        res = {kind: np.load(root / name / 'rfs' / f'retina_{method}_by_reliability.npy', allow_pickle=True).item()
               for kind, (method, _) in KINDS.items()}
        network_figure(res, out / 'rfs' / f'{name}.png')
        for kind, r in res.items():
            raw = torch.tensor(r['raw']['rfs'], dtype=torch.float64)       # unscaled gradients, reliability order
            osi, bpi = osi_bpi(raw, gratings, orientations)
            for i, ch in enumerate(r['channels']):
                dead = bool(r['dead'][i])
                units.append(dict(family=fam, network=name, kind=kind, channel=int(ch),
                                  reliability=float(r['activations'][i]),
                                  osi=None if dead else float(osi[i]), bpi=None if dead else float(bpi[i]),
                                  cls='no RF' if dead else classify(osi[i], bpi[i])))
        print(f'{name:24s} done', flush=True)

    summary = classes_figure(units, out / 'rf_classes.png')
    json.dump(dict(summary=summary, units=units), open(out / 'rf_classes.json', 'w'), indent=1)
    for kind, s in summary.items():
        print(kind)
        for f, d in s['pooled'].items():
            t = sum(d.values())
            print(f'  {f:16s} n={t:3d}  ' + '  '.join(f'{c} {100 * v / t:4.1f}%' for c, v in d.items()))
        print('  trend', {c: (round(a, 2), b) for c, (a, b) in s['trend'].items()})
    print('->', out)


if __name__ == '__main__':
    main()
