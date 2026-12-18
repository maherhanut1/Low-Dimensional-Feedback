"""
Retina receptive-field analysis across LDFA feedback ranks (stage 2; stage 1 is
scripts/retina_unit_measures.py, which this reads).

1. Response threshold. A unit's response strength is its `drive`: the std over CIFAR-10 test
   images of its post-ReLU response, times the norm of VVS1's weights reading it (invariant to
   the ReLU rescaling symmetry). The overall drive level differs between networks (low-rank
   networks run ~5x higher, at the same ablation importance), so each unit's drive is taken
   relative to its network's median unit. The distribution of log10(relative drive), pooled over
   all units, has a single mode and a weak tail (no gap to split with a mixture model), so weak
   units are the tail by Tukey's outlier rule: below Q1 - 1.5 IQR. Checked against mean-ablation
   (units below threshold should not matter to accuracy) and repeated over thresholds from 1/4x
   to 4x the chosen one (sensitivity analysis).

2. Classification of the units above threshold, from gratings (network responses, pre-ReLU):
       oriented         OSI > 0.5
       center-surround  OSI < 0.3 and band-pass index >= 0.5 (an antagonistic surround cancels
                        at least half of the centre's drive by uniform light)
       blob             OSI < 0.3 and band-pass index < 0.5 (circular, no real surround)
       intermediate     0.3 <= OSI <= 0.5
   (reference: an ideal DoG has OSI 0 and BPI ~1, an ideal Gabor OSI 0.67, a Gaussian BPI ~0)

3. Statistics with the network as the unit of replication (5 networks per rank): the trend
   with rank is the Spearman correlation between log2(rank) and the network-level value over the
   25 LDFA networks (permutation p over networks); each rank vs BP_bn32 by an exact Mann-Whitney test.

Writes to <root>/rf_figures/retina_analysis/: threshold.png, classification.png, gallery.png,
results.json.

Usage (from the repo root):
    python scripts/retina_rf_analysis.py
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu

ROOT = Path('artifacts/training_checkpoints/cifar10_gray/retina_vvs')
RANKS = [1, 2, 4, 8, 32]
CIRC_TH, ORI_TH, BPI_TH = 0.3, 0.5, 0.5
CLASSES = ['center-surround', 'blob', 'intermediate', 'oriented']
CLASS_COLORS = {'center-surround': '#257de0', 'blob': '#00b894', 'intermediate': '#b0b0b0', 'oriented': '#f47230'}
TEXT, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
BP_COLOR, BP4_COLOR = '#555555', '#a0a0a0'


def rank_colors():
    cmap = plt.get_cmap('Blues')
    return {r: cmap(v) for r, v in zip(RANKS, np.linspace(0.45, 0.95, len(RANKS)))}


def style(ax, ygrid=True):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def classify(u):
    osi, bpi = u['osi'], u['bpi']
    if osi > ORI_TH:
        return 'oriented'
    if osi < CIRC_TH:
        return 'center-surround' if bpi >= BPI_TH else 'blob'
    return 'intermediate'


# ----------------------------------------------------------------------------- threshold

def relative_log_drive(units):
    """log10(drive / median drive of the unit's network)."""
    drive = np.array([max(u['drive'], 1e-12) for u in units])
    nets = np.array([u['network'] for u in units])
    rel = np.empty_like(drive)
    for n in dict.fromkeys(nets):
        m = nets == n
        rel[m] = drive[m] / np.median(drive[m])
    return np.log10(rel)


def fit_threshold(x):
    """Tukey's lower fence."""
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1 - 1.5 * (q3 - q1)), float(q1), float(q3)


# ----------------------------------------------------------------------------- per-network summaries

def network_table(units, keep):
    nets = {}
    for u, k in zip(units, keep):
        n = nets.setdefault(u['network'], dict(family=u['family'], rank=u['rank'], exp=u['exp'],
                                               n_total=0, n_kept=0, osi=[], cls=[], acc=u['net_acc']))
        n['n_total'] += 1
        if k:
            n['n_kept'] += 1
            n['osi'].append(u['osi'])
            n['cls'].append(classify(u))
    for n in nets.values():
        m = max(n['n_kept'], 1)
        n['median_osi'] = float(np.median(n['osi'])) if n['osi'] else float('nan')
        for c in CLASSES:
            n[f'frac_{c}'] = n['cls'].count(c) / m
        n['frac_circular'] = n['frac_center-surround'] + n['frac_blob']
    return nets


def perm_trend(nets, key, n_perm=20000, seed=0):
    ldfa = [n for n in nets.values() if n['rank'] is not None]
    x = np.array([math.log2(n['rank']) for n in ldfa]); y = np.array([n[key] for n in ldfa])
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    rho = spearmanr(x, y)[0]
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(rng.permutation(x), y)[0] for _ in range(n_perm)])
    return float(rho), float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))


def per_rank(nets, key):
    out = {}
    for r in RANKS:
        v = np.array([n[key] for n in nets.values() if n['rank'] == r])
        out[r] = (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))), v)
    return out


def vs_bp(nets, key):
    bp = [n[key] for n in nets.values() if n['family'] == 'BP_bn32']
    res = {}
    for r in RANKS:
        v = [n[key] for n in nets.values() if n['rank'] == r]
        res[r] = float(mannwhitneyu(v, bp, alternative='two-sided', method='exact').pvalue)
    return res


# ----------------------------------------------------------------------------- figures

def threshold_figure(units, log_drive, th, q1, q3, keep, sens, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw=dict(wspace=0.32))

    ax = axes[0]
    x = np.clip(log_drive, -3, None)
    bins = np.linspace(-3.05, x.max() + 0.05, 80)
    ax.hist(x[~keep], bins=bins, color='#c9c9c9', label=f'excluded ({(~keep).sum()})', zorder=2)
    ax.hist(x[keep], bins=bins, color='#257de0', alpha=0.85, label=f'kept ({keep.sum()})', zorder=2)
    ax.axvspan(q1, q3, color=GRID, zorder=1, lw=0)
    ax.axvline(th, color='#c0392b', lw=1.5, zorder=4)
    ax.text(th, ax.get_ylim()[1] * 0.97, f' Q1 - 1.5 IQR\n = {10 ** th:.2f} x network median', color='#c0392b',
            fontsize=8, va='top')
    ax.text(-3.0, ax.get_ylim()[1] * 0.55, 'dead units\n(drive < 0.001,\nshown at -3)', fontsize=7, color=MUTED)
    ax.set_xlabel('log10 (drive / network median drive)', fontsize=9, color=TEXT)
    ax.set_ylabel('units (all 35 networks)', fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.set_title('A  Response strength relative to the network\nthreshold = Tukey lower fence; gray band = IQR',
                 fontsize=10, color=TEXT, loc='left')
    style(ax)

    ax = axes[1]
    drop = np.array([u['abl_drop'] for u in units])
    ax.scatter(x[~keep], drop[~keep], s=9, color='#9a9a9a', zorder=3, label='excluded')
    ax.scatter(x[keep], drop[keep], s=9, color='#257de0', alpha=0.5, zorder=3, label='kept')
    ax.set_yscale('symlog', linthresh=1)
    ax.axvline(th, color='#c0392b', lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    below = drop[~keep]
    ax.set_title(f'B  Accuracy drop when a unit is ablated\nexcluded: median {np.median(below):.2f}, '
                 f'max {below.max():.2f} pp | kept: median {np.median(drop[keep]):.2f} pp',
                 fontsize=10, color=TEXT, loc='left')
    ax.set_xlabel('log10 (drive / network median drive)', fontsize=9, color=TEXT)
    ax.set_ylabel('test accuracy drop when mean-ablated (pp)', fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    style(ax)

    ax = axes[2]
    mult = sens['multipliers']
    for key, label, col in (('frac_oriented', 'oriented', CLASS_COLORS['oriented']),
                            ('frac_center-surround', 'center-surround', CLASS_COLORS['center-surround']),
                            ('median_osi', 'median OSI', TEXT)):
        ax.plot(mult, sens[key], marker='o', ms=5, lw=1.8, color=col, label=label)
    ax.axvline(1, color='#c0392b', lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale('log', base=2)
    ax.set_xticks(mult, [f'x{m:g}\n{n} kept' for m, n in zip(mult, sens['n_kept'])])
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel('threshold, relative to the chosen one', fontsize=9, color=TEXT)
    ax.set_ylabel('Spearman rho with log2(rank)\n(25 LDFA networks)', fontsize=9, color=TEXT)
    ax.legend(fontsize=8, frameon=False, loc='lower left')
    ax.set_title('C  Do the rank trends depend on the threshold?', fontsize=10, color=TEXT, loc='left')
    style(ax)

    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def classification_figure(nets, stats, path):
    colors = rank_colors()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1, 1.3]))
    xs = np.arange(len(RANKS))
    bp = [n for n in nets.values() if n['family'] == 'BP_bn32']
    bp4 = [n for n in nets.values() if n['family'] == 'BP_bn4']

    def refs(ax, key):
        for vals, col, name, x in ((bp, BP_COLOR, 'BP_bn32', len(RANKS) + 0.1), (bp4, BP4_COLOR, 'BP_bn4', len(RANKS) + 0.9)):
            v = [n[key] for n in vals]
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(v)), v, s=22, color=col, edgecolor='white', lw=0.5, zorder=3)
            ax.errorbar(x + 0.25, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt='o', ms=6, color=col,
                        capsize=3, zorder=4)

    for ax, key, ylabel, title in ((axes[0], 'median_osi', 'median OSI of the network\'s kept units', 'A  Orientation selectivity'),
                                   (axes[1], 'frac_oriented', 'fraction of kept units', 'B  Oriented units (OSI > 0.5)')):
        pr = stats['per_rank'][key]
        for i, r in enumerate(RANKS):
            v = pr[r][2]
            ax.scatter(i - 0.12 + rng.uniform(-0.08, 0.08, len(v)), v, s=22, color=colors[r], edgecolor='white', lw=0.5, zorder=3)
            ax.errorbar(i + 0.15, pr[r][0], yerr=pr[r][1], fmt='o', ms=7, color=colors[r], mec=TEXT, mew=0.6,
                        capsize=3, zorder=4)
        ax.plot(xs + 0.15, [pr[r][0] for r in RANKS], color=TEXT, lw=1, zorder=2)
        refs(ax, key)
        t = stats['trend'][key]
        ax.set_title(f'{title}\nrho with rank = {t[0]:+.2f}, p = {t[1]:.1g} (25 networks)',
                     fontsize=10, color=TEXT, loc='left')
        ax.set_xticks(list(xs) + [len(RANKS) + 0.1, len(RANKS) + 0.9], [f'r={r}' for r in RANKS] + ['BP\nbn32', 'BP\nbn4'],
                      fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
        ax.set_ylim(0, 1)
        style(ax)

    # Stacked composition, mean over the 5 networks of each group
    ax = axes[2]
    groups = [(f'r={r}', [n for n in nets.values() if n['rank'] == r]) for r in RANKS] + [('BP bn32', bp), ('BP bn4', bp4)]
    bottom = np.zeros(len(groups))
    for c in CLASSES:
        v = np.array([np.mean([n[f'frac_{c}'] for n in g]) for _, g in groups])
        ax.bar(np.arange(len(groups)), v, bottom=bottom, color=CLASS_COLORS[c], width=0.7, label=c,
               edgecolor='white', linewidth=1.5, zorder=3)
        for i, (val, b) in enumerate(zip(v, bottom)):
            if val > 0.06:
                ax.text(i, b + val / 2, f'{100 * val:.0f}%', ha='center', va='center', fontsize=7.5,
                        color='white' if c != 'intermediate' else TEXT)
        bottom += v
    ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel('fraction of kept units (mean of 5 networks)', fontsize=9, color=TEXT)
    t = stats['trend']
    ax.set_title(f'C  Unit types (mean of 5 networks per group)\nrho with rank: center-surround '
                 f'{t["frac_center-surround"][0]:+.2f} (p = {t["frac_center-surround"][1]:.1g}), '
                 f'oriented {t["frac_oriented"][0]:+.2f} (p = {t["frac_oriented"][1]:.1g})', fontsize=10, color=TEXT, loc='left')
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    style(ax)
    fig.text(0.5, -0.04, 'Dots = networks (5 per group); marker with bar = mean ± SEM. Only units above the response '
             'threshold. Center-surround: OSI < 0.3 and band-pass index >= 0.5; blob: OSI < 0.3, band-pass index < 0.5; '
             'oriented: OSI > 0.5.', ha='center', fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def gallery_figure(units, rfs, keep, path, per_row=16):
    """Every kept unit of each rank's first network, grouped by class; excluded units at the end."""
    fams = [f'LDFA_{r}_bp_rest' for r in RANKS] + ['BP_bn32']
    fig, axes = plt.subplots(len(fams), 1, figsize=(16, 2.3 * len(fams)), gridspec_kw=dict(hspace=0.55))
    cm = plt.get_cmap('gray').copy(); cm.set_bad('white')
    for ax, fam in zip(axes, fams):
        idx = [i for i, u in enumerate(units) if u['network'] == fam]
        order = sorted(idx, key=lambda i: (not keep[i], CLASSES.index(classify(units[i])) if keep[i] else 0,
                                           units[i]['osi']))
        s = rfs.shape[-1]
        rows = math.ceil(len(order) / per_row)
        img = np.full((rows * (s + 4), per_row * (s + 1)), np.nan)
        for j, i in enumerate(order):
            rr, cc = divmod(j, per_row)
            t = rfs[i] / max(np.abs(rfs[i]).max(), 1e-12)
            img[rr * (s + 4): rr * (s + 4) + s, cc * (s + 1): cc * (s + 1) + s] = t
        ax.imshow(img, cmap=cm, vmin=-1, vmax=1, interpolation='nearest')
        for j, i in enumerate(order):
            rr, cc = divmod(j, per_row)
            x0, y0 = cc * (s + 1), rr * (s + 4)
            col = CLASS_COLORS[classify(units[i])] if keep[i] else '#c9c9c9'
            ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec=col, lw=2))
            ax.text(x0 + s / 2 - 0.5, y0 + s + 0.3, f"{units[i]['osi']:.2f}/{units[i]['bpi']:.1f}" if keep[i] else 'weak',
                    ha='center', va='top', fontsize=5.5, color=MUTED)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f'{fam} (experiment 1)', fontsize=9, color=TEXT, loc='left')
    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, ec=CLASS_COLORS[c], lw=2) for c in CLASSES] + \
              [plt.Rectangle((0, 0), 1, 1, fill=False, ec='#c9c9c9', lw=2)]
    fig.legend(handles, CLASSES + ['below response threshold'], loc='upper center', ncol=5, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.925))
    fig.text(0.5, 0.08, 'Post-ReLU RFs (gradient_natural), frame colour = class; label = OSI / band-pass index.',
             ha='center', fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--dir', default=str(ROOT / 'rf_figures' / 'retina_analysis'))
    args = p.parse_args()
    d = Path(args.dir)
    units = json.load(open(d / 'retina_units.json'))
    rfs = np.load(d / 'retina_units_rfs.npz', allow_pickle=True)['rfs']
    log_drive = relative_log_drive(units)

    th, q1, q3 = fit_threshold(log_drive)
    keep = log_drive >= th
    nets = network_table(units, keep)

    keys = ['median_osi', 'frac_oriented', 'frac_center-surround', 'frac_blob', 'frac_circular']
    stats = dict(threshold_log10_relative_drive=th, threshold_relative_drive=10 ** th, q1=q1, q3=q3,
                 trend={k: perm_trend(nets, k) for k in keys},
                 per_rank={k: per_rank(nets, k) for k in keys},
                 vs_bp32={k: vs_bp(nets, k) for k in keys})

    mult = [0.25, 0.5, 1, 2, 4]
    sens = dict(multipliers=mult, n_kept=[], **{k: [] for k in ('median_osi', 'frac_oriented', 'frac_center-surround')})
    for m in mult:
        sens['n_kept'].append(int((log_drive >= th + math.log10(m)).sum()))
        n_m = network_table(units, log_drive >= th + math.log10(m))
        for k in ('median_osi', 'frac_oriented', 'frac_center-surround'):
            sens[k].append(perm_trend(n_m, k, n_perm=2000)[0])

    threshold_figure(units, log_drive, th, q1, q3, keep, sens, d / 'threshold.png')
    classification_figure(nets, stats, d / 'classification.png')
    gallery_figure(units, rfs, keep, d / 'gallery.png')

    # ---- report
    print(f'threshold: drive >= {10 ** th:.4g} x network median (log10 {th:.3f}); kept {keep.sum()}/{len(keep)} units')
    drop = np.array([u['abl_drop'] for u in units])
    print(f'ablation drop: excluded median {np.median(drop[~keep]):.3f} max {drop[~keep].max():.3f} | '
          f'kept median {np.median(drop[keep]):.3f}')
    for fam in [f'LDFA_{r}_bp_rest' for r in RANKS] + ['BP_bn32', 'BP_bn4']:
        g = [n for n in nets.values() if n['family'] == fam]
        print(f'{fam:16s} kept {np.mean([n["n_kept"] for n in g]):5.1f}/{g[0]["n_total"]}  '
              f'median OSI {np.mean([n["median_osi"] for n in g]):.2f}  ' +
              '  '.join(f'{c} {100 * np.mean([n[f"frac_{c}"] for n in g]):4.1f}%' for c in CLASSES))
    for k in keys:
        rho, pv = stats['trend'][k]
        print(f'trend {k:22s} rho {rho:+.2f} p {pv:.2g} | vs BP_bn32 p: ' +
              ' '.join(f'r{r}={stats["vs_bp32"][k][r]:.3f}' for r in RANKS))
    print('sensitivity (rho at threshold x', mult, '):', {k: np.round(v, 2).tolist() for k, v in sens.items() if k not in ('multipliers',)})

    out = dict(stats={**stats, 'per_rank': {k: {r: dict(mean=v[0], sem=v[1], values=v[2].tolist()) for r, v in pr.items()}
                                            for k, pr in stats['per_rank'].items()}},
               sensitivity=sens,
               networks={k: {kk: vv for kk, vv in v.items() if kk not in ('osi', 'cls')} for k, v in nets.items()})
    with open(d / 'results.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(f'-> {d}')


if __name__ == '__main__':
    main()
