"""
Per-unit measurements of the retina output units of every retina/VVS network (stage 1 of the
retina RF analysis; scripts/retina_rf_analysis.py does the thresholding, classification and stats).

For every retina output channel k of every network (LDFA_{r}_bp_rest[_exp_i], BP_bn32[_exp_i],
BP_bn4[_exp_i]), on the 10,000 CIFAR-10 test images (grayscale, normalised to [-1, 1]):

  Response strength
    resp_sd      std over images of the unit's post-ReLU response at the image centre
    out_norm     L2 norm of VVS1's weights reading channel k
    drive        resp_sd * out_norm: the response as VVS1 receives it. A ReLU unit can be scaled
                 by c and its outgoing weights by 1/c without changing the network, so resp_sd
                 alone is arbitrary; drive is invariant to that rescaling, and comparable across
                 units and networks.
    active_frac  fraction of images where the centre unit fires
    abl_drop     test-accuracy drop (percentage points) when channel k is mean-ablated (replaced
                 by its mean activation map over the test set): the unit's functional importance

  Shape (all from the network's responses or exact gradients; weights loaded into a plain BP net)
    osi          orientation selectivity from full-field gratings (16 orientations x 10 spatial
                 frequencies x 8 phases, amplitude 0.5), pre-ReLU response minus the response to
                 gray, best phase, at the preferred frequency:
                     OSI = |sum R(theta) e^{2i theta}| / sum R(theta)       0 circular, 1 one orientation
    bpi          band-pass index: 1 - R_uniform / R_best, where R_uniform is the best response to a
                 uniform field (+-0.5) and R_best the best grating response. ~1: an antagonistic
                 surround cancels uniform light (center-surround, or a Gabor); ~0 or below: low-pass
                 (a blob with no surround).
    pref_sf      preferred spatial frequency (cycles/pixel)
    osi_rf       orientation selectivity from the power spectrum of the unit's RF image
    reliability  correlation, over test images, of the unit's response with its RF's prediction
    rf           gradient_natural RF: post-ReLU gradient averaged over the images where it fires

Output: <out>/retina_units.json (one record per unit) and retina_units_rfs.npz (RFs, same order).

Usage (from the repo root):
    python scripts/retina_unit_measures.py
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

from generate_receptive_fields import (load_model, layer_stack, load_test_images, natural_gradient_rf,
                                       rf_reliability)
from quantify_receptive_fields import make_gratings

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path('artifacts/training_checkpoints/cifar10_gray/retina_vvs')
FAMILIES = [f'LDFA_{r}_bp_rest' for r in (1, 2, 4, 8, 32)] + ['BP_bn32', 'BP_bn4']


def spectral_osi(rfs, pad=32):
    P = np.abs(np.fft.fft2(rfs, s=(pad, pad))) ** 2
    f = np.fft.fftfreq(pad)
    fy, fx = np.meshgrid(f, f, indexing='ij')
    P[:, 0, 0] = 0
    vec = (P * np.exp(2j * np.arctan2(fy, fx))).sum((1, 2))
    return np.abs(vec) / P.sum((1, 2)).clip(1e-30)


@torch.no_grad()
def grating_measures(pre, gratings, orientations, sfs, device, batch=512):
    O, S, P, H, W = gratings.shape
    c = H // 2
    resp = lambda x: torch.cat([pre(x[i:i + batch].to(device))[:, :, c, c] for i in range(0, len(x), batch)]).double().cpu()
    r0 = resp(torch.zeros(1, 1, H, W))[0]
    r = (resp(gratings.reshape(-1, 1, H, W)) - r0).view(O, S, P, -1)
    peak = r.amax(dim=2)                                   # (O, S, C) best phase
    C = peak.shape[-1]
    pref = peak.amax(dim=0).argmax(dim=0)                  # (C,)
    tuning = peak[:, pref, torch.arange(C)].clamp_min(0)   # (O, C)
    total = tuning.sum(0)
    vec = (tuning * torch.exp(2j * orientations.double().view(-1, 1))).sum(0)
    osi = torch.where(total > 0, vec.abs() / total.clamp_min(1e-12), torch.full_like(total, float('nan')))
    best = peak.amax(dim=(0, 1)).clamp_min(1e-12)          # best grating response
    uni = (resp(torch.tensor([0.5, -0.5]).view(2, 1, 1, 1).expand(2, 1, H, W).contiguous()) - r0).amax(0)
    bpi = 1 - uni.clamp_min(0) / best
    return osi.numpy(), bpi.numpy(), sfs[pref].numpy(), best.numpy()


@torch.no_grad()
def ablation(model, images, device, batch=500):
    """Accuracy and per-channel mean-ablation accuracy drop (percentage points)."""
    labels = load_labels()
    R = torch.cat([model.retina(images[i:i + batch].to(device)) for i in range(0, len(images), batch)])
    mean_map = R.mean(0)                                   # (C, H, W)

    def acc(Rx_fn):
        correct = 0
        for i in range(0, len(R), batch):
            x = Rx_fn(R[i:i + batch])
            out = model.classifier(torch.flatten(model.vvs(x), 1))
            correct += (out.argmax(1).cpu() == labels[i:i + batch]).sum().item()
        return 100 * correct / len(R)

    base = acc(lambda x: x)
    drops = []
    for k in range(R.shape[1]):
        def ablate(x, k=k):
            x = x.clone(); x[:, k] = mean_map[k]; return x
        drops.append(base - acc(ablate))
    del R
    return base, np.array(drops)


_LABELS = None
def load_labels(root='./data'):
    global _LABELS
    if _LABELS is None:
        import torchvision
        _LABELS = torch.tensor(torchvision.datasets.CIFAR10(root=root, train=False, download=False).targets)
    return _LABELS


def network_list(root):
    nets = []
    for fam in FAMILIES:
        for name in [fam] + [f'{fam}_exp_{i}' for i in range(2, 6)]:
            if any((root / name).glob('checkpoint_*.pt')):
                nets.append((fam, name))
    return nets


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--root', default=str(ROOT))
    p.add_argument('--out', default=None, help='Default: <root>/rf_figures/retina_analysis')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / 'rf_figures' / 'retina_analysis'
    out.mkdir(parents=True, exist_ok=True)

    images = load_test_images()
    orientations = torch.linspace(0, math.pi, 17)[:-1]
    sfs = torch.logspace(math.log10(1 / 32), math.log10(0.4), 10)
    gratings = make_gratings(32, orientations, sfs, torch.linspace(0, 2 * math.pi, 9)[:-1], 0.5)
    c = images.shape[-1] // 2

    records, rfs_all = [], []
    for fam, name in network_list(root):
        model, config, ckpt = load_model(root / name, device=args.device)
        post = layer_stack(model, 'retina')
        pre = layer_stack(model, 'retina', pre_relu=True)
        C = [m for m in post if isinstance(m, torch.nn.Conv2d)][-1].out_channels

        with torch.no_grad():
            resp = torch.cat([post(images[i:i + 1000].to(args.device))[:, :, c, c]
                              for i in range(0, len(images), 1000)]).double().cpu()
        resp_sd = resp.std(0).numpy()
        out_norm = model.vvs[0].weight.detach().double().cpu().pow(2).sum((0, 2, 3)).sqrt().numpy()

        g = natural_gradient_rf(post, images, C, device=args.device)
        rel = rf_reliability(post, g, images, post_relu=True, device=args.device)
        inv = np.argsort(g['channels'])                    # back to channel order
        rf = g['rfs'][inv]; reliability = rel[inv]; active = g['active_frac'][inv]

        osi, bpi, pref_sf, best = grating_measures(pre, gratings, orientations, sfs, args.device)
        base_acc, drops = ablation(model, images, args.device)
        saved = json.load(open(root / name / 'results.json'))['final_accuracy'] * 100

        rank = int(re.match(r'LDFA_(\d+)', fam).group(1)) if fam.startswith('LDFA') else None
        exp = int(re.search(r'_exp_(\d+)$', name).group(1)) if '_exp_' in name else 1
        osi_rf = spectral_osi(rf)
        for k in range(C):
            records.append(dict(network=name, family=fam, rank=rank, exp=exp, channel=k,
                                resp_sd=float(resp_sd[k]), out_norm=float(out_norm[k]),
                                drive=float(resp_sd[k] * out_norm[k]), active_frac=float(active[k]),
                                abl_drop=float(drops[k]), osi=float(osi[k]), bpi=float(bpi[k]),
                                pref_sf=float(pref_sf[k]), grating_resp=float(best[k]),
                                osi_rf=float(osi_rf[k]), reliability=float(reliability[k]),
                                net_acc=float(base_acc)))
        rfs_all.append(rf)
        print(f'{name:24s} acc {base_acc:.2f} (results.json {saved:.2f})  drive median {np.median(resp_sd * out_norm):.3f}  '
              f'max abl drop {drops.max():.2f}', flush=True)
        del model, post, pre
        torch.cuda.empty_cache()

    with open(out / 'retina_units.json', 'w') as f:
        json.dump(records, f)
    sizes = {r.shape[-1] for r in rfs_all}
    np.savez_compressed(out / 'retina_units_rfs.npz', rfs=np.concatenate(rfs_all) if len(sizes) == 1 else
                        np.array(rfs_all, dtype=object))
    print(f'{len(records)} units -> {out}')


if __name__ == '__main__':
    main()
