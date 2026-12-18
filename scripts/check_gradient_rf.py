"""
Checks that gradient_rf() (generate_receptive_fields.py, --method gradient_pre) computes the
linear receptive field it claims to, on trained runs. Runs in float64 on the CPU.

    1. blank image = mid-gray: the training normalisation maps pixel value 0.5 to 0
    2. one conv layer (a purely linear unit): the RF must equal the conv kernel exactly
       (no flip, no transpose, centred)
    3. finite differences: the RF matches (r(x + eps e_i) - r(x - eps e_i)) / 2 eps
    4. one backward pass for all channels == one backward pass per channel
    5. nothing outside the receptive-field crop
    6. centring: the RF of the unit 3 px right / 2 px down is the centre RF shifted by (2, 3)
    7. response strength: gain is sorted, equals the response change it claims, and how
       close the unit is to linear (gain / (contrast * |g|), 1 = linear)
    8. the previous implementation (2 SGD steps, get_rfs): how far it is from the gradient
       at gray, and whether its recorded response belongs to the image it returns
    9. the float32 GPU computation used for the figures matches this float64 reference

Usage (from the repo root):
    python scripts/check_gradient_rf.py artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn32 \
        artifacts/training_checkpoints/cifar10_gray/retina_vvs/BP_bn4
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as T

from generate_receptive_fields import crop_box, gradient_rf, layer_stack, load_model, receptive_field_size

torch.set_default_dtype(torch.float64)
FAILED = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def n_out(stack):
    return [m for m in stack if isinstance(m, torch.nn.Conv2d)][-1].out_channels


def rf_at(stack, ch, y, x, image_size=32):
    img = torch.zeros(1, 1, image_size, image_size, requires_grad=True)
    g, = torch.autograd.grad(stack(img)[0, ch, y, x], img)
    return g[0, 0]


def check_layer(stack, layer, contrast, rng, gpu_stack=None):
    C, S = n_out(stack), 32
    c = S // 2
    size = receptive_field_size(stack)
    lo, hi = crop_box(S, size)
    g = gradient_rf(stack, C, contrast=contrast, device='cpu')
    rf = np.empty_like(g['rfs'])
    rf[g['channels']] = g['rfs']                      # by channel

    # 3. finite differences
    errs = []
    for ch in rng.choice(C, size=min(C, 8), replace=False):
        for _ in range(25):
            py, px = rng.integers(lo, hi, size=2)
            eps = 1e-6
            x = torch.zeros(2, 1, S, S)
            x[0, 0, py, px], x[1, 0, py, px] = eps, -eps
            with torch.no_grad():
                r = stack(x)[:, ch, c, c]
            fd = float(r[0] - r[1]) / (2 * eps)
            errs.append(abs(fd - rf[ch, py - lo, px - lo]))
    scale = np.abs(rf).max()
    check('finite differences', max(errs) < 1e-6 * scale,
          f'max |FD - grad| = {max(errs):.1e} (RF max {scale:.2e}, {len(errs)} pixels)')

    # 4. batched == per channel
    per = np.stack([rf_at(stack, ch, c, c)[lo:hi, lo:hi].detach().numpy() for ch in range(C)])
    check('one pass == per channel', np.abs(per - rf).max() < 1e-12, f'max diff {np.abs(per - rf).max():.1e}')

    # 5. crop
    check('nothing outside the crop', g['outside'] == 0, f'max |grad| outside {size}x{size}: {g["outside"]:.1e}')

    # 6. centring
    shifted = np.stack([rf_at(stack, ch, c + 2, c + 3).detach().numpy() for ch in range(min(C, 6))])
    expect = np.zeros_like(shifted)
    expect[:, lo + 2:hi + 2, lo + 3:hi + 3] = rf[:len(shifted)]
    check('centring (shift by 2, 3)', np.abs(shifted - expect).max() < 1e-12,
          f'max diff {np.abs(shifted - expect).max():.1e}')

    # 7. strength
    check('sorted strongest first', bool(np.all(np.diff(g['gain']) <= 0)), 'gain is non-increasing')
    idx = torch.arange(C)
    with torch.no_grad():
        full = torch.zeros(C, 1, S, S)
        full[:, 0, lo:hi, lo:hi] = torch.from_numpy(g['rfs'])
        stim = (contrast * full / full.flatten(1).norm(dim=1).view(-1, 1, 1, 1)).clamp(-1, 1)
        resp = stack(stim)[idx, g['channels'], c, c]
        base = stack(torch.zeros(1, 1, S, S))[0, g['channels'], c, c]
    check('gain = r(RF stimulus) - r(blank)', np.abs((resp - base).numpy() - g['gain']).max() < 1e-10,
          f'max diff {np.abs((resp - base).numpy() - g["gain"]).max():.1e}')
    lin = g['gain'] / (contrast * g['grad_norm'])
    clipped = float((stim.abs() >= 1).float().mean())
    print(f'        linearity gain / (contrast |g|): median {np.median(lin):.2f} '
          f'(range {lin.min():.2f} - {lin.max():.2f}); {100 * clipped:.1f}% of stimulus pixels clipped at +-1')
    print('        strongest first, channel:gain  ' +
          '  '.join(f'{ch}:{v:.2f}' for ch, v in zip(g['channels'][:8], g['gain'][:8])) +
          ('  ...' if C > 8 else ''))

    # 9. GPU float32 vs this float64 reference
    if gpu_stack is not None:
        g32 = gradient_rf(gpu_stack, C, contrast=contrast, device='cuda')
        rf32 = np.empty_like(g32['rfs'])
        rf32[g32['channels']] = g32['rfs']
        rel = np.abs(rf32 - rf).max() / scale
        check('GPU float32 == float64 reference', rel < 1e-5 and list(g32['channels']) == list(g['channels']),
              f'max diff {rel:.1e} of the RF max; same order: {list(g32["channels"]) == list(g["channels"])}')

    # 8. the previous implementation (get_rfs, 2 SGD steps lr 1)
    corr, mismatch = [], []
    for ch in range(C):
        img = torch.zeros(1, 1, S, S, requires_grad=True)
        opt = optim.SGD([img], lr=1.0)
        for _ in range(2):
            opt.zero_grad()
            loss = -stack(img)[0, ch, c, c]
            loss.backward()
            opt.step()
        old = img.detach()[0, 0, lo:hi, lo:hi].numpy().ravel()
        a, b = old - old.mean(), rf[ch].ravel() - rf[ch].mean()
        corr.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))
        with torch.no_grad():
            final = float(stack(img.detach())[0, ch, c, c])
        mismatch.append(abs(final - (-loss.item())) / (abs(final) + 1e-12))
    print(f'        previous 2-step method vs gradient at gray: correlation median {np.median(corr):.3f} '
          f'(min {min(corr):.3f}); its recorded response differs from the response to the image it '
          f'returns by a median {100 * np.median(mismatch):.0f}%')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs='+')
    parser.add_argument('--checkpoint', default='checkpoint_119.pt')
    parser.add_argument('--layers', nargs='+', default=['retina', 'vvs1'])
    parser.add_argument('--contrast', type=float, default=5.0)
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    print('1. blank image')
    gray = T.Normalize((0.5,), (0.5,))(torch.full((1, 2, 2), 0.5))
    check('mid-gray -> 0', bool((gray == 0).all()), 'Normalize((0.5,), (0.5,)) maps pixel 0.5 to 0')

    for d in map(Path, args.run_dirs):
        model, _, ckpt = load_model(d, d / args.checkpoint, None, 'cpu')
        gpu = None
        if torch.cuda.is_available():
            gpu = load_model(d, d / args.checkpoint, None, 'cuda')[0].float()
            for p in gpu.parameters():
                p.requires_grad_(False)
        model = model.double()
        for p in model.parameters():
            p.requires_grad_(False)
        print(f'\n{d.name} ({ckpt.name})')
        conv = model.retina[0]
        g = gradient_rf(torch.nn.Sequential(conv), conv.out_channels, device='cpu')
        rf = np.empty_like(g['rfs'])
        rf[g['channels']] = g['rfs']
        diff = np.abs(rf - conv.weight[:, 0].numpy()).max()
        check('2. one conv layer: RF == kernel', diff < 1e-12, f'max |RF - W| = {diff:.1e}')
        for layer in args.layers:
            print(f' {layer} (before ReLU)')
            check_layer(layer_stack(model, layer, pre_relu=True), layer, args.contrast, rng,
                        layer_stack(gpu, layer, pre_relu=True) if gpu is not None else None)

    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
