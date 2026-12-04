"""Moment-anchored composition: each call of a rollout is evaluated in the Galilean frame and
velocity units of the initial cloud, using two exact symmetries of the reference system.

  Galilean:  (x, v) -> (x + c t, v + c)
  scaling:   (v, t, rate) -> (a v, t / a, a rate)       (collision time rate*t unchanged)

A cloud whose mean velocity m and thermal scale s have drifted from the initial (m0, s0) is mapped to
v' = m0 + (v - m) / a with a = s / s0, advanced with (t', rate') = (a t, rate / a), and mapped back by
v = m + a (v' - m0), x = x' + (m - m0) t.  The network, its weights and the latent draws are unchanged.
mode 'none' reproduces the sealed sampler; 'clip' keeps rate' inside the trained interval [1, 20];
'full' always rescales.

  python xcanon.py --sealed A_seed0 --modes none,clip,full
"""
from xcommon import *
from common import seed, dump
from metrics import scores
from model import Transition
from legacy_model import stats
import argparse, json, time
import numpy as np
import torch


@torch.inference_mode()
def generated_anchored(model, xx, vv, t, rate, sd, m_ref, s_ref, mode='clip', steps=12, chunk=32, lo=1., hi=20.):
    gen = torch.Generator(device='cuda').manual_seed(sd)
    x = torch.as_tensor(xx, device='cuda', dtype=torch.float32); v = torch.as_tensor(vv, device='cuda', dtype=torch.float32)
    draws = len(x)
    p = torch.randn((draws, x.shape[1], 9), generator=gen, device='cuda'); q = torch.randn((draws, 4), generator=gen, device='cuda')
    m, s = stats(v)
    if mode == 'none':
        a = torch.ones(draws, device='cuda'); shift = torch.zeros_like(m); vc = v
    else:
        a = (s / s_ref).reshape(-1)
        if mode == 'clip': a = a.clamp(rate / hi, rate / lo)
        shift = m - m_ref
        vc = m_ref + (v - m) / a[:, None, None]
    tt = t * a; rr = rate / a; ox = []; ov = []
    for i in range(0, draws, chunk):
        j = min(i + chunk, draws)
        cc = model.condition(x[i:j], vc[i:j], tt[i:j], rr[i:j])
        pa, qa = model.integrate(cc, p[i:j], q[i:j], steps); xo, vo = model.decode(x[i:j], vc[i:j], tt[i:j], pa, qa)
        if mode != 'none':
            vo = m[i:j] + a[i:j, None, None] * (vo - m_ref)
            xo = (xo + shift[i:j] * t) % 1
        ox.append(xo.cpu().numpy()); ov.append(vo.cpu().numpy())
    return np.concatenate(ox), np.concatenate(ov), float(a.min()), float(a.max())


def rollout(model, z, fit, mode, steps=12):
    n = int(z['N']); fam = str(z['family']); ic = int(z['ic']); rate = float(z['rate']); x0, v0 = z['x0'], z['v0']
    cx = np.repeat(x0[None], 64, 0); cv = np.repeat(v0[None], 64, 0); current = 0.; call = 0; failed = False; rows = []
    m_ref, s_ref = stats(torch.as_tensor(v0[None], device='cuda', dtype=torch.float32))
    amin, amax = 1., 1.
    for j, t in enumerate(z['times']):
        t = float(t)
        while current < t - 1e-8 and not failed:
            dt = min(1., 4 / rate, t - current)
            cx, cv, lo, hi = generated_anchored(model, cx, cv, dt, rate, seed('rollout', fit, n, fam, ic, rate, call), m_ref, s_ref, mode, steps)
            amin = min(amin, lo); amax = max(amax, hi)
            current += dt; call += 1; failed = not (np.isfinite(cx).all() and np.isfinite(cv).all())
        result = None if failed else scores(cx, cv, z['rx'][:, j], z['rv'][:, j], v0)
        rows.append(dict(kind='composed_' + mode, N=n, family=fam, ic=ic, rate=rate, time=t, collision_time=rate * t, finite=not failed,
                         scores=result, calls=call, scale_factor_range=[amin, amax]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sealed', default=''); ap.add_argument('--name', default=''); ap.add_argument('--modes', default='none,clip,full')
    ap.add_argument('--folder', default=''); ap.add_argument('--tag', default='long')
    args = ap.parse_args()
    torch.set_num_threads(2); torch.set_float32_matmul_precision('high')
    if args.sealed:
        cp = SEALED / 'runs' / args.sealed / 'step_060000.pt'; track = 'sealed_' + args.sealed; arm = args.sealed[0]; fit = int(args.sealed[-1])
    else:
        cp = HERE / 'runs' / args.name / 'final.pt'; track = args.name
        meta = json.loads((HERE / 'runs' / args.name / 'run.json').read_text()); arm = meta['arm']; fit = meta['seed']
    model = Transition(192, arm).cuda().eval(); model.load_state_dict(torch.load(cp, map_location='cuda', weights_only=False)['model'])
    folder = Path(args.folder) if args.folder else SEALED / 'data/long'
    for mode in args.modes.split(','):
        out = HERE / 'results' / f'anchored-{track}-{args.tag}-{mode}.json'
        if out.exists(): print('cached', out.name); continue
        rows = []; start = time.perf_counter()
        for path in sorted(folder.glob('*.npz')):
            with np.load(path) as f: z = {k: f[k] for k in f.files}
            rows.extend(rollout(model, z, fit, mode))
        dump(out, dict(track=track, mode=mode, seconds=time.perf_counter() - start, rows=rows))
        for rate in sorted(set(r['rate'] for r in rows)):
            sel = [r for r in rows if r['rate'] == rate and r['time'] == max(q['time'] for q in rows)]
            fin = [r for r in sel if r['finite']]
            print(f"{track} {mode:5s} rate {rate:4g} t=10: finite {len(fin)}/{len(sel)} | per-input law<1 {sum(r['scores']['law']['ratio'] < 1 for r in fin)}"
                  f" density<1 {sum(r['scores']['density']['ratio'] < 1 for r in fin)} energy<1 {sum(r['scores']['energy']['ratio'] < 1 for r in fin)}"
                  f" | median law {np.median([r['scores']['law']['ratio'] for r in fin]) if fin else float('nan'):.3f}"
                  f" energy {np.median([r['scores']['energy']['ratio'] for r in fin]) if fin else float('nan'):.3f}"
                  f" | scale range {min(r['scale_factor_range'][0] for r in sel):.2f}-{max(r['scale_factor_range'][1] for r in sel):.2f} | {time.perf_counter() - start:.0f}s", flush=True)


if __name__ == '__main__':
    main()
