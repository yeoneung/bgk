"""Exploratory fits (2026-12-04).  The loop is train.py of the sealed campaign with options.

With the default options (arm A, seed 0, 60,000 updates, sealed training data, no extra
loss terms) the initialization, batch stream and Gaussian stream are those of the sealed
fit A_seed0, so every variant differs from it only by the stated option.

Options
  --w-energy / --w-momentum   add the mean-matching U-statistic, which the sealed objective
                              applies to the density Fourier coefficients only, to the
                              kinetic-energy and momentum Fourier coefficients as well
  --extra-N                   add sealed-prior training fields at N = 1024 and/or 2048
  --ics                       number of training fields per class (8 = sealed, up to 32)
  --updates                   update budget (cosine schedule stretched to the budget)
  --sym-aug                   symmetry augmentation: every training cell is mapped by a random exact
                              symmetry of the reference system, (v, t, rate) -> (a v + c, t / a, a rate)
                              with positions shifted by c t / a; a log-uniform in [1/A, A], c ~ N(0, sigma^2 I)
"""
from xcommon import *
from common import seed, sha, dump, replace_file, MODES
import argparse, json, math, time
import numpy as np
import torch
from model import Transition, objective, geometry
from legacy_model import stats, periodic, coeff


def field_coefficients(x, v, speed):
    """Orthonormal Fourier coefficients of the kinetic-energy and momentum fields (metrics.field)."""
    phase = 2 * torch.pi * (x @ x.new_tensor(MODES).T)
    basis = torch.cat([torch.ones_like(phase[..., :1]), math.sqrt(2) * torch.cos(phase), -math.sqrt(2) * torch.sin(phase)], -1)
    u = v / speed
    energy = (basis * (.5 * u.square().sum(-1, keepdim=True))).mean(1)
    momentum = torch.einsum('bnk,bnc->bkc', basis, u).flatten(1) / x.shape[1]
    return energy, momentum


def mean_match(a, b, groups):
    a = a.reshape(groups, -1, a.shape[-1]); b = b.reshape(groups, -1, b.shape[-1])
    return ((a.mean(1) - b.mean(1)).square() - a.var(1, unbiased=True) / a.shape[1] - b.var(1, unbiased=True) / b.shape[1]).mean()


def objective_x(model, x0, v0, t, rate, x, v, generator, groups=4, geo=None, w_energy=0., w_momentum=0.):
    """legacy_model.objective plus optional hydrodynamic-moment mean matching (same random draws)."""
    condition = model.condition(x0, v0, t, rate, geo)
    tp, tq = model.target(x0, v0, t, x, v)
    p = torch.randn(tp.shape, generator=generator, device=x0.device); q = torch.randn(tq.shape, generator=generator, device=x0.device)
    u = torch.rand((len(x0),), generator=generator, device=x0.device)
    dp, dq = model.vector_field(condition, (1 - u[:, None, None]) * p + u[:, None, None] * tp, (1 - u[:, None]) * q + u[:, None] * tq, u)
    fm = (dp - (tp - p)).square().mean() + (dq - (tq - q)).square().mean()
    gp, gq = model.integrate(condition, p, q, 4); gx, gv = model.decode(x0, v0, t, gp, gq)
    m0, s0 = stats(v0)
    a = torch.cat([periodic(gx), (gv - m0) / s0], -1).reshape(groups, -1, 9)
    b = torch.cat([periodic(x), (v - m0) / s0], -1).reshape(groups, -1, 9)
    direction = torch.randn((9, 32), generator=generator, device=x0.device); direction /= torch.linalg.vector_norm(direction, dim=0, keepdim=True)
    sw = (torch.sort(a @ direction, dim=1).values - torch.sort(b @ direction, dim=1).values).square().mean()
    ca = coeff(gx).reshape(groups, -1, 18); cb = coeff(x).reshape(groups, -1, 18)
    spectral = 2 * ((ca.mean(1) - cb.mean(1)).square() - ca.var(1, unbiased=True) / ca.shape[1] - cb.var(1, unbiased=True) / cb.shape[1]).mean()
    spatial_sw = x.shape[1] * (torch.sort(ca, dim=1).values - torch.sort(cb, dim=1).values).square().mean()
    loss = .2 * fm + sw + 5 * spectral + .25 * spatial_sw
    speed = v0.square().sum(-1).mean(1).clamp_min(1e-6).sqrt()[:, None, None]
    ea, ma = field_coefficients(gx, gv, speed); eb, mb = field_coefficients(x, v, speed)
    e_term = mean_match(ea, eb, groups); m_term = mean_match(ma, mb, groups)
    loss = loss + w_energy * e_term + w_momentum * m_term
    return loss, dict(flow=fm.detach(), particle_SW=sw.detach(), density_mean=spectral.detach(), density_distribution=spatial_sw.detach(),
                      energy_mean=e_term.detach(), momentum_mean=m_term.detach())


def load_corpus(train_n, extra_n, ics):
    files = [p for p in sorted((SEALED / 'data/train').glob('*.npz')) if int(p.name.split('_')[0][1:]) in train_n]
    if ics > 8:
        files += [p for p in sorted((DATA / 'train_data4').glob('*.npz'))
                  if int(p.name.split('_')[0][1:]) in train_n and int(p.name.split('_ic')[1].split('_')[0]) < ics]
    for n in extra_n:
        files += sorted((DATA / 'train_bigN').glob(f'N{n}_*.npz'))
    corpus = {n: [] for n in list(train_n) + list(extra_n)}
    for path in files:
        with np.load(path) as z:
            cell = {k: torch.as_tensor(z[k], device='cuda', dtype=torch.float32) for k in ['x0', 'v0', 'rx', 'rv', 'times', 'rate']}
        with torch.no_grad():
            cell['geo'] = tuple(a[0] for a in geometry(cell['x0'][None], cell['v0'][None]))
        corpus[len(cell['x0'])].append(cell)
    return corpus, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--arm', default='A', choices=['A', 'B', 'C'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--updates', type=int, default=60000)
    ap.add_argument('--stop', type=int, default=0, help='stop early after this many updates (harness check only)')
    ap.add_argument('--extra-N', default='')
    ap.add_argument('--ics', type=int, default=8)
    ap.add_argument('--w-energy', type=float, default=0.)
    ap.add_argument('--w-momentum', type=float, default=0.)
    ap.add_argument('--sym-aug', type=float, default=0., help='A: scale factor log-uniform in [1/A, A]; 0 = off')
    ap.add_argument('--sym-boost', type=float, default=0.5, help='sigma of the Galilean boost (only with --sym-aug)')
    ap.add_argument('--big-groups', type=int, default=4, help='number of training cells per batch at N >= 2048')
    args = ap.parse_args()
    extra_n = [int(s) for s in args.extra_N.split(',') if s]
    plain = args.w_energy == 0 and args.w_momentum == 0
    torch.set_num_threads(2); torch.set_float32_matmul_precision('high'); torch.manual_seed(seed('init', args.seed))
    model = Transition(192, args.arm).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.00001, fused=True)
    gen = torch.Generator(device='cuda').manual_seed(seed('latent', args.seed)); rng = np.random.default_rng(seed('batches', args.seed))
    aug_rng = np.random.default_rng(seed('symmetry-augmentation', args.seed))  # separate stream: the batch stream stays that of the sealed fit
    run = HERE / 'runs' / args.name; run.mkdir(parents=True, exist_ok=True)
    start_load = time.perf_counter()
    corpus, nfiles = load_corpus([64, 256, 512], extra_n, args.ics)
    print(f'Loaded {nfiles} cells ({ {n: len(v) for n, v in corpus.items()} }) in {time.perf_counter() - start_load:.1f}s', flush=True)
    meta = dict(name=args.name, arm=args.arm, seed=args.seed, updates=args.updates, extra_N=extra_n, ics=args.ics,
                w_energy=args.w_energy, w_momentum=args.w_momentum, sym_aug=args.sym_aug, sym_boost=args.sym_boost,
                big_groups=args.big_groups, parameters=sum(p.numel() for p in model.parameters()),
                cells=nfiles, exploratory=True, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    dump(run / 'run.json', meta)
    history = []; start_step = 0; prior_seconds = 0.; snapshot = run / 'latest.pt'
    if snapshot.exists():
        ck = torch.load(snapshot, map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); gen.set_state(ck['generator'].cpu()); rng.bit_generator.state = ck['rng']
        start_step = ck['step']; prior_seconds = ck['seconds']; history = ck['history']
        print(f'Resumed at {start_step}', flush=True)
    start = time.perf_counter()

    def save(step, final=False):
        state = dict(**meta, step=step, seconds=prior_seconds + time.perf_counter() - start, model=model.state_dict(), optimizer=opt.state_dict(),
                     generator=gen.get_state(), rng=rng.bit_generator.state, history=history)
        torch.save(state, run / 'latest.tmp'); replace_file(run / 'latest.tmp', snapshot)
        if final:
            torch.save(dict(**meta, step=step, model=model.state_dict()), run / 'final.pt')
        dump(run / 'history.json', history)

    total = args.updates
    last = args.stop if args.stop else total
    for step in range(start_step + 1, last + 1):
        n = int(rng.choice(list(corpus))); xx = []; vv = []; tt = []; rr = []; tx = []; tv = []; gg = [[], []]
        groups = args.big_groups if n >= 2048 else 4
        for choice in rng.integers(len(corpus[n]), size=groups):
            c = corpus[n][int(choice)]; j = int(rng.integers(5)); ids = torch.as_tensor(rng.integers(32, size=16), device='cuda')
            v0c = c['v0']; tj = c['times'][j]; rate_c = c['rate']; txc = c['rx'][ids, j]; tvc = c['rv'][ids, j]
            if args.sym_aug:
                a = float(np.exp(aug_rng.uniform(-math.log(args.sym_aug), math.log(args.sym_aug))))
                boost = torch.as_tensor(aug_rng.normal(0, args.sym_boost, 3), device='cuda', dtype=torch.float32)
                v0c = a * v0c + boost; tj = tj / a; rate_c = rate_c * a
                txc = torch.remainder(txc + boost * tj, 1.); tvc = a * tvc + boost
            xx.append(c['x0'][None].expand(16, -1, -1)); vv.append(v0c[None].expand(16, -1, -1)); tt.append(tj.expand(16)); rr.append(rate_c.expand(16))
            tx.append(txc); tv.append(tvc)
            for k in range(2): gg[k].append(c['geo'][k][None].expand(16, *c['geo'][k].shape))
        lr = .0001 + .0003 * (1 + math.cos(math.pi * (step - 1) / total))
        for group in opt.param_groups: group['lr'] = lr
        opt.zero_grad(set_to_none=True)
        batch = (torch.cat(xx), torch.cat(vv), torch.cat(tt), torch.cat(rr), torch.cat(tx), torch.cat(tv), gen)
        geo = tuple(torch.cat(a) for a in gg)
        if plain:
            loss, parts = objective(model, *batch, groups=groups, geo=geo)
        else:
            loss, parts = objective_x(model, *batch, groups=groups, geo=geo, w_energy=args.w_energy, w_momentum=args.w_momentum)
        if not torch.isfinite(loss):
            save(step - 1); raise RuntimeError(f'Nonfinite objective at {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5., foreach=True, error_if_nonfinite=True); opt.step()
        if step % 1000 == 0:
            torch.cuda.synchronize()
            record = dict(step=step, loss=float(loss.detach()), **{k: float(v) for k, v in parts.items()}, lr=lr, seconds=prior_seconds + time.perf_counter() - start,
                          steps_per_second=(step - start_step) / (time.perf_counter() - start), max_memory_MB=torch.cuda.max_memory_allocated() / 1e6)
            history.append(record); print(json.dumps(record), flush=True)
            if step % 5000 == 0 or step == last: save(step)
    save(last, final=True)
    dump(run / 'DONE.json', dict(**meta, finished_updates=last, seconds=prior_seconds + time.perf_counter() - start, checkpoint_sha256=sha(run / 'final.pt')))


if __name__ == '__main__':
    main()
