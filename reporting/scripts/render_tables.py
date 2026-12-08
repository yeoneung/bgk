"""Table calculations extracted from the final CMAME renderer; article prose omitted."""
from pathlib import Path
from collections import defaultdict
import json, re, math
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data/consolidated'
DRAFT = ROOT / 'source_parts'

def read(n):
    return json.loads((D / n).read_text(encoding='utf-8'))

def f(x):
    if x is None:
        return 'unavailable'
    x = float(f'{x:.3g}')
    if x == 0:
        return '0.00'
    exponent = math.floor(math.log10(abs(x)))
    if -2 <= exponent <= 2:
        return f'{x:.{max(0, 2 - exponent)}f}'
    mantissa, power = f'{x:.2e}'.split('e')
    return '$' + mantissa + '\\times10^{' + str(int(power)) + '}$'

def frac(x, key='law'):
    return f"{x[key]}/{x['n']}"

def decimal_summary(x):
    """Three significant digits in decimal notation for interval endpoints."""
    x = float(f'{float(x):.3g}')
    places = 2 if x == 0 else max(0, 2 - math.floor(math.log10(abs(x))))
    return f'{x:.{places}f}'

def table(tag, headers, rows, caption):
    captions = ROOT / 'data/table-captions.json'
    if captions.exists():
        caption = json.loads(captions.read_text(encoding='utf-8')).get(tag, caption)
    aliases = {'D20': 'D', 'A: first fit': 'A: first model', 'A: three fits': 'A: three models', '192 / 329,101 in every arm': '192 / 329,101 in every model', 'Final prescribed checkpoint; 3 training runs per arm': 'Final checkpoint; 3 training runs per model', 'Withheld collision rate': 'Excluded collision rate', 'Unseen particle counts': 'Excluded particle counts', 'Global collision (full workload)': 'Global collision (all conditions)', '60,000 / 4 conditions $\\times$ 16 paths': '60,000 / 4 conditions $\\times$ 16 continuations'}
    rows = [[aliases.get(cell, cell) if isinstance(cell, str) else cell for cell in row] for row in rows]
    if tag == 'composition':
        headers = ['Plain' if h == 'Composed' else h for h in headers]
    if tag == 'design':
        headers = ['Continuations' if h == 'Paths' else h for h in headers]
    if tag == 'partition':
        headers = [{'15-call partition': 'Observation-aligned (15 calls)', '13-call partition': 'Uniform (13 calls)'}.get(h, h) for h in headers]
    if tag == 'observable-risk':
        headers = [h.replace('W_M', '\\Delta_M').replace('W_E', '\\Delta_E') for h in headers]
    text = '| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] + ['---:'] * (len(headers) - 1)) + ' |\n'
    text += '\n'.join(('| ' + ' | '.join(map(str, r)) + ' |' for r in rows)) + '\n\nTable: \\label{tab:' + tag + '} ' + caption + '\n'
    (ROOT / 'data' / ('table-' + tag + '.md')).write_text(text, encoding='utf-8')
    return '<!-- BEGIN table:' + tag + ' -->\n\n' + text + '\n<!-- END table:' + tag + ' -->'

def render_detail_tables(p, core, moments, uc):
    classrows = []
    for fam in ['fourier3d', 'bumps', 'sinusoidalT', 'checker3d', 'shell', 'slabsT']:
        rr = [r for r in core if r['role'] == 'test' and r['track'].startswith('A_') and (r['family'] == fam)]
        n = len(rr)
        uk = [uc[tuple((r[k] for k in ['role', 'N', 'family', 'rate', 'time', 'track']))] for r in rr if tuple((r[k] for k in ['role', 'N', 'family', 'rate', 'time', 'track'])) in uc]
        gr = [r for r in core if r['role'] == 'test' and r['family'] == fam and (r['track'] == 'GC')]
        label = {'fourier3d': 'Fourier', 'bumps': 'Gaussian bumps', 'sinusoidalT': 'Sinusoidal temperature', 'checker3d': '3D checkerboard', 'shell': 'Spherical shell', 'slabsT': 'Temperature slabs'}[fam]
        classrows.append([label] + [f"{sum((r['finite'] and r[m + '_ratio'] < 1 for r in rr))}/{n}" for m in ['law']] + [f"{sum((r['law_MC_upper95'] < 1 for r in uk))}/{n}"] + [f"{sum((r['finite'] and r[m + '_ratio'] < 1 for r in rr))}/{n}" for m in ['density', 'energy']] + [f"{sum((r['finite'] and r['law_ratio'] < 1 for r in gr))}/{len(gr)}"])
    table('classes', ['Field class', 'Distribution', '95th pct.', 'Density', 'Energy', 'GC'], classrows, 'Distributional and field-bias criteria by class. Distribution counts normalized energy distances below one; 95th pct. counts continuation-bootstrap 95th percentiles below one. Each A row covers five counts, three rates, three lags and three training runs (135 comparisons); GC has 45 conditions per class.')
    partrows = []
    for fam in ['fourier3d', 'checker3d', 'slabsT']:
        rr = [r for r in core if r['role'] == 'long' and r['family'] == fam and (r['rate'] == 5) and (r['time'] == 10) and r['track'].startswith('composed_A_')]
        qq = [r for r in core if r['role'] == 'partition' and r['family'] == fam]
        partrows.append([{'fourier3d': 'Fourier', 'checker3d': '3D checkerboard', 'slabsT': 'Temperature slabs'}[fam]] + [f"[{decimal_summary(min((r['law_ratio'] for r in rows)))}, {decimal_summary(max((r['law_ratio'] for r in rows)))}]" for rows in [rr, qq]])
    table('partition', ['Class', '15-call partition', '13-call partition'], partrows, 'Normalized energy distances at rate five and time ten. Ranges cover the three trained A models; each condition averages the same three inputs under both prescribed partitions.')
    nonfinite = sum((not r['finite'] for r in core if r['role'] == 'long' and r['rate'] == 20 and (r['time'] == 10) and r['track'].startswith('composed_A_')))
    table('scaling', ['$N$', 'Mean variance ratio', 'Energy bias', 'Energy tolerance', 'Energy ratio'], [[r['N'], f(r['mean_variance_ratio_median']), f(r['energy_error_median']), f(r['energy_allowance_median']), f(r['energy_ratio_median'])] for r in p['by_N']], 'Medians over endpoint A conditions and training runs. Energy bias is the signed variance-corrected squared coefficient-mean estimate. Tolerances use measured reference variance divided by sixteen. The median of individual ratios need not equal the ratio of the two displayed medians.')
    floor = read('moment-floor.json')['rows']
    fr = []
    for n in [64, 128, 256, 512, 1024]:
        rr = [r for r in floor if r['N'] == n]
        fr.append([n, f(float(np.median([r['mean_floor'] for r in rr]))), f(float(np.median([r['radius_floor'] for r in rr]))), f(100 * float(np.median([r['floor_relative_to_initial_radius'] for r in rr])))])
    table('floor', ['$N$', 'Mean term', 'Radius term', 'Floor / radius squared (%)'], fr, 'Reference-only velocity-cloud moment floor from Proposition 2. Medians cover individual endpoint input queries, with each reference set used once. The denominator is the input squared centered velocity radius. The floor is a distance between velocity-cloud distributions.')
    expanded = read('expanded-fields.json')['cells']
    erows = []
    for arm in ['A', 'B', 'C']:
        for subset in ['trained', 'untrained', 'signature111', 'all']:
            rr = [r for r in expanded if r['track'].startswith(arm + '_') and r['subset'] == subset]
            erows.append([arm + ' / ' + {'trained': '9 loss modes', 'untrained': '53 other', 'signature111': '(1,1,1)', 'all': 'all 62'}[subset]] + [f"{sum((r['ratio'] < 1 for r in rr if r['metric'] == m))}/{sum((r['metric'] == m for r in rr))}" for m in ['density', 'momentum', 'energy']])
    table('expanded', ['Model / mode subset', 'Density', 'Momentum', 'Energy'], erows, 'Field-bias criteria in the expanded spatial test. Each model/subset has 54 comparisons per metric. The nine loss modes reproduce the primary nineteen-coefficient scores. The archive includes both controls and individual-input results.')
    integ = read('integrator-check.json')
    g = [r for r in integ['gaps'] if r['coarse'] == 12 and r['finite']]
    timings = read('matched-cost.json')['rows']
    cost = read('cost-at-precision.json')['rows']
    cr = []
    for r in cost:
        if r['track'] == 'GC':
            continue
        cpu = next((x for x in timings if x['role'] == r['role'] and x['N'] == r['N'] and (x['rate'] == r['rate']) and (x['method'] == 'reference') and (x['draws'] == 16)))
        gpu = next((x for x in timings if x['role'] == r['role'] and x['N'] == r['N'] and (x['rate'] == r['rate']) and (x['method'] == 'A_seed0') and (x['device'] == 'cuda') and (x['draws'] == 64)))
        cr.append([f"${r['N']},{r['rate']:g},{r['time']:g}$", f(cpu['seconds'][0]), f(float(np.median(gpu['seconds'])))] + [f(r.get(k)) for k in ['law_MC_upper95', 'density_MSE_MC_upper95', 'energy_MSE_MC_upper95']])
    table('cost', ['$N,\\lambda,t$', 'Ref. (s)', 'GPU (s)', 'Distribution', 'Density', 'Energy'], cr, 'Cost and accuracy for A from its first training run. Reference uses sixteen paths on one CPU core; GPU uses 64 draws. Distribution, Density and Energy report continuation-bootstrap 95th percentiles of the three normalized error measures. Cost is compared at matched accuracy when all three are below one. The archive reports all draw counts, controls and timing repeats.')

def main():
    p = json.loads((ROOT / 'data/paper-results.json').read_text())
    core = json.loads((ROOT / 'data/consolidated-cells.json').read_text())
    moments = json.loads((ROOT / 'data/consolidated-moments.json').read_text())
    uc = {tuple((r[k] for k in ['role', 'N', 'family', 'rate', 'time', 'track'])): r for r in read('uncertainty.json')['cells']}
    tr = p['transfer']
    allp = tr[0]
    triple = tr[5]
    hard = tr[1]
    arms = {r['arm']: r for r in p['arms']}
    comp = {r['rate']: r for r in p['composition']}
    gc = p['GC']
    a = [r for r in core if r['role'] == 'test' and r['track'].startswith('A_')]
    lower_counts = [r for r in p['by_N'] if r['N'] <= 512]
    largest_count = next((r for r in p['by_N'] if r['N'] == 1024))
    density_variance = {arm: float(np.median([r['density_variance_ratio'] for r in core if r['role'] == 'test' and r['track'].startswith(arm + '_') and r['finite']])) for arm in ['A', 'C']}
    nonfinite_long = [r for r in core if r['role'] == 'long' and r['rate'] == 20 and (r['time'] == 10) and r['track'].startswith('composed_A_') and (not r['finite'])]
    nonfinite_fits = len({r['track'] for r in nonfinite_long})
    boundary = [r for r in a if r['finite'] and r['law_ratio'] >= 1]
    controls = {tuple((r[k] for k in ['N', 'family', 'rate', 'time'])): r for r in core if r['role'] == 'test' and r['track'] == 'GC'}
    boundary_gc = [controls[tuple((r[k] for k in ['N', 'family', 'rate', 'time']))]['law_ratio'] for r in boundary]
    assert {r['rate'] * r['time'] for r in boundary} == {2.0, 4.0} and {r['family'] for r in boundary} == {'sinusoidalT', 'shell', 'slabsT'}
    fixed_rows = [r for r in read('rows.json') if r['role'] == 'long' and r['rate'] == 20 and (r['time'] == 10) and r['track'].startswith('composed_C_')]
    fixed_cells = [r for r in core if r['role'] == 'long' and r['rate'] == 20 and (r['time'] == 10) and r['track'].startswith('composed_C_')]
    timing_rows = read('matched-cost.json')['rows']
    endpoint_gpu = [float(np.median(r['seconds'])) for r in timing_rows if r['role'] == 'test' and r['method'] == 'A_seed0' and (r['device'] == 'cuda') and (r['draws'] == 64)]
    endpoint_ref = [r['seconds'][0] for r in timing_rows if r['role'] == 'test' and r['method'] == 'reference' and (r['draws'] == 16)]
    design = table('design', ['Stage', '$N$', '$\\lambda$', 'Fields', 'Paths'], [['Training', '64,256,512', '1,5,20', '$5\\times8$', '32'], ['Validation', '64,256,512', '1,5,20', '$5\\times1$', '32'], ['Endpoint', '64,128,256,512,1024', '1,10,20', '$6\\times6$', '64'], ['Large-count subset', '2048', '10,20', '$2\\times3$', '64'], ['Composition', '256', '1,5,20', '$3\\times3$', '64']], 'Fixed data design. Fields count continuous initial-field realizations; reusing a field across counts or rates does not add independent fields. The large-count subset resamples the first three Fourier and slabs test fields at the new count. Endpoint conditions average six inputs; composition and the large-count subset average three.')
    transfer = table('transfer', ['Test subset', 'Distribution', '95th pct.', 'Density', 'Energy'], [[r['label'].replace('All endpoint cells', 'All endpoint conditions').replace('GC hard stratum', 'GC above tolerance')] + [frac(r, k) for k in ['law', 'law_upper', 'density', 'energy']] for r in tr] + [['Global collision (full workload)'] + [frac(p['GC'], k) for k in ['law', 'law_upper', 'density', 'energy']]], 'Main model A across three training runs and the global-collision control. Distribution counts normalized energy distances below one; 95th pct. counts continuation-bootstrap 95th percentiles below one. Density and energy count comparisons meeting their bias tolerances. A rows count conditions across runs; GC counts 270 conditions. Subsets overlap; the 2048 subset is outside the 810-comparison endpoint workload.')
    ablation = table('ablation', ['Model', 'Distribution', 'Mean distance', 'Density', 'Energy', 'Positive covariance'], [[{'A': 'A: stochastic moments', 'B': 'B: absolute positions', 'C': 'C: fixed physical moments'}[k], frac(arms[k]), f(arms[k]['law_mean'])] + [frac(arms[k], m) for m in ['density', 'energy']] + [f"{arms[k]['positive_covariance']}/{arms[k]['n']}"] for k in ['A', 'B', 'C']], 'Parameter-matched comparisons: 329,101 parameters per model, common data and paired initialization, minibatches and Gaussian streams. Distribution counts comparisons meeting the criterion; Mean distance averages normalized energy distances over all comparisons. Positive covariance counts positive average cross-particle covariance traces. C retains shared latent capacity and fixes the physical output moments.')
    composition = table('composition', ['$\\lambda$', 'Composed', 'Direct', 'GC', 'Density', 'Energy'], [[r] + [frac(comp[r][k]) for k in ['composed', 'direct', 'GC']] + [frac(comp[r]['composed'], k) for k in ['density', 'energy']] for r in [1, 5, 20]], 'Physical time ten with the endpoint-test weights. Composed, Direct and GC count comparisons meeting the distributional criterion; density and energy refer to the composed operator. Learned counts cover three classes and three training runs; GC covers three classes. Each condition averages three fresh inputs. The observation-driven partition uses 10, 15 and 50 calls at the three rates.')
    architecture = table('architecture', ['Item', 'Setting'], [['Particle/shared state', '9 per particle / 4 per cloud'], ['Hidden width / parameters', '192 / 329,101 in every arm'], ['Activation / pooling', 'SiLU / arithmetic mean'], ['Flow integrator', 'Heun: 12 steps for generation; 4 in decoded losses'], ['Optimizer / decay', 'AdamW / $10^{-5}$'], ['Learning rate', '$7\\times10^{-4}$ to $10^{-4}$, cosine'], ['Updates / batch', '60,000 / 4 conditions $\\times$ 16 paths'], ['Gradient clipping', 'Norm 5'], ['Loss weights', '0.2, 1, 5, 0.25'], ['Selection', 'Final prescribed checkpoint; 3 training runs per arm']], 'Common architecture and fitting settings. Only the predefined position representation or velocity-moment decoder changes between arms. Monitoring at updates 10,000, 30,000 and 60,000 does not select checkpoints.')
    render_detail_tables(p, core, moments, uc)
    print('Eleven main-campaign tables regenerated.', flush=True)
if __name__ == '__main__':
    main()
