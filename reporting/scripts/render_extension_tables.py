from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]

def main():
    from render_tables import table, decimal_summary as f
    p = json.loads((ROOT / 'data/extension/report.json').read_text())

    def frac(q, k):
        return f"{q[k]}/{q['n']}"
    rows = []
    for n in [256, 1024, 2048]:
        for arm in ['A', 'D20']:
            q = p['endpoint'][arm]['by_N'][str(n)]
            rows.append([str(n), arm] + [frac(q, k) for k in ['law', 'density', 'energy', 'joint']])
    ep = table('field-confirmation', ['$N$', 'Model', 'Distribution', 'Density', 'Energy', 'Joint'], rows, 'Independent fixed-weight field confirmation. Each row covers three classes, two rates, three collision lags and three fits (54 comparisons); each condition averages six new input fields. Joint requires all three original point criteria. D20 adds mean energy- and momentum-coefficient matching with fixed weights 20; it reuses three completed exploratory fits. The same 18 continuous fields are reused across counts and rates. All original A/B/C results remain those of the primary campaign.')
    a = p['endpoint']['A']['all']
    d = p['endpoint']['D20']['all']
    delta = p['paired_energy_difference']
    lo, hi = delta['percentile95']
    scales = json.loads((ROOT / 'data/extension/audit.json').read_text())['energy_scale']
    physical = {arm: [100 * q['relative_energy_structure_RMS'] for q in scales if q['model'] == arm] for arm in ['A', 'D20']}
    rows = []
    for rate in [1, 5, 20]:
        plain = p['composition'][f'{rate}/10/plain']
        anch = p['composition'][f'{rate}/10/anchored']
        rows.append([str(rate), frac(plain, 'finite'), frac(anch, 'finite'), frac(plain, 'law'), frac(anch, 'law'), frac(anch, 'joint')])
    ct = table('anchored-composition', ['$\\lambda$', 'Plain finite', 'Anchored finite', 'Plain law', 'Anchored law', 'Anchored joint'], rows, 'Independent time-ten composition using the original three A fits. Each condition averages three new inputs; three classes times three fits give nine comparisons per rate. Finite requires every continuation of every input to be finite. Joint requires distributional, density and energy point criteria. Plain and anchored calls use the same Gaussian draws and observation-driven partition, giving 10, 15 and 50 calls. The anchor remains fixed throughout each rollout.')
    q = p['composition']['20/10/anchored']
    base = p['composition']['20/10/plain']
if __name__ == '__main__':
    main()
