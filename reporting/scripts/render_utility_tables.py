"""Table calculations extracted from the final CMAME confirmation renderer."""
from pathlib import Path
import json, re
ROOT = Path(__file__).resolve().parents[1]

def main():
    from render_tables import table, f, decimal_summary
    u = json.loads((ROOT / 'data/utility-results.json').read_text())
    assert u['benchmark']['passed']

    def pooled(reg, model, metric, R=64):
        return next((q for q in u['pooled'] if q['regime'] == reg and q['model'] == model and (q['metric'] == metric) and (q['draws'] == R)))

    def short(x):
        return decimal_summary(x)
    uncertainty = []
    for reg, label in [('joint_transfer', '$1024,10,0.4$'), ('composed_lambda5', '$256,5,10$')]:
        for model, name, R in [('A_seed0', 'A: first fit', 64), ('A_all_seeds', 'A: three fits', 64), ('A_all_seeds', 'A: three fits', 16), ('GC_exact', 'GC: exact moments', None), ('fixed_moments', 'Fixed moments', None)]:
            wm = pooled(reg, model, 'velocity_drift', R or 64)
            we = pooled(reg, model, 'energy_drift', R or 64)
            uncertainty.append([label, name, str(R) if R else '--', f"{short(wm['mean_risk_ratio'])} ({short(wm['upper95'])})", f"{short(we['mean_risk_ratio'])} ({short(we['upper95'])})"])
    risk_table = table('observable-risk', ['$N,\\lambda,t$', 'Predictor', '$R$', '$W_M$ MSE ratio', '$W_E$ MSE ratio'], uncertainty, 'Primary bulk-velocity and secondary energy-fluctuation predictions on nine independent initial fields. Entries are mean inputwise MSE ratios for R generated clouds against sixteen reference paths, with field-and-continuation resampling 95th percentiles in parentheses. Three-fit rows average separately deployed models. GC uses exact conditional moments at zero sampling cost; fixed moments give zero drift. A dash denotes a direct prediction without sampling.')
    names = {'fourier3d': 'Fourier', 'checker3d': '3D checkerboard', 'slabsT': 'Temperature slabs'}
    costrows = []
    for q in u['groups']:
        label = ('$1024,10,0.4$' if q['regime'] == 'joint_transfer' else '$256,5,10$') + ' / ' + names[q['family']]
        lo, hi = (q['qualified_min_time_ratio'], q['qualified_max_time_ratio'])
        ratio = '--' if lo is None else short(lo) if abs(lo - hi) < 1e-12 else short(lo) + '--' + short(hi)
        costrows.append([label, f"{q['A_all_passes']}/9", f"{q['GC_passes']}/3", short(q['reference16_median_seconds']), short(q['GPU64_median_seconds']), ratio])
    costrows = costrows[3:] + costrows[:3]
    cost_table = table('utility-cost', ['Query / class', 'A', 'GC', 'Ref. (s)', 'GPU (s)', 'Time ratio'], costrows, 'Independent confirmation with the original final weights. A counts input--fit comparisons meeting all accuracy criteria, three inputs times three fits; GC counts three inputs. Each continuation-bootstrap 95th percentile must be below one for the distributional distance and density/energy MSE. Times are medians across the three inputs; reference uses sixteen paths and the fastest measured count of 1, 8 or 16 CPU workers for each input. GPU uses 64 clouds from the preselected first fit. Time-ratio ranges include only its inputs meeting all criteria; a dash means none. GPU and parallel-CPU settings have seven repetitions with randomized method order, single-thread CPU three. Transfers and physical-coefficient output are included; loading, compilation and pool creation are excluded.')
    print('Two independent-confirmation tables regenerated.', flush=True)
if __name__ == '__main__':
    main()
