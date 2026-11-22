"""Reference moment floor, absolute field bias and fluctuation scaling, new data only."""
from common import *
def main():
    rows=[]
    for path in sorted((ROOT/'data/test').glob('*.npz')):
        with np.load(path) as z:
            v0=z['v0'].astype(float);m0=v0.mean(0);r0=np.sqrt(np.mean(np.sum((v0-m0)**2,-1)))
            for j,t in enumerate(z['times']):
                v=z['rv'][:,j].astype(float);m=v.mean(1);r=np.sqrt(np.mean(np.sum((v-m[:,None])**2,-1),1))
                mean_term=np.sum((m-m0)**2,-1);scale_term=(r-r0)**2
                rows.append(dict(N=int(z['N']),family=str(z['family']),ic=int(z['ic']),rate=float(z['rate']),time=float(t),mean_floor=float(mean_term.mean()),radius_floor=float(scale_term.mean()),floor=float((mean_term+scale_term).mean()),initial_radius_squared=float(r0*r0),reference_mean_variance=float(m.var(0,ddof=1).sum()),floor_relative_to_initial_radius=float((mean_term+scale_term).mean()/(r0*r0))))
    raw=json.loads((ROOT/'test/rows.json').read_text());scaling=[]
    for n in [64,128,256,512,1024]:
        rr=[r for r in raw if r['role']=='test' and r['N']==n and r['track'].startswith('A_') and r['finite']]
        scaling.append(dict(N=n,energy_bias_squared_median=float(np.median([r['scores']['energy']['error'] for r in rr])),energy_allowance_median=float(np.median([r['scores']['energy']['allowance'] for r in rr])),energy_reference_variance_median=float(np.median([r['scores']['energy']['reference_variance'] for r in rr])),energy_ratio_median=float(np.median([r['scores']['energy']['ratio'] for r in rr])),density_bias_squared_median=float(np.median([r['scores']['density']['error'] for r in rr])),reference_mean_variance_median=float(np.median([r['scores']['reference_moments']['mean_variance_trace'] for r in rr]))))
    dump(ROOT/'analysis/moment-floor.json',dict(rows=rows,scaling_by_N=scaling,interpretation='Exact Wasserstein velocity-cloud obstruction; diagnostic not a feature-law bound. Empirical N scaling only, input-conditioned interactions need not follow a universal 1/N law.'))
    print('Moment floor:',len(rows),'new input queries',flush=True)
if __name__=='__main__':main()
