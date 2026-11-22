"""NumPy-only replay of expanded coefficients and integration sensitivity kernels."""
from common import *
from analyze import reduce_arrays
def main():
    audit=json.loads((ROOT/'analysis/expanded-fields.json').read_text());verified=0
    for path in sorted((ROOT/'test/expanded-fields').glob('*.npz')):
        with np.load(path) as z:
            meta=json.loads(str(z['meta']))
            for subset,ids in audit['subsets'].items():
                cols=[0]+[1+i for i in ids]+[63+i for i in ids]
                for metric in ['density','momentum','energy']:
                    a=z['model_'+metric][:,cols].reshape(64,-1);b=z['reference_'+metric][:,cols].reshape(64,-1)
                    va=a.var(0,ddof=1).sum();vb=b.var(0,ddof=1).sum();error=np.sum((a.mean(0)-b.mean(0))**2)-va/64-vb/64
                    old=next(r for r in audit['rows'] if all(r[k]==meta[k] for k in meta) and r['subset']==subset and r['metric']==metric)
                    np.testing.assert_allclose(error/(vb/16),old['ratio'],rtol=2e-12,atol=2e-12);verified+=1
    integ=json.loads((ROOT/'analysis/integrator-check.json').read_text());iv=0
    for r in integ['rows']:
        if not r['finite']:continue
        with np.load(ROOT/'test/integrator'/(r['key']+'.npz')) as z:result=reduce_arrays(z)
        for m in ['law','density','momentum','energy']:np.testing.assert_allclose(result[m]['ratio'],r['scores'][m]['ratio'],rtol=2e-7,atol=2e-9)
        iv+=1
    dump(ROOT/'analysis/audit-replay.json',dict(expanded_metric_rows_verified=verified,integrator_kernel_cases_verified=iv));print('CPU audit replay',verified,iv,flush=True)
if __name__=='__main__':main()
