"""Separate a measured speed from a fixed-precision advantage using B^2+V/R."""
from common import *
def main():
    raw=json.loads((ROOT/'test/rows.json').read_text());timings=json.loads((ROOT/'analysis/matched-cost.json').read_text())['rows'];out=[]
    for role,n,rate in [('test',n,r) for n in [256,1024] for r in [1.,20.]]+[('long',256,r) for r in [1.,20.]]:
        t=4/rate if role=='test' else 10.;track='A_seed0' if role=='test' else 'composed_A_seed0'
        for name,R in [(track,64),('GC',16),('GC',64)]:
            r=next(r for r in raw if r['role']==role and r['N']==n and r['rate']==rate and r['family']=='fourier3d' and r['ic']==0 and r['time']==t and r['track']==name)
            if not r['finite']:
                out.append(dict(role=role,N=n,rate=rate,time=t,track=name,draws=R,finite=False,precision_diagnostic=False));continue
            with np.load(ROOT/'test/kernels'/(r['kernel_key']+'.npz')) as z:a={k:z[k] for k in z.files}
            rng=np.random.default_rng(seed('cost-precision',role,n,rate,name,R));wa=rng.multinomial(64,np.full(64,1/64),500).astype(float);wb=rng.multinomial(64,np.full(64,1/64),500).astype(float)
            aa,bb,ab=[a[k] for k in ['law_model','law_reference','law_cross']]
            sb=np.einsum('bi,bi->b',wb@bb,wb)/(64*63)
            er=2*np.einsum('bi,bi->b',wa@ab,wb)/(64*64)-np.einsum('bi,bi->b',wa@aa,wa)/(64*63)-sb
            law_upper=float(np.quantile(er/(.1*sb),.95))
            item=dict(role=role,N=n,rate=rate,time=t,track=name,draws=R,finite=True,law_ratio=r['scores']['law']['ratio'],law_MC_upper95=law_upper)
            for metric in ['density','energy']:
                u,v=a['model_'+metric],a['reference_'+metric];mu=wa@u/64;mv=wb@v/64
                vu=(wa@(u*u)-64*mu*mu).sum(1)/63;vv=(wb@(v*v)-64*mv*mv).sum(1)/63
                bias=((mu-mv)**2).sum(1)-vu/64-vv/64
                mse=(bias+vu/R)/(vv/16)
                item[metric+'_MSE_over_reference16']=r['scores'][metric]['ratio']+16/R*r['scores'][metric]['variance_ratio']
                item[metric+'_MSE_MC_upper95']=float(np.quantile(mse,.95))
            item['precision_diagnostic']=law_upper<1 and item['density_MSE_MC_upper95']<1 and item['energy_MSE_MC_upper95']<1
            ref=next(q for q in timings if q['role']==role and q['N']==n and q['rate']==rate and q['method']=='reference' and q['draws']==16)
            method='A_seed0' if name!='GC' else 'GC'
            candidates=[q for q in timings if q['role']==role and q['N']==n and q['rate']==rate and q['method']==method and q['draws']==R]
            item['timings']=[dict(device=q['device'],median_seconds=float(np.median(q['seconds'])),reference16_seconds=ref['seconds'][0],raw_reference16_cost_ratio=ref['seconds'][0]/float(np.median(q['seconds']))) for q in candidates]
            out.append(item)
    dump(ROOT/'analysis/cost-at-precision.json',dict(scope='Prespecified single input zero in six workloads; seed-zero model fixed before tests. Target MSE is the reference variance/16 for both density and energy. B^2+V/R uses signed U estimates; exploratory conditional upper diagnostics required as well as the feature-law upper diagnostic. A raw timing ratio alone is not a precision-qualified speedup; admissible GC costs must also be compared. Neither simultaneous nor population guarantees.',rows=out))
    print('Fixed-precision cost diagnostics',len(out))
if __name__=='__main__':main()
