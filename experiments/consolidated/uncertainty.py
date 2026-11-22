"""Conditional-continuation and field-cluster uncertainty, separately reported."""
from common import *
from collections import defaultdict
def run(raw,cells,B=500):
    grouped=defaultdict(list)
    for r in raw:grouped[(r['role'],r['N'],r['family'],r['rate'],r['time'],r['track'])].append(r)
    records=[]
    for index,(key,rr) in enumerate(sorted(grouped.items())):
        if not all(r['finite'] for r in rr):continue
        role,n,fam,rate,t,track=key;eb={m:[] for m in ['law','density','energy']};ab={m:[] for m in eb}
        for r in rr:
            with np.load(ROOT/'test/kernels'/(r['kernel_key']+'.npz')) as z:a={k:z[k] for k in z.files}
            na=len(a['law_model']);nb=len(a['law_reference'])
            rb=np.random.default_rng(seed('MC-reference',role,n,fam,r['ic'],rate)).multinomial(nb,np.full(nb,1/nb),size=B).astype(float)
            # Couple Gaussian sample-index resampling between A/B/C within each fit.
            coupled_track=track.replace('A_','fit_').replace('B_','fit_').replace('C_','fit_')
            ma=np.random.default_rng(seed('MC-model',role,n,fam,r['ic'],rate,coupled_track)).multinomial(na,np.full(na,1/na),size=B).astype(float)
            aa,bb,cr=[a[k] for k in ['law_model','law_reference','law_cross']]
            ra=np.einsum('bi,bi->b',ma@aa,ma)/(na*(na-1));sb=np.einsum('bi,bi->b',rb@bb,rb)/(nb*(nb-1));cross=np.einsum('bi,bi->b',ma@cr,rb)/(na*nb)
            eb['law'].append(2*cross-ra-sb);ab['law'].append(.1*sb)
            for m in ['density','energy']:
                u,v=a['model_'+m],a['reference_'+m];mu=ma@u/na;mv=rb@v/nb
                vu=(ma@(u*u)-na*mu*mu).sum(1)/(na-1);vb=(rb@(v*v)-nb*mv*mv).sum(1)/(nb-1)
                eb[m].append(((mu-mv)**2).sum(1)-vu/na-vb/nb);ab[m].append(vb/16)
        rec=dict(role=role,N=n,family=fam,rate=rate,time=t,track=track,inputs=len(rr))
        iw=np.random.default_rng(seed('input-bootstrap',role,n,fam)).multinomial(len(rr),np.full(len(rr),1/len(rr)),size=B)
        for m in eb:
            ratios=np.mean(eb[m],axis=0)/np.mean(ab[m],axis=0)
            rec[m+'_MC_lower05'],rec[m+'_MC_upper95']=map(float,np.quantile(ratios,[.05,.95]))
            ee=np.array([r['scores'][m]['error'] for r in rr]);aa=np.array([r['scores'][m]['allowance'] for r in rr]);br=iw@ee/(iw@aa)
            rec[m+'_input_lower05'],rec[m+'_input_upper95']=map(float,np.quantile(br,[.05,.95]))
        records.append(rec)
        if (index+1)%200==0:print('Uncertainty',index+1,'/',len(grouped),flush=True)
    # Field is the independent input unit; keep N/rate/lag/fit dependence intact.
    lookup={(r['N'],r['family'],r['ic'],r['rate'],r['time'],r['track']):r for r in raw if r['role']=='test' and r['finite']}
    comparisons=[]
    for arm in ['B','C']:
        clusters=defaultdict(list)
        for r in raw:
            if r['role']!='test' or not r['finite'] or not r['track'].startswith(arm+'_'):continue
            a=lookup.get((r['N'],r['family'],r['ic'],r['rate'],r['time'],'A'+r['track'][1:]))
            if a is None:continue
            clusters[(r['family'],r['ic'])].append({m:(r['scores'][m]['error']-a['scores'][m]['error'])/a['scores'][m]['allowance'] for m in ['law','density','energy']})
        families=protocol()['test_families'];rng=np.random.default_rng(seed('paired-field-bootstrap',arm));boots={m:[] for m in ['law','density','energy']}
        for _ in range(B):
            sample=[x for fam in families for ic in rng.integers(6,size=6) for x in clusters[(fam,int(ic))]]
            for m in boots:boots[m].append(float(np.mean([x[m] for x in sample])))
        allpairs=[x for v in clusters.values() for x in v]
        comparisons.append(dict(arm=arm,pairs=len(allpairs),fields=len(clusters),nonfinite_pairs=4860-len(allpairs),metrics={m:dict(mean_delta=float(np.mean([x[m] for x in allpairs])),lower05=float(np.quantile(boots[m],.05)),upper95=float(np.quantile(boots[m],.95))) for m in boots}))
    result=dict(rows_sha256=sha(ROOT/'test/rows.json'),replicates=B,scope='Separate conditional-continuation and field-input diagnostics; 5/95 percentiles. Six fields/class endpoint, three long/large. No simultaneous guarantees. Field clusters retain N/rate/lag/fit dependence in paired comparisons.',cells=records,paired_ablations=comparisons)
    dump(ROOT/'analysis/uncertainty.json',result);return result
if __name__=='__main__':run(json.loads((ROOT/'test/rows.json').read_text()),json.loads((ROOT/'analysis/all-cells.json').read_text()))
