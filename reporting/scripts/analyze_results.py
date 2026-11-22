"""CPU reaggregation of the single final campaign. No previous study is pooled."""
from pathlib import Path
from collections import defaultdict
import json,math,csv,re,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/consolidated'
KEYS=['role','N','family','rate','time','track'];MS=['law','density','momentum','energy']
def read(n):return json.loads((DATA/n).read_text(encoding='utf-8'))
def write(n,x):(ROOT/'data'/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def ident(r):return tuple(r[k] for k in KEYS)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def aggregate(raw):
    groups=defaultdict(list)
    for r in raw:groups[ident(r)].append(r)
    cells=[];moments=[]
    for key,rr in sorted(groups.items()):
        r=dict(zip(KEYS,key));expected=6 if r['role']=='test' else 3;assert len(rr)==expected,(key,len(rr))
        r.update(inputs=expected,finite=all(x['finite'] for x in rr))
        for m in MS:
            e=float(np.mean([x['scores'][m]['error'] for x in rr])) if r['finite'] else None
            a=float(np.mean([x['scores'][m]['allowance'] for x in rr])) if r['finite'] else None
            r.update({m+'_error':e,m+'_allowance':a,m+'_ratio':e/a if a else None})
            if m!='law':r[m+'_variance_ratio']=float(np.mean([x['scores'][m]['variance_ratio'] for x in rr])) if r['finite'] else None
        r['held_N']=r['N'] in [128,1024];r['held_family']=r['family'] in ['checker3d','shell','slabsT'];cells.append(r)
        if r['finite']:
            q=dict(zip(KEYS,key));model=np.mean([x['scores']['model_moments']['mean_variance_trace'] for x in rr]);ref=np.mean([x['scores']['reference_moments']['mean_variance_trace'] for x in rr])
            q.update(mean_variance_trace_ratio=float(model/ref),model_cross_covariance=float(np.mean([x['scores']['model_moments']['average_cross_covariance_trace'] for x in rr])),reference_cross_covariance=float(np.mean([x['scores']['reference_moments']['average_cross_covariance_trace'] for x in rr])))
            moments.append(q)
    return cells,moments
def main():
    manifest=json.loads((ROOT/'data/input-manifest.json').read_text())
    for name,x in manifest.items():assert digest(DATA/name)==x['sha256'],name
    raw=read('rows.json');original={ident(r):r for r in read('all-cells.json')};cells,moments=aggregate(raw)
    assert len(raw)==20403 and len(cells)==3831 and len(original)==len(cells),(len(raw),len(cells))
    for r in cells:
        for m in MS:
            if r['finite']:np.testing.assert_allclose(r[m+'_ratio'],original[ident(r)][m+'_ratio'],rtol=1e-11,atol=3e-12)
    uc={ident(r):r for r in read('uncertainty.json')['cells']}
    def stats(rr):
        n=len(rr);finite=[r for r in rr if r['finite']]
        d=dict(n=n,finite=len(finite),law=sum(r['finite'] and r['law_ratio']<1 for r in rr),law_upper=sum(ident(r) in uc and uc[ident(r)]['law_MC_upper95']<1 for r in rr),law_input_upper=sum(ident(r) in uc and uc[ident(r)]['law_input_upper95']<1 for r in rr),density=sum(r['finite'] and r['density_ratio']<1 for r in rr),energy=sum(r['finite'] and r['energy_ratio']<1 for r in rr),joint=sum(r['finite'] and all(r[m+'_ratio']<1 for m in ['law','density','energy']) for r in rr),law_max=max([r['law_ratio'] for r in finite],default=None),law_upper_max=max([uc[ident(r)]['law_MC_upper95'] for r in rr if ident(r) in uc],default=None))
        d['law_mean']=float(np.mean([r['law_ratio'] for r in finite])) if finite else None
        return d
    endpoint=[r for r in cells if r['role']=='test'];a=[r for r in endpoint if r['track'].startswith('A_')];gc=[r for r in endpoint if r['track']=='GC'];free=[r for r in endpoint if r['track']=='free'];assert len(a)==810
    controls={(r['N'],r['family'],r['rate'],r['time'],r['track']):r for r in endpoint if r['track'] in ['GC','free']}
    hard=[r for r in a if controls[(*[r[k] for k in ['N','family','rate','time']],'GC')]['law_ratio']>1]
    subsets=[('All endpoint cells',a),('GC hard stratum',hard),('Unseen particle counts',[r for r in a if r['held_N']]),('Excluded field classes',[r for r in a if r['held_family']]),('Withheld collision rate',[r for r in a if r['rate']==10]),('All three exclusions',[r for r in a if r['held_N'] and r['held_family'] and r['rate']==10]),('Count extrapolation to 2048',[r for r in cells if r['role']=='large' and r['track'].startswith('A_')])]
    transfer=[dict(label=k,**stats(rr)) for k,rr in subsets];beats={}
    for ctrl in ['GC','free']:
        counts=0
        for r in (gc if ctrl=='GC' else free):
            rr=[q for q in a if all(q[k]==r[k] for k in ['N','family','rate','time'])]
            counts+=all(q['finite'] and q['law_ratio']<r['law_ratio'] for q in rr)
        beats[ctrl]=counts
    composition=[]
    for rate in [1,5,20]:
        q=[r for r in cells if r['role']=='long' and r['rate']==rate and r['time']==10]
        composition.append(dict(rate=rate,calls={1:10,5:15,20:50}[rate],composed=stats([r for r in q if r['track'].startswith('composed_A_')]),direct=stats([r for r in q if r['track'].startswith('direct_A_')]),GC=stats([r for r in q if r['track']=='GC'])))
    arms=[]
    for arm in ['A','B','C']:
        mm=[r for r in moments if r['role']=='test' and r['track'].startswith(arm+'_')]
        arms.append(dict(arm=arm,**stats([r for r in endpoint if r['track'].startswith(arm+'_')]),positive_covariance=sum(r['model_cross_covariance']>0 for r in mm),mean_variance_ratio_median=float(np.median([r['mean_variance_trace_ratio'] for r in mm]))))
    byn=[]
    for n in [64,128,256,512,1024]:
        rr=[r for r in a if r['N']==n];mm=[r for r in moments if r['role']=='test' and r['N']==n and r['track'].startswith('A_')]
        byn.append(dict(N=n,**stats(rr),mean_variance_ratio_median=float(np.median([r['mean_variance_trace_ratio'] for r in mm])),density_variance_median=float(np.median([r['density_variance_ratio'] for r in rr if r['finite']])),energy_ratio_median=float(np.median([r['energy_ratio'] for r in rr if r['finite']])),energy_allowance_median=float(np.median([r['energy_allowance'] for r in rr if r['finite']])),energy_error_median=float(np.median([r['energy_error'] for r in rr if r['finite']]))))
    individual=[r for r in raw if r['role']=='test' and r['track'].startswith('A_')]
    floor=read('moment-floor.json')['rows'];cost=read('cost-at-precision.json')['rows'];partition=[r for r in cells if r['role']=='partition']
    result=dict(campaign='operator_consolidated_20261119',raw_input_queries_verified=len(raw),cell_metrics_verified=len(cells),transfer=transfer,GC=stats(gc),free=stats(free),beats_controls_all_fits=beats,arms=arms,composition=composition,by_N=byn,individual=dict(n=len(individual),law=sum(r['finite'] and r['scores']['law']['ratio']<1 for r in individual),max=max(r['scores']['law']['ratio'] for r in individual if r['finite'])),paired_ablations=read('uncertainty.json')['paired_ablations'],partition=stats(partition),floor=dict(median_relative_to_radius=float(np.median([r['floor_relative_to_initial_radius'] for r in floor])),median_mean_term=float(np.median([r['mean_floor'] for r in floor])),median_radius_term=float(np.median([r['radius_floor'] for r in floor]))),cost_qualified=sum(r['precision_diagnostic'] for r in cost if r['track']!='GC'),author_review_completed=False)
    write('paper-results.json',result);write('consolidated-cells.json',cells);write('consolidated-moments.json',moments)
    write('analysis-validation.json',dict(passed=True,input_level_scores_reaggregated=len(raw),cell_metrics_identical=len(cells),one_campaign_only=True,old_performance_pooled=False,author_review_completed=False))
    print('Reaggregated',len(raw),'input records and',len(cells),'cells; endpoint A law',result['transfer'][0]['law'],'/',result['transfer'][0]['n'],flush=True)
if __name__=='__main__':main()
