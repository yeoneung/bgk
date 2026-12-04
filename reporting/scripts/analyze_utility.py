"""CPU replay of independent physical-observable and query-value confirmation."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import csv,hashlib,json,math
from collections import defaultdict
import numpy as np
from utility_math import seed,risk,gc_exact
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/utility';METRICS=['velocity_drift','energy_drift']

def read(n):return json.loads((D/n).read_text(encoding='utf-8'))
def write(n,x):(ROOT/'data'/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    manifest=read('input-manifest.json')
    for name,h in manifest['files'].items():assert sha(D/name)==h,name
    cases=read('cases.json');p=read('confirmation-protocol.json');n=p['evaluation_draws'];B=p['bootstrap_replicates']
    prior={(q['case'],q['model'],q['metric'],q['draws']):q for q in read('saved-observable-risks.json')}
    oldfull={(q['case'],q['model']):q for q in read('saved-full-metrics.json')}
    rows=[];boots={};full=[];calibration=[];max_gap=0.
    for case in cases:
        with np.load(D/'arrays'/(case['id']+'.npz')) as z:arrays={k:z[k] for k in z.files}
        with np.load(D/case['input_file']) as z:exact=gc_exact(z['v0'],case['rate'],case['time'])
        rb=np.random.default_rng(seed('value-bootstrap-reference',case['id'])).multinomial(n,np.full(n,1/n),B).astype(float)
        for model in [f'{arm}_seed{s}' for arm in ['A','B'] for s in [0,1,2]]+['GC_samples','GC_exact','fixed_moments']:
            sd=model.split('seed')[-1] if model.startswith(('A_','B_')) else model
            ma=np.random.default_rng(seed('value-bootstrap-model',case['id'],sd)).multinomial(n,np.full(n,1/n),B).astype(float)
            for metric in METRICS:
                v=arrays['reference__'+metric]
                u=np.full(n,exact[metric] if model=='GC_exact' else 0.) if model in ['GC_exact','fixed_moments'] else arrays[model+'__'+metric]
                br=(ma@u)/(rb@v)
                calibration.append(dict(case=case['id'],regime=case['regime'],model=model,metric=metric,ratio=float(u.mean()/v.mean()),lower05=float(np.quantile(br,.05)),upper95=float(np.quantile(br,.95))))
                for R in p['query_draws']:
                    val,boot=risk(u,v,ma,rb,R)
                    q=dict(case=case['id'],regime=case['regime'],family=case['family'],ic=case['ic'],model=model,metric=metric,draws=R,**val)
                    q.update(point_pass=q['risk_ratio']<1,diagnostic_pass=q['upper95']<1);rows.append(q);boots[(case['id'],model,metric,R)]=boot
                    expected=prior[(case['id'],model,metric,R)]
                    for key in ['risk_ratio','upper95','reference_mean','model_mean']:
                        max_gap=max(max_gap,abs(q[key]-expected[key]));assert np.isclose(q[key],expected[key],rtol=2e-10,atol=2e-11),(case['id'],model,metric,key)
        # Original field MSE test. Law percentiles are immutable saved distance diagnostics;
        # regeneration from raw x/v is provided separately in the numerical addendum.
        rb=np.random.default_rng(seed('value-full-reference',case['id'])).multinomial(n,np.full(n,1/n),B).astype(float)
        for model in [f'{arm}_seed{s}' for arm in ['A','B'] for s in [0,1,2]]+['GC']:
            expected=oldfull[(case['id'],model)];q=dict(case=case['id'],regime=case['regime'],family=case['family'],model=model,law_upper95=expected['law_upper95'],law_point_ratio=expected['law_point_ratio'])
            ma=np.random.default_rng(seed('value-full-model',case['id'],model.split('seed')[-1])).multinomial(n,np.full(n,1/n),B).astype(float)
            for metric in ['density','energy']:
                u,v=arrays[model+'__'+metric],arrays['reference__'+metric];mu,mv=ma@u/n,rb@v/n
                vu=(ma@(u*u)-n*mu*mu).sum(1)/(n-1);vv=(rb@(v*v)-n*mv*mv).sum(1)/(n-1)
                bias=((mu-mv)**2).sum(1)-vu/n-vv/n
                q[metric+'_MSE_upper95']=float(np.quantile((bias+vu/64)/(vv/16),.95))
                assert np.isclose(q[metric+'_MSE_upper95'],expected[metric+'_MSE_upper95'],rtol=2e-9,atol=2e-10)
            q['joint_pass']=all(q[k]<1 for k in ['law_upper95','density_MSE_upper95','energy_MSE_upper95']);assert q['joint_pass']==expected['joint_pass'];full.append(q)
    summaries=[];field_weights=np.random.default_rng(seed('value-input-bootstrap')).multinomial(9,np.full(9,1/9),B)/9
    for regime in [x['name'] for x in p['regimes']]:
        selected=[c for c in cases if c['regime']==regime]
        for model in ['A_seed0','A_seed1','A_seed2','A_all_seeds','B_seed0','B_all_seeds','GC_exact','fixed_moments']:
            names=[f'{model[0]}_seed{s}' for s in [0,1,2]] if model.endswith('all_seeds') else [model]
            for metric in METRICS:
                for R in p['query_draws']:
                    rr=[q for q in rows if q['regime']==regime and q['model'] in names and q['metric']==metric and q['draws']==R]
                    perfield=np.array([np.mean([boots[(c['id'],m,metric,R)] for m in names],axis=0) for c in selected]);b=np.sum(field_weights*perfield.T,axis=1)
                    summaries.append(dict(regime=regime,model=model,metric=metric,draws=R,comparisons=len(rr),mean_risk_ratio=float(np.mean([q['risk_ratio'] for q in rr])),lower05=float(np.quantile(b,.05)),upper95=float(np.quantile(b,.95)),point_passes=sum(q['point_pass'] for q in rr),diagnostic_passes=sum(q['diagnostic_pass'] for q in rr)))
    finished=read('clean-benchmark-completed.json');assert finished['passed'] and not finished['competing_research_processes_detected']
    assert sha(D/'clean-benchmark-rows.json')==finished['benchmark_rows_sha256']
    assert sha(D/'clean-benchmark-protocol.json')==finished['protocol_sha256']
    assert sha(ROOT/'experiments/utility_20261204/benchmark_executed.py')==read('clean-benchmark-protocol.json')['benchmark_source_sha256']
    time_rows=read('clean-benchmark-rows.json')['rows'];timings=[]
    for case in cases:
        for method in ['CPU1','CPU8','CPU16','GPU16','GPU64','GPU256']:
            tt=[q['seconds'] for q in time_rows if q['case']==case['id'] and q['method']==method]
            assert len(tt)==(3 if method=='CPU1' else 7)
            timings.append(dict(case=case['id'],regime=case['regime'],family=case['family'],method=method,repetitions=len(tt),median_seconds=float(np.median(tt)),min_seconds=min(tt),max_seconds=max(tt),q25_seconds=float(np.quantile(tt,.25)),q75_seconds=float(np.quantile(tt,.75))))
    joined=[]
    fit_seconds=read('original-fitting-cost.json')['A_seed0_original_fitting_seconds']
    for case in cases:
        tt={q['method']:q for q in timings if q['case']==case['id']};best=min(['CPU1','CPU8','CPU16'],key=lambda m:tt[m]['median_seconds'])
        fp=next(q for q in full if q['case']==case['id'] and q['model']=='A_seed0')
        gc=next(q for q in full if q['case']==case['id'] and q['model']=='GC')
        saving=tt[best]['median_seconds']-tt['GPU64']['median_seconds']
        joined.append(dict(case=case['id'],regime=case['regime'],family=case['family'],best_reference_method=best,reference16_seconds=tt[best]['median_seconds'],CPU1_seconds=tt['CPU1']['median_seconds'],CPU8_seconds=tt['CPU8']['median_seconds'],CPU16_seconds=tt['CPU16']['median_seconds'],GPU64_seconds=tt['GPU64']['median_seconds'],time_ratio=tt[best]['median_seconds']/tt['GPU64']['median_seconds'],precision_pass=fp['joint_pass'],GC_precision_pass=gc['joint_pass'],fitting_only_break_even_queries=math.ceil(fit_seconds/saving) if saving>0 and fp['joint_pass'] else None))
    groups=[]
    for regime in [x['name'] for x in p['regimes']]:
        for family in p['families']:
            cc=[c for c in cases if c['regime']==regime and c['family']==family];ids={c['id'] for c in cc};jj=[q for q in joined if q['case'] in ids];qualified=[q['time_ratio'] for q in jj if q['precision_pass']]
            groups.append(dict(regime=regime,family=family,A_all_passes=sum(q['joint_pass'] for q in full if q['case'] in ids and q['model'].startswith('A_')),A_comparisons=9,A0_passes=sum(q['precision_pass'] for q in jj),inputs=3,GC_passes=sum(q['GC_precision_pass'] for q in jj),reference16_median_seconds=float(np.median([q['reference16_seconds'] for q in jj])),GPU64_median_seconds=float(np.median([q['GPU64_seconds'] for q in jj])),qualified_min_time_ratio=min(qualified) if qualified else None,qualified_max_time_ratio=max(qualified) if qualified else None))
    result=dict(source='Independent confirmation using the original final weights; no fitting or changed accuracy thresholds.',independent_fields=9,queries=18,evaluation_draws=n,primary_query_draws=64,reference_query_draws=16,primary_model='A_seed0',observable_rows=rows,pooled=summaries,calibration=calibration,full_precision=full,timings=timings,joined=joined,groups=groups,benchmark=finished,review_state_source='author_metadata.json')
    write('utility-results.json',result)
    write('utility-validation.json',dict(passed=True,result_sha256=sha(ROOT/'data/utility-results.json'),source_files_hashed=len(manifest['files']),observable_checks=len(rows),physical_precision_checks=len(full),maximum_original_statistic_difference=max_gap,old_classifications_preserved=True,no_retraining=True,isolated_timing_complete=True,benchmark_observations=len(time_rows)))
    for name,records in [('utility-observables',rows),('utility-accuracy-cost',joined)]:
        with (ROOT/'data'/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    print('Utility replay:',len(rows),'observable estimates,',len(full),'original precision checks,',len(time_rows),'clean timing observations.',flush=True)

if __name__=='__main__':main()
