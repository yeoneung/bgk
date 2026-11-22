"""CPU-only replay from saved kernels/physical coefficients, retaining all cells."""
from common import *
from collections import defaultdict
import csv

METRICS=['law','density','momentum','energy']
def reduce_arrays(a):
    aa,bb,ab=[a[k] for k in ['law_model','law_reference','law_cross']];na=len(aa);nb=len(bb)
    sb=bb.sum()/(nb*(nb-1));out=dict(law=dict(error=float(2*ab.mean()-aa.sum()/(na*(na-1))-sb),allowance=float(.1*sb)))
    for metric in METRICS[1:]:
        u,v=a['model_'+metric],a['reference_'+metric];vu=u.var(0,ddof=1).sum();vv=v.var(0,ddof=1).sum()
        out[metric]=dict(error=float(np.sum((u.mean(0)-v.mean(0))**2)-vu/len(u)-vv/len(v)),allowance=float(vv/16),variance_ratio=float(vu/vv))
    for m in out:out[m]['ratio']=out[m]['error']/out[m]['allowance']
    return out

def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['role'],r['N'],r['family'],r['rate'],r['time'],r['track'])].append(r)
    out=[]
    for k,rr in sorted(groups.items()):
        role,n,fam,rate,t,track=k;finite=all(r['finite'] for r in rr)
        row=dict(role=role,N=n,family=fam,rate=rate,time=t,track=track,inputs=len(rr),finite=finite,
                 held_N=n in protocol()['heldout_N'],held_family=fam in protocol()['heldout_families'])
        for metric in METRICS:
            if finite:
                error=float(np.mean([r['scores'][metric]['error'] for r in rr]));allow=float(np.mean([r['scores'][metric]['allowance'] for r in rr]))
                row[metric+'_error']=error;row[metric+'_allowance']=allow;row[metric+'_ratio']=error/allow
                if metric!='law':row[metric+'_variance_ratio']=float(np.mean([r['scores'][metric]['variance_ratio'] for r in rr]))
            else:
                row[metric+'_error']=None;row[metric+'_allowance']=None;row[metric+'_ratio']=None
                if metric!='law':row[metric+'_variance_ratio']=None
        row['law_pass']=finite and row['law_ratio']<1
        row['physical_pass']=finite and row['density_ratio']<1 and row['energy_ratio']<1
        row['joint_pass']=row['law_pass'] and row['physical_pass'];out.append(row)
    return out

def verify_replay(actual,expected,metric,key,arrays,row,roundoff):
    """Keep strict checks, allowing only conditioning-scaled physical roundoff.

    The signed U estimator subtracts squared means and two variance terms.
    A relative comparison to its residual alone is unsuitable after cancellation.
    This check changes neither the stored score nor its scientific threshold.
    """
    if np.isclose(actual,expected,rtol=2e-7,atol=2e-10):return
    assert metric!='law' and key in ['error','ratio'],(row['kernel_key'],metric,key)
    u,v=arrays['model_'+metric],arrays['reference_'+metric]
    mean_term=float(np.sum((u.mean(0)-v.mean(0))**2))
    va=float(u.var(0,ddof=1).sum()/len(u));vb=float(v.var(0,ddof=1).sum()/len(v))
    scale=abs(mean_term)+abs(va)+abs(vb);bound=64*np.finfo(float).eps*scale
    cpu=reduce_arrays(arrays)[metric];gpu=row['scores'][metric]
    if key=='ratio':
        bound=bound/abs(cpu['allowance'])+abs(gpu['error'])*abs(cpu['allowance']-gpu['allowance'])/abs(cpu['allowance']*gpu['allowance'])
    assert abs(actual-expected)<=bound,(row['kernel_key'],actual,expected,bound)
    assert (cpu['ratio']<1)==(gpu['ratio']<1),(row['kernel_key'],'criterion changed')
    assert format(actual,'.3g')==format(expected,'.3g'),(row['kernel_key'],'display changed')
    roundoff.append(dict(kernel=row['kernel_key'],metric=metric,key=key,CPU=float(actual),GPU=float(expected),absolute_difference=float(abs(actual-expected)),conditioning_scale=scale,roundoff_bound=float(bound),point_classification_unchanged=True,three_significant_digits_unchanged=True))

def main():
    raw=json.loads((ROOT/'test/rows.json').read_text());verified=0;flat=[];roundoff=[]
    for r in raw:
        if r['finite']:
            with np.load(ROOT/'test/kernels'/(r['kernel_key']+'.npz')) as z:arrays={k:z[k] for k in z.files}
            s=reduce_arrays(arrays)
            for metric in METRICS:
                for key in ['error','allowance','ratio']:
                    verify_replay(s[metric][key],r['scores'][metric][key],metric,key,arrays,r,roundoff)
            verified+=1
        q={k:v for k,v in r.items() if k!='scores'}
        for metric in METRICS:
            for key in ['error','allowance','ratio']:
                q[metric+'_'+key]=r['scores'][metric][key] if r['finite'] else None
        flat.append(q)
    cells=aggregate(raw);folder=ROOT/'analysis';folder.mkdir(exist_ok=True)
    dump(folder/'replay-roundoff.json',dict(rows_sha256=sha(ROOT/'test/rows.json'),strict_rtol=2e-7,strict_atol=2e-10,physical_roundoff_rule='64 machine eps times sum of absolute U-estimator terms; criterion and three-significant-digit output must also agree',exceptions=roundoff,stored_scores_changed=False,scientific_thresholds_changed=False))
    for name,data in [('per-input.csv',flat),('all-cells.csv',cells)]:
        keys=sorted(set().union(*(r.keys() for r in data)))
        with (folder/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    dump(folder/'all-cells.json',cells)
    summaries=[]
    for role in ['test','large','long','partition']:
        for track in sorted(set(r['track'] for r in cells if r['role']==role)):
            for scope in (['all','held_N','held_family','held_both','represented'] if role=='test' else ['all','t10']):
                rr=[r for r in cells if r['role']==role and r['track']==track and (scope=='all' or scope=='held_N' and r['held_N'] or scope=='held_family' and r['held_family'] or scope=='held_both' and r['held_N'] and r['held_family'] or scope=='represented' and not r['held_N'] and not r['held_family'] or scope=='t10' and r['time']==10)]
                finite=[r for r in rr if r['finite']]
                summaries.append(dict(role=role,track=track,scope=scope,cells=len(rr),finite=len(finite),law_pass=sum(r['law_pass'] for r in rr),density_pass=sum(r['finite'] and r['density_ratio']<1 for r in rr),energy_pass=sum(r['finite'] and r['energy_ratio']<1 for r in rr),joint_pass=sum(r['joint_pass'] for r in rr),law_max=max([r['law_ratio'] for r in finite],default=None),density_mean=float(np.mean([r['density_ratio'] for r in finite])) if finite else None,density_variance_mean=float(np.mean([r['density_variance_ratio'] for r in finite])) if finite else None))
    dump(folder/'summary.json',dict(input_rows=len(raw),kernel_replay_verified=verified,nonfinite_rows=len(raw)-verified,summaries=summaries))
    print('Kernel replay verified',verified,'/',len(raw),flush=True)
if __name__=='__main__':main()
