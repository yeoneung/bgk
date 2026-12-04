"""Fixed-weight confirmation of symmetry-based composition and field-mean matching.

No training. Freeze protocol/source/checkpoint hashes before generating new fields.
Run: python run.py freeze; python run.py generate; python run.py evaluate; python run.py report
"""
from pathlib import Path
import os, sys, json, hashlib, argparse, time, shutil
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, str(ROOT / 'src'))

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def dump(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8'); tmp.replace(p)

def stamp(): return datetime.now(timezone.utc).isoformat()

def freeze():
    if (ROOT/'protocol.json').exists():
        verify_seal(); print('Existing protocol and source/checkpoint seal verified.'); return
    assert not (ROOT/'data').exists(), 'Protocol must precede confirmation data.'
    source = PARENT/'exploration_claude_20261204'
    shutil.copytree(source/'src', ROOT/'src', ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    for fit in range(3):
        shutil.copy2(PARENT/f'operator_consolidated_20261119/runs/A_seed{fit}/step_060000.pt', ROOT/f'models/A_seed{fit}.pt')
        shutil.copy2(source/f'runs/D20_seed{fit}/final.pt', ROOT/f'models/D20_seed{fit}.pt')
    for name in ['xtrain.py','xcanon.py','README.md']:
        target=ROOT/'exploratory_sources'/name; target.parent.mkdir(exist_ok=True); shutil.copy2(source/name,target)
    protocol = dict(created_utc=stamp(), status='confirmation after exploratory development',
      purpose='Confirm corrected exact-symmetry composition and fixed-weight D20 on new fields; preserve original campaign.',
      previous_data_used_for_development=['sealed original test/long','exploration confirm/confirm_long/confirm_long40'],
      training_updates=0, model_selection='All three final A and all three final D20 fits, no checkpoint or seed selection.',
      D20_weights=dict(energy=20, momentum=20), draws=64, families=['fourier3d','checker3d','slabsT'],
      endpoint=dict(N=[256,1024,2048], rates=[10,20], collision_lags=[.5,2,4], inputs_per_family=6,
        field_role='operator-extension-20261204-fixed-D20-endpoint',
        primary='Paired reduction of mean normalized squared energy-field bias, D20 minus A, over fixed conditions and fits.',
        secondary='Law, density, energy and joint pass counts using unchanged original thresholds; per-count breakdown.'),
      composition=dict(N=256, rates=[1,5,20], times=[1,2,5,10], inputs_per_family=3,
        field_role='operator-extension-20261204-corrected-anchor-long',
        primary='Rate 20, time 10: finite outputs and distributional pass counts for corrected anchoring against plain composition.',
        secondary='Density/energy/joint criteria; rates 1 and 5; all earlier observation times.',
        step='min(1,4/rate,next observation-current time)', anchor='initial mean and thermal scale, fixed for each complete rollout',
        transform='a=s/s0; v_c=m0+(v-m)/a; h_c=a*h; rate_c=rate/a; v_out=m+a*(v_c_out-m0); x_out=x_c_out+(m-a*m0)*h mod 1',
        support='Do not clip transformed rates/lags. Record range and out-of-training-support calls. No universal-anchor claim.'),
      statistics=dict(bootstrap_replicates=1000, cluster='continuous field, stratified by family; keep all counts/rates/lags and fixed fits together',
        interval='percentile 2.5 and 97.5; diagnostic, no simultaneous coverage claim',
        no_adaptation='No tuning, retraining, added variants or threshold changes after confirmation evaluation.'))
    dump(ROOT/'protocol.json', protocol)
    files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for folder in ['src','models','exploratory_sources'] for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    files['run.py']=sha(ROOT/'run.py'); files['protocol.json']=sha(ROOT/'protocol.json')
    dump(ROOT/'seals/pre-data.json',dict(created_utc=stamp(),confirmation_data_absent=True,files=files))
    print('Frozen before data generation:',sha(ROOT/'protocol.json'),flush=True)

def verify_seal():
    seal=json.loads((ROOT/'seals/pre-data.json').read_text())
    for name,h in seal['files'].items(): assert sha(ROOT/name)==h, name

def tasks():
    p=json.loads((ROOT/'protocol.json').read_text()); result=[]
    for role in ['endpoint','composition']:
        d=p[role]
        for n in d.get('N') if isinstance(d['N'],list) else [d['N']]:
            for family in p['families']:
                for ic in range(d['inputs_per_family']):
                    for rate in d['rates']:
                        times=d['times'] if role=='composition' else [v/rate for v in d['collision_lags']]
                        result.append(dict(role=role,N=n,family=family,ic=ic,rate=rate,times=times,draws=p['draws'],field_role=d['field_role']))
    return sorted(result,key=lambda t:-t['N'])

def data_name(t): return f"{t['role']}/N{t['N']}_{t['family']}_ic{t['ic']}_rate{t['rate']}.npz"

def generate_one(t):
    from common import initial, seed
    from reference import reference
    path=ROOT/'data'/data_name(t)
    if path.exists(): return dict(path=data_name(t),sha256=sha(path),cached=True)
    started=time.perf_counter(); x,v=initial(t['family'],t['field_role'],t['ic'],t['N']); rx=[];rv=[];events=[]
    for k in range(t['draws']):
        a,b,c=reference(x,v,seed(t['field_role'],'reference',t['N'],t['family'],t['ic'],t['rate'],k),t['times'],t['rate'])
        rx.append(a.astype('float32'));rv.append(b.astype('float32'));events.append(c)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,x0=x,v0=v,rx=np.stack(rx),rv=np.stack(rv),times=t['times'],N=t['N'],family=t['family'],ic=t['ic'],rate=t['rate'],events=events,field_role=t['field_role'])
    return dict(path=data_name(t),sha256=sha(path),seconds=time.perf_counter()-started)

def generate(workers):
    verify_seal(); todo=tasks(); rows=[]; started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(generate_one,t) for t in todo]
        for f in as_completed(futures):
            rows.append(f.result())
            if len(rows)%12==0 or len(rows)==len(todo): print('reference',len(rows),'/',len(todo),round(time.perf_counter()-started,1),'s',flush=True)
    dump(ROOT/'seals/data.json',dict(created_utc=stamp(),protocol_sha256=sha(ROOT/'protocol.json'),seconds=time.perf_counter()-started,files=sorted(rows,key=lambda r:r['path'])))

def symmetry_check():
    from reference import path_from_tape, tape
    rng=np.random.default_rng(20261204);n=24;x=rng.uniform(size=(n,3));w=rng.normal(size=(n,3))+[.15,-.08,.12]
    m0=w.mean(0); a=1.8; m=m0+[.2,-.1,.05];v=m+a*(w-m0);h=.1;rate=5.;draw=tape(n,rate,h,123456)
    xo,vo,eo=path_from_tape(x,v,np.array([h]),rate,.06,*draw)
    xc,vc,ec=path_from_tape(x,w,np.array([a*h]),rate/a,.06,*draw)
    pe=float(np.max(np.abs((xo-xc-(m-a*m0)*h+.5)%1-.5)));ve=float(np.max(np.abs(vo-(m+a*(vc-m0)))))
    wrong=float(np.max(np.abs((xo-xc-(m-m0)*h+.5)%1-.5)))
    assert eo==ec and pe<1e-10 and ve<1e-10 and wrong>1e-4
    return dict(passed=True,position_error=pe,velocity_error=ve,events=eo,old_formula_error=wrong)

def draw(model,x,v,h,rate,sd,anchor=None):
    import torch
    from legacy_model import stats
    generator=torch.Generator(device='cuda').manual_seed(sd)
    x=torch.as_tensor(x,device='cuda',dtype=torch.float32);v=torch.as_tensor(v,device='cuda',dtype=torch.float32)
    count=len(x); p=torch.randn((count,x.shape[1],9),generator=generator,device='cuda');q=torch.randn((count,4),generator=generator,device='cuda')
    if anchor is None:
        a=torch.ones(count,device='cuda');vc=v;shift=torch.zeros_like(v[:,:1]);m=None
    else:
        m,s=stats(v);m0,s0=anchor;a=(s/s0).reshape(-1);vc=m0+(v-m)/a[:,None,None]
        shift=m-a[:,None,None]*m0
    lag=h*a;rr=rate/a;ox=[];ov=[]
    for i in range(0,count,32):
        j=min(i+32,count);cc=model.condition(x[i:j],vc[i:j],lag[i:j],rr[i:j]);pa,qa=model.integrate(cc,p[i:j],q[i:j],12)
        xx,vv=model.decode(x[i:j],vc[i:j],lag[i:j],pa,qa)
        if anchor is not None:
            vv=m[i:j]+a[i:j,None,None]*(vv-anchor[0]);xx=(xx+shift[i:j]*h)%1
        ox.append(xx.cpu().numpy());ov.append(vv.cpu().numpy())
    return np.concatenate(ox),np.concatenate(ov),dict(rate_min=float(rr.min()),rate_max=float(rr.max()),lag_max=float(lag.max()),outside=int(((rr<1)|(rr>20)|(lag>1)).sum()))

def evaluate():
    import torch
    from model import Transition
    from common import seed
    from legacy_model import stats
    from metrics import scores
    verify_seal();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    dump(ROOT/'results/symmetry-check.json',symmetry_check())
    with torch.inference_mode():
        for role,tracks,modes in [('endpoint',['A','D20'],['endpoint']),('composition',['A'],['plain','anchored'])]:
            for track in tracks:
                for fit in range(3):
                    model=Transition(192,'A').cuda().eval();cp=ROOT/f'models/{track}_seed{fit}.pt';model.load_state_dict(torch.load(cp,map_location='cuda',weights_only=False)['model'])
                    for mode in modes:
                        out=ROOT/f'results/{role}-{track}_seed{fit}-{mode}.json'
                        if out.exists(): print('cached',out.name,flush=True);continue
                        rows=[];store={};start=time.perf_counter();paths=sorted((ROOT/'data'/role).glob('*.npz'))
                        for number,path in enumerate(paths):
                            with np.load(path) as f:z={k:f[k] for k in f.files}
                            n=int(z['N']);fam=str(z['family']);ic=int(z['ic']);rate=float(z['rate']);x0=z['x0'];v0=z['v0']
                            cx=np.repeat(x0[None],64,0);cv=np.repeat(v0[None],64,0);current=0.;call=0;failed=False
                            anchor=stats(torch.as_tensor(v0[None],device='cuda',dtype=torch.float32)) if mode=='anchored' else None
                            support=dict(rate_min=rate,rate_max=rate,lag_max=0.,outside=0)
                            for j,t in enumerate(z['times']):
                                t=float(t)
                                if role=='endpoint':
                                    x,v,_=draw(model,cx,cv,t,rate,seed('extension-endpoint',fit,n,fam,ic,rate,t))
                                else:
                                    while current<t-1e-8 and not failed:
                                        h=min(1.,4/rate,t-current)
                                        cx,cv,sp=draw(model,cx,cv,h,rate,seed('extension-rollout',fit,n,fam,ic,rate,call),anchor)
                                        current+=h;call+=1;failed=not(np.isfinite(cx).all() and np.isfinite(cv).all())
                                        for key in ['rate_min']: support[key]=min(support[key],sp[key])
                                        for key in ['rate_max','lag_max']: support[key]=max(support[key],sp[key])
                                        support['outside']+=sp['outside']
                                    x,v=cx,cv
                                finite=not failed and bool(np.isfinite(x).all() and np.isfinite(v).all());result=None
                                key=f'{path.stem}/j{j}'
                                if finite:
                                    result,arrays=scores(x,v,z['rx'][:,j],z['rv'][:,j],v0,keep=True)
                                    for k,a in arrays.items():store[key+'/'+k]=a
                                rows.append(dict(role=role,model=track,fit=fit,mode=mode,N=n,family=fam,ic=ic,rate=rate,time=t,finite=finite,scores=result,key=key,calls=call,support=dict(support)))
                            if (number+1)%12==0 or number+1==len(paths):print(out.stem,number+1,'/',len(paths),round(time.perf_counter()-start,1),'s',flush=True)
                        (ROOT/'arrays').mkdir(exist_ok=True);np.savez_compressed(ROOT/'arrays'/(out.stem+'.npz'),**store)
                        dump(out,dict(created_utc=stamp(),checkpoint_sha256=sha(cp),protocol_sha256=sha(ROOT/'protocol.json'),seconds=time.perf_counter()-start,rows=rows))

def replay_rows():
    rows=[]
    for p in sorted((ROOT/'results').glob('endpoint-*.json'))+sorted((ROOT/'results').glob('composition-*.json')):
        block=json.loads(p.read_text()); rows+=block['rows']
    return rows

def cells(rows):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in ['role','model','fit','mode','N','family','rate','time'])].append(r)
    out=[]
    for key,rr in sorted(groups.items()):
        q=dict(zip(['role','model','fit','mode','N','family','rate','time'],key));q.update(finite=all(r['finite'] for r in rr),inputs=len(rr))
        for metric in ['law','density','energy','momentum']:
            q[metric]=float(np.mean([r['scores'][metric]['error'] for r in rr])/np.mean([r['scores'][metric]['allowance'] for r in rr])) if q['finite'] else None
        out.append(q)
    return out

def summary(cc):
    q=dict(n=len(cc),finite=sum(c['finite'] for c in cc))
    for m in ['law','density','energy','momentum']:q[m]=sum(c['finite'] and c[m]<1 for c in cc)
    q['joint']=sum(c['finite'] and all(c[m]<1 for m in ['law','density','energy']) for c in cc)
    return q

def report():
    rows=replay_rows();cc=cells(rows); result=dict(protocol_sha256=sha(ROOT/'protocol.json'),cells=cc,endpoint={},composition={})
    for arm in ['A','D20']:
        rr=[c for c in cc if c['role']=='endpoint' and c['model']==arm]
        result['endpoint'][arm]=dict(all=summary(rr),by_N={str(n):summary([c for c in rr if c['N']==n]) for n in [256,1024,2048]})
    for rate in [1,5,20]:
        for t in [1,2,5,10]:
            for mode in ['plain','anchored']:
                rr=[c for c in cc if c['role']=='composition' and c['rate']==rate and c['time']==t and c['mode']==mode]
                raw=[r for r in rows if r['role']=='composition' and r['rate']==rate and r['time']==t and r['mode']==mode]
                q=summary(rr);q['input_finite']=sum(r['finite'] for r in raw);q['input_total']=len(raw)
                finite=[r for r in raw if r['finite']]
                q['transformed_rate_min']=min((r['support']['rate_min'] for r in finite),default=None);q['transformed_rate_max']=max((r['support']['rate_max'] for r in finite),default=None)
                q['transformed_lag_max']=max((r['support']['lag_max'] for r in finite),default=None)
                q['calls_outside_support']=sum(r['support']['outside'] for r in finite)
                result['composition'][f'{rate}/{t}/{mode}']=q
    # Paired, family-stratified resampling of continuous fields, retaining all conditions and fits.
    ep=[r for r in rows if r['role']=='endpoint'];rng=np.random.default_rng(20261204);families=sorted({r['family'] for r in ep})
    def difference(indices):
        means={}
        for arm in ['A','D20']:
            group=defaultdict(list)
            lookup={(r['N'],r['family'],r['ic'],r['rate'],r['time'],r['fit']):r for r in ep if r['model']==arm}
            for family,ics in indices.items():
                for ic in ics:
                    for n in [256,1024,2048]:
                        for rate in [10,20]:
                            for tau in [.5,2,4]:
                                for fit in range(3):
                                    r=lookup[n,family,int(ic),rate,tau/rate,fit];s=r['scores']['energy'];group[n,family,rate,tau,fit].append(s)
            means[arm]=float(np.mean([sum(s['error'] for s in ss)/sum(s['allowance'] for s in ss) for ss in group.values()]))
        return means['D20']-means['A']
    point=difference({f:list(range(6)) for f in families})
    boots=[difference({f:rng.integers(0,6,6) for f in families}) for _ in range(1000)]
    result['paired_energy_difference']=dict(D20_minus_A=point,percentile95=np.percentile(boots,[2.5,97.5]).tolist(),replicates=1000,independent_fields=18)
    dump(ROOT/'report.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cells'},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['freeze','generate','evaluate','report','verify']);ap.add_argument('--workers',type=int,default=12);a=ap.parse_args()
    if a.command=='freeze':freeze()
    elif a.command=='generate':generate(a.workers)
    elif a.command=='evaluate':evaluate()
    elif a.command=='report':report()
    else:
        verify_seal()
        for q in json.loads((ROOT/'seals/data.json').read_text())['files']:assert sha(ROOT/'data'/q['path'])==q['sha256'],q['path']
        print('Source/checkpoint/protocol/data seals verified.')

if __name__=='__main__':main()
