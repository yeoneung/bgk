"""Report every predeclared track. Final sources/checkpoints must be sealed first."""
from common import *
from sampling import generated
from metrics import scores
from model import Transition
import torch

def endpoint_seed(track,n,fam,ic,rate,t):
    sd=int(track[-1]);return seed('endpoint',sd,n,fam,ic,float(rate),float(t))

def record_case(role,track,path,digest,model):
    cache=ROOT/'test/cells'/f'{role}_{track}_{path.stem}.json';input_digest=sha(path)
    if cache.exists():
        d=json.loads(cache.read_text());assert d['input_sha256']==input_digest and d['checkpoint_sha256']==digest;return d['rows']
    with np.load(path) as f:z={k:f[k] for k in f.files}
    n=int(z['N']);fam=str(z['family']);ic=int(z['ic']);rate=float(z['rate']);rows=[]
    x0,v0=z['x0'],z['v0'];cx=np.repeat(x0[None],64,0);cv=np.repeat(v0[None],64,0);current=0.;call=0;failed=False
    js=[len(z['times'])-1] if role=='partition' else range(len(z['times']))
    for j in js:
        t=float(z['times'][j]);start=time.perf_counter()
        if track=='GC':x,v=z['gcx'][:,j],z['gcv'][:,j]
        elif track=='free':x=np.repeat(((x0+t*v0)%1)[None],64,0);v=np.repeat(v0[None],64,0)
        elif track.startswith('composed_') or role=='partition':
            while current<t-1e-8 and not failed:
                dt=min(.8 if role=='partition' else min(1.,4/rate),t-current)
                cx,cv=generated(model,cx,cv,dt,rate,seed('rollout',int(track[-1]),n,fam,ic,rate,call),duplicate=False)
                current+=dt;call+=1;failed=not (np.isfinite(cx).all() and np.isfinite(cv).all())
            x,v=cx,cv
        else:x,v=generated(model,x0,v0,t,rate,endpoint_seed(track,n,fam,ic,rate,t))
        torch.cuda.synchronize();elapsed=time.perf_counter()-start;finite=bool(np.isfinite(x).all() and np.isfinite(v).all()) and not failed
        key=f'{role}_{track}_{path.stem}_j{j}';result=None
        if finite:
            result,arrays=scores(x,v,z['rx'][:,j],z['rv'][:,j],v0,keep=True)
            folder=ROOT/'test/kernels';folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/(key+'.npz'),**arrays)
        rows.append(dict(role=role,track=track,N=n,family=fam,ic=ic,rate=rate,time=t,collision_time=rate*t,held_N=n in protocol()['heldout_N'],held_family=fam in protocol()['heldout_families'],finite=finite,scores=result,generation_seconds=elapsed,kernel_key=key if finite else None,calls=call if call else 1))
    dump(cache,dict(input_sha256=input_digest,checkpoint_sha256=digest,rows=rows));return rows

def main():
    frozen=json.loads((ROOT/'pre-test-freeze.json').read_text());check_source_freeze()
    for name,h in frozen['evaluation_inputs'].items():assert sha(ROOT/name)==h,name
    assert sha(ROOT/'data/feature-directions.npy')==json.loads((ROOT/'feature-directions-freeze.json').read_text())['sha256']
    for name,h in frozen['evaluation_sources'].items():assert sha(ROOT/name)==h,name
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');rows=[];start=time.perf_counter()
    for role,count in [('test',540),('large',12),('long',27),('partition',9)]:
        if role=='partition':
            paths=sorted((ROOT/'data/long').glob('*_rate5.npz'));tracks=[f'uniform_A_seed{s}' for s in range(3)]
        else:
            paths=sorted((ROOT/'data'/role).glob('*.npz'));tracks=['GC','free']+[f'{prefix}{a}_seed{s}' for prefix in (['composed_','direct_'] if role=='long' else ['']) for a in ['A','B','C'] for s in range(3)]
        assert len(paths)==count
        for track in tracks:
            model=None;digest=None
            if track not in ['GC','free']:
                bare=track.split('_')[-2]+'_'+track.split('_')[-1];cp=ROOT/'runs'/bare/'step_060000.pt';digest=sha(cp);assert digest==frozen['checkpoints'][bare]
                ck=torch.load(cp,map_location='cuda',weights_only=False);assert ck['step']==60000
                model=Transition(192,bare[0]).cuda().eval();model.load_state_dict(ck['model'])
            for i,path in enumerate(paths):
                rows.extend(record_case(role,track,path,digest,model))
                if (i+1)%60==0 or i+1==len(paths):print(f'{role} {track} {i+1}/{len(paths)}, {time.perf_counter()-start:.1f}s',flush=True)
            del model;torch.cuda.empty_cache()
    dump(ROOT/'test/rows.json',rows);dump(ROOT/'test/EVALUATION.json',dict(rows=len(rows),seconds=time.perf_counter()-start,nonfinite_rows=sum(not r['finite'] for r in rows),sources=frozen['evaluation_sources'],checkpoints=frozen['checkpoints']))
if __name__=='__main__':main()
