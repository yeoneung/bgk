"""Out-of-channel spatial audit on preselected workloads and identical frozen draws."""
from common import *
import torch,itertools
from model import Transition
from sampling import generated
from test import endpoint_seed

def wavevectors():
    return np.array([k for k in itertools.product(range(-2,3),repeat=3) if any(k) and next(x for x in k if x)>0],dtype=float)
def coefficients(x,v,v0,modes):
    x=torch.as_tensor(x,device='cuda',dtype=torch.float64);v=torch.as_tensor(v,device='cuda',dtype=torch.float64);v0=torch.as_tensor(v0,device='cuda',dtype=torch.float64)
    phase=2*torch.pi*(x@x.new_tensor(modes).T);basis=torch.cat([torch.ones_like(phase[...,:1]),math.sqrt(2)*torch.cos(phase),-math.sqrt(2)*torch.sin(phase)],-1)
    speed=v0.square().sum(-1).mean().clamp_min(1e-6).sqrt();u=v/speed
    return dict(density=basis.mean(1).cpu().numpy(),momentum=(torch.einsum('bnk,bnc->bkc',basis,u)/len(x[0])).cpu().numpy(),
                energy=(basis*(.5*u.square().sum(-1,keepdim=True))).mean(1).cpu().numpy())

def summarize(paths,modes):
    subsets=dict(all=list(range(62)),trained=[i for i,k in enumerate(modes) if tuple(k) in set(map(tuple,MODES))],untrained=[i for i,k in enumerate(modes) if tuple(k) not in set(map(tuple,MODES))],signature111=[i for i,k in enumerate(modes) if tuple(k)==(1,1,1)])
    assert len(modes)==62 and len(subsets['trained'])==9 and len(subsets['untrained'])==53
    rows=[]
    oldrows=json.loads((ROOT/'test/rows.json').read_text())
    lookup={(r['N'],r['family'],r['ic'],r['rate'],r['time'],r['track']):r for r in oldrows if r['role']=='test'}
    for path in paths:
        with np.load(path) as z:
            meta=json.loads(str(z['meta']))
            for subset,indices in subsets.items():
                cols=[0]+[1+i for i in indices]+[63+i for i in indices]
                for metric in ['density','momentum','energy']:
                    a=z['model_'+metric][:,cols];b=z['reference_'+metric][:,cols]
                    a=a.reshape(len(a),-1);b=b.reshape(len(b),-1)
                    va=a.var(0,ddof=1).sum();vb=b.var(0,ddof=1).sum();bias=np.sum((a.mean(0)-b.mean(0))**2)-va/len(a)-vb/len(b)
                    record=dict(**meta,subset=subset,metric=metric,error=float(bias),allowance=float(vb/16),ratio=float(bias/(vb/16)),variance_ratio=float(va/vb))
                    if subset=='trained':
                        old=lookup[(meta['N'],meta['family'],meta['ic'],meta['rate'],meta['time'],meta['track'])]
                        np.testing.assert_allclose(record['ratio'],old['scores'][metric]['ratio'],atol=2e-6,rtol=2e-6)
                    rows.append(record)
    groups={}
    for r in rows:
        key=(r['N'],r['family'],r['rate'],r['time'],r['track'],r['subset'],r['metric']);groups.setdefault(key,[]).append(r)
    cells=[]
    for key,rr in sorted(groups.items()):
        n,fam,rate,t,track,subset,metric=key;error=float(np.mean([r['error'] for r in rr]));allow=float(np.mean([r['allowance'] for r in rr]))
        cells.append(dict(N=n,family=fam,rate=rate,time=t,track=track,subset=subset,metric=metric,inputs=len(rr),error=error,allowance=allow,ratio=error/allow,variance_ratio=float(np.mean([r['variance_ratio'] for r in rr]))))
    dump(ROOT/'analysis/expanded-fields.json',dict(plan_sha256=sha(ROOT/'protocol_consolidated.json'),modes=modes.tolist(),subsets=subsets,rows=rows,cells=cells))
    return cells

def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');folder=ROOT/'test/expanded-fields';folder.mkdir(parents=True,exist_ok=True);modes=wavevectors()
    assert len(modes)==62;start=time.perf_counter();files=[]
    for track in ['GC','free']+[f'{arm}_seed{sd}' for arm in ['A','B','C'] for sd in range(3)]:
        model=None
        if track not in ['GC','free']:
            model=Transition(192,track[0]).cuda().eval();model.load_state_dict(torch.load(ROOT/'runs'/track/'step_060000.pt',map_location='cuda',weights_only=False)['model'])
        for n in [128,256,1024]:
            for fam in ['fourier3d','checker3d','slabsT']:
                for ic in range(3):
                    source=ROOT/'data/test'/f'N{n}_{fam}_ic{ic}_rate20.npz'
                    with np.load(source) as z:
                        x0=z['x0'];v0=z['v0']
                        for j in [0,2]:
                            t=float(z['times'][j]);path=folder/f'{track}_{source.stem}_j{j}.npz';files.append(path)
                            if path.exists():continue
                            if track=='GC':x,v=z['gcx'][:,j],z['gcv'][:,j]
                            elif track=='free':x=np.repeat(((x0+t*v0)%1)[None],64,0);v=np.repeat(v0[None],64,0)
                            else:
                                with torch.inference_mode():x,v=generated(model,x0,v0,t,20.,endpoint_seed(track,n,fam,ic,20.,t))
                            if not (np.isfinite(x).all() and np.isfinite(v).all()):raise RuntimeError('Expanded-audit nonfinite draw; report explicit failure rather than dropping this workload')
                            a=coefficients(x,v,v0,modes);b=coefficients(z['rx'][:,j],z['rv'][:,j],v0,modes)
                            arrays={f'model_{k}':v for k,v in a.items()};arrays.update({f'reference_{k}':v for k,v in b.items()})
                            arrays['meta']=json.dumps(dict(N=n,family=fam,ic=ic,rate=20.,time=t,track=track))
                            np.savez_compressed(path,**arrays)
        del model;torch.cuda.empty_cache();print('Expanded fields',track,round(time.perf_counter()-start,1),'s',flush=True)
    cells=summarize(files,modes);print('Expanded audit',len(files),'arrays,',len(cells),'aggregated metric/subset cells',flush=True)
if __name__=='__main__':main()
