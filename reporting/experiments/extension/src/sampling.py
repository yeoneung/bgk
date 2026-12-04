"""Fixed-shape, memory-bounded generation; RNG streams shared between ablation arms."""
from common import *
import torch
from metrics import scores

@torch.inference_mode()
def generated(model,x0,v0,t,rate,sd,duplicate=True,draws=64,steps=12,chunk=32):
    gen=torch.Generator(device='cuda').manual_seed(sd)
    xx=torch.as_tensor(x0,device='cuda',dtype=torch.float32)
    vv=torch.as_tensor(v0,device='cuda',dtype=torch.float32)
    if duplicate:xx=xx[None].expand(draws,-1,-1);vv=vv[None].expand(draws,-1,-1)
    draws=len(xx);tt=xx.new_full((draws,),t);rr=tt.new_full((draws,),rate)
    # All latent arrays are drawn before chunking, giving reproducible coupling.
    p=torch.randn((draws,xx.shape[1],9),generator=gen,device='cuda')
    q=torch.randn((draws,4),generator=gen,device='cuda');ox=[];ov=[]
    if duplicate:c=model.condition(xx[:1],vv[:1],tt[:1],rr[:1])
    for i in range(0,draws,chunk):
        j=min(i+chunk,draws)
        cc=c.expand(j-i,-1,-1) if duplicate else model.condition(xx[i:j],vv[i:j],tt[i:j],rr[i:j])
        a,b=model.integrate(cc,p[i:j],q[i:j],steps);x,v=model.decode(xx[i:j],vv[i:j],tt[i:j],a,b)
        ox.append(x.cpu().numpy());ov.append(v.cpu().numpy())
    return np.concatenate(ox),np.concatenate(ov)

def validation(model,fit_seed):
    rows=[];model.eval()
    for path in sorted((ROOT/'data/validation').glob('*.npz')):
        with np.load(path) as z:
            n=int(z['N']);rate=float(z['rate']);fam=str(z['family']);t=float(z['times'][-1])
            x,v=generated(model,z['x0'],z['v0'],t,rate,seed('validation',fit_seed,n,fam,rate),draws=32)
            s=scores(x,v,z['rx'][:,-1],z['rv'][:,-1],z['v0'])
            rows.append(dict(N=n,rate=rate,family=fam,law=s['law']['ratio'],density=s['density']['ratio'],energy=s['energy']['ratio']))
    model.train()
    return dict(cells=rows,law_mean=float(np.mean([r['law'] for r in rows])),density_mean=float(np.mean([r['density'] for r in rows])))
