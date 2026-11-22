"""Preselected warmed complete-query timings, including physical coefficient output."""
from common import *
from reference import reference,gc
from model import Transition
import torch

def physical_output(x,v):
    # Same physical scales/modes as scoring, no expensive law-diagnostic work.
    a=2*np.pi*np.einsum('bnc,kc->bnk',x.astype(float),MODES)
    basis=np.concatenate([np.ones_like(a[...,:1]),np.sqrt(2)*np.cos(a),-np.sqrt(2)*np.sin(a)],-1)
    return basis.mean((0,1)),(np.einsum('bnk,bnc->bkc',basis,v)/x.shape[1]).mean(0),(basis*(.5*np.sum(v.astype(float)**2,axis=-1,keepdims=True))).mean((0,1))

def model_query(m,x,v,t,rate,device,compose,sd,draws):
    xx=torch.as_tensor(np.repeat(x[None],draws,0),device=device,dtype=torch.float32);vv=torch.as_tensor(np.repeat(v[None],draws,0),device=device,dtype=torch.float32)
    gen=torch.Generator(device=device).manual_seed(sd);elapsed=0.;calls=0
    with torch.inference_mode():
        while elapsed<t-1e-9:
            dt=min(1,4/rate,t-elapsed) if compose else t;tt=xx.new_full((draws,),dt);rr=tt.new_full((draws,),rate)
            p=torch.randn((draws,len(x),9),generator=gen,device=device);q=torch.randn((draws,4),generator=gen,device=device)
            ox=[];ov=[]
            if calls==0:c=m.condition(xx[:1],vv[:1],tt[:1],rr[:1])
            for i in range(0,draws,32):
                j=min(i+32,draws);cc=c.expand(j-i,-1,-1) if calls==0 else m.condition(xx[i:j],vv[i:j],tt[i:j],rr[i:j])
                a,b=m.integrate(cc,p[i:j],q[i:j],12);a,b=m.decode(xx[i:j],vv[i:j],tt[i:j],a,b);ox.append(a);ov.append(b)
            xx=torch.cat(ox);vv=torch.cat(ov);elapsed+=dt;calls+=1
    x,v=xx.cpu().numpy(),vv.cpu().numpy()
    if device=='cuda':torch.cuda.synchronize()
    physical_output(x,v);return bool(np.isfinite(x).all() and np.isfinite(v).all()),calls

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');rows=[];cp=ROOT/'runs/A_seed0/step_060000.pt';state=torch.load(cp,map_location='cpu',weights_only=False)
    for role,n,rate in [('test',n,r) for n in [256,1024] for r in [1,20]]+[('long',256,r) for r in [1,20]]:
        with np.load(ROOT/'data'/role/f'N{n}_fourier3d_ic0_rate{rate}.npz') as z:x,v=z['x0'],z['v0'];t=float(z['times'][-1])
        reference(x,v,seed('warmref',role,n,rate),[min(t,.01)],rate)
        for kind,func in [('reference',reference),('GC',gc)]:
            for draws in [16,64]:
                start=time.perf_counter();xx=[];vv=[]
                for k in range(draws):
                    out=func(x,v,seed('cost',role,n,rate,kind,k),[t],rate);xx.append(out[0][-1]);vv.append(out[1][-1])
                physical_output(np.stack(xx),np.stack(vv));rows.append(dict(role=role,N=n,rate=rate,time=t,method=kind,device='CPU single core',seconds=[time.perf_counter()-start],draws=draws,repetitions=1))
        for device in ['cpu','cuda']:
            m=Transition(192,'A').to(device).eval();m.load_state_dict(state['model'])
            for draws in ([16,64] if device=='cpu' else [1,4,16,64]):
                model_query(m,x,v,t,rate,device,role=='long',seed('warmmodel'),draws);measurements=[];finite=[]
                for k in range(1 if device=='cpu' else 3):
                    start=time.perf_counter();ok,calls=model_query(m,x,v,t,rate,device,role=='long',seed('costmodel',k),draws);measurements.append(time.perf_counter()-start);finite.append(ok)
                rows.append(dict(role=role,N=n,rate=rate,time=t,method='A_seed0',device=device,seconds=measurements,draws=draws,repetitions=len(measurements),finite=all(finite),calls=calls))
            del m
        dump(ROOT/'analysis/matched-cost.json',dict(scope='Six preselected complete queries, device transfer and physical coefficients included; CPU single thread, GPU distinct hardware; warmed; no data/training amortization asserted.',checkpoint_sha256=sha(cp),rows=rows))
        print('Benchmarked',role,n,rate,flush=True)
if __name__=='__main__':main()
