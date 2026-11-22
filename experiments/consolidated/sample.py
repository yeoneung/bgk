"""Apply one archived operator to a user-supplied cloud, with optional restart."""
from common import *
from model import Transition
from sampling import generated
import argparse,torch
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--arm',choices=['A','B','C'],default='A');ap.add_argument('--fit-seed',type=int,choices=[0,1,2],default=0)
    ap.add_argument('--rate',type=float,required=True);ap.add_argument('--times',type=float,nargs='+',required=True);ap.add_argument('--draws',type=int,default=64);ap.add_argument('--noise-seed',type=int,default=42);ap.add_argument('--compose',action='store_true');a=ap.parse_args()
    assert a.rate>0 and a.draws>0 and all(t>0 for t in a.times) and a.times==sorted(set(a.times))
    with np.load(a.input) as z:x0=z['x0'] if 'x0' in z else z['x'];v0=z['v0'] if 'v0' in z else z['v']
    assert x0.ndim==2 and x0.shape==v0.shape and x0.shape[1]==3 and np.isfinite(x0).all() and np.isfinite(v0).all()
    cp=ROOT/'runs'/f'{a.arm}_seed{a.fit_seed}/step_060000.pt';torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    m=Transition(192,a.arm).cuda().eval();m.load_state_dict(torch.load(cp,map_location='cuda',weights_only=False)['model'])
    current=0.;call=0;xx=np.repeat(x0[None],a.draws,0);vv=np.repeat(v0[None],a.draws,0);ox=[];ov=[];calls=[]
    for t in a.times:
        if a.compose:
            while current<t-1e-9:
                h=min(1,4/a.rate,t-current);xx,vv=generated(m,xx,vv,h,a.rate,seed('user',a.noise_seed,call),duplicate=False,draws=a.draws);current+=h;call+=1
            x,v=xx,vv
        else:x,v=generated(m,x0,v0,t,a.rate,seed('user',a.noise_seed,t),draws=a.draws);call+=1
        assert np.isfinite(x).all() and np.isfinite(v).all();ox.append(x);ov.append(v);calls.append(call)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,x=np.stack(ox),v=np.stack(ov),times=a.times,calls=calls,rate=a.rate,checkpoint_sha256=sha(cp),composed=a.compose)
    print('Saved',a.output,tuple(np.stack(ox).shape),flush=True)
if __name__=='__main__':main()
