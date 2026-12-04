"""Sample new particle clouds with original or corrected anchored transitions.

python sample.py --input cloud.npz --model models/A_seed0.pt --rate 20 --times 1,2,5,10 --compose --anchored --output forecast.npz
Input keys: x,v (or x0,v0), each N by 3. No field-class label is used.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from run import draw,sha
from model import Transition
from legacy_model import stats

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--model',type=Path,required=True);ap.add_argument('--rate',type=float,required=True);ap.add_argument('--times',required=True);ap.add_argument('--draws',type=int,default=64);ap.add_argument('--seed',type=int,default=0);ap.add_argument('--compose',action='store_true');ap.add_argument('--anchored',action='store_true');ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    assert args.rate>0 and args.draws>0
    if args.anchored:assert args.compose,'Anchoring is defined with a retained rollout context.'
    times=np.array([float(t) for t in args.times.split(',')]);assert len(times)>0 and (np.diff(np.r_[0.,times])>0).all()
    with np.load(args.input) as z:x=z['x'] if 'x' in z else z['x0'];v=z['v'] if 'v' in z else z['v0']
    assert x.shape==v.shape and x.ndim==2 and x.shape[1]==3 and len(x)>1
    assert np.isfinite(x).all() and np.isfinite(v).all()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    model=Transition(192,'A').cuda().eval();model.load_state_dict(torch.load(args.model,map_location='cuda',weights_only=False)['model'])
    x0=np.repeat((x%1)[None],args.draws,0);v0=np.repeat(v[None],args.draws,0)
    anchor=stats(torch.as_tensor(v[None],device='cuda',dtype=torch.float32)) if args.anchored else None
    cx,cv=x0,v0;current=0.;calls=0;xs=[];vs=[]
    for t in times:
        if args.compose:
            while current<t-1e-8:
                h=min(1.,4/args.rate,t-current)
                cx,cv,_=draw(model,cx,cv,h,args.rate,args.seed+calls,anchor);current+=h;calls+=1
                if not(np.isfinite(cx).all() and np.isfinite(cv).all()):raise RuntimeError(f'Nonfinite output at physical time {current}; no successful forecast is saved.')
        else:cx,cv,_=draw(model,x0,v0,float(t),args.rate,args.seed+calls);calls+=1
        xs.append(cx.copy());vs.append(cv.copy())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    meta=dict(model_sha256=sha(args.model),input_sha256=sha(args.input),rate=args.rate,compose=args.compose,anchored=args.anchored,seed=args.seed,calls=calls)
    np.savez_compressed(args.output,x=np.stack(xs),v=np.stack(vs),times=times,initial_x=x,initial_v=v,metadata=json.dumps(meta))
    print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
