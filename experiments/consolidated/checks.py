"""Coordinate roundtrips, physical-moment intervention and paired initialization."""
from common import *
from model import Transition,stats
import torch
from reference import check

def main():
    torch.set_num_threads(2);rows=[];states=[]
    for arm in ['A','B','C']:
        torch.manual_seed(seed('init',0));model=Transition(192,arm).cuda()
        states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        for n in [64,128,256,512,1024]:
            x0=torch.rand((2,n,3),device='cuda');v0=torch.randn_like(x0);t=x0.new_tensor([.2,.1]);r=t.new_tensor([5,20])
            x=torch.rand_like(x0);v=torch.randn_like(x0);p,q=model.target(x0,v0,t,x,v);xx,vv=model.decode(x0,v0,t,p,q)
            assert ((xx-x+.5)%1-.5).abs().max()<3e-5
            if arm!='C':torch.testing.assert_close(vv,v,atol=3e-6,rtol=1e-6)
            else:
                a,b=stats(vv);c,d=stats(v0);torch.testing.assert_close(a,c,atol=2e-6,rtol=1e-6);torch.testing.assert_close(b,d,atol=2e-6,rtol=1e-6)
            perm=torch.randperm(n,device='cuda');c=model.condition(x0,v0,t,r)
            torch.testing.assert_close(model.condition(x0[:,perm],v0[:,perm],t,r),c[:,perm],atol=4e-5,rtol=4e-5)
            rows.append(dict(arm=arm,N=n,target_decode=True,permutation_equivariance=True,parameters=sum(p.numel() for p in model.parameters())))
    for other in states[1:]:
        for k in states[0]:torch.testing.assert_close(states[0][k],other[k],rtol=0,atol=0)
    dump(ROOT/'reference-check.json',check());dump(ROOT/'model-checks.json',dict(rows=rows,identical_initial_states=True))
    print('Scientific checks passed',flush=True)
if __name__=='__main__':main()
