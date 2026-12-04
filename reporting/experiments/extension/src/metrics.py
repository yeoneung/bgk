"""Numerically compatible with the MATCOM finite-query metrics; CUDA float64."""
from common import *
import torch
DIRECTIONS=torch.as_tensor(np.load(ROOT/'data/feature-directions.npy'),device='cuda',dtype=torch.float64)
def tensor(a):return torch.as_tensor(a,device='cuda',dtype=torch.float64)
def feature(x,v,v0):
    m=v0.mean(0);s=(v0-m).square().mean().clamp_min(1e-6).sqrt()
    a=torch.cat([torch.sin(2*torch.pi*x),torch.cos(2*torch.pi*x),(v-m)/s],-1)
    return torch.sort(a@DIRECTIONS,dim=1).values.flatten(1)/math.sqrt(v.shape[1]*128)
def field(x,v,v0):
    speed=v0.square().sum(-1).mean().clamp_min(1e-6).sqrt();phase=2*torch.pi*(x@x.new_tensor(MODES).T)
    basis=torch.cat([torch.ones_like(phase[...,:1]),math.sqrt(2)*torch.cos(phase),-math.sqrt(2)*torch.sin(phase)],-1);u=v/speed
    return dict(density=basis.mean(1)/math.sqrt(19),momentum=torch.einsum('bnk,bnc->bkc',basis,u).flatten(1)/(x.shape[1]*math.sqrt(57)),
                energy=(basis*(.5*u.square().sum(-1,keepdim=True))).mean(1)/math.sqrt(19))
def scores(x,v,rx,rv,v0,keep=False):
    x,v,rx,rv,v0=[tensor(a) for a in [x,v,rx,rv,v0]]
    af,bf=field(x,v,v0),field(rx,rv,v0);result={};arrays={}
    for metric in af:
        a,b=af[metric],bf[metric];va=a.var(0,unbiased=True).sum();vb=b.var(0,unbiased=True).sum()
        bias=(a.mean(0)-b.mean(0)).square().sum()-va/len(a)-vb/len(b)
        result[metric]=dict(error=float(bias),allowance=float(vb/16),ratio=float(bias/(vb/16)),variance_ratio=float(va/vb),model_variance=float(va),reference_variance=float(vb))
        arrays['model_'+metric]=a.cpu().numpy();arrays['reference_'+metric]=b.cpu().numpy()
    a,b=feature(x,v,v0),feature(rx,rv,v0)
    aa=torch.cdist(a,a).fill_diagonal_(0);bb=torch.cdist(b,b).fill_diagonal_(0);ab=torch.cdist(a,b)
    sa=aa.sum()/(len(a)*(len(a)-1));sb=bb.sum()/(len(b)*(len(b)-1));error=2*ab.mean()-sa-sb
    result['law']=dict(error=float(error),allowance=float(.1*sb),ratio=float(error/(.1*sb)))
    for name,array in zip(['law_model','law_reference','law_cross'],[aa,bb,ab]):arrays[name]=array.cpu().numpy()
    for name,vv in [('model',v),('reference',rv)]:
        centered=vv-vv.mean(0,keepdim=True);means=centered.mean(1)
        mv=means.var(0,unbiased=True).sum();dv=centered.var(0,unbiased=True).sum(-1).mean();n=vv.shape[1]
        result[name+'_moments']=dict(mean_variance_trace=float(mv),average_cross_covariance_trace=float((n*mv-dv)/(n-1)))
    return (result,arrays) if keep else result
