"""Variable-N flow with jointly stochastic global moments and spatial modes."""
from common import *
import torch
from torch import nn
def mlp(a,b,w):return nn.Sequential(nn.Linear(a,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,b))
def stats(v):
    m=v.mean(1,keepdim=True);s=(v-m).square().mean((1,2),keepdim=True).clamp_min(1e-6).sqrt();return m,s
def periodic(x):return torch.cat([torch.sin(2*torch.pi*x),torch.cos(2*torch.pi*x)],-1)
def coeff(x):
    a=2*torch.pi*(x@x.new_tensor(MODES).T)
    return torch.cat([torch.cos(a).mean(1),torch.sin(a).mean(1)],-1)
def geometry(x,v):
    m,s=stats(v);u=(v-m)/s
    d=torch.remainder(x[:,:,None]-x[:,None]+.5,1)-.5
    kernel=torch.exp(-d.square().sum(-1)/(2*.06**2));den=kernel.sum(-1,keepdim=True)
    weights=kernel/den;local=weights@u
    centered=u[:,None,:,:]-local[:,:,None,:]
    temp=(weights[:,:,:,None]*centered.square()).sum((2,3)).unsqueeze(-1)/3
    # Raw local effective count, fixed-epsilon density, and normalized spatial moments.
    local_features=torch.cat([local,temp.clamp_min(1e-6).log(),den.log()],-1)
    c=coeff(x)
    return local_features,c

def project(x,target,steps=4):
    """Fixed differentiable regularized Gauss--Newton moment projection on the torus."""
    modes=x.new_tensor(MODES);n=x.shape[1]
    eye=torch.eye(18,device=x.device,dtype=x.dtype)[None]
    for _ in range(steps):
        a=2*torch.pi*(x@modes.T);co=torch.cos(a);si=torch.sin(a)
        current=torch.cat([co.mean(1),si.mean(1)],-1)
        jac=torch.cat([-si[:,:,:,None]*modes[None,None],co[:,:,:,None]*modes[None,None]],2)*(2*torch.pi/n)
        jac=jac.permute(0,2,1,3).flatten(2)
        gram=jac@jac.transpose(1,2)
        ridge=(1e-3/n)*eye
        dual=torch.linalg.solve(gram+ridge,(target-current).unsqueeze(-1))
        displacement=(jac.transpose(1,2)@dual).reshape_as(x)
        # Smooth cap keeps failed/extrapolative targets from causing large particle jumps.
        displacement=.1*torch.tanh(displacement/.1)
        x=torch.remainder(x+displacement,1.)
    return x

class Transition(nn.Module):
    def __init__(self,width=192,spatial=True):
        super().__init__();self.width=width;self.spatial=spatial;self.qdim=22 if spatial else 4
        # periodic positions12 + velocity3 + physical/time/N8 + mean/logscale4 + local5 + density18
        self.encoder=mlp(50,width,width);cd=2*width+3+8+4+5+18
        self.particle_field=mlp(cd+9+self.qdim+3,9,width)
        self.moment_field=mlp(cd+9+self.qdim+3,self.qdim,width)
    def condition(self,x0,v0,t,rate,geo=None):
        m,s=stats(v0);n=x0.shape[1];collision=t*rate;scaled=collision/4
        context=torch.stack([scaled,torch.sin(torch.pi*scaled),torch.cos(torch.pi*scaled),torch.sin(2*torch.pi*scaled),
            torch.cos(2*torch.pi*scaled),torch.log(rate)/np.log(20),t/4,torch.full_like(t,math.log(n/256))],-1)
        c=context[:,None].expand(-1,n,-1);st=torch.cat([m,s.log()],-1).expand(-1,n,-1);u=(v0-m)/s
        local,density=geometry(x0,v0) if geo is None else geo
        den=density[:,None].expand(-1,n,-1);pos=torch.cat([periodic(x0),periodic(2*x0)],-1)
        h=self.encoder(torch.cat([pos,u,c,st,local,den],-1))
        return torch.cat([h,h.mean(1,keepdim=True).expand_as(h),u,c,st,local,den],-1)
    def target(self,x0,v0,t,x,v):
        m0,s0=stats(v0);m,s=stats(v);n=x.shape[1]
        p=torch.cat([periodic((x-x0-t[:,None,None]*v0)%1),(v-m)/s],-1)
        q=torch.cat([((m-m0)/s0).squeeze(1),torch.log(s/s0).reshape(-1,1)],-1)*math.sqrt(n)
        if self.spatial:q=torch.cat([q,coeff(x)*math.sqrt(n)],-1)
        return p,q
    def vector_field(self,condition,p,q,u):
        tf=torch.stack([u,torch.sin(torch.pi*u),torch.cos(torch.pi*u)],-1)
        b=torch.cat([q,tf],-1)[:,None].expand(-1,p.shape[1],-1)
        return self.particle_field(torch.cat([condition,p,b],-1)),self.moment_field(torch.cat([condition.mean(1),p.mean(1),q,tf],-1))
    def integrate(self,condition,p,q,steps):
        h=1/steps
        for k in range(steps):
            u=p.new_full((len(p),),k*h);a,b=self.vector_field(condition,p,q,u)
            c,d=self.vector_field(condition,p+h*a,q+h*b,u+h)
            p=p+.5*h*(a+c);q=q+.5*h*(b+d)
        return p,q
    def decode(self,x0,v0,t,p,q):
        m0,s0=stats(v0);n=x0.shape[1];ballistic=(x0+t[:,None,None]*v0)%1
        shift=torch.atan2(p[:,:,:3],p[:,:,3:6])/(2*torch.pi)
        x=(ballistic+shift)%1
        if self.spatial:x=project(x,q[:,4:]/math.sqrt(n))
        shape=p[:,:,6:];sm,ss=stats(shape);shape=(shape-sm)/ss
        m=m0+s0*q[:,:3,None].transpose(1,2)/math.sqrt(n)
        s=s0*torch.exp(q[:,3,None,None]/math.sqrt(n))
        return x,m+s*shape
    def generate(self,x0,v0,t,rate,generator,steps=12):
        condition=self.condition(x0,v0,t,rate)
        p=torch.randn((*x0.shape[:2],9),generator=generator,device=x0.device)
        q=torch.randn((len(x0),self.qdim),generator=generator,device=x0.device)
        p,q=self.integrate(condition,p,q,steps)
        return self.decode(x0,v0,t,p,q)

def objective(model,x0,v0,t,rate,x,v,generator,groups=4,geo=None):
    condition=model.condition(x0,v0,t,rate,geo)
    tp,tq=model.target(x0,v0,t,x,v)
    p=torch.randn(tp.shape,generator=generator,device=x0.device);q=torch.randn(tq.shape,generator=generator,device=x0.device)
    u=torch.rand((len(x0),),generator=generator,device=x0.device)
    dp,dq=model.vector_field(condition,(1-u[:,None,None])*p+u[:,None,None]*tp,(1-u[:,None])*q+u[:,None]*tq,u)
    fm=(dp-(tp-p)).square().mean()+(dq-(tq-q)).square().mean()
    gp,gq=model.integrate(condition,p,q,4);gx,gv=model.decode(x0,v0,t,gp,gq)
    m0,s0=stats(v0)
    a=torch.cat([periodic(gx),(gv-m0)/s0],-1).reshape(groups,-1,9)
    b=torch.cat([periodic(x),(v-m0)/s0],-1).reshape(groups,-1,9)
    direction=torch.randn((9,32),generator=generator,device=x0.device);direction/=torch.linalg.vector_norm(direction,dim=0,keepdim=True)
    sw=(torch.sort(a@direction,dim=1).values-torch.sort(b@direction,dim=1).values).square().mean()
    ca=coeff(gx).reshape(groups,-1,18);cb=coeff(x).reshape(groups,-1,18)
    spectral=2*((ca.mean(1)-cb.mean(1)).square()-ca.var(1,unbiased=True)/ca.shape[1]-cb.var(1,unbiased=True)/cb.shape[1]).mean()
    # Match the across-cloud mode distribution, equally in treatment/control.
    spatial_sw=x.shape[1]*(torch.sort(ca,dim=1).values-torch.sort(cb,dim=1).values).square().mean()
    loss=.2*fm+sw+5*spectral+.25*spatial_sw
    return loss,dict(flow=fm.detach(),particle_SW=sw.detach(),density_mean=spectral.detach(),density_distribution=spatial_sw.detach())

def checks():
    torch.manual_seed(20261117);torch.set_num_threads(2)
    results=[]
    for spatial in [False,True]:
        m=Transition(64,spatial).cuda()
        for n in [64,128,256,512,1024]:
            x0=torch.rand((2,n,3),device='cuda');v0=torch.randn_like(x0);t=x0.new_tensor([.2,.1]);r=t.new_tensor([5.,20.])
            x=torch.rand_like(x0);v=torch.randn_like(x0);p,q=m.target(x0,v0,t,x,v)
            xx,vv=m.decode(x0,v0,t,p,q)
            # Circular positions, not a Euclidean boundary assertion.
            assert torch.remainder(xx-x+.5,1).sub(.5).abs().max()<3e-5
            torch.testing.assert_close(vv,v,atol=3e-6,rtol=1e-6)
            perm=torch.randperm(n,device='cuda');c=m.condition(x0,v0,t,r)
            torch.testing.assert_close(m.condition(x0[:,perm],v0[:,perm],t,r),c[:,perm],atol=4e-5,rtol=4e-5)
            pp=p[:,perm];px,pv=m.decode(x0[:,perm],v0[:,perm],t,pp,q)
            assert torch.remainder(px-xx[:,perm]+.5,1).sub(.5).abs().max()<4e-5
            with torch.no_grad():gx,gv=m.generate(x0,v0,t,r,torch.Generator(device='cuda').manual_seed(42),steps=2)
            assert torch.isfinite(gx).all() and torch.isfinite(gv).all()
            results.append(dict(spatial=spatial,N=n,target_roundtrip=True,permutation_equivariance=True,finite_generation=True))
    return results
if __name__=='__main__':dump(ROOT/'model-checks.json',checks());print('Model checks passed')
