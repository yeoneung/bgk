"""Parameter-matched transport and physical-moment readout comparisons."""
from common import *
import torch
from legacy_model import Transition as Base, objective, geometry, periodic, coeff, stats


class Transition(Base):
    def __init__(self,width=192,arm='A'):
        assert arm in ['A','B','C']
        super().__init__(width,False);self.arm=arm

    def target(self,x0,v0,t,x,v):
        p,q=super().target(x0,v0,t,x,v)
        if self.arm=='B':p=torch.cat([periodic(x),p[:,:,6:]],dim=-1)
        return p,q

    def decode(self,x0,v0,t,p,q):
        if self.arm=='A':return super().decode(x0,v0,t,p,q)
        if self.arm=='B':
            _,v=super().decode(x0,v0,t,p,q)
            x=(torch.atan2(p[:,:,:3],p[:,:,3:6])/(2*torch.pi))%1
            return x,v
        # C keeps the identical four-dimensional latent flow and auxiliary targets,
        # but fixes the physical output moments. It is NOT a no-shared-state model.
        m0,s0=stats(v0);ballistic=(x0+t[:,None,None]*v0)%1
        shift=torch.atan2(p[:,:,:3],p[:,:,3:6])/(2*torch.pi)
        shape=p[:,:,6:];m,s=stats(shape);shape=(shape-m)/s
        return (ballistic+shift)%1,m0+s0*shape
