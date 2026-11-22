"""Compiled event-driven BGK reference, with an externally fixed random tape.

Same wrapped-Gaussian local moments and jump process as the frozen implementation.
No time discretization, nearest-image approximation, or GPU/CPU cost conflation.
"""
from common import *
from numba import njit

@njit(cache=True)
def path_from_tape(x0,v0,times,rate,eps,wait,indices,jump,normal):
    x=x0.astype(np.float64).copy();v=v0.astype(np.float64).copy();n=len(x)
    xx=np.empty((len(times),n,3));vv=np.empty_like(xx)
    t=0.;j=0;events=0;weights=np.empty(n)
    for e in range(len(wait)):
        nt=t+wait[e]/(n*rate)
        while j<len(times) and times[j]<=nt:
            xx[j]=(x+v*(times[j]-t))%1.;vv[j]=v;j+=1
        if j==len(times):return xx,vv,events
        x=(x+v*(nt-t))%1.;t=nt;i=indices[e]
        y=(x[i]+eps*jump[e])%1.
        total=0.
        for k in range(n):
            w=1.
            for d in range(3):
                delta=(x[k,d]-y[d]+.5)%1.-.5;val=0.
                for image in range(-1,2):val+=np.exp(-.5*((delta+image)/eps)**2)
                w*=val
            weights[k]=w;total+=w
        u=np.zeros(3)
        for k in range(n):u+=weights[k]/total*v[k]
        temperature=0.
        for k in range(n):
            for d in range(3):temperature+=weights[k]/total*(v[k,d]-u[d])**2/3
        x[i]=y;v[i]=u+np.sqrt(max(0.,temperature))*normal[e];events+=1
    raise RuntimeError('Random tape exhausted; no partial trajectory is accepted')

def tape(n,rate,end,sd):
    rng=np.random.default_rng(sd);expected=n*rate*end
    length=int(expected+15*np.sqrt(expected+1)+1024)
    return (rng.exponential(size=length),rng.integers(n,size=length),rng.normal(size=(length,3)),rng.normal(size=(length,3)))

def reference(x,v,sd,times,rate):
    return path_from_tape(x,v,np.array(times,dtype=float),rate,.06,*tape(len(x),rate,times[-1],sd))

def gc(x0,v0,sd,times,rate):
    rng=np.random.default_rng(sd);x=x0.astype(float).copy();v=v0.astype(float).copy()
    m=v.mean(0);s=np.sqrt(np.mean((v-m)**2));last=np.zeros(len(x));nxt=rng.exponential(1/rate,len(x));xx=[];vv=[]
    for t in times:
        while np.any(nxt<=t):
            ids=np.flatnonzero(nxt<=t)
            x[ids]=(x[ids]+v[ids]*(nxt[ids]-last[ids])[:,None]+rng.normal(0,.06,(len(ids),3)))%1
            v[ids]=m+s*rng.normal(size=(len(ids),3));last[ids]=nxt[ids];nxt[ids]+=rng.exponential(1/rate,len(ids))
        xx.append((x+v*(t-last)[:,None])%1);vv.append(v.copy())
    return np.stack(xx),np.stack(vv)

def check():
    import sys
    sys.path.insert(0,str(ROOT/'vendor'))
    from boltzmann_approx.data import bgk_simulator as sim
    x,v=initial('fourier3d','reference-check',0,64);times=np.array([.03,.1,.2]);rate=5.
    draws=tape(64,rate,.2,seed('reference-check'));a,b,events=path_from_tape(x,v,times,rate,.06,*draws)
    xx=x.astype(float);vv=v.astype(float);outx=[];outv=[];t=0.;j=0;count=0
    for e,wait in enumerate(draws[0]):
        nt=t+wait/(len(x)*rate)
        while j<len(times) and times[j]<=nt:
            outx.append((xx+vv*(times[j]-t))%1);outv.append(vv.copy());j+=1
        if j==len(times):break
        xx=(xx+vv*(nt-t))%1;t=nt;i=int(draws[1][e]);y=(xx[i]+.06*draws[2][e])%1
        u,T,_=sim.local_empirical_moments(y,xx,vv,.06,1.,0.,sim.KERNEL_WRAPPED_GAUSSIAN)
        xx[i]=y;vv[i]=u+np.sqrt(T)*draws[3][e];count+=1
    np.testing.assert_allclose(a,outx,atol=2e-12,rtol=0);np.testing.assert_allclose(b,outv,atol=2e-12,rtol=0);assert count==events
    return dict(externally_fixed_tape_matches_vendor=True,events=events,max_position_error=float(np.max(np.abs(a-outx))),max_velocity_error=float(np.max(np.abs(b-outv))))

if __name__=='__main__':dump(ROOT/'reference-check.json',check());print((ROOT/'reference-check.json').read_text())

