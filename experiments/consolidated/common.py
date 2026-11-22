"""Shared definitions for the final consolidated finite-particle operator study."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import hashlib,json,math,time
import numpy as np

ROOT=Path(__file__).resolve().parent
MODES=np.array([(1,0,0),(0,1,0),(0,0,1),(2,0,0),(0,2,0),(0,0,2),
                (1,1,0),(1,0,1),(0,1,1)],dtype=float)
SCIENTIFIC_SOURCES=['common.py','legacy_model.py','model.py','reference.py','metrics.py',
                    'sampling.py','prepare.py','train.py','freeze.py','checks.py','resource_probe.py']


def seed(*parts):return int.from_bytes(hashlib.sha256((':'.join(map(str,('consolidated-20261119',)+parts))).encode()).digest()[:8],'little')%(2**63)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def replace_file(source,target):
    for k in range(60):
        try:Path(source).replace(target);return
        except PermissionError:
            if k==59:raise
            time.sleep(.25)


def dump(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8');replace_file(tmp,path)


def protocol():return json.loads((ROOT/'protocol_consolidated.json').read_text(encoding='utf-8'))


def scientific_sources():return {name:sha(ROOT/name) for name in SCIENTIFIC_SOURCES}


def check_source_freeze():
    f=json.loads((ROOT/'protocol-freeze.json').read_text());assert sha(ROOT/'protocol_consolidated.json')==f['protocol_sha256']
    for name,h in f['scientific_sources'].items():assert sha(ROOT/name)==h,name
    return f


def field_parameters(family,role,ic):
    rng=np.random.default_rng(seed('field',family,role,ic))
    phase=rng.uniform(0,2*np.pi,12);coef=rng.normal(size=(2,12));modes=rng.integers(-2,3,(12,3));modes[np.all(modes==0,axis=1),0]=1
    centers=rng.uniform(0,1,(4,3));sign=rng.choice([-1.,1.],4);amplitude=rng.uniform(.35,1.5,2);axis=int(rng.integers(3))
    a=float(rng.uniform(.75,.95)) if role=='train' else .9
    return dict(phase=phase,coef=coef,modes=modes,centers=centers,sign=sign,amplitude=amplitude,axis=axis,a=a)


def fields(family,x,p):
    phase=p['phase'];analytic=family.endswith('T')
    if analytic:
        shifted=(x+phase[:3]/(2*np.pi))%1
        if family=='sinusoidalT':g=np.cos(2*np.pi*shifted[:,0])
        elif family=='checkerT':g=np.prod(np.where(shifted[:,:2]<.5,1.,-1.),axis=1)
        elif family=='slabsT':g=np.where(shifted[:,0]<.5,1.,-1.)
        else:raise ValueError(family)
        return np.zeros(len(x)),1+p['a']*g
    if family=='fourier3d':z=np.cos(2*np.pi*x@p['modes'].T+phase)@p['coef'].T/np.sqrt(12)
    elif family=='bumps':
        d=(x[:,None]-p['centers']+.5)%1-.5;b=np.exp(-np.sum(d*d,axis=-1)/(2*.14**2))
        z=np.column_stack((3*b@p['sign'],3*b@p['sign'][::-1]))
    elif family=='anisotropic':
        j=p['axis'];z=np.column_stack((np.sin(2*np.pi*x[:,j]+phase[0])+.5*np.cos(4*np.pi*x[:,j]+phase[1]),np.cos(2*np.pi*x[:,j]+phase[2])+.5*np.sin(6*np.pi*x[:,j]+phase[3])))
    elif family=='checker3d':
        g=np.prod(np.where(((x+phase[:3]/(2*np.pi))%1)<.5,-1.,1.),axis=1);z=np.column_stack((g,g))
    elif family=='shell':
        d=(x-p['centers'][0]+.5)%1-.5;r=np.linalg.norm(d,axis=1)
        z=np.column_stack((np.where((r>.18)&(r<.35),1.,-1.),np.where(r<.3,1.,-1.)))
    else:raise ValueError(family)
    return p['amplitude'][0]*np.tanh(z[:,0]),np.exp(p['amplitude'][1]*np.tanh(z[:,1]))


def initial(family,role,ic,n):
    p=field_parameters(family,role,ic);rng=np.random.default_rng(seed('particles',family,role,ic,n))
    if family.endswith('T'):x=rng.uniform(0,1,(n,3))
    else:
        chunks=[];left=n
        while left:
            c=rng.uniform(0,1,(max(4*left,128),3));lr,_=fields(family,c,p)
            selected=c[rng.random(len(c))<np.exp(lr-p['amplitude'][0])][:left];chunks.append(selected);left-=len(selected)
        x=np.concatenate(chunks)
    _,temperature=fields(family,x,p)
    mean=np.zeros_like(x) if family.endswith('T') else .2*np.sin(2*np.pi*x+p['phase'][4:7])
    v=mean+rng.normal(size=(n,3))*np.sqrt(temperature[:,None])
    return x.astype(np.float32),v.astype(np.float32)
