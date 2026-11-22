"""Verify the fixed physical readout from independently saved Fourier coefficients."""
from common import *
def main():
    raw=json.loads((ROOT/'test/rows.json').read_text());maxmean=0.;maxscale=0.;count=0
    cache={}
    for r in raw:
        if r['role']!='test' or not r['track'].startswith('C_') or not r['finite']:continue
        key=(r['N'],r['family'],r['ic'],r['rate'])
        if key not in cache:
            with np.load(ROOT/'data/test'/f"N{r['N']}_{r['family']}_ic{r['ic']}_rate{r['rate']:g}.npz") as z:v0=z['v0'].astype(float)
            m0=v0.mean(0);s0=np.sqrt(np.mean((v0-m0)**2));speed=np.sqrt(np.mean(np.sum(v0*v0,-1)));cache[key]=(m0,s0,speed)
        m0,s0,speed=cache[key]
        with np.load(ROOT/'test/kernels'/(r['kernel_key']+'.npz')) as z:
            m=z['model_momentum'][:,:3]*(speed*np.sqrt(57));e=z['model_energy'][:,0]*(speed*speed*np.sqrt(19))
            s=np.sqrt(np.maximum(0,(2*e-np.sum(m*m,-1))/3));maxmean=max(maxmean,float(np.max(np.abs(m-m0))));maxscale=max(maxscale,float(np.max(np.abs(s-s0))));count+=len(m)
    assert maxmean<1e-4 and maxscale<1e-4,(maxmean,maxscale)
    dump(ROOT/'analysis/physical-moment-check.json',dict(endpoint_C_draws=count,max_mean_component_error=maxmean,max_component_scale_error=maxscale,passed=True));print('Physical moment readout verified',count,flush=True)
if __name__=='__main__':main()
