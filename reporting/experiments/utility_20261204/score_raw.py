"""Recompute law/field diagnostics from raw confirmation arrays on CUDA."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
PAPER=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PAPER/'scripts'))
from utility_math import seed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();sys.path.insert(0,str(a.campaign.resolve()))
    protocol=json.loads((PAPER/'data/utility/original-search-protocol.json').read_text())
    for name,h in protocol['source_hashes'].items():
        with (a.campaign/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==h,name
    import torch
    from metrics import scores
    torch.set_num_threads(2);cases=json.loads((a.raw/'validation/cases.json').read_text());out=[];n=512;B=500
    for c in cases:
        with np.load(a.raw/c['input_file'].replace('\\','/')) as z:v0=z['v0']
        with np.load(a.raw/'validation/reference'/(c['id']+'.npz')) as z:rx,rv,gx,gv=[z[k] for k in ['rx','rv','gcx','gcv']]
        rb=np.random.default_rng(seed('value-full-reference',c['id'])).multinomial(n,np.full(n,1/n),B).astype(float)
        for model in [f'{arm}_seed{s}' for arm in ['A','B'] for s in [0,1,2]]+['GC']:
            if model=='GC':x,v=gx,gv;finite=True
            else:
                with np.load(a.raw/'validation/models'/model/(c['id']+'.npz')) as z:x,v,finite=z['x'],z['v'],bool(z['finite'])
            q=dict(case=c['id'],regime=c['regime'],model=model,finite=finite)
            if not finite:q['joint_pass']=False;out.append(q);continue
            result,arrays=scores(x,v,rx,rv,v0,keep=True);ma=np.random.default_rng(seed('value-full-model',c['id'],model.split('seed')[-1])).multinomial(n,np.full(n,1/n),B).astype(float)
            aa,bb,ab=[arrays[k] for k in ['law_model','law_reference','law_cross']];sb=np.einsum('bi,bi->b',rb@bb,rb)/(n*(n-1))
            err=2*np.einsum('bi,bi->b',ma@ab,rb)/(n*n)-np.einsum('bi,bi->b',ma@aa,ma)/(n*(n-1))-sb
            q['law_point_ratio']=result['law']['ratio'];q['law_upper95']=float(np.quantile(err/(.1*sb),.95))
            for m in ['density','energy']:
                u,v=arrays['model_'+m],arrays['reference_'+m];mu,mv=ma@u/n,rb@v/n;vu=(ma@(u*u)-n*mu*mu).sum(1)/(n-1);vv=(rb@(v*v)-n*mv*mv).sum(1)/(n-1)
                q[m+'_MSE_upper95']=float(np.quantile((((mu-mv)**2).sum(1)-vu/n-vv/n+vu/64)/(vv/16),.95))
            q['joint_pass']=all(q[k]<1 for k in ['law_upper95','density_MSE_upper95','energy_MSE_upper95']);out.append(q);del arrays;torch.cuda.empty_cache()
        print('Scored',c['id'],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
