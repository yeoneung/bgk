"""Regenerate confirmation arrays in a fresh directory with frozen campaign weights."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,json,sys,time
import numpy as np
PAPER=Path(__file__).resolve().parents[2];DATA=PAPER/'data/utility'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def root():return Path(os.environ['BGK_UTILITY_OUTPUT'])
def campaign():return Path(os.environ['BGK_CAMPAIGN'])
def write(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2)+'\n')

def reference_block(item):
    case,start=item;sys.path.insert(0,str(campaign()))
    from common import seed
    from reference import reference,gc
    p=root()/'validation/reference_blocks'/f"{case['id']}_{start:04}.npz";p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        with np.load(p) as z:assert all(z[k].shape==(64,case['N'],3) for k in ['rx','rv','gcx','gcv'])
        return str(p)
    with np.load(root()/case['input_file']) as z:x,v=z['x0'],z['v0']
    arrays={k:[] for k in ['rx','rv','gcx','gcv']}
    for k in range(start,start+64):
        ref=reference(x,v,seed('value-reference-20261204',case['id'],k),[case['time']],case['rate'])
        ctl=gc(x,v,seed('value-GC-20261204',case['id'],k),[case['time']],case['rate'])
        for key,val in zip(arrays,[ref[0][-1],ref[1][-1],ctl[0][-1],ctl[1][-1]]):arrays[key].append(val)
    np.savez_compressed(p,**{k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()});return str(p)

def inputs():
    from common import initial
    protocol=json.loads((DATA/'confirmation-protocol.json').read_text());cases=[]
    for r in protocol['regimes']:
        for family in protocol['families']:
            for ic in range(3):
                x,v=initial(family,protocol['field_role'],ic,r['N']);cid=f"{r['name']}_{family}_ic{ic}";name='validation/inputs/'+cid+'.npz';p=root()/name;p.parent.mkdir(parents=True,exist_ok=True)
                if not p.exists():np.savez_compressed(p,x0=x,v0=v)
                else:
                    with np.load(p) as z:assert np.array_equal(x,z['x0']) and np.array_equal(v,z['v0'])
                with np.load(DATA/'inputs'/(cid+'.npz')) as z:assert np.array_equal(x,z['x0']) and np.array_equal(v,z['v0'])
                cases.append(dict(id=cid,regime=r['name'],family=family,ic=ic,N=r['N'],rate=r['rate'],times=r['times'],time=r['times'][-1],calls=r['calls'],input_file=name,input_sha256=sha(p)))
    write(root()/'validation/cases.json',cases);return cases

def references(cases):
    with ProcessPoolExecutor(max_workers=8) as pool:
        tasks=[pool.submit(reference_block,(c,k)) for c in cases for k in range(0,512,64)]
        for j,f in enumerate(as_completed(tasks)):f.result();print('Reference block',j+1,'/',len(tasks),flush=True)
    for c in cases:
        banks={k:[] for k in ['rx','rv','gcx','gcv']}
        for k in range(0,512,64):
            with np.load(root()/'validation/reference_blocks'/f"{c['id']}_{k:04}.npz") as z:
                for name in banks:banks[name].append(z[name])
        out=root()/'validation/reference';out.mkdir(exist_ok=True);np.savez_compressed(out/(c['id']+'.npz'),**{k:np.concatenate(v) for k,v in banks.items()})

def draw(model,c,sd):
    from sampling import generated
    from common import seed
    with np.load(root()/c['input_file']) as z:x0,v0=z['x0'],z['v0']
    namespace=f'value-evaluation-20261204-seed{sd}'
    if c['calls']==1:return generated(model,x0,v0,c['time'],c['rate'],seed(namespace,c['id']),draws=512,steps=12)
    x=np.repeat(x0[None],512,0);v=np.repeat(v0[None],512,0);current=0.;call=0
    for end in c['times']:
        while current<end-1e-8:
            h=min(1.,4/c['rate'],end-current);x,v=generated(model,x,v,h,c['rate'],seed(namespace,c['id'],call),duplicate=False,draws=512,steps=12);current+=h;call+=1
    assert call==c['calls'];return x,v

def models(cases):
    import torch
    from model import Transition
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    for arm in ['A','B']:
        for sd in [0,1,2]:
            model=Transition(192,arm).cuda().eval();model.load_state_dict(torch.load(campaign()/'runs'/f'{arm}_seed{sd}/step_060000.pt',map_location='cuda',weights_only=False)['model'])
            out=root()/'validation/models'/f'{arm}_seed{sd}';out.mkdir(parents=True,exist_ok=True)
            for c in cases:
                if (out/(c['id']+'.npz')).exists():continue
                x,v=draw(model,c,sd);np.savez_compressed(out/(c['id']+'.npz'),x=x,v=v,finite=np.isfinite(x).all() and np.isfinite(v).all());print('Sampled',arm,sd,c['id'],flush=True)
            del model;torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['inputs','reference','models','all']);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    os.environ['BGK_CAMPAIGN']=str(a.campaign.resolve());os.environ['BGK_UTILITY_OUTPUT']=str(a.output.resolve());root().mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(campaign()));p=json.loads((DATA/'original-search-protocol.json').read_text())
    for n,h in p['source_hashes'].items():assert sha(campaign()/n)==h,n
    for n,x in p['checkpoints'].items():assert sha(campaign()/x['path'])==x['sha256'],n
    cases=inputs();write(root()/'generation-source.json',dict(script_sha256=sha(Path(__file__)),checkpoints=p['checkpoints'],protocol_sha256=sha(DATA/'confirmation-protocol.json'),new_training_updates=0))
    if a.command in ['reference','all']:references(cases)
    if a.command in ['models','all']:models(cases)

if __name__=='__main__':main()
