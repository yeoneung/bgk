"""Stage portable saved-array inputs; the discovery archive is read only."""
from pathlib import Path
import argparse,hashlib,json,shutil,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();src=a.source.resolve();dst=ROOT/'data/utility';dst.mkdir(exist_ok=True)
    manifest=json.loads((src/'MANIFEST.json').read_text())['files'];audit=json.loads((src/'validation/SCIENTIFIC_AUDIT.json').read_text());assert audit['passed']
    sources={}
    def checked(rel):
        rel=Path(rel).as_posix()
        p=src/rel;h=sha(p);assert h==manifest[rel]['sha256'],rel;sources[rel]=h;return p
    mapping={'validation/protocol.json':'confirmation-protocol.json','validation/source-freeze.json':'confirmation-source-freeze.json','search_protocol.json':'original-search-protocol.json','validation/full-metrics.json':'saved-full-metrics.json','validation/observable-risks.json':'saved-observable-risks.json','validation/observable-summary.json':'saved-observable-summary.json','validation/SCIENTIFIC_AUDIT.json':'original-audit.json','validation/execution-amendment-01.json':'original-io-amendment.json','validation/execution-amendment-02-resources.json':'original-resource-amendment.json','validation/original-fitting-cost.json':'original-fitting-cost.json'}
    for rel,name in mapping.items():shutil.copy2(checked(rel),dst/name)
    cases=json.loads(checked('validation/cases.json').read_text());portable=[]
    for case in cases:
        inp=checked(case['input_file']);target=dst/'inputs'/inp.name;target.parent.mkdir(exist_ok=True);shutil.copy2(inp,target)
        with np.load(inp) as z:v0=z['v0'].astype(float)
        speed=max(float(np.sqrt(np.mean(np.sum(v0*v0,axis=1)))),1e-3);m0=v0.mean(0);k0=np.mean(np.sum(v0*v0,axis=1))/2
        cc=dict(case,input_file='inputs/'+inp.name,speed=speed,m0=m0.tolist(),K0=float(k0));portable.append(cc)
        arrays={}
        refpath=checked('validation/reference/'+case['id']+'.npz')
        with np.load(refpath) as z:
            for name,v in [('reference',z['rv']),('GC_samples',z['gcv'])]:
                v=v.astype(float);arrays[name+'__velocity_drift']=np.sum((v.mean(1)-m0)**2,axis=1);arrays[name+'__energy_drift']=(np.mean(np.sum(v*v,axis=-1),axis=1)/2-k0)**2
        for model in [f'{arm}_seed{s}' for arm in ['A','B'] for s in [0,1,2]]+['GC']:
            cp=checked('validation/physical_coefficients/'+model+'/'+case['id']+'.npz')
            with np.load(cp) as z:
                for metric in ['density','momentum','energy']:
                    arrays[model+'__'+metric]=z['model_'+metric]
                    key='reference__'+metric
                    if key in arrays:assert np.array_equal(arrays[key],z['reference_'+metric])
                    else:arrays[key]=z['reference_'+metric]
            if model!='GC':
                p=checked('validation/models/'+model+'/'+case['id']+'.npz')
                with np.load(p) as z:
                    assert bool(z['finite']);v=z['v'].astype(float)
                    arrays[model+'__velocity_drift']=np.sum((v.mean(1)-m0)**2,axis=1);arrays[model+'__energy_drift']=(np.mean(np.sum(v*v,axis=-1),axis=1)/2-k0)**2
        out=dst/'arrays';out.mkdir(exist_ok=True);np.savez_compressed(out/(case['id']+'.npz'),**arrays)
    (dst/'cases.json').write_text(json.dumps(portable,indent=2)+'\n')
    files={p.relative_to(dst).as_posix():sha(p) for p in dst.rglob('*') if p.is_file() and p.name!='input-manifest.json' and not p.name.startswith('clean-')}
    (dst/'input-manifest.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_archive=src.name,source_files_verified=sources,files=files,new_training=False),indent=2)+'\n')
    print('Staged',len(portable),'portable cases;',len(sources),'source artifacts verified.',flush=True)

if __name__=='__main__':main()
