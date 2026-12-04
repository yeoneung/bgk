"""Independent NumPy replay of every saved field statistic and distance estimate."""
from pathlib import Path
from collections import defaultdict
import json,numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    fields=defaultdict(list);maxerr=0.;queries=0;classifications=0
    for path in sorted((ROOT/'results').glob('endpoint-*.json'))+sorted((ROOT/'results').glob('composition-*.json')):
        block=json.loads(path.read_text()); archive=ROOT/'arrays'/(path.stem+'.npz')
        with np.load(archive) as z:
            for row in block['rows']:
                if not row['finite']:continue
                key=row['key']+'/'
                for metric in ['density','energy','momentum']:
                    a=z[key+'model_'+metric];b=z[key+'reference_'+metric]
                    va=a.var(0,ddof=1).sum();vb=b.var(0,ddof=1).sum()
                    bias=np.square(a.mean(0)-b.mean(0)).sum()-va/len(a)-vb/len(b);allow=vb/16
                    old=row['scores'][metric];err=max(abs(bias-old['error']),abs(allow-old['allowance']))
                    maxerr=max(maxerr,float(err));assert np.isclose(bias,old['error'],atol=1e-13,rtol=1e-9),(path.name,key,metric)
                    assert (bias/allow<1)==(old['ratio']<1),(path.name,key,metric);classifications+=1
                    if row['role']=='endpoint' and metric=='energy':
                        fields[row['model'],row['N']].append(dict(bias=float(bias),allowance=float(allow),reference_structure=float(np.square(b.mean(0)[1:]).sum())))
                aa=z[key+'law_model'];bb=z[key+'law_reference'];ab=z[key+'law_cross'];na=len(aa);nb=len(bb)
                sa=aa.sum()/(na*(na-1));sb=bb.sum()/(nb*(nb-1));error=2*ab.mean()-sa-sb;allow=.1*sb
                old=row['scores']['law'];assert np.isclose(error,old['error'],atol=1e-12,rtol=1e-8)
                assert (error/allow<1)==(old['ratio']<1);classifications+=1;queries+=1
    scale=[]
    for (model,n),rows in sorted(fields.items()):
        scale.append(dict(model=model,N=n,queries=len(rows),relative_energy_structure_RMS=float(np.sqrt(max(0,sum(r['bias'] for r in rows))/sum(r['reference_structure'] for r in rows))),pooled_energy_ratio=float(sum(r['bias'] for r in rows)/sum(r['allowance'] for r in rows))))
    result=dict(passed=True,finite_queries_recomputed=queries,classifications_unchanged=classifications,max_field_absolute_difference=maxerr,energy_scale=scale)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
