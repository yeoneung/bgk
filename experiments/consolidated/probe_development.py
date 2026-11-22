"""Read-only inference with old weights. Development record, never main evidence."""
from common import *
from model import Transition
from sampling import generated
from metrics import scores
import torch
def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');rows=[]
    for sd in range(3):
        cp=ROOT.parent/'operator_project_absolute_20261117/runs'/f'global_seed{sd}/step_060000.pt'
        m=Transition(192,'A').cuda().eval();m.load_state_dict(torch.load(cp,map_location='cuda',weights_only=False)['model'])
        for path in sorted((ROOT/'data/probe').glob('*.npz')):
            with np.load(path) as z:
                for j,t in enumerate(z['times']):
                    x,v=generated(m,z['x0'],z['v0'],float(t),float(z['rate']),seed('probe',sd,path.stem,j))
                    ss=scores(x,v,z['rx'][:,j],z['rv'][:,j],z['v0'])
                    rows.append(dict(fit_seed=sd,N=int(z['N']),family=str(z['family']),rate=float(z['rate']),tau=float(t*z['rate']),law=ss['law']['ratio'],density=ss['density']['ratio'],energy=ss['energy']['ratio'],source_checkpoint_sha256=sha(cp)))
    dump(ROOT/'provenance/development-probe.json',dict(purpose='OOD development context only; no fitting/tuning or pooling',rows=rows))
    print('Development probe complete:',len(rows),'input-query-fit records',flush=True)
if __name__=='__main__':main()
