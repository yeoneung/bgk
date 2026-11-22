"""Implementation check using a fitting-class validation input, never final tests."""
from common import *
from model import Transition
from sampling import generated
from metrics import scores
from analyze import reduce_arrays
from expanded_fields import coefficients,wavevectors
import torch
def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');cp=ROOT/'runs/A_seed0/step_060000.pt'
    m=Transition(192,'A').cuda().eval();m.load_state_dict(torch.load(cp,map_location='cuda',weights_only=False)['model'])
    path=ROOT/'data/validation/N256_fourier3d_ic0_rate20.npz'
    with np.load(path) as z:
        t=float(z['times'][-1]);x,v=generated(m,z['x0'],z['v0'],t,20,seed('engineering-smoke'))
        result,arrays=scores(x,v,z['rx'][:,-1],z['rv'][:,-1],z['v0'],keep=True);replay=reduce_arrays(arrays)
        for metric in ['law','density','momentum','energy']:np.testing.assert_allclose(replay[metric]['ratio'],result[metric]['ratio'],rtol=2e-7,atol=2e-9)
        modes=wavevectors();a=coefficients(x,v,z['v0'],modes);b=coefficients(z['rx'][:,-1],z['rv'][:,-1],z['v0'],modes)
        ids=[i for i,k in enumerate(modes) if tuple(k) in set(map(tuple,MODES))];cols=[0]+[1+i for i in ids]+[63+i for i in ids]
        for metric in ['density','momentum','energy']:
            u=a[metric][:,cols].reshape(64,-1);vv=b[metric][:,cols].reshape(32,-1);va=u.var(0,ddof=1).sum();vb=vv.var(0,ddof=1).sum();bias=np.sum((u.mean(0)-vv.mean(0))**2)-va/64-vb/32
            np.testing.assert_allclose(bias/(vb/16),result[metric]['ratio'],rtol=2e-6,atol=2e-6)
    dump(ROOT/'provenance/engineering-smoke.json',dict(validation_input=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(cp),kernel_CPU_replay=True,expanded_trained_modes_match=True,test_data_access=False,model_or_protocol_changes=False))
    print('Validation-input kernel and spatial-mode replay checks passed.',flush=True)
if __name__=='__main__':main()
