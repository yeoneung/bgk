"""Synthetic memory/time measurement only, never a final test field."""
from common import *
from model import Transition
from sampling import generated
import torch
def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');m=Transition(192,'A').cuda().eval();rows=[]
    for n in [256,1024,2048]:
        rng=np.random.default_rng(seed('resource',n));x=rng.uniform(size=(n,3)).astype(np.float32);v=rng.normal(size=(n,3)).astype(np.float32)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        a,b=generated(m,x,v,.2,20,seed('resource-noise',n));torch.cuda.synchronize()
        assert np.isfinite(a).all() and np.isfinite(b).all()
        rows.append(dict(N=n,seconds=time.perf_counter()-start,peak_MB=torch.cuda.max_memory_allocated()/1e6))
    dump(ROOT/'resource-probe.json',dict(gpu=torch.cuda.get_device_name(),rows=rows));print(rows,flush=True)
if __name__=='__main__':main()
