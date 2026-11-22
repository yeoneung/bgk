"""Verify pairing of initialization, minibatch choices and latent draw counts."""
from common import *
import torch
def main():
    rows=[]
    for sd in range(3):
        cs=[torch.load(ROOT/'runs'/f'{a}_seed{sd}/step_060000.pt',map_location='cpu',weights_only=False) for a in ['A','B','C']]
        assert all(c['step']==60000 for c in cs)
        assert len({c['initial_state_sha256'] for c in cs})==1
        assert all(torch.equal(cs[0]['generator'],c['generator']) for c in cs[1:])
        assert all(cs[0]['rng']==c['rng'] for c in cs[1:])
        rows.append(dict(seed=sd,identical_initial_state=True,identical_minibatch_rng_state=True,identical_latent_generator_state=True))
    dump(ROOT/'analysis/paired-rng-check.json',rows);print('All initialization/batch/noise streams paired',flush=True)
if __name__=='__main__':main()
