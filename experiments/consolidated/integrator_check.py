"""Prespecified Heun 6/12/24 sensitivity, with identical Gaussian bases."""
from common import *
from model import Transition
from sampling import generated
from test import endpoint_seed
from metrics import scores
import torch
def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');rows=[];gaps=[]
    folder=ROOT/'test/integrator';folder.mkdir(parents=True,exist_ok=True)
    original=json.loads((ROOT/'test/rows.json').read_text())
    for arm in ['A','B','C']:
        track=arm+'_seed0';m=Transition(192,arm).cuda().eval();m.load_state_dict(torch.load(ROOT/'runs'/track/'step_060000.pt',map_location='cuda',weights_only=False)['model'])
        for n in [128,1024]:
            for fam in ['fourier3d','slabsT']:
                with np.load(ROOT/'data/test'/f'N{n}_{fam}_ic0_rate10.npz') as z:
                    for j in [0,2]:
                        t=float(z['times'][j]);states={}
                        for steps in [6,12,24]:
                            x,v=generated(m,z['x0'],z['v0'],t,10,endpoint_seed(track,n,fam,0,10,t),steps=steps)
                            finite=bool(np.isfinite(x).all() and np.isfinite(v).all());key=f'{track}_N{n}_{fam}_j{j}_steps{steps}'
                            rec=dict(track=track,N=n,family=fam,rate=10,time=t,steps=steps,finite=finite,key=key)
                            if finite:
                                s,a=scores(x,v,z['rx'][:,j],z['rv'][:,j],z['v0'],keep=True);rec['scores']=s
                                np.savez_compressed(folder/(key+'.npz'),**a);states[steps]=(x,v)
                                if steps==12:
                                    old=next(r for r in original if r['role']=='test' and r['track']==track and r['N']==n and r['family']==fam and r['ic']==0 and r['rate']==10 and r['time']==t)
                                    for metric in ['law','density','momentum','energy']:np.testing.assert_allclose(s[metric]['ratio'],old['scores'][metric]['ratio'],atol=2e-6,rtol=2e-6)
                            rows.append(rec)
                        for a,b in [(6,12),(12,24)]:
                            rec=dict(track=track,N=n,family=fam,rate=10,time=t,coarse=a,fine=b,finite=a in states and b in states)
                            if rec['finite']:
                                x,v=states[a];xx,vv=states[b];rec.update(position_circular_RMS=float(np.sqrt(np.mean(((x-xx+.5)%1-.5)**2))),velocity_RMS=float(np.sqrt(np.mean((v-vv)**2))))
                            gaps.append(rec)
        print('Heun audit',track,flush=True)
    dump(ROOT/'analysis/integrator-check.json',dict(protocol_sha256=sha(ROOT/'protocol_consolidated.json'),primary_steps=12,rows=rows,gaps=gaps,selection_from_test=False))
if __name__=='__main__':main()
