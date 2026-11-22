"""Fixed-budget, restartable multi-N fits. Last checkpoint only, no test access."""
from common import *
import argparse,torch
from model import Transition,objective,geometry
from sampling import validation
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['A','B','C'],required=True);ap.add_argument('--seed',type=int,choices=[0,1,2],required=True);args=ap.parse_args()
    frozen=json.loads((ROOT/'pre-training-freeze.json').read_text())
    for name,digest in frozen['sources'].items():assert sha(ROOT/name)==digest,name
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(seed('init',args.seed))
    model=Transition(192,args.arm).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.00001,fused=True)
    gen=torch.Generator(device='cuda').manual_seed(seed('latent',args.seed));rng=np.random.default_rng(seed('batches',args.seed))
    run=ROOT/'runs'/f'{args.arm}_seed{args.seed}';run.mkdir(parents=True,exist_ok=True)
    corpus={n:[] for n in protocol()['training_N']};start_load=time.perf_counter()
    for path in sorted((ROOT/'data/train').glob('*.npz')):
        rel=str(path.relative_to(ROOT)).replace('\\','/');assert sha(path)==frozen['data'][rel]
        with np.load(path) as z:
            cell={k:torch.as_tensor(z[k],device='cuda',dtype=torch.float32) for k in ['x0','v0','rx','rv','times','rate']}
        with torch.no_grad():cell['geo']=tuple(a[0] for a in geometry(cell['x0'][None],cell['v0'][None]))
        corpus[len(cell['x0'])].append(cell)
    print(f'Loaded {sum(map(len,corpus.values()))} cells in {time.perf_counter()-start_load:.1f}s',flush=True)
    history=[];start_step=0;prior_seconds=0.;snapshot=run/'latest.pt'
    if snapshot.exists():
        ck=torch.load(snapshot,map_location='cuda',weights_only=False)
        assert ck['protocol_sha256']==sha(ROOT/'protocol_consolidated.json')
        assert ck['sources']==frozen['sources']
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);gen.set_state(ck['generator'].cpu());rng.bit_generator.state=ck['rng']
        start_step=ck['step'];prior_seconds=ck['seconds'];history=ck['history']
    start=time.perf_counter();other=sum(json.loads(p.read_text())['seconds'] for p in (ROOT/'runs').glob('*/DONE.json') if p.parent!=run)
    meta=dict(arm=args.arm,seed=args.seed,width=192,parameters=sum(p.numel() for p in model.parameters()),protocol_sha256=sha(ROOT/'protocol_consolidated.json'),sources=frozen['sources'])
    import hashlib
    initial_digest=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest() if start_step==0 else ck['initial_state_sha256']
    meta['initial_state_sha256']=initial_digest
    dump(run/'run.json',meta)
    def save(step):
        state=dict(**meta,step=step,seconds=prior_seconds+time.perf_counter()-start,model=model.state_dict(),optimizer=opt.state_dict(),generator=gen.get_state(),rng=rng.bit_generator.state,history=history)
        torch.save(state,run/'latest.tmp');replace_file(run/'latest.tmp',snapshot)
        if step in [10000,30000,60000] and not (run/f'step_{step:06d}.pt').exists():torch.save(state,run/f'step_{step:06d}.pt')
        dump(run/'history.json',history)
    for step in range(start_step+1,60001):
        n=int(rng.choice(list(corpus)));xx=[];vv=[];tt=[];rr=[];tx=[];tv=[];gg=[[],[]]
        for choice in rng.integers(len(corpus[n]),size=4):
            c=corpus[n][int(choice)];j=int(rng.integers(5));ids=torch.as_tensor(rng.integers(32,size=16),device='cuda')
            xx.append(c['x0'][None].expand(16,-1,-1));vv.append(c['v0'][None].expand(16,-1,-1));tt.append(c['times'][j].expand(16));rr.append(c['rate'].expand(16))
            tx.append(c['rx'][ids,j]);tv.append(c['rv'][ids,j])
            for k in range(2):gg[k].append(c['geo'][k][None].expand(16,*c['geo'][k].shape))
        lr=.0001+.0003*(1+math.cos(math.pi*(step-1)/60000))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,parts=objective(model,torch.cat(xx),torch.cat(vv),torch.cat(tt),torch.cat(rr),torch.cat(tx),torch.cat(tv),gen,geo=tuple(torch.cat(a) for a in gg))
        if not torch.isfinite(loss):save(step-1);raise RuntimeError(f'Nonfinite objective at {step}; no silent restart')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,foreach=True,error_if_nonfinite=True);opt.step()
        if step%1000==0:
            torch.cuda.synchronize();record=dict(step=step,loss=float(loss.detach()),**{k:float(v) for k,v in parts.items()},lr=lr,seconds=prior_seconds+time.perf_counter()-start,
                steps_per_second=(step-start_step)/(time.perf_counter()-start),max_memory_MB=torch.cuda.max_memory_allocated()/1e6)
            if step in [10000,30000,60000]:record['validation']=validation(model,args.seed)
            history.append(record);dump(run/'progress.json',record);dump(run/'history.json',history)
            print(json.dumps({k:v for k,v in record.items() if k!='validation'}),flush=True)
            if 'validation' in record:print('VALIDATION '+json.dumps(record['validation']),flush=True)
            save(step)
            if other+record['seconds']>18000:raise RuntimeError('Five-hour total fitting cap reached')
    save(60000);dump(run/'DONE.json',dict(**meta,updates=60000,seconds=prior_seconds+time.perf_counter()-start,checkpoint_sha256=sha(run/'step_060000.pt'),validation=history[-1].get('validation'),test_evaluated=False))
if __name__=='__main__':main()

