"""Warmed, counterbalanced CPU1/8/16 versus CUDA query timings; no fitting."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,datetime,hashlib,json,subprocess,sys,time
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/utility'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    for k in range(120):
        try:tmp.replace(path);return
        except PermissionError:
            if k==119:raise
            time.sleep(.25)

def hardware():
    line=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(GPU_utilization_percent=float(line[0]),GPU_memory_MiB=float(line[1]),GPU_power_W=float(line[2]),GPU_temperature_C=float(line[3]),CPU_utilization_percent=psutil.cpu_percent(interval=.2))

def competitors():
    allowed={os.getpid(),*[p.pid for p in psutil.Process().children(recursive=True)]}
    result=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid in allowed or 'python' not in (p.info['name'] or '').lower():continue
        scripts=[Path(x).name for x in (p.info['cmdline'] or []) if x.lower().endswith('.py')]
        result.append(dict(pid=p.pid,script=scripts))
    return result

def seed(*parts):return int.from_bytes(hashlib.sha256((':'.join(map(str,('consolidated-20261119',)+parts))).encode()).digest()[:8],'little')%(2**63)

def init_worker(campaign,case):
    sys.path.insert(0,campaign)
    from reference import reference
    with np.load(DATA/case['input_file']) as z:reference(z['x0'],z['v0'],seed('clean-worker-warm'),[.001],case['rate'])

def refpath(args):
    campaign,case,rep,k=args;sys.path.insert(0,campaign)
    from reference import reference
    with np.load(DATA/case['input_file']) as z:x,v=z['x0'],z['v0']
    out=reference(x,v,seed('utility-clean-reference',case['id'],rep,k),[case['time']],case['rate'])
    return out[0][-1],out[1][-1]

def model_draw(model,case,R,rep):
    from sampling import generated
    with np.load(DATA/case['input_file']) as z:x0,v0=z['x0'],z['v0']
    if case['calls']==1:return generated(model,x0,v0,case['time'],case['rate'],seed('utility-clean-model',case['id'],rep),draws=R,steps=12)
    xx=np.repeat(x0[None],R,axis=0);vv=np.repeat(v0[None],R,axis=0);current=0.;calls=0
    for end in case['times']:
        while current<end-1e-8:
            h=min(1.,4/case['rate'],end-current)
            xx,vv=generated(model,xx,vv,h,case['rate'],seed('utility-clean-model',case['id'],rep,calls),duplicate=False,draws=R,steps=12)
            current+=h;calls+=1
    assert calls==case['calls'];return xx,vv

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',type=Path,default=ROOT.parent/'operator_consolidated_20261119');ap.add_argument('--wait-seconds',type=int,default=120);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();campaign=a.campaign.resolve();out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();idle=[]
    while True:
        c=competitors();h=hardware();idle.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),competitors=c,hardware=h))
        if not c and h['GPU_utilization_percent']<=10 and h['CPU_utilization_percent']<=15 and len(idle)>=3 and all(not x['competitors'] and x['hardware']['GPU_utilization_percent']<=10 for x in idle[-3:]):break
        if time.monotonic()-start>a.wait_seconds:raise RuntimeError('No uncontended measurement window; no timing data claimed.')
        time.sleep(3)
    old=json.loads((DATA/'original-search-protocol.json').read_text());cases=json.loads((DATA/'cases.json').read_text())
    for name,digest in old['source_hashes'].items():assert sha(campaign/name)==digest,name
    cp=campaign/'runs/A_seed0/step_060000.pt';assert sha(cp)==old['checkpoints']['A_seed0']['sha256']
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=[q['id'] for q in cases],primary_model='A_seed0',reference_draws=16,reference_workers=[1,8,16],CPU1_repetitions=[0,3,6],parallel_and_GPU_repetitions=7,GPU_draws=[16,64,256],primary_GPU_draws=64,method_order='Pseudorandom permutation within each case/repetition, seed fixed by case and repeat',load_JIT_pool_creation_excluded=True,output_included='Particle clouds, host/device transfers and all physical coefficients; warm CPU pools include input IPC and scheduling.',same_reference_random_tapes_across_worker_counts=True,selection='All 18 confirmation cases; no accuracy-based timing selection; fastest measured reference worker count reported per case.',max_wall_seconds=1200,checkpoint_sha256=sha(cp),benchmark_source_sha256=sha(Path(__file__)),idle_window=idle)
    protocol_path=out/'clean-benchmark-protocol.json';assert not protocol_path.exists(),'Do not overwrite an existing benchmark seal.';write(protocol_path,protocol);(out/'clean-benchmark-protocol.sha256').write_text(sha(protocol_path)+'\n')
    sys.path.insert(0,str(campaign));import torch
    from model import Transition
    from reference import reference
    from benchmark import physical_output
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    model=Transition(192,'A').cuda().eval();model.load_state_dict(torch.load(cp,map_location='cuda',weights_only=False)['model'])
    p8=ProcessPoolExecutor(max_workers=8,initializer=init_worker,initargs=(str(campaign),cases[0]));p16=ProcessPoolExecutor(max_workers=16,initializer=init_worker,initargs=(str(campaign),cases[0]))
    warm=dict(cases[0],time=.001)
    list(p8.map(refpath,[(str(campaign),warm,-1,k) for k in range(32)]));list(p16.map(refpath,[(str(campaign),warm,-1,k) for k in range(64)]))
    rows=[];begin=time.monotonic()
    try:
        for case in cases:
            assert not competitors(),competitors()
            with np.load(DATA/case['input_file']) as z:x0,v0=z['x0'],z['v0']
            reference(x0,v0,seed('clean-reference-warm',case['id']),[.001],case['rate'])
            for R in [16,64,256]:model_draw(model,case,R,-1)
            before=hardware()
            for rep in range(7):
                methods=['CPU8','CPU16','GPU16','GPU64','GPU256']+(['CPU1'] if rep in [0,3,6] else [])
                np.random.default_rng(seed('clean-timing-order',case['id'],rep)).shuffle(methods)
                for method in methods:
                    assert time.monotonic()-begin<protocol['max_wall_seconds'],'Benchmark wall cap exceeded'
                    torch.cuda.synchronize();ts=time.perf_counter()
                    if method.startswith('CPU'):
                        work=int(method[3:]);items=[(str(campaign),case,rep,k) for k in range(16)]
                        outputs=list(map(refpath,items)) if work==1 else list((p8 if work==8 else p16).map(refpath,items))
                        xx,vv=map(np.stack,zip(*outputs))
                    else:xx,vv=model_draw(model,case,int(method[3:]),rep);torch.cuda.synchronize()
                    physical_output(xx,vv);elapsed=time.perf_counter()-ts
                    assert np.isfinite(xx).all() and np.isfinite(vv).all()
                    rows.append(dict(case=case['id'],regime=case['regime'],method=method,repetition=rep,seconds=elapsed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            other=competitors();assert not other,other
            write(out/'clean-benchmark-rows.json',dict(protocol_sha256=sha(protocol_path),rows=rows,completed_cases=len({q['case'] for q in rows}),total_cases=len(cases),last_case_hardware_before=before,last_case_hardware_after=hardware(),competing_research_processes=[]))
            print('Completed uncontended timing',case['id'],len({q['case'] for q in rows}),'/',len(cases),round(time.monotonic()-begin,1),'s',flush=True)
    finally:p8.shutdown(wait=True);p16.shutdown(wait=True)
    result=dict(passed=True,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=len(cases),observations=len(rows),protocol_sha256=sha(protocol_path),benchmark_rows_sha256=sha(out/'clean-benchmark-rows.json'),timing_wall_seconds=time.monotonic()-begin,torch=torch.__version__,CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name(),CPU='Intel Core i9-14900KF',checkpoint_sha256=sha(cp),competing_research_processes_detected=False,new_training_updates=0)
    write(out/'clean-benchmark-completed.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
