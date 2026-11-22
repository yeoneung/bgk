"""Independent continuous fields and continuations; final data require checkpoint sealing."""
from common import *
from reference import reference,gc
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse

def tasks(role):
    p=protocol();out=[]
    if role in ['train','validation']:
        for n in p['training_N']:
            for family in p['training_families']:
                for ic in range(8 if role=='train' else 1):
                    for rate in p['training_rates']:out.append((role,n,family,ic,rate,32,[tau/rate for tau in p['collision_times']]))
    elif role in ['test','large']:
        ns=[64,128,256,512,1024] if role=='test' else [2048]
        fs=p['test_families'] if role=='test' else ['fourier3d','slabsT']
        for n in ns:
            for family in fs:
                for ic in range(6 if role=='test' else 3):
                    for rate in ([1,10,20] if role=='test' else [10,20]):out.append((role,n,family,ic,rate,64,[tau/rate for tau in [.5,2,4]]))
    elif role=='long':
        for family in ['fourier3d','checker3d','slabsT']:
            for ic in range(3):
                for rate in [1,5,20]:out.append((role,256,family,ic,rate,64,[1,2,5,10]))
    elif role=='probe':
        for n in [256,1024]:
            for family in ['sinusoidalT','checkerT','slabsT']:
                for rate in [10,20]:out.append((role,n,family,0,rate,64,[tau/rate for tau in [.5,2,4]]))
    else:raise ValueError(role)
    return out

def worker(task):
    role,n,family,ic,rate,draws,times=task
    folder=ROOT/'data'/role;folder.mkdir(parents=True,exist_ok=True);path=folder/f'N{n}_{family}_ic{ic}_rate{rate:g}.npz'
    if path.exists():return dict(file=path.relative_to(ROOT).as_posix(),cached=True,sha256=sha(path))
    start=time.perf_counter();field_role='test' if role=='large' else ('composition' if role=='long' else ('development_probe' if role=='probe' else role))
    x0,v0=initial(family,field_role,ic,n);evolved=role=='train' and ic>=4
    if evolved:
        a,b,_=reference(x0,v0,seed('burn-in',n,family,ic,rate),[4/rate],rate);x0=a[-1].astype(np.float32);v0=b[-1].astype(np.float32)
    rx=[];rv=[];gx=[];gv=[];counts=[]
    for k in range(draws):
        a,b,c=reference(x0,v0,seed(role,n,family,ic,rate,'ref',k),times,rate)
        rx.append(a.astype(np.float32));rv.append(b.astype(np.float32));counts.append(c)
        if role in ['test','large','long','probe']:
            a,b=gc(x0,v0,seed(role,n,family,ic,rate,'gc',k),times,rate);gx.append(a.astype(np.float32));gv.append(b.astype(np.float32))
    arrays=dict(x0=x0,v0=v0,rx=np.stack(rx),rv=np.stack(rv),times=np.array(times),rate=rate,events=counts,
                family=family,ic=ic,N=n,evolved=evolved,role=role,field_role=field_role)
    if gx:arrays.update(gcx=np.stack(gx),gcv=np.stack(gv))
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);replace_file(tmp,path)
    return dict(file=path.relative_to(ROOT).as_posix(),cached=False,seconds=time.perf_counter()-start,sha256=sha(path),events=int(sum(counts)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--role',choices=['train','validation','test','large','long','probe'],required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    if a.role in ['train','validation']:check_source_freeze()
    if a.role in ['test','large','long']:assert (ROOT/'pre-test-freeze.json').exists()
    todo=tasks(a.role);rows=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(worker,t) for t in todo]
        for f in as_completed(futures):
            rows.append(f.result())
            if len(rows)%12==0 or len(rows)==len(todo):print(f'{a.role} {len(rows)}/{len(todo)}, {time.perf_counter()-start:.1f}s',flush=True)
    dump(ROOT/f'prepare-{a.role}.json',dict(seconds=time.perf_counter()-start,files=sorted(rows,key=lambda r:r['file'])))
if __name__=='__main__':main()
