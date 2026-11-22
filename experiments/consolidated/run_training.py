"""Fixed nine-fit schedule, with durable per-fit logs and explicit exit checks."""
from common import *
import subprocess,sys
def run(*args):
    print('RUN',' '.join(args),flush=True)
    subprocess.run([sys.executable,'-X','utf8',*args],cwd=ROOT,check=True)
def main():
    assert (ROOT/'provenance/development-probe.json').exists()
    if not (ROOT/'protocol-freeze.json').exists():run('freeze.py','protocol')
    check_source_freeze()
    for role in ['train','validation']:
        if not (ROOT/f'prepare-{role}.json').exists():run('prepare.py','--role',role,'--workers','8')
    if not (ROOT/'pre-training-freeze.json').exists():run('freeze.py','training')
    for sd in range(3):
        for arm in ['A','B','C']:
            if (ROOT/'runs'/f'{arm}_seed{sd}/DONE.json').exists():continue
            with (ROOT/'logs'/f'{arm}_seed{sd}.log').open('a',encoding='utf-8') as log:
                print('FIT',arm,sd,flush=True)
                subprocess.run([sys.executable,'-X','utf8','train.py','--arm',arm,'--seed',str(sd)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    for sd in range(3):
        ds=[json.loads((ROOT/'runs'/f'{a}_seed{sd}/DONE.json').read_text())['initial_state_sha256'] for a in ['A','B','C']]
        assert len(set(ds))==1
    dump(ROOT/'training-complete.json',dict(fits=9,updates_per_fit=60000))
    print('ALL NINE FITS COMPLETE. Final data remain ungenerated.',flush=True)
if __name__=='__main__':main()
