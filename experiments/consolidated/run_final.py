"""Execute the complete final workload once nine fits and evaluation code are sealed."""
from common import *
import subprocess,sys
def run(*args):
    print('RUN',' '.join(args),flush=True);subprocess.run([sys.executable,'-X','utf8',*args],cwd=ROOT,check=True)
def main():
    assert (ROOT/'training-complete.json').exists()
    run('paired_rng_check.py')
    if not (ROOT/'pre-test-freeze.json').exists():run('freeze.py','test')
    frozen=json.loads((ROOT/'pre-test-freeze.json').read_text())
    if 'evaluation_inputs' not in frozen:
        for role in ['test','large','long']:assert not list((ROOT/'data'/role).glob('*.npz'))
        frozen['evaluation_inputs']={name:sha(ROOT/name) for name in ['data/feature-directions.npy','feature-directions-freeze.json','reference-check.json','model-checks.json']}
        dump(ROOT/'pre-test-freeze.json',frozen)
    for name,h in frozen['evaluation_sources'].items():assert sha(ROOT/name)==h,name
    # Disjoint files and per-task RNG keys permit concurrent reference generation.
    # All three groups start only after the same nine-checkpoint seal above.
    processes=[]
    for role,workers in [('test',12),('large',8),('long',4)]:
        if not (ROOT/f'prepare-{role}.json').exists():
            print('REFERENCE DATA',role,'workers',workers,flush=True)
            processes.append((role,subprocess.Popen([sys.executable,'-X','utf8','prepare.py','--role',role,'--workers',str(workers)],cwd=ROOT)))
    codes=[(role,p.wait()) for role,p in processes]
    assert all(code==0 for role,code in codes),codes
    for script in ['test.py','analyze.py','physical_moment_check.py','uncertainty.py','expanded_fields.py','integrator_check.py','moment_floor.py','benchmark.py','cost_precision.py','replay_audits.py']:run(script)
    dump(ROOT/'COMPLETED.json',dict(final_checkpoints=9,all_predeclared_tracks_retained=True,author_review_completed=False))
    print('FINAL NUMERICAL CAMPAIGN COMPLETE',flush=True)
if __name__=='__main__':main()
