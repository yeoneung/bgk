"""Single-entry report replay, fixed training, and final sealed evaluation."""
from common import *
import argparse,subprocess,sys
def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['verify','report','train','evaluate']);a=ap.parse_args()
    if a.command=='verify':
        check_source_freeze();f=json.loads((ROOT/'pre-test-freeze.json').read_text())
        for name,h in f['evaluation_inputs'].items():assert sha(ROOT/name)==h,name
        assert sha(ROOT/'data/feature-directions.npy')==json.loads((ROOT/'feature-directions-freeze.json').read_text())['sha256']
        for name,h in f['evaluation_sources'].items():assert sha(ROOT/name)==h,name
        for run,h in f['checkpoints'].items():assert sha(ROOT/'runs'/run/'step_060000.pt')==h,run
        for role in ['train','validation','test','large','long']:
            d=json.loads((ROOT/f'prepare-{role}.json').read_text())
            for r in d['files']:assert sha(ROOT/r['file'])==r['sha256'],r['file']
        print('Seals, nine checkpoints and all reported trajectory arrays verified.',flush=True)
    else:
        commands={'report':['analyze.py','physical_moment_check.py','uncertainty.py','moment_floor.py','cost_precision.py','replay_audits.py'],'train':['run_training.py'],'evaluate':['run_final.py']}[a.command]
        for script in commands:subprocess.run([sys.executable,'-X','utf8',script],cwd=ROOT,check=True)
if __name__=='__main__':main()
