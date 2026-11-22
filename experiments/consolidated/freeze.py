"""Chronological seals before training and final test exposure."""
from common import *
import argparse
from datetime import datetime,timezone

def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['protocol','training','test']);a=ap.parse_args()
    out=ROOT/('protocol-freeze.json' if a.phase=='protocol' else f'pre-{a.phase}-freeze.json');assert not out.exists()
    rec=dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(ROOT/'protocol_consolidated.json'),scientific_sources=scientific_sources())
    if a.phase=='protocol':
        assert not list((ROOT/'data/train').glob('*.npz')) and not list((ROOT/'runs').glob('*/step_*.pt'))
        assert (ROOT/'model-checks.json').exists() and (ROOT/'resource-probe.json').exists()
    else:
        check_source_freeze();rec['sources']=rec['scientific_sources']
    if a.phase=='training':
        rec['data']={p.relative_to(ROOT).as_posix():sha(p) for role in ['train','validation'] for p in sorted((ROOT/'data'/role).glob('*.npz'))};assert len(rec['data'])==405
    if a.phase=='test':
        for role in ['test','large','long']:assert not list((ROOT/'data'/role).glob('*.npz'))
        rec['checkpoints']={}
        for arm in ['A','B','C']:
            for sd in range(3):
                run=ROOT/'runs'/f'{arm}_seed{sd}';done=json.loads((run/'DONE.json').read_text());assert done['updates']==60000
                cp=run/'step_060000.pt';assert sha(cp)==done['checkpoint_sha256'];rec['checkpoints'][run.name]=sha(cp)
        rec['evaluation_sources']={p.name:sha(p) for p in ROOT.glob('*.py')}
    dump(out,rec);print(out.name,rec['utc'],flush=True)
if __name__=='__main__':main()
