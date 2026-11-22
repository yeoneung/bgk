"""Read-only progress metadata; no inference or score-based decisions."""
from common import *
def main():
    done=[];active=[];updates=0
    for folder in (ROOT/'runs').iterdir():
        if (folder/'DONE.json').exists():done.append(folder.name);updates+=60000
        elif (folder/'progress.json').exists():
            p=json.loads((folder/'progress.json').read_text());active.append(dict(run=folder.name,updates=p['step']));updates+=p['step']
    phase='training'
    if (ROOT/'pre-test-freeze.json').exists():phase='reference_generation'
    cases=len(list((ROOT/'test/cells').glob('*.json')))
    if cases:phase='evaluation'
    if (ROOT/'test/rows.json').exists():phase='diagnostics'
    if (ROOT/'COMPLETED.json').exists():phase='complete'
    print(json.dumps(dict(phase=phase,completed_fits=len(done),active=active,updates=updates,total_updates=540000,
       references={role:len(list((ROOT/'data'/role).glob('*.npz'))) for role in ['test','large','long']},evaluated_cases=cases,total_cases=6639,numerical_complete=phase=='complete')))
if __name__=='__main__':main()
