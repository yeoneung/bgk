"""CPU replay of fixed-weight extension: aggregate saved scores, check paired effects."""
from pathlib import Path
import json,sys,hashlib,shutil,csv
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    d=ROOT/'data/extension';manifest=json.loads((d/'input-manifest.json').read_text())
    for n,h in manifest['files'].items():assert sha(d/n)==h,n
    sys.path.insert(0,str(ROOT/'experiments/extension'))
    import run
    # Pure CPU reporting functions; no model or CUDA imports occur in report().
    run.ROOT=d
    run.report()
    p=json.loads((d/'report.json').read_text())
    with (ROOT/'data/extension-cells.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(p['cells'][0]));writer.writeheader();writer.writerows(p['cells'])
    assert all(p['endpoint'][a]['all']['n']==162 for a in ['A','D20'])
    assert json.loads((d/'results/symmetry-check.json').read_text())['passed']
    assert json.loads((d/'audit.json').read_text())['passed']
    assert json.loads((d/'results/coordinate-check.json').read_text())['passed']
    validation=dict(passed=True,source_seal_sha256=sha(d/'seals/pre-data.json'),protocol_sha256=sha(d/'protocol.json'),report_sha256=sha(d/'report.json'),new_training_updates=0,additional_existing_D20_fits=3,independent_endpoint_fields=18,independent_composition_fields=9,immutable_report_inputs=len(manifest['files']))
    (ROOT/'data/extension-validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
    print('Fixed-weight extension CPU replay verified.',flush=True)
if __name__=='__main__':main()
