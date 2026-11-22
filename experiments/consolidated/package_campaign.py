"""Package only this final study, verify CRCs, then replay from a fresh extraction."""
from common import *
import zipfile,argparse,subprocess,sys,tempfile,shutil
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',action='store_true');a=ap.parse_args();assert (ROOT/'COMPLETED.json').exists()
    files=[p for p in ROOT.rglob('*') if p.is_file() and not any(s in ['dist','__pycache__'] for s in p.relative_to(ROOT).parts) and not p.name.endswith(('.tmp','.tmp.npz')) and p.name!='package-manifest.json' and p.suffix!='.docx' and not p.name.startswith('codex_brief_')]
    manifest={p.relative_to(ROOT).as_posix():sha(p) for p in files};pm=ROOT/'package-manifest.json';dump(pm,dict(files=manifest,author_review_completed=False))
    out=ROOT/'dist/operator_consolidated_20261119.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for p in files+[pm]:z.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
    release=dict(name=out.name,bytes=out.stat().st_size,sha256=sha(out),files=len(files)+1,CRC=True,author_review_completed=False)
    if a.replay:
        temp=Path(tempfile.mkdtemp(prefix='bgk-consolidated-replay-'));target=temp/ROOT.name
        with zipfile.ZipFile(out) as z:z.extractall(temp)
        try:
            for name,h in manifest.items():assert sha(target/name)==h,name
            subprocess.run([sys.executable,'-X','utf8',str(target/'reproduce.py'),'verify'],cwd=target,check=True)
            log=ROOT/'dist/fresh-replay.log'
            with log.open('w',encoding='utf-8') as stream:subprocess.run([sys.executable,'-X','utf8',str(target/'reproduce.py'),'report'],cwd=target,stdout=stream,stderr=subprocess.STDOUT,check=True)
            for name in ['all-cells.json','uncertainty.json','moment-floor.json','cost-at-precision.json']:
                x=json.loads((ROOT/'analysis'/name).read_text());y=json.loads((target/'analysis'/name).read_text());assert x==y,name
            release['fresh_extraction_CPU_replay']=True
        finally:
            assert target.resolve().parent==temp.resolve() and temp.name.startswith('bgk-consolidated-replay-')
            assert temp.resolve().parent==Path(tempfile.gettempdir()).resolve()
            shutil.rmtree(temp)
    dump(ROOT/'dist/RELEASE.json',release);print(json.dumps(release),flush=True)
if __name__=='__main__':main()
