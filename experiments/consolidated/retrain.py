"""Repeat a fixed fit in a fresh directory, preserving the released evidence."""
from common import *
import argparse,shutil,subprocess,sys
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--arm',choices=['A','B','C'],required=True);ap.add_argument('--seed',type=int,choices=[0,1,2],required=True);a=ap.parse_args()
    target=a.output.resolve();assert not target.exists() and not target.is_relative_to(ROOT.resolve())
    seal=json.loads((ROOT/'pre-training-freeze.json').read_text());target.mkdir(parents=True)
    files=list(seal['sources'])+['protocol_consolidated.json','protocol-freeze.json','pre-training-freeze.json','data/feature-directions.npy','feature-directions-freeze.json']+list(seal['data'])
    for name in files:
        p=target/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,p)
    subprocess.run([sys.executable,'-X','utf8',str(target/'train.py'),'--arm',a.arm,'--seed',str(a.seed)],cwd=target,check=True)
    print('Independent fit saved in',target,flush=True)
if __name__=='__main__':main()
