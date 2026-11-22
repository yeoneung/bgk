"""Continue the authorized sealed evaluation after the fixed fits finish."""
from common import *
import subprocess,sys
def main():
    while not (ROOT/'training-complete.json').exists():time.sleep(1)
    with (ROOT/'logs/final-workload.log').open('a',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-X','utf8','run_final.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Complete numerical workload finished.',flush=True)
if __name__=='__main__':main()
