"""Independent D20 fitting using the archived objective and original corpus.

python train_field_matching.py --campaign /path/to/extracted/operator_consolidated_20261119 --output /new/fits --seed 0
Requires the full original training corpus; confirmation never invokes this command.
"""
from pathlib import Path
import argparse,runpy,sys,types

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,choices=range(3),required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parent;campaign=args.campaign.resolve();output=args.output.resolve()
    assert (campaign/'data/train').is_dir(),'Supply the extracted original full numerical archive, including data/train.'
    assert not (output/'runs'/f'D20_seed{args.seed}').exists(),'Use a fresh fitting destination.'
    sys.path.insert(0,str(root/'src'))
    module=types.ModuleType('xcommon');module.Path=Path;module.HERE=output;module.SEALED=campaign;module.DATA=output/'unused-additional-data'
    sys.modules['xcommon']=module
    sys.argv=['xtrain.py','--name',f'D20_seed{args.seed}','--seed',str(args.seed),'--w-energy','20','--w-momentum','20']
    runpy.run_path(str(root/'exploratory_sources/xtrain.py'),run_name='__main__')
if __name__=='__main__':main()
