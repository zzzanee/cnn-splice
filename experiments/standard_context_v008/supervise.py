"""Use the tested owned-group supervisor, scoped to this invocation."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v008_supervisor',HERE.parent/'standard_residual_v007/supervise.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
parent.ROOT=HERE.parents[1]/'results/standard_context_v008'
run=parent.run

if __name__=='__main__':
    import argparse
    import json
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,required=True)
    parser.add_argument('--final',action='store_true');parser.add_argument('name');parser.add_argument('argv',nargs=argparse.REMAINDER)
    args=parser.parse_args();state=run(args.name,args.argv,args.seconds,not args.final)
    print(json.dumps(state),flush=True);raise SystemExit(0 if state['complete'] else 1)
