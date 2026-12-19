"""Use the existing bounded process-group supervisor with this stage's fixed clock."""
import importlib.util
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('v009_owned_supervisor', BASE/'experiments/standard_residual_v007/supervise.py')
owned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owned)
owned.ROOT = BASE/'results/standard_hybrid_v009'

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--final', action='store_true')
    p.add_argument('name')
    p.add_argument('argv', nargs=argparse.REMAINDER)
    a = p.parse_args()
    state = owned.run(a.name, a.argv, a.seconds, not a.final)
    print(json.dumps(state), flush=True)
    sys.exit(0 if state['complete'] else 1)
