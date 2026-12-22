"""Use the existing owned-process supervisor with R01's fresh clock and paths."""
import argparse
import importlib.util
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('r01_owned', BASE / 'experiments/standard_residual_v007/supervise.py')
owned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owned)
owned.ROOT = BASE / 'results/research_bridge'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('name')
    parser.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state = owned.run(args.name, args.argv, args.seconds, not args.final)
    print(json.dumps(state), flush=True)
    raise SystemExit(0 if state['complete'] else 1)
