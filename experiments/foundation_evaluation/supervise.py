"""Reuse the repository's owned process-group and deadline supervisor."""
import argparse
import importlib.util
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('foundation_owned', BASE/'experiments/standard_residual_v007/supervise.py')
owned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owned)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['foundation_evaluation', 'foundation_errors'], default='foundation_evaluation')
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--final', action='store_true')
    p.add_argument('name')
    p.add_argument('argv', nargs=argparse.REMAINDER)
    a = p.parse_args()
    owned.ROOT = BASE/'results'/a.stage
    state = owned.run(a.name, a.argv, a.seconds, not a.final)
    print(json.dumps(state), flush=True)
    raise SystemExit(0 if state['complete'] else 1)
