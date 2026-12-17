#!/usr/bin/env python3
"""One bounded, new-root MPS completion of the frozen v001 queries."""
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import benchmark_queries as benchmark
from train_cnn import file_sha256, write_json


def deadline(signum, frame):
    raise TimeoutError('v002 ten-minute budget exhausted')


def main():
    root = Path(sys.argv[1])
    benchmark.prepare(root)
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text())
    original = json.loads(Path('experiments/query_benchmark_v001/frozen_queries.json').read_text())
    assert manifest['queries'] == original['queries']
    if 'mps' not in manifest['devices']:
        raise RuntimeError('MPS unavailable; no substitution')
    manifest['devices'] = ['mps']
    manifest['models'] = ['residual_w160_s42']
    for p in (Path(__file__), Path('experiments/query_benchmark_v002/plan.md')):
        manifest['code'][str(p)] = file_sha256(p)
    write_json(path, manifest)
    write_json(root / 'frozen_manifest.json', manifest)
    benchmark.MODELS = ('residual_w160_s42',)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(600)
    try:
        benchmark.run(root)
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
