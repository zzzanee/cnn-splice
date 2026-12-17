#!/usr/bin/env python3
"""Export compact evidence from completed requests; never infer or retune."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v001-root', type=Path, required=True)
    parser.add_argument('--v002-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics, workers, artifacts, outcomes = [], {}, [], []
    for root, model, device in ((args.v001_root, 'cnn_w40_s42', 'cpu'),
                                (args.v001_root, 'cnn_w40_s42', 'mps'),
                                (args.v002_root, 'residual_w160_s42', 'mps')):
        data = json.loads((root / f'{model}_{device}.json').read_text())
        assert len(data['timings']) == 8
        assert all(len(r['seconds']) == 3 for r in data['timings'])
        workers[f'{model}/{device}'] = {k: v for k, v in data.items() if k != 'metrics'}
        for row in data['metrics']:
            metrics.append(dict(model=model, device=device, **row))
        # Reconcile pooled exact counts and denominators against disjoint queries.
        for pooled in (r for r in data['metrics'] if r['query'] == 'pooled'):
            selected = [r for r in data['metrics'] if r['query'] != 'pooled' and
                        all(r[k] == pooled[k] for k in ('profile', 'label', 'stratum'))]
            for key in ('annotated', 'scorable_annotated', 'true_positives', 'unmatched',
                        'predictions', 'false_negatives', 'genomic_bases', 'sequence_end_annotated'):
                assert pooled[key] == sum(r[key] for r in selected), (model, key)
        for timing in data['timings']:
            if 'cli_summary' in timing:
                coverage = timing['coverage']
                summary = timing['cli_summary']
                for status, key in (('scored', 'model_windows'), ('sequence_end', 'sequence_end'),
                                    ('ambiguous', 'ambiguous')):
                    assert sum(coverage.get(f'{s}:{status}', 0) for s in ('+', '-')) == summary[key]
                assert timing['cli_score_max_difference'] == 0
    partial = json.loads((args.v001_root / 'residual_w160_s42_cpu_progress.json').read_text())
    assert len(partial) == 6 and all(len(r['seconds']) == 3 for r in partial)
    workers['residual_w160_s42/cpu'] = dict(status='partial, timed out; cold/quality not persisted', timings=partial)
    for root in (args.v001_root, args.v002_root):
        manifest = json.loads((root / 'manifest.json').read_text())
        outcomes.append({k: v for k, v in manifest.items() if k != 'inventory'})
        for path in sorted(root.rglob('*')):
            if path.is_file():
                artifacts.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path)))
    def save(name, value):
        (args.output_dir / name).write_text(json.dumps(value, indent=2) + '\n')
    save('timings.json', workers)
    save('outcomes.json', outcomes)
    save('artifact_index.json', artifacts)
    with (args.output_dir / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    (args.output_dir / 'tests.txt').write_text((args.v002_root / 'full_suite.log').read_text())
    print(f'{len(metrics)} metric rows; {len(artifacts)} hashed local artifacts; '
          f'{sum(a["bytes"] for a in artifacts)} bytes')


if __name__ == '__main__':
    main()
