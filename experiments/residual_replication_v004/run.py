#!/usr/bin/env python3
"""Frozen v004 experiment stages; invoke under supervise.py (see plan.md)."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from supervise import atomic, CUTOFF


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


old = module('v003_runner', HERE.parent/'residual_improvements_v003/run.py')
g = module('v003_summary', HERE.parent/'residual_improvements_v003/summarize.py')
t = old.t
QUOTA = Path('results/residual_improvements_v003/prepared/c_briggsae/CGC2/windows.csv')
NEAR25 = Path('data/prepared/scanner_sampling_v002_near/c_briggsae/CGC2/windows.csv')
ROOT = Path('results/residual_replication_v004')


def update(phase, next_action):
    m = json.loads((HERE/'manifest.json').read_text())
    m.update(phase=phase, next_action=next_action, elapsed_seconds=time.time()-1797484844)
    atomic(HERE/'manifest.json', m)
    atomic(HERE/'status.md', f'# Status\nPhase: {phase}\nNext exact action: {next_action}\n'
           f'Fits started: {m["fits_started"]}/4; remaining fit cap {4-m["fits_started"]}.\n'
           f'Elapsed seconds: {m["elapsed_seconds"]:.0f}. Deadline 15:20:44Z; cutoff 14:20:44Z.\n'
           'See manifest.json owned_jobs for live process group and log/state paths.\n'
           'No architecture work. Stop rather than retry inconclusive failures.\n')


def fit(root, name, seed, data):
    if time.time()+3000 > CUTOFF:
        raise RuntimeError('Insufficient fit plus evaluation time before finalization')
    m = json.loads((HERE/'manifest.json').read_text())
    assert m['fits_started'] < 4
    m['fits_started'] += 1
    atomic(HERE/'manifest.json', m)
    update(f'fit {name}', 'Finish bounded fit, then tune/assess without model selection')
    cmd = [sys.executable, 'scripts/train_cnn.py', '--train', '--features', str(data),
           '--output-dir', str(root/'models'), '--genome-id', 'c_briggsae', '--species-name',
           'Caenorhabditis briggsae', '--assembly-id', 'CGC2', '--model-version', name,
           '--architecture', 'residual', '--training-seed', str(seed), '--split-file',
           str(old.PILOT/'splits.json'), '--epochs', '20', '--patience', '4', '--learning-rate',
           '.001', '--batch-size', '128', '--cpu-threads', '1', '--device', 'mps',
           '--withhold-test', '--log-every', '1000']
    with (root/'commands.jsonl').open('a') as f: f.write(json.dumps(cmd)+'\n')
    start = time.monotonic()
    with (root/f'{name}.log').open('x') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    atomic(root/f'{name}_execution.json', {'seconds': time.monotonic()-start, 'returncode': result.returncode})
    result.check_returncode()
    return root/'models/c_briggsae/CGC2'/name


def assess(root, name, bundle, panel='assess', policy=None):
    old.PLAN = HERE
    if policy is None:
        _, policy = old.measure(bundle, 'tune', root/'scans'/name/'tune')
    rows, _ = old.measure(bundle, panel, root/'assessment'/name/panel, policy, True)
    return {'name': name, 'bundle': str(bundle), 'thresholds': str(root/'scans'/name/'tune/thresholds.json'),
            'metrics': rows, 'policy': policy, 'panel': panel}


def compare(root, baseline, candidate, repeat):
    def data(entry): return {r['label']: r for r in entry['metrics'] if r['stratum'] == 'all'}
    def regional(entry):
        path = root/'assessment'/entry['name']/entry['panel']/'regional_metrics.csv'
        return {(r['region_start'], r['label']): r for r in g.read_csv(path) if r['stratum'] == 'all'}
    return g.gates(data(baseline), data(candidate), regional(baseline), regional(candidate), repeat=repeat)


def timing(root, entries):
    simple = [dict(kind=e['name'], seed=e.get('seed', 0), bundle=e['bundle'], thresholds=e['thresholds']) for e in entries]
    old.timing(root, simple)
    values = json.loads((root/'timing.json').read_text())
    if any(v['median'] > values[0]['median']*1.1 for v in values[1:]):
        (root/'timing.json').rename(root/'timing_initial.json')
        old.timing(root, simple)


def controls(root):
    import pandas as pd
    frames = {name: t.load_training_table(path)[0] for name, path in
              [('legacy', old.LEGACY), ('quota125', QUOTA), ('quota25', NEAR25)]}
    positive_fields = ['sequence','label','chrom','strand','position']
    def positives(frame):
        return frame.loc[frame.label.ne('none'), positive_fields].sort_values(
            ['chrom','strand','position','label']).reset_index(drop=True)
    for frame in frames.values():
        pd.testing.assert_frame_equal(positives(frames['legacy']), positives(frame))
    # Union test guards prevent leakage against every source actually consulted.
    test = pd.concat([f.loc[f.chrom.eq('V')] for f in frames.values()]).drop_duplicates().reset_index(drop=True)
    val = frames['legacy'].loc[frames['legacy'].chrom.eq('X')].copy()
    val = val.loc[~val.sequence.isin(test.sequence)].reset_index(drop=True)
    datasets, audit, parts = {}, {}, {}
    for name, frame in frames.items():
        train = frame.loc[~frame.chrom.isin(['V', 'X'])]
        combined = pd.concat([train, val, test], ignore_index=True)
        splits = t.split_by_chromosome(combined, ['V'], ['X'])
        path = root/f'{name}_controlled.csv'
        combined.to_csv(path, index=False)
        datasets[name] = path
        parts[name] = splits
        source_splits = t.split_by_chromosome(frame, ['V'], ['X'])
        audit[name] = {'raw_train_rows': len(train), 'retained': {k: len(v) for k, v in splits.items()},
                       'original_policy_retained': {k: len(v) for k, v in source_splits.items()},
                       'retained_positive_rows': {k: len(positives(v)) for k, v in splits.items()},
                       'train_removed': len(train)-len(splits['train']), 'sha256': t.file_sha256(path)}
    validate_control_parts(parts)
    atomic(root/'controlled_cohorts.json', {'rows': audit, 'identical_validation_test': True,
            'identical_raw_positives': True, 'identical_train_positives': True,
            'union_test_rows': len(test), 'fixed_validation_rows': len(val),
            'guard': 'union V > fixed legacy X > source I-IV'})
    return datasets


def validate_control_parts(parts):
    import pandas as pd
    def positives(frame):
        return frame.loc[frame.label.ne('none'), ['sequence','label','chrom','strand','position']].sort_values(
            ['chrom','strand','position','label']).reset_index(drop=True)
    baseline = parts['legacy']
    for p in parts.values():
        for split in ('validation', 'test'):
            pd.testing.assert_frame_equal(baseline[split], p[split])
        pd.testing.assert_frame_equal(positives(baseline['train']), positives(p['train']))
        for a, b in [('train','validation'), ('train','test'), ('validation','test')]:
            assert not set(p[a].sequence) & set(p[b].sequence)


def main(stage):
    old.torch.set_num_threads(1)
    # Immutable data verified once during inspection, then required fit inputs checked.
    identities = json.loads((HERE/'identities.json').read_text())
    for p in (str(QUOTA), str(old.LEGACY), str(NEAR25)):
        assert t.file_sha256(p) == identities[p]['sha256']
    root = ROOT/stage
    root.mkdir(parents=True, exist_ok=False)
    update(stage, 'Execute frozen stage; preserve partial evidence on any failure')
    if stage == 'repeat':
        bundle = fit(root, 'quota_s73', 73, QUOTA)
        base = assess(root, 'baseline_s73', old.baseline(73))
        cand = assess(root, 'quota_s73', bundle)
        result = compare(root, base, cand, True)
        atomic(root/'gates.json', result)
        original = assess(root, 'original_s42', old.baseline(42))
        timing(root, [original, base, cand])
        atomic(root/'entries.json', [base, cand, original])
    elif stage == 'confirm':
        assert json.loads((ROOT/'repeat/gates.json').read_text())['passes']
        q101 = fit(root, 'quota_s101', 101, QUOTA)
        entries = []
        results = {}
        for seed, candidate in [(42, Path('results/residual_improvements_v003/models/c_briggsae/CGC2/quota_s42')),
                                (73, ROOT/'repeat/models/c_briggsae/CGC2/quota_s73'), (101, q101)]:
            base = assess(root, f'baseline_s{seed}', old.baseline(seed))
            cand = assess(root, f'quota_s{seed}', candidate)
            results[f'old_s{seed}'] = compare(root, base, cand, seed != 42)
            broad_b = assess(root, base['name'], old.baseline(seed), 'broader', base['policy'])
            broad_c = assess(root, cand['name'], candidate, 'broader', cand['policy'])
            results[f'broader_s{seed}'] = compare(root, broad_b, broad_c, False)
            entries.extend([base, cand, broad_b, broad_c])
        atomic(root/'gates.json', results)
        timing(root, [e for e in entries if e['panel'] == 'assess'])
        atomic(root/'entries.json', entries)
    else:
        assert not json.loads((ROOT/'repeat/gates.json').read_text())['passes']
        datasets = controls(root)
        entries = []
        for name, data in datasets.items():
            bundle = fit(root, f'controlled_{name}_s73', 73, data)
            entries.append(assess(root, name, bundle))
        atomic(root/'gates.json', {c['name']: compare(root, entries[0], c, False) for c in entries[1:]})
        original = assess(root, 'original_s42', old.baseline(42))
        timing(root, [original, *entries])
        atomic(root/'entries.json', entries)
    atomic(root/'completed.json', {'status': 'completed'})
    update(f'{stage} completed', 'Interpret frozen gates, then applicable branch or final verification')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['repeat','confirm','controls'], required=True)
    args = p.parse_args()
    main(args.stage)
