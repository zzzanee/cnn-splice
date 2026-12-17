#!/usr/bin/env python3
"""Run the predeclared, bounded within-species pilot sequentially; never resume or overwrite.

The five-species pooled experiment remains blocked by source preflight failures.
This runner consumes a passed independent preflight and an immutable JSON plan.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from train_cnn import file_sha256, write_json


def validation_score(path):
    with Path(path).open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['strategy'] == 'exhaustive'
                and row['profile'] == 'balanced' and row['stratum'] == 'all']
    if len(rows) != 2 or {row['label'] for row in rows} != {'donor', 'acceptor'}:
        raise ValueError('Need both validation classes')
    return sum(float(row['f1_all_annotated']) for row in rows) / 2


def interval_rows(length, chrom, bases):
    start = max(1, length // 2 - bases // 2 + 1)
    end = min(length, start + bases - 1)
    return [[chrom, start, end, strand] for strand in ('+', '-')]


def tree_bytes(roots):
    return sum(path.stat().st_size for root in roots if root.exists()
               for path in root.rglob('*') if path.is_file())


def run(plan_path, root):
    plan = json.loads(plan_path.read_text())
    inventory_path = Path(plan['preflight'])
    inventory = json.loads(inventory_path.read_text())
    if inventory['status'] != 'passed' or inventory['species_id'] != plan['species'] or inventory['assembly_id'] != plan['assembly']:
        raise ValueError('Plan needs a passed matching independent species preflight')
    from train_multi import read_table
    record = next(item for item in read_table(Path(plan['table'])) if item['species_id'] == plan['species'])
    for key, path in [('fasta', record['fasta_path']), ('annotation', record['annotation_path'])]:
        if file_sha256(path) != inventory[f'{key}_sha256']:
            raise ValueError(f'{key} changed since independent preflight')
    for key in ('fasta_path', 'annotation_path'):
        record[key] = str(Path(record[key]).relative_to(Path.cwd()))
    prepared = {item['radius']: Path(f"{plan['prepared_root_prefix']}_w{item['radius']}") for item in plan['candidates']}
    if root.exists() or any((path / plan['species'] / plan['assembly']).exists() for path in prepared.values()):
        raise FileExistsError('Output or prepared species already exists; copy plan with new immutable paths, never resume')
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    code = {str(path): file_sha256(path) for path in sorted(Path('scripts').glob('*.py'))}
    manifest = {'status': 'running', 'plan': str(plan_path), 'plan_sha256': file_sha256(plan_path),
                'table_sha256': file_sha256(plan['table']), 'preflight_sha256': file_sha256(inventory_path),
                'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'code_sha256': code, 'seed': plan['seed'], 'commands': [], 'outputs': [],
                'split': {name: plan[name] for name in ('train', 'validation', 'test')}}
    write_json(root / 'manifest.json', manifest)

    def unchanged():
        if file_sha256(plan_path) != manifest['plan_sha256'] or file_sha256(plan['table']) != manifest['table_sha256']:
            raise RuntimeError('Immutable plan/table changed')
        if any(file_sha256(path) != digest for path, digest in code.items()):
            raise RuntimeError('Code changed during experiment; stop rather than mix implementations')

    def budget():
        if time.monotonic() - started > plan['max_wall_hours'] * 3600:
            raise RuntimeError('Wall-time budget exceeded')
        if shutil.disk_usage('.').free < plan['min_free_disk_gib'] * 1024**3:
            raise RuntimeError('Free-disk reserve reached')
        if tree_bytes([root, *prepared.values()]) > plan['max_new_artifacts_gib'] * 1024**3:
            raise RuntimeError('New-artifact budget exceeded')

    def command(name, arguments):
        unchanged()
        budget()
        log = root / f'{name}.log'
        event = {'name': name, 'command': ['python', *map(str, arguments)], 'status': 'running', 'log': str(log)}
        manifest['commands'].append(event)
        write_json(root / 'manifest.json', manifest)
        before = time.monotonic()
        peak = 0
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        print(name, flush=True)
        with log.open('x') as handle:
            child = subprocess.Popen([sys.executable, *map(str, arguments)], stdout=handle, stderr=subprocess.STDOUT, env=env)
            try:
                while child.poll() is None:
                    time.sleep(1)
                    rss = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)], capture_output=True, text=True).stdout.strip()
                    peak = max(peak, int(rss or 0) * 1024)
                    if peak > plan['max_process_rss_gib'] * 1024**3:
                        raise RuntimeError('Process RSS budget exceeded')
                    budget()
                event['returncode'] = child.returncode
                if child.returncode:
                    raise RuntimeError(f'{name} failed; inspect {log}')
                event['status'] = 'completed'
            except BaseException as error:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                event['status'] = 'failed'
                event['error'] = f'{type(error).__name__}: {error}'
                raise
            finally:
                event['seconds'] = time.monotonic() - before
                event['sampled_peak_process_rss_bytes'] = peak
                event['log_sha256'] = file_sha256(log)
                write_json(root / 'manifest.json', manifest)

    def train_and_select(candidate, seed):
        radius, architecture = candidate['radius'], candidate['architecture']
        tag = f'{architecture}_w{radius}_s{seed}'
        command('train_' + tag, ['scripts/train_multi.py', 'per-species', '--table', plan['table'],
                '--prepared-dir', prepared[radius], '--species', plan['species'], '--split-file', root / 'splits.json',
                '--output-dir', root / 'models', '--model-version', tag, '--withhold-test',
                '--architecture', architecture, '--training-seed', seed, '--epochs', plan['epochs'],
                '--patience', plan['patience'], '--learning-rate', plan['learning_rate'], '--batch-size', plan['batch_size'],
                '--cpu-threads', plan['cpu_threads'], '--device', plan['device'], '--log-every', 1000])
        bundle = root / 'models' / plan['species'] / plan['assembly'] / tag
        selection = root / ('validation_' + tag)
        command('select_' + tag, ['scripts/evaluate_intervals.py', 'select', '--bundle', bundle,
                '--fasta', record['fasta_path'], '--sites', root / f'reference_w{radius}' / 'sites.csv',
                '--intervals', root / 'validation_intervals.csv', '--output-dir', selection,
                '--batch-size', plan['batch_size'], '--device', plan['device']])
        result = dict(candidate, seed=seed, bundle=str(bundle), selection=str(selection),
                      validation_score=validation_score(selection / 'metrics.csv'))
        manifest['outputs'].append(result)
        write_json(root / 'manifest.json', manifest)
        return result

    try:
        # Accelerator correctness and a bounded batch-128 forward/backward pilot precede preparation.
        command('hardware', ['-c', '''import torch,time,json,resource,sys
from scripts import train_cnn as t
t.seed_training(1); d=t.select_device(sys.argv[1]); rows=[]
for architecture,length in [('cnn',80),('residual',320)]:
 m=t.make_model(architecture,length).eval(); x=torch.randn(128,4,length)
 with torch.no_grad(): expected=m(x)
 m=m.to(d)
 with torch.no_grad(): actual=m(x.to(d)).cpu()
 torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)
 m.train(); start=time.perf_counter()
 for _ in range(4):
  m.zero_grad(); y=m(x.to(d)); y.square().mean().backward()
 if d.type=='mps': torch.mps.synchronize()
 assert torch.isfinite(y).all() and all(torch.isfinite(p.grad).all() for p in m.parameters())
 rows.append(dict(architecture=architecture,length=length,batch=128,forward_backward_windows_per_second=512/(time.perf_counter()-start)))
print(json.dumps(dict(check='PASS',rows=rows,peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
''', plan['device']])
        write_json(root / 'splits.json', {name: plan[name] for name in ('test', 'validation')})
        for split in ('validation', 'test'):
            rows = []
            for chrom in plan[split]:
                rows.extend(interval_rows(inventory['fasta_records'][chrom], chrom, plan['interval_bases']))
            with (root / f'{split}_intervals.csv').open('x', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['chrom', 'start', 'end', 'strand'])
                writer.writerows(rows)
        initial = []
        for candidate in plan['candidates']:
            radius = candidate['radius']
            command(f'prepare_w{radius}', ['scripts/train_multi.py', 'prepare', '--table', plan['table'],
                    '--prepared-dir', prepared[radius], '--species', plan['species'], '--window', radius,
                    '--seed', plan['seed'], '--hard-negative-fraction', plan['hard_negative_fraction']])
            features = prepared[radius] / plan['species'] / plan['assembly'] / 'windows.csv'
            audit = root / f'audit_w{radius}'
            command(f'audit_w{radius}', ['scripts/audit_training.py', '--features', features, '--fasta', record['fasta_path'],
                    '--split-file', root / 'splits.json', '--output-dir', audit])
            command(f'reference_w{radius}', ['scripts/prepare_scan_reference.py', '--fasta', record['fasta_path'],
                    '--annotation', record['annotation_path'], '--audit', audit / 'audit.json',
                    '--transcript-feature', record.get('transcript_feature', 'mRNA'), '--output-dir', root / f'reference_w{radius}'])
            # Independently parsed annotation truth must match the released DB-based utility exactly.
            reference = root / f'reference_w{radius}' / 'sites.csv'
            if file_sha256(reference) != inventory['sites_sha256']:
                raise RuntimeError('DB-derived reference differs from independent exon-parent preflight')
            initial.append(train_and_select(candidate, plan['seed']))
        winner = max(initial, key=lambda item: item['validation_score'])
        write_json(root / 'configuration_selection.json', {'rule': plan['configuration_selection'], 'candidates': initial, 'winner': winner})
        finalists = [winner] + [train_and_select(winner, seed) for seed in plan['final_seeds'] if seed != plan['seed']]
        selected = max(finalists, key=lambda item: (item['validation_score'], -item['seed']))
        bundle, selection = Path(selected['bundle']), Path(selected['selection'])
        frozen = {'rule': plan['representative_seed'], 'validation_results': finalists, 'selected': selected,
                  'model_sha256': file_sha256(bundle / 'model.ts'), 'metadata_sha256': file_sha256(bundle / 'metadata.json'),
                  'policy_sha256': file_sha256(selection / 'thresholds.json'), 'test_evaluated': False}
        write_json(root / 'frozen_selection.json', frozen)
        command('test_frozen', ['scripts/evaluate_intervals.py', 'test', '--bundle', bundle, '--fasta', record['fasta_path'],
                '--sites', root / f"reference_w{selected['radius']}" / 'sites.csv', '--intervals', root / 'test_intervals.csv',
                '--thresholds', selection / 'thresholds.json', '--output-dir', root / 'test_frozen',
                '--batch-size', plan['batch_size'], '--device', plan['device']])
        for path, key in [(bundle / 'model.ts', 'model_sha256'), (bundle / 'metadata.json', 'metadata_sha256'),
                          (selection / 'thresholds.json', 'policy_sha256')]:
            if file_sha256(path) != frozen[key]:
                raise RuntimeError('Frozen model or policy changed')
        # Exercise the user-facing thresholded FASTA CLI on the same already-opened test region.
        command('scan_smoke', ['scripts/scan_cnn.py', '--bundle', bundle, '--fasta', record['fasta_path'],
                '--intervals', root / 'test_intervals.csv', '--thresholds', selection / 'thresholds.json',
                '--output-dir', root / 'scan_smoke', '--device', plan['device'], '--batch-size', plan['batch_size']])
        manifest['status'] = 'completed'
    except BaseException as error:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        manifest['seconds'] = time.monotonic() - started
        manifest['output_bytes'] = tree_bytes([root, *prepared.values()])
        write_json(root / 'manifest.json', manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.plan, args.output_dir)


if __name__ == '__main__':
    main()
