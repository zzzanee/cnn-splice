#!/usr/bin/env python3
"""Sequential four-species extension, gated on the completed within-species pilot.

No downloads, implicit split substitution, overwrites, resumption, or test selection.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_scanner_pilot import interval_rows, tree_bytes, validation_score
from train_cnn import file_sha256, write_json
from train_multi import read_table


def check_positive_sites(features, reference):
    """Every retained training positive must be an independently inferred annotation site."""
    with Path(reference).open() as handle:
        truth = {(row['chrom'], row['strand'], int(row['position']), row['label']) for row in csv.DictReader(handle)}
    counts = {'positives_checked': 0, 'mismatches': 0}
    with Path(features).open() as handle:
        for row in csv.DictReader(handle):
            if row['label'] != 'none':
                counts['positives_checked'] += 1
                if (row['chrom'], row['strand'], int(row['position']), row['label']) not in truth:
                    counts['mismatches'] += 1
    if counts['mismatches']:
        raise ValueError(f'Training positive anchors disagree with independent annotation: {counts}')
    return counts


def run(plan_path, root):
    plan = json.loads(plan_path.read_text())
    within = Path(plan['within_run'])
    if json.loads((within / 'manifest.json').read_text())['status'] != 'completed':
        raise ValueError('Do not scale before the first end-to-end pilot completes')
    species = plan['train'] + plan['validation'] + plan['test']
    if len(species) != len(set(species)) or len(plan['validation']) != 1 or len(plan['test']) != 1:
        raise ValueError('This pilot needs disjoint species and one validation/test source')
    records = {record['species_id']: record for record in read_table(Path(plan['table'])) if record['species_id'] in species}
    if set(records) != set(species):
        raise ValueError('Missing selected species')
    inventories = {}
    for name, record in records.items():
        inventory = json.loads((Path(plan['preflight_root']) / name / 'inventory.json').read_text())
        if inventory['status'] != 'passed' or inventory['assembly_id'] != record['assembly_id']:
            raise ValueError(f'Source preflight failed: {name}')
        for key in ('fasta', 'annotation'):
            if file_sha256(record[key + '_path']) != inventory[key + '_sha256']:
                raise ValueError(f'{name}: {key} changed after preflight')
            record[key + '_path'] = str(Path(record[key + '_path']).relative_to(Path.cwd()))
        inventories[name] = inventory
    prepared = {candidate['radius']: Path(f"{plan['prepared_root_prefix']}_w{candidate['radius']}") for candidate in plan['candidates']}
    if root.exists():
        raise FileExistsError('Choose a new output directory; no resume')
    # Only the declared within-pilot validation species may reuse verified prepared artifacts.
    for directory in prepared.values():
        for name in species:
            if name != plan['validation'][0] and (directory / name / records[name]['assembly_id']).exists():
                raise FileExistsError(f'New pooled source already exists: {directory / name}')
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    code = {str(path): file_sha256(path) for path in Path('scripts').glob('*.py')}
    manifest = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(), 'plan': str(plan_path), 'plan_sha256': file_sha256(plan_path),
                'table_sha256': file_sha256(plan['table']), 'code_sha256': code,
                'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'species_splits': {key: plan[key] for key in ('train', 'validation', 'test')},
                'commands': [], 'outputs': [], 'positive_audits': {}}
    existing_roots = [Path(path) for path in plan.get('budget_existing_roots', [])]
    roots = [root, within, *prepared.values(), *existing_roots]

    def save():
        write_json(root / 'manifest.json', manifest)

    def budget():
        if (time.monotonic() - started > plan['max_wall_hours'] * 3600
                or datetime.now(timezone.utc) >= datetime.fromisoformat(plan['latest_compute_stop_utc'])):
            raise RuntimeError('Wall-time budget reached; preserve the final four hours for tests/docs/commit')
        if shutil.disk_usage('.').free < plan['min_free_disk_gib'] * 1024**3:
            raise RuntimeError('Free-disk reserve reached')
        if tree_bytes(roots) > plan['max_new_artifacts_gib'] * 1024**3:
            raise RuntimeError('New-artifact budget reached')

    def command(name, args):
        if (file_sha256(plan_path) != manifest['plan_sha256'] or file_sha256(plan['table']) != manifest['table_sha256']
                or any(file_sha256(path) != digest for path, digest in code.items())):
            raise RuntimeError('Immutable code/plan/table changed')
        budget()
        log = root / (name + '.log')
        event = {'name': name, 'command': ['python', *map(str, args)], 'status': 'running', 'log': str(log),
                 'started_utc': datetime.now(timezone.utc).isoformat()}
        manifest['commands'].append(event)
        save()
        print(name, flush=True)
        before, peak = time.monotonic(), 0
        with log.open('x') as handle:
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
            child = subprocess.Popen([sys.executable, *map(str, args)], stdout=handle, stderr=subprocess.STDOUT, env=env)
            try:
                while child.poll() is None:
                    time.sleep(1)
                    rss = subprocess.run(['ps', '-o', 'rss=', '-p', str(child.pid)], capture_output=True, text=True).stdout.strip()
                    peak = max(peak, int(rss or 0) * 1024)
                    if peak > plan['max_process_rss_gib'] * 1024**3:
                        raise RuntimeError('Process RSS budget reached')
                    budget()
                event['returncode'] = child.returncode
                if child.returncode:
                    raise RuntimeError(f'{name} failed; see {log}')
                event['status'] = 'completed'
            except BaseException as error:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                event['status'], event['error'] = 'failed', f'{type(error).__name__}: {error}'
                raise
            finally:
                event['finished_utc'] = datetime.now(timezone.utc).isoformat()
                event['seconds'] = time.monotonic() - before
                event['sampled_peak_process_rss_bytes'] = peak
                event['log_sha256'] = file_sha256(log)
                save()

    def fit(candidate, seed):
        radius, architecture = candidate['radius'], candidate['architecture']
        tag = f'{architecture}_w{radius}_s{seed}'
        command('train_' + tag, ['scripts/train_multi.py', 'pooled', '--table', plan['table'], '--prepared-dir', prepared[radius],
                '--pool-id', 'animals4', '--train-species', *plan['train'], '--validation-species', *plan['validation'],
                '--test-species', *plan['test'], '--model-version', tag, '--output-dir', root / 'models', '--withhold-test',
                '--architecture', architecture, '--training-seed', seed, '--epochs', plan['epochs'], '--patience', plan['patience'],
                '--batch-size', plan['batch_size'], '--learning-rate', plan['learning_rate'], '--cpu-threads', plan['cpu_threads'],
                '--device', plan['device'], '--log-every', 1000])
        bundle, selection = root / 'models' / 'pooled' / 'animals4' / tag, root / ('validation_' + tag)
        name = plan['validation'][0]
        record = records[name]
        command('select_' + tag, ['scripts/evaluate_intervals.py', 'select', '--bundle', bundle,
                '--source-species', name, '--source-assembly', record['assembly_id'], '--fasta', record['fasta_path'],
                '--sites', within / f'reference_w{radius}' / 'sites.csv', '--intervals', root / 'validation_intervals.csv',
                '--output-dir', selection, '--device', plan['device'], '--batch-size', plan['batch_size']])
        result = dict(architecture=architecture, radius=radius, seed=seed, bundle=str(bundle), selection=str(selection),
                      validation_score=validation_score(selection / 'metrics.csv'))
        manifest['outputs'].append(result)
        save()
        return result

    save()
    try:
        # Deliberately conservative estimates, not measurements. Actual RSS/disk are monitored.
        validation = plan['validation'][0]
        baseline = inventories[validation]
        projected_disk = 0
        projected_rss = {}
        for radius, directory in prepared.items():
            baseline_root = Path(f"{plan.get('baseline_prepared_root_prefix', plan['prepared_root_prefix'])}_w{radius}")
            base = baseline_root / validation / records[validation]['assembly_id']
            db_bytes, csv_bytes = (base / 'annotation.gffdb').stat().st_size, (base / 'windows.csv').stat().st_size
            base_annotation = Path(records[validation]['annotation_path']).stat().st_size
            for name, record in records.items():
                csv_projection = csv_bytes * inventories[name]['unique_sites'] / baseline['unique_sites']
                projected_disk += db_bytes * Path(record['annotation_path']).stat().st_size / base_annotation + csv_projection
                projected_rss[f'{name}_w{radius}'] = 0.5 * 1024**3 + Path(record['fasta_path']).stat().st_size + 6 * csv_projection
        manifest['resource_projection'] = {'method': 'DB proportional to annotation bytes; CSV proportional to unique sites; RSS=0.5GiB+FASTA bytes+6*CSV; safety factor 1.2 on disk',
                                           'estimated_prepared_bytes': projected_disk * 1.2, 'estimated_prepare_rss_bytes': projected_rss}
        save()
        if projected_disk * 1.2 + tree_bytes([within, *existing_roots]) > plan['max_new_artifacts_gib'] * 1024**3:
            raise RuntimeError('Conservative disk projection exceeds budget; do not scale')
        if max(projected_rss.values()) > plan['max_process_rss_gib'] * 1024**3:
            raise RuntimeError('Conservative preparation RSS projection exceeds budget; do not scale')
        for split, record_key in [('validation', 'validation_record'), ('test', 'test_record')]:
            name = plan[split][0]
            chrom = plan[record_key]
            length = inventories[name]['fasta_records'][chrom]
            with (root / f'{split}_intervals.csv').open('x', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['chrom', 'start', 'end', 'strand'])
                writer.writerows(interval_rows(length, chrom, plan['interval_bases']))
        initial = []
        for candidate in plan['candidates']:
            radius = candidate['radius']
            for name in species:
                record = records[name]
                features = prepared[radius] / name / record['assembly_id'] / 'windows.csv'
                if name != validation or not features.exists():
                    command(f'prepare_{name}_w{radius}', ['scripts/train_multi.py', 'prepare', '--table', plan['table'],
                            '--prepared-dir', prepared[radius], '--species', name, '--window', radius, '--seed', plan['seed'],
                            '--hard-negative-fraction', plan['hard_negative_fraction']])
                    audit = root / f'audit_{name}_w{radius}'
                    command(f'audit_{name}_w{radius}', ['scripts/audit_training.py', '--features', features,
                            '--fasta', record['fasta_path'], '--output-dir', audit])
                    reference = root / f'reference_{name}_w{radius}'
                    command(f'reference_{name}_w{radius}', ['scripts/prepare_scan_reference.py', '--fasta', record['fasta_path'],
                            '--annotation', record['annotation_path'], '--audit', audit / 'audit.json',
                            '--transcript-feature', record.get('transcript_feature', 'mRNA'), '--output-dir', reference])
                    if file_sha256(reference / 'sites.csv') != inventories[name]['sites_sha256']:
                        raise RuntimeError(f'{name}: DB and independent reference truth differ')
                source_manifest = json.loads(features.with_name('manifest.json').read_text())
                if any(source_manifest['inputs'][key]['sha256'] != inventories[name][key + '_sha256'] for key in ('fasta', 'annotation')):
                    raise RuntimeError('Prepared source provenance changed')
                manifest['positive_audits'][f'{name}_w{radius}'] = check_positive_sites(features, Path(plan['preflight_root']) / name / 'sites.csv')
                save()
            initial.append(fit(candidate, plan['seed']))
        winner = max(initial, key=lambda item: item['validation_score'])
        write_json(root / 'configuration_selection.json', {'rule': plan['configuration_selection'], 'candidates': initial, 'winner': winner})
        finalists = [winner] + [fit(winner, seed) for seed in plan['final_seeds'] if seed != plan['seed']]
        selected = max(finalists, key=lambda item: (item['validation_score'], -item['seed']))
        bundle, selection = Path(selected['bundle']), Path(selected['selection'])
        frozen = {'created_utc': datetime.now(timezone.utc).isoformat(), 'rule': plan['representative_seed'], 'validation_results': finalists, 'selected': selected,
                  'model_sha256': file_sha256(bundle / 'model.ts'), 'metadata_sha256': file_sha256(bundle / 'metadata.json'),
                  'policy_sha256': file_sha256(selection / 'thresholds.json'), 'test_evaluated': False}
        write_json(root / 'frozen_selection.json', frozen)
        name = plan['test'][0]
        record = records[name]
        command('test_frozen', ['scripts/evaluate_intervals.py', 'test', '--bundle', bundle, '--source-species', name,
                '--source-assembly', record['assembly_id'], '--fasta', record['fasta_path'],
                '--sites', root / f"reference_{name}_w{selected['radius']}" / 'sites.csv',
                '--intervals', root / 'test_intervals.csv', '--thresholds', selection / 'thresholds.json',
                '--output-dir', root / 'test_frozen', '--device', plan['device'], '--batch-size', plan['batch_size']])
        if (file_sha256(bundle / 'model.ts') != frozen['model_sha256'] or file_sha256(bundle / 'metadata.json') != frozen['metadata_sha256']
                or file_sha256(selection / 'thresholds.json') != frozen['policy_sha256']):
            raise RuntimeError('Frozen model/policy changed')
        manifest['status'] = 'completed'
    except BaseException as error:
        manifest['status'], manifest['error'] = 'failed', f'{type(error).__name__}: {error}'
        raise
    finally:
        manifest['seconds'] = time.monotonic() - started
        manifest['output_bytes_including_within_and_prepared'] = tree_bytes(roots)
        save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.plan, args.output_dir)


if __name__ == '__main__':
    main()
