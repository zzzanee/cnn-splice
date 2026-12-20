#!/usr/bin/env python3
"""Bounded c_elegans comparison, not a general hyperparameter-search engine.

Run from the repository root. Every invocation requires a new output directory.
The saved manifest declares the plan before preparation or training starts.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.parse import unquote

try:
    import resource
except ImportError:  # Unavailable on Windows; memory telemetry is optional.
    resource = None

from Bio import SeqIO
import numpy as np
import pandas as pd
import torch

if __package__:
    from . import build_dataset, train_cnn as trainer
else:
    import build_dataset
    import train_cnn as trainer

RADII = [20, 40, 80, 160]
ARCHITECTURES = ['cnn', 'residual', 'bigru']
SEEDS = [42, 73, 101]


def verify_annotation(frame, path):
    """Check submitted positive introns against gaps of GFF3 mRNA exons."""
    transcripts, exons = set(), defaultdict(list)
    with Path(path).open() as handle:
        for line in handle:
            if line.startswith('#') or not line.strip():
                continue
            fields = line.rstrip().split('\t')
            if len(fields) != 9:
                raise ValueError('Expected nine-column GFF3.')
            if fields[2] not in ('mRNA', 'exon'):
                continue
            attrs = dict(item.split('=', 1) for item in fields[8].split(';') if '=' in item)
            if fields[2] == 'mRNA':
                transcripts.add(unquote(attrs['ID']))
            else:
                for parent in attrs.get('Parent', '').split(','):
                    exons[unquote(parent)].append((fields[0], fields[6], int(fields[3]), int(fields[4])))
    introns = set()
    for transcript in transcripts:
        ordered = sorted(exons[transcript], key=lambda exon: exon[2])
        for left, right in zip(ordered, ordered[1:]):
            if left[:2] != right[:2]:
                raise ValueError('Exon chromosome/strand differs within transcript.')
            if right[2] - 1 > left[3] + 1:
                introns.add((*left[:2], left[3] + 1, right[2] - 1))
    positives = frame.loc[frame.label.ne('none')]
    for row in positives.itertuples():
        if (row.chrom, row.strand, int(row.intron_start), int(row.intron_end)) not in introns:
            raise ValueError(f'Positive intron not supported by annotation: {row.Index}')
        expected = (row.intron_start if row.strand == '+' else row.intron_end) if row.label == 'donor' else (
            row.intron_end if row.strand == '+' else row.intron_start)
        if row.position != expected:
            raise ValueError(f'Positive anchor differs from annotation: {row.Index}')
    return {'verified_positive_rows': len(positives), 'unique_annotated_introns': len(introns)}


def counts(frame):
    return {str(key): int(value) for key, value in frame.groupby(
        ['label', 'negative_type'], dropna=False).size().items()}


def window_cohort(frame, genome, radii, holdouts):
    """One eligible cohort; drop the union of conflicts/overlaps at every radius."""
    radii = sorted(set(radii))
    if not radii or any(type(w) is not int or w < 1 for w in radii):
        raise ValueError('Radii must be positive integers.')
    trainer.validate_dataset(frame)
    original_radius = len(frame.sequence.iloc[0]) // 2
    largest = []
    for row in frame.itertuples():
        record = genome[row.chrom]
        original = build_dataset.get_window(record, int(row.position), row.strand, original_radius)
        if original != row.sequence:
            raise ValueError(f'Original sequence does not match FASTA at source row {row.Index}')
        largest.append(build_dataset.get_window(record, int(row.position), row.strand, max(radii)))
    cohort = frame.copy()
    cohort['source_row'] = np.arange(len(frame))
    cohort['sequence'] = largest
    valid = cohort.sequence.str.len().eq(2 * max(radii)) & cohort.sequence.str.fullmatch('[ACGT]+')
    cohort = cohort.loc[valid].copy()
    eligible = cohort.copy()
    tables, remove = {}, set()
    for radius in radii:
        table = cohort.copy()
        start = max(radii) - radius
        table['sequence'] = table.sequence.str.slice(start, start + 2 * radius)
        # Shorter contexts can create conflicting labels absent at the original radius.
        conflicts = table.groupby('sequence').label.nunique()
        conflict_rows = table.sequence.isin(conflicts.index[conflicts.gt(1)])
        remove.update(table.loc[conflict_rows, 'source_row'])
        clean = table.loc[~conflict_rows]
        partitions = trainer.split_by_chromosome(clean, holdouts['test'], holdouts['validation'])
        retained = set(pd.concat(partitions.values()).source_row)
        remove.update(set(table.source_row) - retained)
        tables[radius] = table
    tables = {radius: table.loc[~table.source_row.isin(remove)].reset_index(drop=True)
              for radius, table in tables.items()}
    for table in tables.values():
        trainer.validate_dataset(table)
        partitions = trainer.split_by_chromosome(table, holdouts['test'], holdouts['validation'])
        assert sum(map(len, partitions.values())) == len(table)
    return tables, {'before': counts(frame), 'largest_window_eligible': counts(eligible),
                    'retained': counts(next(iter(tables.values()))),
                    'invalid_largest_context_rows': int((~valid).sum()),
                    'union_conflict_or_overlap_rows': len(remove),
                    'negative_resampling': False}


def stratified_ids(frame, target):
    """One fixed proportional sample retaining label and negative category composition."""
    fraction = min(1.0, target / len(frame))
    return set(frame.groupby(['label', 'negative_type'], dropna=False, group_keys=False).sample(
        frac=fraction, random_state=42).source_row)


def select_best(results):
    """Selection explicitly accepts validation fields only, never test metrics."""
    return max(results, key=lambda row: row['validation_macro_f1'])


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    trainer.write_json(temporary, value)
    temporary.replace(path)


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def benchmark(model, length, device):
    """Warm inference timing, batch 128; process peak RSS is not model-only RAM."""
    inputs = torch.randn(128, 4, length, device=device)
    model = model.to(device).eval()
    with torch.inference_mode():
        for _ in range(3):
            model(inputs)
        synchronize(device)
        start = time.monotonic()
        for _ in range(10):
            model(inputs)
        synchronize(device)
    result = {'inference_windows_per_second': 1280 / (time.monotonic() - start),
              'benchmark_batch_size': 128, 'benchmark_device': str(device)}
    if device.type == 'mps':
        result['mps_current_allocated_bytes'] = torch.mps.current_allocated_memory()
        result['mps_driver_allocated_bytes'] = torch.mps.driver_allocated_memory()
    return result


def prepare(root, inputs, old_bundle):
    columns = ['sequence', 'label', 'chrom', 'strand', 'position', 'intron_start', 'intron_end', 'negative_type']
    frame = pd.read_csv(inputs['features'], usecols=columns, dtype={'chrom': str})
    trainer.validate_dataset(frame)
    negatives = frame.loc[frame.label.eq('none')]
    if set(negatives.negative_type) != {'background', 'hard_donor_gt', 'hard_acceptor_ag'}:
        raise ValueError('Expected all three known negative categories.')
    for category, start, motif in [('hard_donor_gt', 40, 'GT'), ('hard_acceptor_ag', 39, 'AG')]:
        if not negatives.loc[negatives.negative_type.eq(category), 'sequence'].str.slice(start, start + 2).eq(motif).all():
            raise ValueError(f'Original hard-negative motif mismatch: {category}')
    annotation = verify_annotation(frame, inputs['annotation'])
    old = json.loads((old_bundle / 'metadata.json').read_text())
    holdouts = {name: old['training'][name + '_chromosomes'] for name in ('test', 'validation')}
    trainer.write_json(root / 'splits.json', holdouts)
    genome = SeqIO.to_dict(SeqIO.parse(inputs['fasta'], 'fasta'))
    tables, changes = window_cohort(frame, genome, RADII, holdouts)
    first = tables[RADII[0]]
    first['species_id'], first['assembly_id'] = 'c_elegans', 'WBcel235'
    splits = trainer.split_by_chromosome(first, holdouts['test'], holdouts['validation'])
    train_ids = stratified_ids(splits['train'], 24000)
    val_ids = stratified_ids(splits['validation'], 12000)
    test_ids = set(splits['test'].source_row)
    datasets = {}
    for radius, table in tables.items():
        table['species_id'], table['assembly_id'] = 'c_elegans', 'WBcel235'
        full = root / f'windows_w{radius}.csv'
        table.to_csv(full, index=False)
        screen = root / f'screen_w{radius}.csv'
        sampled = table.loc[table.source_row.isin(train_ids | val_ids | test_ids)]
        sampled.to_csv(screen, index=False)
        datasets[str(radius)] = {
            'full': {'path': str(full), 'sha256': trainer.file_sha256(full)},
            'screen': {'path': str(screen), 'sha256': trainer.file_sha256(screen)},
            'full_counts': counts(table), 'screen_counts': counts(sampled)}
    cohort_path = root / 'cohort.csv'
    first.drop(columns='sequence').to_csv(cohort_path, index=False)
    provenance = {'annotation_verification': annotation, 'cohort_changes': changes,
                  'cohort_sha256': trainer.file_sha256(cohort_path),
                  'split_sha256': trainer.file_sha256(root / 'splits.json'),
                  'split_assignments': holdouts, 'sampling_seed': 42, 'datasets': datasets,
                  'original_provenance': 'Incomplete; anchors verified against supplied FASTA and GFF3, not resampled.',
                  'prior_test_use': 'NC_003283.11 already used in cnn_poc_v001 and README results; not independent.'}
    trainer.write_json(root / 'provenance.json', provenance)
    return provenance


def run_trial(root, stage, architecture, radius, seed, provenance, deadline, device, epochs):
    name = f'{stage}_{architecture}_w{radius}_s{seed}'
    dataset = provenance['datasets'][str(radius)]['screen' if stage == 'screen' else 'full']
    args = trainer.parse_args(['--train', '--validation-only', '--features', dataset['path'],
        '--output-dir', str(root / 'models'), '--model-version', name,
        '--architecture', architecture, '--training-seed', str(seed), '--device', device,
        '--split-file', str(root / 'splits.json'), '--epochs', str(epochs), '--patience', '3',
        '--batch-size', '128', '--log-every', '1000'])
    _, directory = trainer.training_paths(args)
    command = [sys.executable, str(Path(trainer.__file__).resolve())]
    for key, value in vars(args).items():
        if value is None or value is False:
            continue
        command.append('--' + key.replace('_', '-'))
        if value is not True:
            command.append(str(value))
    status = {'name': name, 'stage': stage, 'architecture': architecture, 'radius': radius, 'seed': seed,
              'command': command, 'status': 'running', 'run_dir': str(directory),
              'dataset_sha256': dataset['sha256'], 'provenance_sha256': trainer.file_sha256(root / 'provenance.json')}
    atomic_json(root / 'active_trial.json', status)
    started = time.monotonic()
    try:
        with (root / f'{name}.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=max(1, deadline - time.monotonic()))
        trainer.write_json(directory / 'experiment_provenance.json', {
            'provenance_sha256': status['provenance_sha256'],
            'manifest': str(root / 'manifest.json'), 'sources': provenance})
        metrics = json.loads((directory / 'validation_metrics.json').read_text())
        status.update(status='complete', validation_macro_f1=metrics['best_validation_macro_f1'],
                      parameter_count=metrics['parameter_count'], epochs=metrics['epochs'],
                      training_seconds=metrics['training_seconds'], wall_seconds=time.monotonic() - started)
        model = torch.jit.load(str(directory / 'validation_model.ts'))
        status.update(benchmark(model, 2 * radius, trainer.select_device(device)))
        status['child_peak_rss_bytes'] = None
        if resource is not None:
            value = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            # macOS reports bytes; Linux reports KiB. Maximum across completed children.
            status['child_peak_rss_bytes'] = value * (1 if sys.platform == 'darwin' else 1024)
    except BaseException as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(root / f'{name}.json', status)
        atomic_json(root / 'active_trial.json', status)
    return status


def final_test(root, row, provenance, device):
    """Called only after frozen_selection.json exists; no training or reselection."""
    if not (root / 'frozen_selection.json').is_file():
        raise RuntimeError('Freeze selection before accessing test metrics.')
    directory = Path(row['run_dir'])
    config = json.loads((directory / 'run_config.json').read_text())
    args = argparse.Namespace(**config)
    args.features = Path(args.features)
    args.output_dir = Path(args.output_dir)
    frame, length = trainer.load_training_table(args.features)
    holdouts = provenance['split_assignments']
    splits = trainer.split_by_chromosome(frame, holdouts['test'], holdouts['validation'])
    loaders = trainer.make_loaders(splits, length, args.batch_size)
    selected_device = trainer.select_device(device)
    model = torch.jit.load(str(directory / 'validation_model.ts'), map_location=selected_device)
    truth, scores = trainer.collect_probabilities(model, loaders['test'], selected_device)
    metrics, per_class = trainer.classification_metrics(truth, scores)
    summary = {'model': args.model_version, **metrics,
               'per_class': per_class.astype(object).where(pd.notna(per_class), None).to_dict('records'),
               'test_status': 'previously used development holdout, not independent'}
    trainer.write_json(directory / 'test_metrics.json', summary)
    per_class.to_csv(directory / 'test_per_class.csv', index=False)
    pd.crosstab(pd.Series(truth, name='true'), pd.Series(scores.argmax(1), name='predicted'),
                dropna=False).reindex(index=range(3), columns=range(3), fill_value=0).to_csv(directory / 'test_confusion_matrix.csv')
    trainer.plot_confusion(truth, scores, args.model_version, directory / 'test_confusion_matrix.png')
    # Reconstruct only for export; bundle consumers use the normal scripted artifact loader.
    eager = trainer.make_model(args.architecture, length)
    eager.load_state_dict(model.state_dict())
    bundle, _ = trainer.training_paths(args)
    inputs, _ = next(iter(loaders['validation']))
    trainer.export_bundle(eager.eval(), pd.read_csv(directory / 'training_history.csv'),
                          row['validation_macro_f1'], args, bundle, frame, splits, holdouts,
                          summary, per_class, inputs[:8])
    trainer.write_json(bundle / 'experiment_provenance.json', {
        'provenance': provenance, 'frozen_selection_sha256': trainer.file_sha256(root / 'frozen_selection.json')})
    return {'run': row['name'], 'bundle': str(bundle), **summary}


def report(root, results, final=None):
    table = pd.DataFrame(results)
    table.to_csv(root / 'experiments.csv', index=False)
    lines = ['# c_elegans architecture/window comparison', '',
             'Selection: validation macro F1 only. Radii are half-lengths, not total lengths.',
             'Screening uses one fixed category-stratified training/validation subset; finalists use the full retained cohort.',
             'The test chromosome was already used during earlier development. It is not independent.', '',
             '## Validation results', '',
             '|Stage|Architecture|Radius|Seed|Macro F1|Parameters|Epochs|Training seconds|Windows/s|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in results:
        lines.append(f"|{row['stage']}|{row['architecture']}|{row['radius']}|{row['seed']}|{row['validation_macro_f1']:.5f}|{row['parameter_count']}|{row['epochs']}|{row['training_seconds']:.1f}|{row['inference_windows_per_second']:.0f}|")
    repeated = table.loc[table.stage.eq('finalist')]
    if not repeated.empty:
        summaries = repeated.groupby(['architecture', 'radius']).validation_macro_f1.agg(['count', 'mean', 'std', 'min', 'max'])
        summaries.to_csv(root / 'seed_summary.csv')
        lines.extend(['', '## Repeated-seed validation summary', '', '```', summaries.to_string(), '```'])
    if final:
        trainer.write_json(root / 'final_test_results.json', final)
        winner = json.loads((root / 'frozen_selection.json').read_text())['winner']
        lines.extend(['', f"**Best tested configuration:** {winner['architecture']}, radius {winner['radius']} "
                      f"({2 * winner['radius']} bases), selected by repeated-seed validation mean.",
                      'This compares combined architecture/window settings, not architecture alone.',
                      '', '## Frozen final test results', '',
                      '|Run|Macro F1|Accuracy|', '|---|---:|---:|'])
        for row in final:
            lines.append(f"|{row['run']}|{row['macro_f1_all']:.5f}|{row['accuracy']:.5f}|")
        lines.extend(['', '|Run|Class|Precision|Recall|F1|Average precision|', '|---|---|---:|---:|---:|---:|'])
        for row in final:
            for item in row['per_class']:
                ap = item['average_precision']
                ap_text = f'{ap:.5f}' if ap is not None else 'undefined'
                lines.append(f"|{row['run']}|{item['class']}|{item['precision']:.5f}|{item['recall']:.5f}|{item['f1']:.5f}|{ap_text}|")
        lines.extend(['', 'Normal bundles and confusion matrices are in the corresponding `models/c_elegans/WBcel235/` bundle/run directories.',
                      'Full precision metrics and bundle paths: `final_test_results.json`.'])
    changes = json.loads((root / 'provenance.json').read_text())['cohort_changes']
    lines.extend(['', '## Cohort changes', '', '|Label/category|Original|Eligible at radius 160|Retained everywhere|', '|---|---:|---:|---:|'])
    for category, count in changes['before'].items():
        lines.append(f"|{category}|{count}|{changes['largest_window_eligible'].get(category, 0)}|{changes['retained'].get(category, 0)}|")
    lines.extend(['', f"Removed {changes['invalid_largest_context_rows']} invalid largest-context rows, then the union of "
                  f"{changes['union_conflict_or_overlap_rows']} conflict/overlap rows. No negative resampling.",
                  '', '## Memory observations', '',
                  (f"Maximum completed-child peak RSS: {table.child_peak_rss_bytes.max() / 1024**3:.2f} GiB."
                   if table.child_peak_rss_bytes.notna().any() else 'Completed-child peak RSS: unavailable on this platform.'),
                  f"MPS inference snapshots: maximum allocated {table.get('mps_current_allocated_bytes', pd.Series([0])).max() / 1024**2:.1f} MiB; "
                  f"maximum driver allocation {table.get('mps_driver_allocated_bytes', pd.Series([0])).max() / 1024**2:.1f} MiB.",
                  'Per-run observations are in `experiments.csv`; these are not isolated training-device peaks.',
                  '', '## Measurement and evidence limits', '',
        '- Throughput: synthetic one-hot batch 128, three warmups and ten timed batches; synchronized accelerator, no CSV/encoding time.',
        '- Child peak RSS is the cumulative maximum across trainer subprocesses, not isolated per-model memory. MPS snapshots are allocated/driver bytes after inference, not training peaks; unified memory overlaps RSS.',
        '- One fixed learning rate (0.001), batch size (128), and preset per architecture. Equal screening epochs and finalist early-stopping limits; no exhaustive tuning.',
        '- Screening uses 24k training / 12k validation targets sampled proportionally by label and negative category, rounding per category. Test rows are never sampled or scored for screening.',
        '- Historical negative sampling seed and original build command are unknown. No negatives are replaced; filtering changes counts as recorded above. Larger windows retain the original negative anchors/exclusion policy; they do not impose a new radius-sized exclusion zone.',
        '- Repeated seeds test training variability only. One organism and previously used chromosome holdouts do not establish universal superiority, whole-genome scanning accuracy, or cross-species transfer.',
        '- TorchScript is deprecated upstream; the installed Python 3.14 stack warns, although round-trip tests pass.'])
    (root / 'report.md').write_text('\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    args = parser.parse_args(argv)
    args.device = str(trainer.select_device(args.device))
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 4 * 3600
    inputs = {key: Path('data/c_elegans') / name for key, name in (
        ('features', 'features.csv'), ('fasta', 'genome.fna'), ('annotation', 'annotation.gff3'))}
    old_bundle = Path('artifacts/c_elegans/WBcel235/cnn_poc_v001')
    manifest = {'status': 'preparing', 'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(),
        'budget': {'wall_hours': 4, 'new_disk_gib': 8, 'parallel_training_jobs': 1},
        'plan': {'architectures': ARCHITECTURES, 'radii': RADII, 'selection_metric': 'validation_macro_f1',
                 'screen': {'seed': 42, 'epochs': 3, 'train_target': 24000, 'validation_target': 12000},
                 'finalists': 'best screen configuration plus cnn radius 40 baseline',
                 'repeat_seeds': SEEDS, 'max_epochs': 12, 'patience': 3,
                 'learning_rate': 0.001, 'batch_size': 128, 'cpu_threads': 1,
                 'freeze_rule': 'highest repeated-seed mean validation F1; select highest-validation seed per configuration for test/export',
                 'stopping': 'stop on failure, four-hour deadline, or eight-GiB disk limit; never extend automatically'},
        'inputs': {key: {'path': str(path.resolve()), 'sha256': trainer.file_sha256(path)} for key, path in inputs.items()},
        'old_bundle_metadata_sha256': trainer.file_sha256(old_bundle / 'metadata.json'),
        'code': {'git_commit': trainer.git_revision(),
                 'sha256': {name: trainer.file_sha256(Path(__file__).with_name(name)) for name in
                            ['compare_architectures.py', 'train_cnn.py', 'build_dataset.py']}},
        'machine': {'platform': platform.platform(), 'torch': str(torch.__version__), 'device': args.device,
                    'cpu_count': os.cpu_count(), 'ram_bytes': int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True)) if sys.platform == 'darwin' else os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') if hasattr(os, 'sysconf') else None,
                    'free_disk_bytes': __import__('shutil').disk_usage(root).free},
        'prior_test_use': 'NC_003283.11 previously evaluated in cnn_poc_v001; not a fresh test.'}
    atomic_json(root / 'manifest.json', manifest)
    results = []

    def check_budget():
        if time.monotonic() >= deadline:
            raise TimeoutError('Declared four-hour budget exhausted.')
        if sum(path.stat().st_size for path in root.rglob('*') if path.is_file()) >= 8 * 1024**3:
            raise RuntimeError('Declared eight-GiB disk budget exhausted.')

    def trial(stage, architecture, radius, seed, epochs):
        check_budget()
        manifest.update(status=stage, active=f'{architecture}_w{radius}_s{seed}')
        atomic_json(root / 'manifest.json', manifest)
        row = run_trial(root, stage, architecture, radius, seed, provenance, deadline, args.device, epochs)
        results.append(row)
        report(root, results)
        return row

    try:
        trainer.seed_training(1)
        provenance = prepare(root, inputs, old_bundle)
        # Real-device forward/backward smoke tests before any expensive run.
        device = trainer.select_device(args.device)
        for architecture in ARCHITECTURES:
            model = trainer.make_model(architecture, 320).to(device)
            model(torch.randn(2, 4, 320, device=device)).square().mean().backward()
            del model
        manifest['smoke_tests'] = 'all three architectures forward/backward at radius 160 on requested device'
        for architecture in ARCHITECTURES:
            for radius in RADII:
                trial('screen', architecture, radius, 42, 3)
        winner = select_best([{'architecture': r['architecture'], 'radius': r['radius'],
                              'validation_macro_f1': r['validation_macro_f1']} for r in results])
        finalists = list(dict.fromkeys([(winner['architecture'], winner['radius']), ('cnn', 40)]))
        trainer.write_json(root / 'screen_selection.json', {'winner': winner, 'finalists': finalists})
        repeated = []
        for architecture, radius in finalists:
            for seed in SEEDS:
                repeated.append(trial('finalist', architecture, radius, seed, 12))
        means = [{'architecture': architecture, 'radius': radius,
                  'validation_macro_f1': float(np.mean([r['validation_macro_f1'] for r in repeated
                      if (r['architecture'], r['radius']) == (architecture, radius)]))}
                 for architecture, radius in finalists]
        selected = select_best(means)
        frozen = [select_best([r for r in repeated if (r['architecture'], r['radius']) == config])
                  for config in finalists]
        trainer.write_json(root / 'frozen_selection.json', {'winner': selected, 'means': means,
                           'test_runs': frozen, 'test_metrics_used_for_selection': False})
        final = []
        for row in frozen:
            check_budget()
            final.append(final_test(root, row, provenance, args.device))
        report(root, results, final)
        manifest.update(status='complete', winner=selected)
    except BaseException as error:
        manifest.update(status='failed_or_interrupted', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(root / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
