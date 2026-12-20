#!/usr/bin/env python3
"""
File: train_multi.py
Description:
    Prepare reusable FASTA/GFF3 datasets, then train per-species CNNs with
    chromosome holdouts or one pooled CNN with explicit species holdouts.
Example:
    python scripts/train_multi.py prepare --table species.csv --prepared-dir data/prepared/v001
    python scripts/train_multi.py pooled --help
Output:
    Immutable species datasets and versioned model bundles with source provenance.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

if __package__:
    from . import build_dataset, build_model, train_cnn as trainer
else:
    import build_dataset
    import build_model
    import train_cnn as trainer


TABLE_COLUMNS = {'species_id', 'species_name', 'assembly_id', 'fasta_path',
                 'annotation_path', 'exclude_chroms'}


def read_table(path):
    """Read explicit identities and paths; relative paths are relative to the table."""
    path = path.expanduser().resolve()
    records = []
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not TABLE_COLUMNS <= set(reader.fieldnames or []):
            raise ValueError(f'Input table requires columns: {sorted(TABLE_COLUMNS)}')
        for number, row in enumerate(reader, 2):
            if None in row or any(row.get(key) is None for key in TABLE_COLUMNS):
                raise ValueError(f'{path}:{number}: malformed CSV row')
            record = {key: row[key].strip() for key in TABLE_COLUMNS}
            if row.get('transcript_feature'):
                record['transcript_feature'] = row['transcript_feature'].strip()
            if any(not record[key] for key in TABLE_COLUMNS - {'exclude_chroms'}):
                raise ValueError(f'{path}:{number}: required value is empty')
            trainer.training_paths(SimpleNamespace(
                genome_id=record['species_id'], assembly_id=record['assembly_id'],
                model_version='prepared', output_dir=Path('.')))
            for key in ('fasta_path', 'annotation_path'):
                source = Path(record[key]).expanduser()
                record[key] = str((path.parent / source).resolve())
            record['exclude_chroms'] = [value.strip() for value in record['exclude_chroms'].split(';')
                                        if value.strip()]
            records.append(record)
    ids = [record['species_id'] for record in records]
    if not records or len(ids) != len(set(ids)):
        raise ValueError('Input table must contain unique species IDs and at least one species.')
    return records


def select_records(records, species=None):
    available = {record['species_id'] for record in records}
    if species is None:
        return records
    if not species or len(species) != len(set(species)) or set(species) - available:
        raise ValueError('Selected species must be nonempty, unique, and present in the input table.')
    return [record for record in records if record['species_id'] in species]


def prepared_path(root, record):
    return root.expanduser().resolve() / record['species_id'] / record['assembly_id']


def manifest_record(record, directory):
    """Keep source identities relative to the prepared dataset when possible."""
    stored = dict(record)
    for key in ('fasta_path', 'annotation_path'):
        try:
            stored[key] = Path(os.path.relpath(record[key], directory)).as_posix()
        except ValueError:
            # Windows cannot express a relative path between different drives.
            stored[key] = record[key]
    return stored


def prepare(args, records):
    """Build reusable datasets without training or imposing chromosome holdouts.

    PARAMETERS
    ----------
    args : argparse.Namespace
        table, destination root, and dataset sampling settings
    records : list[dict]
        selected, validated input-table rows with explicit exclusions

    RAISES
    ------
    FileExistsError
        if any selected preparation directory already exists
    ValueError or RuntimeError
        if inputs are invalid or dataset sampling cannot complete; failures
        after directory creation retain a manifest and block accidental reuse
    """
    jobs = []
    # Preflight all selected inputs and destinations before processing any genome.
    for record in records:
        directory = prepared_path(args.prepared_dir, record)
        if directory.exists():
            raise FileExistsError(f'Prepared directory already exists: {directory}')
        cli = ['--genome', record['fasta_path'], '--annotation', record['annotation_path'],
               '--output', str(directory / 'windows.csv'), '--window', str(args.window),
               '--seed', str(args.seed), '--hard-negative-fraction', str(args.hard_negative_fraction),
               '--negative-policy', args.negative_policy,
               '--near-boundary-distance', str(args.near_boundary_distance),
               '--near-boundary-fraction', str(args.near_boundary_fraction),
               '--transcript-feature', args.transcript_feature or record.get('transcript_feature', 'mRNA'),
               '--species-id', record['species_id'], '--assembly-id', record['assembly_id']]
        for chrom in record['exclude_chroms']:
            cli.extend(['--exclude-chrom', chrom])
        dataset = build_dataset.parse_args(cli)
        build_dataset.validate_args(dataset)
        build_model.validate_gff3(dataset.annotation)
        jobs.append((record, directory, dataset, cli))
    for record, directory, dataset, cli in jobs:
        directory.mkdir(parents=True, exist_ok=False)
        manifest = {
            'status': 'preparing', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'species': manifest_record(record, directory), 'species_path_base': 'manifest',
            'table_sha256': trainer.file_sha256(args.table),
            'inputs': {name: {'path': str(path), 'sha256': trainer.file_sha256(path)}
                       for name, path in (('fasta', dataset.genome), ('annotation', dataset.annotation))},
            'settings': {'window': args.window, 'seed': args.seed,
                         'hard_negative_fraction': args.hard_negative_fraction,
                         'negative_policy': args.negative_policy,
                         'near_boundary_distance': args.near_boundary_distance,
                         'near_boundary_fraction': args.near_boundary_fraction,
                         'transcript_feature': dataset.transcript_feature},
            'mitochondrial_exclusions': {'method': 'explicit_only', 'record_ids': record['exclude_chroms']},
            'command': ['build_dataset.py', *cli],
        }
        manifest_path = directory / 'manifest.json'
        trainer.write_json(manifest_path, manifest)
        print(f"Preparing {record['species_id']}; explicit exclusions: {record['exclude_chroms']}")
        try:
            build_dataset.main(dataset)
            manifest['dataset_sha256'] = trainer.file_sha256(dataset.output)
            manifest['status'] = 'prepared'
        except BaseException as error:
            manifest['status'] = 'failed'
            manifest['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            trainer.write_json(manifest_path, manifest)


def prepared_source(root, record):
    """Verify provenance and integrity before reusing an immutable prepared CSV."""
    directory = prepared_path(root, record)
    path = directory / 'windows.csv'
    manifest = json.loads((directory / 'manifest.json').read_text())
    stored = dict(manifest['species'])
    if manifest.get('species_path_base') == 'manifest':
        for key in ('fasta_path', 'annotation_path'):
            stored[key] = str((directory / stored[key]).resolve())
    if manifest['status'] != 'prepared' or stored != record:
        raise ValueError(f'Preparation provenance does not match input table: {directory}')
    digest = trainer.file_sha256(path)
    if digest != manifest['dataset_sha256']:
        raise ValueError(f'Prepared dataset hash mismatch: {path}')
    return path, {'species_id': record['species_id'], 'species_name': record['species_name'],
                  'assembly_id': record['assembly_id'], 'path': str(path),
                  'sha256': digest, 'preparation': manifest}


def load_prepared(root, record):
    path, source = prepared_source(root, record)
    frame, length = trainer.load_training_table(path)
    for key in ('species_id', 'assembly_id'):
        if key not in frame or not frame[key].eq(record[key]).all():
            raise ValueError(f'Prepared rows have missing or incorrect {key}: {path}')
    return frame, length, source


def train_per_species(args, records):
    """Preflight all destinations, then run the unchanged chromosome-holdout workflow sequentially."""
    if args.split_file and len(records) != 1:
        raise ValueError('--split-file requires exactly one selected species.')
    jobs = []
    for record in records:
        training = training_args(args, record['species_id'], record['species_name'], record['assembly_id'])
        bundle_dir, run_dir = trainer.training_paths(training)
        for path in (bundle_dir, run_dir):
            if path.exists():
                raise FileExistsError(f'Output already exists: {path}. Choose a new model version.')
        training.features, source = prepared_source(args.prepared_dir, record)
        jobs.append((training, source, bundle_dir, run_dir))
    for training, source, bundle_dir, run_dir in jobs:
        trainer.run_training(training)
        trainer.write_json(run_dir / 'preparation.json', source)
        if bundle_dir.exists():
            trainer.write_json(bundle_dir / 'preparation.json', source)
    return [bundle_dir for _, _, bundle_dir, _ in jobs]


def validate_species_groups(groups, available):
    if len(available) < 3:
        raise ValueError('Pooled training needs at least three species.')
    assigned = []
    for name in ('train', 'validation', 'test'):
        species = groups[name]
        if not species or len(species) != len(set(species)):
            raise ValueError(f'{name} species must be nonempty and unique.')
        assigned.extend(species)
    if len(assigned) != len(set(assigned)):
        raise ValueError('Training, validation, and test species groups must be disjoint.')
    if set(assigned) - set(available):
        raise ValueError('Split species are missing from the input table.')


def split_by_species(frame, groups):
    """Remove exact overlap, retaining test over validation over training."""
    validate_species_groups(groups, frame.species_id.unique())
    if set(frame.species_id) != set(sum(groups.values(), [])):
        raise ValueError('Every pooled species must have an explicit split assignment.')
    trainer.validate_dataset(frame)  # Detect conflicting labels across species before filtering.
    splits = {name: frame.loc[frame.species_id.isin(species)].copy()
              for name, species in groups.items()}
    before = {name: partition.groupby('species_id').size().to_dict()
              for name, partition in splits.items()}
    splits['validation'] = splits['validation'].loc[
        ~splits['validation'].sequence.isin(splits['test'].sequence)].copy()
    splits['train'] = splits['train'].loc[
        ~splits['train'].sequence.isin(splits['test'].sequence)
        & ~splits['train'].sequence.isin(splits['validation'].sequence)].copy()
    removals = {}
    for name, partition in splits.items():
        if set(partition.species_id) != set(groups[name]):
            raise ValueError(f'{name}: overlap removal emptied a species dataset.')
        if set(partition.label) != set(trainer.LABEL_ORDER):
            raise ValueError(f'{name}: empty or missing labels after overlap removal.')
        after = partition.groupby('species_id').size().to_dict()
        removals[name] = {species: int(count - after.get(species, 0))
                          for species, count in before[name].items()}
    print('Exact-sequence overlap removals:', json.dumps(removals, sort_keys=True))
    return {name: partition.reset_index(drop=True) for name, partition in splits.items()}, removals


def balance_training(frame):
    """Keep the same number of rows per training species, without replacement."""
    counts = frame.groupby('species_id').size()
    count = int(counts.min())
    balanced = pd.concat([group.sample(n=count, random_state=trainer.RANDOM_SEED)
                          for _, group in frame.groupby('species_id', sort=True)], ignore_index=True)
    if set(balanced.label) != set(trainer.LABEL_ORDER):
        raise ValueError('Species balancing removed a training class; more training examples are required.')
    return balanced, {'method': 'equal_count_subsample_without_replacement',
                      'seed': trainer.RANDOM_SEED, 'rows_per_species': count,
                      'before': {species: int(value) for species, value in counts.items()},
                      'after': {species: count for species in counts.index}}


def training_args(args, genome_id, species_name, assembly_id):
    cli = ['--train', '--features', str(args.table), '--genome-id', genome_id,
           '--species-name', species_name, '--assembly-id', assembly_id,
           '--model-version', args.model_version, '--output-dir', str(args.output_dir)]
    for name in ('epochs', 'patience', 'batch_size', 'learning_rate', 'device', 'cpu_threads', 'log_every',
                 'architecture', 'training_seed', 'loss', 'focal_gamma'):
        cli.extend(['--' + name.replace('_', '-'), str(getattr(args, name))])
    if args.withhold_test:
        cli.append('--withhold-test')
    if args.save_epoch_weights:
        cli.append('--save-epoch-weights')
    if getattr(args, 'split_file', None):
        cli.extend(['--split-file', str(args.split_file)])
    return trainer.parse_args(cli)


def train_pooled(args, records):
    """Fit one CNN on training species and select weights on validation only.

    PARAMETERS
    ----------
    args : argparse.Namespace
        explicit species splits, pool identity, prepared root and training settings
    records : list[dict]
        validated input-table rows; unselected species are not loaded

    RETURNS
    -------
    pathlib.Path
        schema-1 bundle with aggregate/per-species held-out test metrics

    RAISES
    ------
    ValueError
        if species splits, provenance, lengths, labels or retained classes are invalid
    FileExistsError
        if a run or bundle already exists
    """
    groups = {'train': args.train_species, 'validation': args.validation_species,
              'test': args.test_species}
    validate_species_groups(groups, [record['species_id'] for record in records])
    records = select_records(records, sum(groups.values(), []))
    training = training_args(args, 'pooled', f'Pooled species group: {args.pool_id}', args.pool_id)
    bundle_dir, run_dir = trainer.training_paths(training)
    for path in (bundle_dir, run_dir):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}. Choose a new model version.')
    device = trainer.select_device(training.device)
    # shortcut: pooled tables stay in memory, use streaming if they outgrow available RAM.
    frames, sources, lengths = [], [], set()
    for record in records:
        frame, length, source = load_prepared(args.prepared_dir, record)
        # Preserve the original ID as well as an unambiguous species/assembly namespace.
        frame['source_chrom'] = frame.chrom
        frame['chrom'] = record['species_id'] + '/' + record['assembly_id'] + '/' + frame.chrom
        frames.append(frame)
        sources.append(source)
        lengths.add(length)
    if len(lengths) != 1:
        raise ValueError('Pooled datasets must have the same sequence length; prepare with the same --window.')
    length = lengths.pop()
    frame = pd.concat(frames, ignore_index=True)
    splits, removals = split_by_species(frame, groups)
    splits['train'], balancing = balance_training(splits['train'])
    provenance = {'sources': sources, 'species_splits': groups, 'overlap_removals': removals,
                  'balancing': balancing, 'training_seed': training.training_seed,
                  'table': {'path': str(args.table.resolve()), 'sha256': trainer.file_sha256(args.table)}}
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = trainer.setup_logger(run_dir)
    trainer.seed_training(training.cpu_threads, training.training_seed)
    loaders = trainer.make_loaders(splits, length, training.batch_size)
    inputs, _ = next(iter(loaders['validation']))
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(training).items()}
    trainer.write_json(run_dir / 'run_config.json', {**config, 'device': str(device),
                        'model_construction': trainer.model_spec(training.architecture, length), **provenance})
    # Only the training and validation loaders enter checkpoint selection.
    model, history, best_val_f1 = trainer.train_cnn(
        length, loaders['train'], loaders['validation'], training, device, run_dir, logger)
    holdouts = {name: sorted(splits[name].chrom.unique().tolist()) for name in ('validation', 'test')}
    if training.withhold_test:
        provenance['test_evaluated'] = False
        trainer.export_bundle(model, history, best_val_f1, training, bundle_dir, frame, splits,
                              holdouts, {'test_evaluated': False}, pd.DataFrame(columns=['label']),
                              inputs[:8], pooled_provenance=provenance)
        print(f'Exported pooled model without test scoring: {bundle_dir}')
        return bundle_dir
    truth, scores = trainer.collect_probabilities(model, loaders['test'], device)
    aggregate, per_class = trainer.classification_metrics(truth, scores)
    summary = {'model': f'pooled/{args.pool_id}/{args.model_version}',
               'accuracy': aggregate['accuracy'], 'macro_f1': aggregate['macro_f1_all']}
    species_metrics = []
    for species in groups['test']:
        selected = splits['test'].species_id.eq(species).to_numpy()
        metrics, classes = trainer.classification_metrics(truth[selected], scores[selected])
        species_metrics.append({'species_id': species,
                                'assembly_id': splits['test'].loc[selected, 'assembly_id'].iloc[0],
                                'rows': int(selected.sum()), **metrics,
                                'per_class': classes.astype(object).where(pd.notna(classes), None).to_dict('records')})
    provenance['per_species_test_metrics'] = species_metrics
    trainer.write_json(run_dir / 'test_metrics.json', {'aggregate': summary, 'per_species': species_metrics})
    trainer.plot_confusion(truth, scores, summary['model'], run_dir / 'test_confusion_matrix.png')
    holdouts = {name: sorted(splits[name].chrom.unique().tolist()) for name in ('validation', 'test')}
    trainer.export_bundle(model, history, best_val_f1, training, bundle_dir, frame, splits,
                          holdouts, summary, per_class, inputs[:8], pooled_provenance=provenance)
    trainer.write_json(bundle_dir / 'test_metrics.json', {'aggregate': summary, 'per_species': species_metrics})
    print(f'Exported one pooled model: {bundle_dir}')
    return bundle_dir


def add_training_options(parser):
    parser.add_argument('--withhold-test', action='store_true', help='Export without scoring tests; use during model selection.')
    parser.add_argument('--architecture', choices=['cnn', 'residual', 'bigru'], default='cnn')
    parser.add_argument('--training-seed', type=int, default=42)
    parser.add_argument('--loss', choices=['cross-entropy', 'focal'], default='cross-entropy')
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument('--save-epoch-weights', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--model-version', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--log-every', type=int, default=100)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    preparation = modes.add_parser('prepare', help='Build reusable datasets; do not train.')
    preparation.add_argument('--window', type=int, default=40, help='Bases per side; default 40 = 80 bases.')
    preparation.add_argument('--seed', type=int, default=42)
    preparation.add_argument('--hard-negative-fraction', type=float, default=0.5)
    preparation.add_argument('--negative-policy', choices=('legacy', 'near-boundary'), default='legacy')
    preparation.add_argument('--near-boundary-distance', type=int, default=160)
    preparation.add_argument('--near-boundary-fraction', type=float, default=0.25)
    preparation.add_argument('--transcript-feature', help='Override table transcript_feature (default mRNA). Comma-separated types.')
    preparation.add_argument('--species', nargs='+', help='Species IDs to prepare; default: all table rows.')
    pooled = modes.add_parser('pooled', help='Train ONE model with explicit species holdouts.')
    pooled.add_argument('--pool-id', required=True, help='Group identity, e.g. mammals.')
    pooled.add_argument('--train-species', nargs='+', required=True)
    pooled.add_argument('--validation-species', nargs='+', required=True)
    pooled.add_argument('--test-species', nargs='+', required=True)
    add_training_options(pooled)
    per_species = modes.add_parser('per-species', help='Train one model per species, sequentially.')
    per_species.add_argument('--species', nargs='+', help='Species IDs to train; default: all table rows.')
    per_species.add_argument('--split-file', type=Path, help='Frozen chromosome assignments; use with one selected species.')
    add_training_options(per_species)
    for mode in (preparation, pooled, per_species):
        mode.add_argument('--table', type=Path, required=True)
        mode.add_argument('--prepared-dir', type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = read_table(args.table)
    if args.mode == 'prepare':
        return prepare(args, select_records(records, args.species))
    if args.mode == 'per-species':
        return train_per_species(args, select_records(records, args.species))
    return train_pooled(args, records)


if __name__ == '__main__':
    main()
