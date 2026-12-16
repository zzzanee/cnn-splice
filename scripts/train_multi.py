#!/usr/bin/env python3
"""Prepare reusable species datasets and train separate or pooled splice-site CNNs."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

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


def prepare(args, records):
    """Use the existing builder and GFF3 check, without imposing chromosome holdouts."""
    jobs = []
    # Preflight all selected inputs and destinations before processing any genome.
    for record in records:
        directory = prepared_path(args.prepared_dir, record)
        if directory.exists():
            raise FileExistsError(f'Prepared directory already exists: {directory}')
        cli = ['--genome', record['fasta_path'], '--annotation', record['annotation_path'],
               '--output', str(directory / 'windows.csv'), '--window', str(args.window),
               '--seed', str(args.seed), '--hard-negative-fraction', str(args.hard_negative_fraction),
               '--transcript-feature', args.transcript_feature,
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
            'species': record, 'table_sha256': trainer.file_sha256(args.table),
            'inputs': {name: {'path': str(path), 'sha256': trainer.file_sha256(path)}
                       for name, path in (('fasta', dataset.genome), ('annotation', dataset.annotation))},
            'settings': {'window': args.window, 'seed': args.seed,
                         'hard_negative_fraction': args.hard_negative_fraction,
                         'transcript_feature': args.transcript_feature},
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


def load_prepared(root, record):
    """Verify provenance and integrity before reusing an immutable prepared CSV."""
    directory = prepared_path(root, record)
    path = directory / 'windows.csv'
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'prepared' or manifest['species'] != record:
        raise ValueError(f'Preparation provenance does not match input table: {directory}')
    digest = trainer.file_sha256(path)
    if digest != manifest['dataset_sha256']:
        raise ValueError(f'Prepared dataset hash mismatch: {path}')
    frame, length = trainer.load_training_table(path)
    for key in ('species_id', 'assembly_id'):
        if key not in frame or not frame[key].eq(record[key]).all():
            raise ValueError(f'Prepared rows have missing or incorrect {key}: {path}')
    return frame, length, {'species_id': record['species_id'], 'species_name': record['species_name'],
                           'assembly_id': record['assembly_id'], 'path': str(path),
                           'sha256': digest, 'preparation': manifest}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    preparation = modes.add_parser('prepare', help='Build reusable datasets; do not train.')
    preparation.add_argument('--window', type=int, default=40, help='Bases per side; default 40 = 80 bases.')
    preparation.add_argument('--seed', type=int, default=42)
    preparation.add_argument('--hard-negative-fraction', type=float, default=0.5)
    preparation.add_argument('--transcript-feature', default='mRNA')
    preparation.add_argument('--species', nargs='+', help='Species IDs to prepare; default: all table rows.')
    for mode in (preparation,):
        mode.add_argument('--table', type=Path, required=True)
        mode.add_argument('--prepared-dir', type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = select_records(read_table(args.table), args.species)
    return prepare(args, records)


if __name__ == '__main__':
    main()
