#!/usr/bin/env python3
"""Build a labeled dataset and train a CNN using the existing workflow modules."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import build_dataset, train_cnn
else:
    import build_dataset
    import train_cnn


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genome', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, required=True,
                        help='GFF3 content, regardless of filename extension; GFF2/GTF are not converted.')
    parser.add_argument('--genome-id', required=True)
    parser.add_argument('--species-name', required=True)
    parser.add_argument('--assembly-id', required=True)
    parser.add_argument('--model-version', required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--architecture', choices=['cnn', 'residual', 'bigru'], default='cnn')
    parser.add_argument('--training-seed', type=int, default=42)
    parser.add_argument('--window', type=int, default=40, help='Bases per side (40 produces 80 bases).')
    parser.add_argument('--seed', type=int, default=42, help='Dataset sampling seed; independent of --training-seed.')
    parser.add_argument('--hard-negative-fraction', type=float, default=0.5)
    parser.add_argument('--transcript-feature', default='mRNA')
    parser.add_argument('--exclude-chrom', action='append', default=[])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--prepare-only', action='store_true',
                        help='Build and inspect/split the dataset without training or exporting.')
    return parser.parse_args(argv)


def validate_gff3(path):
    """Check basic GFF3 syntax without guessing missing transcript relationships."""
    features = 0
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if line == '##FASTA':
                break
            if line.startswith('##gff-version'):
                if line.split()[1:] != ['3']:
                    raise ValueError('Only GFF3 is supported. Convert GFF2/GTF with a dedicated converter first.')
            if not line or line.startswith('#'):
                continue
            fields = line.split('\t')
            if len(fields) != 9 or (fields[8] != '.' and any(
                    '=' not in item for item in fields[8].split(';') if item)):
                raise ValueError(f'{path}:{number}: expected nine-column GFF3 with key=value attributes; '
                                 'GFF2/GTF conversion is not supported.')
            features += 1
    if not features:
        raise ValueError(f'No GFF3 features found in {path}.')


def run_pipeline(args):
    """Reuse dataset/training entry points; retain a manifest even after failures."""
    # Let the existing parsers supply defaults and validate their own settings.
    training_cli = []
    for name in ('genome_id', 'species_name', 'assembly_id', 'model_version', 'output_dir',
                 'device', 'epochs', 'patience', 'batch_size', 'learning_rate', 'cpu_threads', 'log_every',
                 'architecture', 'training_seed'):
        training_cli.extend(['--' + name.replace('_', '-'), str(getattr(args, name))])
    if not args.prepare_only:
        training_cli.append('--train')
    training = train_cnn.parse_args(training_cli)
    bundle_dir, run_dir = train_cnn.training_paths(training)
    pipeline_dir = bundle_dir.with_name(bundle_dir.name + '_pipeline')
    dataset_path = pipeline_dir / 'splice_dataset.csv'
    dataset_cli = ['--genome', str(args.genome.expanduser().resolve()),
                   '--annotation', str(args.annotation.expanduser().resolve()),
                   '--output', str(dataset_path), '--window', str(args.window),
                   '--seed', str(args.seed), '--hard-negative-fraction', str(args.hard_negative_fraction),
                   '--transcript-feature', args.transcript_feature,
                   '--species-id', args.genome_id, '--assembly-id', args.assembly_id, '--rebuild-db']
    for chrom in args.exclude_chrom:
        dataset_cli.extend(['--exclude-chrom', chrom])
    dataset = build_dataset.parse_args(dataset_cli)
    build_dataset.validate_args(dataset)
    validate_gff3(dataset.annotation)
    train_cnn.select_device(args.device)
    for path in (bundle_dir, run_dir, pipeline_dir):
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}. Choose a new model version.')
    training.features = dataset_path
    manifest = {
        'status': 'building_dataset',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'inputs': {name: {'path': str(path), 'sha256': train_cnn.file_sha256(path)}
                   for name, path in (('genome', dataset.genome), ('annotation', dataset.annotation))},
        'settings': {name: str(value) if isinstance(value, Path) else value
                     for name, value in vars(args).items()},
        'dataset_seed': args.seed,
        'training_seed': training.training_seed,
        'commands': {'dataset': ['build_dataset.py', *dataset_cli],
                     'training': ['train_cnn.py', *training_cli, '--features', str(dataset_path)]},
        'outputs': {'dataset': str(dataset_path), 'bundle': str(bundle_dir), 'run': str(run_dir)},
    }
    pipeline_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = pipeline_dir / 'manifest.json'

    def save_manifest():
        train_cnn.write_json(manifest_path, manifest)

    save_manifest()
    try:
        build_dataset.main(dataset)
        manifest['dataset_sha256'] = train_cnn.file_sha256(dataset_path)
        manifest['status'] = 'inspecting_dataset' if args.prepare_only else 'training'
        save_manifest()
        train_cnn.run_training(training)
        manifest['status'] = 'prepared' if args.prepare_only else 'complete'
    except BaseException as error:
        manifest['failed_stage'] = manifest['status']
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_manifest()
    print(f'Pipeline manifest: {manifest_path}')
    return manifest_path


def main(argv=None):
    return run_pipeline(parse_args(argv))


if __name__ == '__main__':
    main()
