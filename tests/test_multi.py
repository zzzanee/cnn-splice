"""Small, offline checks for reusable species datasets and pooled training."""

import csv
import json
from pathlib import Path
import random
import shutil

import pandas as pd
import pytest

from scripts import train_multi as multi


@pytest.fixture
def inputs(tmp_path):
    records = []
    for index, species in enumerate(('alpha', 'beta', 'gamma', 'delta')):
        directory = tmp_path / f'{species}, reference'
        directory.mkdir()
        rng = random.Random(100 + index)
        genome = directory / 'genome.fa'
        sequences = {chrom: ''.join(rng.choices('ACGT', k=2000))
                     for chrom in ('001', '002', '003', 'MT')}
        sequences['001'] = sequences['001'][:200] + 'N' + sequences['001'][201:]
        genome.write_text(''.join(f'>{chrom}\n{sequence}\n' for chrom, sequence in sequences.items()))
        annotation = directory / 'annotation.gff'
        lines = ['##gff-version 3']
        for chrom in sequences:
            for ident, strand, start in (('plus', '+', 101), ('minus', '-', 601)):
                ident = chrom + ident
                lines.extend([
                    f'{chrom}\ttest\tmRNA\t{start}\t{start + 299}\t.\t{strand}\t.\tID={ident}',
                    f'{chrom}\ttest\texon\t{start}\t{start + 99}\t.\t{strand}\t.\tParent={ident}',
                    f'{chrom}\ttest\texon\t{start + 200}\t{start + 299}\t.\t{strand}\t.\tParent={ident}',
                ])
        annotation.write_text('\n'.join(lines) + '\n')
        records.append({'species_id': species, 'species_name': f'Synthetic, {species}',
                        'assembly_id': '001', 'fasta_path': str(genome.relative_to(tmp_path)),
                        'annotation_path': str(annotation.relative_to(tmp_path)), 'exclude_chroms': 'MT'})
    table = tmp_path / 'species.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return table, tmp_path / 'prepared'


@pytest.fixture
def prepared(inputs):
    table, root = inputs
    multi.main(['prepare', '--table', str(table), '--prepared-dir', str(root), '--window', '8'])
    return table, root


def test_prepare_and_reuse_preserves_ids_exclusions_and_balance(prepared):
    table, root = prepared
    records = multi.read_table(table)
    assert len(records) == 4
    for record in records:
        frame, length, source = multi.load_prepared(root, record)
        assert length == 16
        assert set(frame.chrom) == {'001', '002', '003'}
        assert frame.species_id.eq(record['species_id']).all()
        assert frame.assembly_id.eq('001').all()
        assert frame.sequence.str.fullmatch('[ACGT]+').all()
        assert len(frame) == 22  # One N-containing donor skipped, MT excluded.
        assert frame.label.eq('none').sum() == frame.label.ne('none').sum()
        assert source['preparation']['mitochondrial_exclusions']['record_ids'] == ['MT']
        assert source['preparation']['inputs']['fasta']['sha256']
        assert source['preparation']['settings']['seed'] == 42
        assert source['sha256'] == multi.trainer.file_sha256(Path(source['path']))
    original = (root / 'alpha/001/windows.csv').read_bytes()
    with pytest.raises(FileExistsError, match='already exists'):
        multi.main(['prepare', '--table', str(table), '--prepared-dir', str(root), '--window', '8'])
    assert (root / 'alpha/001/windows.csv').read_bytes() == original
    # No overwrite of the underlying builder output, even outside the orchestrator.
    with pytest.raises(FileExistsError, match='Dataset already exists'):
        multi.build_dataset.main(multi.build_dataset.parse_args([
            '--genome', records[0]['fasta_path'], '--annotation', records[0]['annotation_path'],
            '--output', str(root / 'alpha/001/windows.csv')]))


def test_prepare_near_policy_records_settings_and_complete_truth(inputs):
    table, root = inputs
    multi.main(['prepare', '--table', str(table), '--prepared-dir', str(root),
                '--species', 'alpha', '--window', '8', '--negative-policy', 'near-boundary',
                '--near-boundary-distance', '12'])
    directory = root / 'alpha/001'
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['settings']['negative_policy'] == 'near-boundary'
    assert manifest['settings']['near_boundary_distance'] == 12
    audit = json.loads((directory / 'windows.sampling.json').read_text())
    assert audit['truth_anchors'] == 12  # Includes the one ambiguous positive filtered out.
    assert sum(r['count'] for r in audit['counts'] if r['category'] == 'near_boundary') == 3
    assert all(r['chrom'] != 'MT' for r in audit['counts'])
    assert not any(r['distance_to_truth'] == '0' and r['category'] not in ('donor', 'acceptor')
                   for r in audit['counts'])


def test_prepared_hash_and_identity_are_checked(prepared):
    table, root = prepared
    record = multi.read_table(table)[0]
    altered = dict(record, exclude_chroms=[])
    with pytest.raises(ValueError, match='provenance'):
        multi.load_prepared(root, altered)
    path = root / 'alpha/001/windows.csv'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        multi.load_prepared(root, record)


def test_prepared_dataset_survives_relocation(prepared, tmp_path):
    table, root = prepared
    moved = tmp_path / 'moved checkout'
    moved.mkdir()
    for path in (table, root, *(table.parent / f'{name}, reference'
                               for name in ('alpha', 'beta', 'gamma', 'delta'))):
        shutil.move(str(path), moved / path.name)
    records = multi.read_table(moved / table.name)
    for record in records:
        frame, _, source = multi.load_prepared(moved / root.name, record)
        assert len(frame) == 22
        assert source['preparation']['species_path_base'] == 'manifest'
        assert not Path(source['preparation']['species']['fasta_path']).is_absolute()
    altered = dict(records[0], fasta_path=str(moved / 'other.fa'))
    with pytest.raises(ValueError, match='provenance'):
        multi.load_prepared(moved / root.name, altered)


def test_legacy_preparation_manifest_still_loads(prepared):
    table, root = prepared
    record = multi.read_table(table)[0]
    path = root / 'alpha/001/manifest.json'
    manifest = json.loads(path.read_text())
    manifest.pop('species_path_base')
    manifest['species'] = record
    path.write_text(json.dumps(manifest))
    assert len(multi.load_prepared(root, record)[0]) == 22


def test_gff2_rejected_before_processing(inputs):
    table, root = inputs
    record = multi.read_table(table)[0]
    Path(record['annotation_path']).write_text('##gff-version 2\n')
    with pytest.raises(ValueError, match='GFF3'):
        multi.main(['prepare', '--table', str(table), '--prepared-dir', str(root)])
    assert not root.exists()


@pytest.fixture
def pooled_frame():
    rng = random.Random(99)
    return pd.DataFrame([
        {'species_id': species, 'assembly_id': '001', 'chrom': f'{species}/001/001',
         'source_chrom': '001', 'strand': '+', 'position': 9, 'label': label,
         'sequence': ''.join(rng.choices('ACGT', k=16))}
        for species in ('alpha', 'beta', 'gamma', 'delta')
        for label in multi.trainer.LABEL_ORDER for _ in range(2)])


def test_species_splits_remove_overlaps_in_priority_order(pooled_frame):
    groups = {'train': ['alpha', 'beta'], 'validation': ['gamma'], 'test': ['delta']}
    shared_test = pooled_frame[pooled_frame.species_id.eq('delta')].iloc[0].to_dict()
    shared_val = pooled_frame[pooled_frame.species_id.eq('gamma')].iloc[1].to_dict()
    extras = [dict(shared_test, species_id='alpha', chrom='alpha/001/001'),
              dict(shared_test, species_id='gamma', chrom='gamma/001/001'),
              dict(shared_val, species_id='beta', chrom='beta/001/001')]
    frame = pd.concat([pooled_frame, pd.DataFrame(extras)], ignore_index=True)
    splits, removals = multi.split_by_species(frame, groups)
    assert removals == {'train': {'alpha': 1, 'beta': 1}, 'validation': {'gamma': 1}, 'test': {'delta': 0}}
    assert {key: len(part) for key, part in splits.items()} == {'train': 12, 'validation': 6, 'test': 6}
    for left, right in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        assert not set(splits[left].sequence) & set(splits[right].sequence)
        assert not set(splits[left].species_id) & set(splits[right].species_id)
        assert not set(splits[left].chrom) & set(splits[right].chrom)


@pytest.mark.parametrize('groups,available,message', [
    ({'train': ['alpha'], 'validation': ['beta'], 'test': ['gamma']}, ['alpha', 'beta'], 'three species'),
    ({'train': [], 'validation': ['beta'], 'test': ['gamma']}, ['alpha', 'beta', 'gamma'], 'nonempty'),
    ({'train': ['alpha'], 'validation': ['alpha'], 'test': ['gamma']}, ['alpha', 'beta', 'gamma'], 'disjoint'),
    ({'train': ['alpha'], 'validation': ['beta'], 'test': ['unknown']}, ['alpha', 'beta', 'gamma'], 'missing'),
    ({'train': ['alpha', 'alpha'], 'validation': ['beta'], 'test': ['gamma']},
     ['alpha', 'beta', 'gamma'], 'unique'),
])
def test_invalid_species_splits_fail_early(inputs, monkeypatch, groups, available, message):
    table, root = inputs
    records = [record for record in multi.read_table(table) if record['species_id'] in available]
    args = multi.parse_args(['pooled', '--table', str(table), '--prepared-dir', str(root),
                             '--pool-id', 'tiny', '--model-version', 'v001',
                             '--train-species', *(groups['train'] or ['placeholder']),
                             '--validation-species', *groups['validation'], '--test-species', *groups['test']])
    args.train_species = groups['train']
    monkeypatch.setattr(multi, 'load_prepared', lambda *a: pytest.fail('must fail before reading datasets'))
    with pytest.raises(ValueError, match=message):
        multi.train_pooled(args, records)


def test_conflicting_sequences_fail_before_overlap_removal(pooled_frame):
    groups = {'train': ['alpha', 'beta'], 'validation': ['gamma'], 'test': ['delta']}
    pooled_frame.loc[0, 'sequence'] = pooled_frame.iloc[-1].sequence
    assert pooled_frame.loc[0, 'label'] != pooled_frame.iloc[-1].label
    with pytest.raises(ValueError, match='conflicting labels'):
        multi.split_by_species(pooled_frame, groups)


@pytest.mark.parametrize('empty_species', [False, True])
def test_overlap_removal_cannot_empty_species_or_classes(pooled_frame, empty_species):
    groups = {'train': ['alpha', 'beta'], 'validation': ['gamma'], 'test': ['delta']}
    source = pooled_frame.loc[pooled_frame.species_id.eq('delta')]
    selected = pooled_frame.species_id.eq('alpha' if empty_species else 'gamma')
    if not empty_species:
        selected &= pooled_frame.label.eq('donor')
        source = source.loc[source.label.eq('donor')]
    pooled_frame.loc[selected, 'sequence'] = source.sequence.to_numpy()
    with pytest.raises(ValueError, match='emptied a species|missing labels'):
        multi.split_by_species(pooled_frame, groups)


def test_species_balancing_uses_training_only(pooled_frame):
    groups = {'train': ['alpha', 'beta'], 'validation': ['gamma'], 'test': ['delta']}
    splits, _ = multi.split_by_species(pooled_frame, groups)
    large = splits['train'].loc[splits['train'].species_id.eq('alpha')]
    train = pd.concat([splits['train'], large, large], ignore_index=True)
    validation, test = splits['validation'].copy(), splits['test'].copy()
    balanced, method = multi.balance_training(train)
    assert method['before'] == {'alpha': 18, 'beta': 6}
    assert method['after'] == {'alpha': 6, 'beta': 6}
    assert balanced.groupby('species_id').size().to_dict() == method['after']
    pd.testing.assert_frame_equal(balanced, multi.balance_training(train)[0])
    pd.testing.assert_frame_equal(validation, splits['validation'])
    pd.testing.assert_frame_equal(test, splits['test'])


def pooled_cli(table, root, output, version='mammals_v001'):
    return ['pooled', '--table', str(table), '--prepared-dir', str(root), '--output-dir', str(output),
            '--pool-id', 'mammals', '--model-version', version, '--device', 'cpu', '--epochs', '1',
            '--train-species', 'alpha', 'beta', '--validation-species', 'gamma', '--test-species', 'delta']


@pytest.mark.parametrize('architecture', ['cnn', 'residual', 'bigru'])
def test_pooled_trains_one_model_and_exports_provenance(prepared, tmp_path, monkeypatch, architecture):
    table, root = prepared
    records = multi.read_table(table)
    by_species = {record['species_id']: set(multi.load_prepared(root, record)[0].sequence)
                  for record in records}
    original_train = multi.trainer.train_cnn
    calls = []

    def train(length, train_loader, val_loader, *args):
        calls.append(True)
        assert set(train_loader.dataset.sequences) <= by_species['alpha'] | by_species['beta']
        assert set(val_loader.dataset.sequences) == by_species['gamma']
        assert not set(train_loader.dataset.sequences) & by_species['delta']
        return original_train(length, train_loader, val_loader, *args)

    monkeypatch.setattr(multi.trainer, 'train_cnn', train)
    output = tmp_path / 'artifacts'
    bundle = multi.main(pooled_cli(table, root, output) + ['--architecture', architecture])
    assert len(calls) == 1
    assert bundle == output / 'pooled/mammals/mammals_v001'
    assert len(list(output.rglob('model.ts'))) == 1
    model, info = multi.trainer.load_bundle(bundle, multi.trainer.select_device('cpu'))
    assert info['schema_version'] == 1
    assert info['model_type'] == 'pooled'
    assert info['model_construction']['name'] == architecture
    assert info['output']['calibrated'] is False
    sources = info['dataset']['sources']
    assert {source['species_id'] for source in sources} == set(by_species)
    for source in sources:
        assert source['sha256'] == multi.trainer.file_sha256(Path(source['path']))
        assert source['assembly_id'] == '001'
    pooled = info['pooled_training']
    assert pooled['species_splits'] == {'train': ['alpha', 'beta'], 'validation': ['gamma'], 'test': ['delta']}
    assert pooled['balancing']['after'] == {'alpha': 22, 'beta': 22}
    assert pooled['training_seed'] == 42
    assert pooled['per_species_test_metrics'][0]['species_id'] == 'delta'
    assert pooled['per_species_test_metrics'][0]['rows'] == 22
    assert len(pooled['per_species_test_metrics'][0]['per_class']) == 3
    assert info['test_metrics']['macro_f1'] >= 0
    assert set(info['training']['train_chromosomes']) == {
        f'{species}/001/{chrom}' for species in ('alpha', 'beta') for chrom in ('001', '002', '003')}
    assert info['training']['validation_chromosomes'] == ['gamma/001/001', 'gamma/001/002', 'gamma/001/003']
    assert (bundle / 'test_metrics.json').is_file()
    scores = multi.trainer.score_sequences(model, [next(iter(by_species['delta']))], 16, 4,
                                           multi.trainer.select_device('cpu'))
    assert scores.shape == (1, 3)
    original = (bundle / 'metadata.json').read_bytes()
    with pytest.raises(FileExistsError, match='already exists'):
        multi.main(pooled_cli(table, root, output))
    assert (bundle / 'metadata.json').read_bytes() == original
    assert len(calls) == 1
    (output / 'pooled/mammals/blocked_run').mkdir()
    with pytest.raises(FileExistsError, match='already exists'):
        multi.main(pooled_cli(table, root, output, 'blocked'))


@pytest.mark.parametrize('change,message', [('length', 'same sequence length'), ('conflict', 'conflicting labels')])
def test_pooled_data_errors_do_not_create_run_directories(prepared, tmp_path, change, message):
    table, root = prepared
    path = root / 'beta/001/windows.csv'
    frame = pd.read_csv(path, dtype={'chrom': str, 'assembly_id': str})
    if change == 'length':
        frame['sequence'] = frame.sequence.str.slice(1, -1)
    else:
        alpha = pd.read_csv(root / 'alpha/001/windows.csv')
        frame.loc[frame.label.eq('none').idxmax(), 'sequence'] = alpha.loc[alpha.label.eq('donor'), 'sequence'].iloc[0]
    frame.to_csv(path, index=False)
    manifest_path = path.with_name('manifest.json')
    manifest = json.loads(manifest_path.read_text())
    manifest['dataset_sha256'] = multi.trainer.file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / 'artifacts'
    with pytest.raises(ValueError, match=message):
        multi.main(pooled_cli(table, root, output))
    assert not output.exists()


def test_pooled_reports_each_test_species(prepared, tmp_path):
    table, root = prepared
    cli = ['pooled', '--table', str(table), '--prepared-dir', str(root),
           '--output-dir', str(tmp_path / 'artifacts'), '--pool-id', 'tiny', '--model-version', 'v001',
           '--device', 'cpu', '--epochs', '1', '--train-species', 'alpha',
           '--validation-species', 'beta', '--test-species', 'gamma', 'delta']
    bundle = multi.main(cli)
    _, info = multi.trainer.load_bundle(bundle, multi.trainer.select_device('cpu'))
    metrics = info['pooled_training']['per_species_test_metrics']
    assert {row['species_id'] for row in metrics} == {'gamma', 'delta'}
    assert sum(row['rows'] for row in metrics) == info['training']['rows']['test'] == 44
    assert all(row['assembly_id'] == '001' and len(row['per_class']) == 3 for row in metrics)


@pytest.mark.parametrize('architecture', ['cnn', 'residual', 'bigru'])
def test_both_modes_reuse_datasets_without_modifying_inputs(prepared, tmp_path, monkeypatch, architecture):
    table, root = prepared
    records = multi.read_table(table)
    hashes = {record['species_id']: multi.prepared_source(root, record)[1]['sha256'] for record in records}
    calls = []
    original = multi.trainer.run_training

    def run(training):
        calls.append(training.genome_id)
        return original(training)

    monkeypatch.setattr(multi.trainer, 'run_training', run)
    output = tmp_path / 'artifacts'
    bundles = multi.main(['per-species', '--table', str(table), '--prepared-dir', str(root),
                          '--output-dir', str(output), '--model-version', 'cnn_v001',
                          '--species', 'alpha', 'beta', '--device', 'cpu', '--epochs', '1',
                          '--architecture', architecture])
    assert calls == ['alpha', 'beta']
    assert len(bundles) == 2
    for species, bundle in zip(calls, bundles):
        model, info = multi.trainer.load_bundle(bundle, multi.trainer.select_device('cpu'))
        assert info['genome_id'] == species
        assert info['model_construction']['name'] == architecture
        assert info['assembly_id'] == '001'
        assert 'pooled_training' not in info
        frame, _ = multi.trainer.load_training_table(root / species / '001/windows.csv')
        folds = multi.trainer.build_chromosome_folds(frame)
        assert info['training']['test_chromosomes'] == folds[0]
        assert info['training']['validation_chromosomes'] == folds[1]
        assert info['training']['train_chromosomes'] == sorted(sum(folds[2:], []))
        assert info['dataset']['sha256'] == hashes[species]
        assert info['output']['calibrated'] is False
        source = json.loads((bundle / 'preparation.json').read_text())
        assert source['sha256'] == hashes[species]
        assert source['preparation']['inputs']['annotation']['sha256']
        scores = multi.trainer.score_sequences(model, ['ACGT' * 4], 16, 2, multi.trainer.select_device('cpu'))
        assert scores.shape == (1, 3)
    pooled = multi.main(pooled_cli(table, root, output))
    assert len(list(output.rglob('model.ts'))) == 3
    result = multi.trainer.evaluate_saved_model(
        pooled, root / 'delta/001/windows.csv', output_dir=tmp_path / 'evaluations', device_request='cpu')
    assert result.status.tolist() == ['ok']
    assert result.scored.tolist() == [22]
    for record in records:
        assert multi.prepared_source(root, record)[1]['sha256'] == hashes[record['species_id']]


@pytest.mark.parametrize('suffix', ['', '_run'])
def test_per_species_preflights_all_outputs(prepared, tmp_path, monkeypatch, suffix):
    table, root = prepared
    output = tmp_path / 'artifacts'
    (output / f'beta/001/cnn_v001{suffix}').mkdir(parents=True)
    monkeypatch.setattr(multi.trainer, 'run_training', lambda *a: pytest.fail('No jobs may launch'))
    with pytest.raises(FileExistsError, match='already exists'):
        multi.main(['per-species', '--table', str(table), '--prepared-dir', str(root),
                    '--output-dir', str(output), '--model-version', 'cnn_v001', '--species', 'alpha', 'beta'])
    assert not (output / 'alpha').exists()


def test_failed_preparation_keeps_manifest_and_blocks_reuse(inputs, monkeypatch):
    table, root = inputs

    def fail(_):
        raise RuntimeError('synthetic failure')

    monkeypatch.setattr(multi.build_dataset, 'main', fail)
    cli = ['prepare', '--table', str(table), '--prepared-dir', str(root), '--species', 'alpha']
    with pytest.raises(RuntimeError, match='synthetic failure'):
        multi.main(cli)
    manifest = json.loads((root / 'alpha/001/manifest.json').read_text())
    assert manifest['status'] == 'failed'
    assert 'synthetic failure' in manifest['error']
    with pytest.raises(FileExistsError, match='already exists'):
        multi.main(cli)


def test_withheld_pooled_export_never_scores_test(prepared, tmp_path, monkeypatch):
    table, root = prepared
    validation, _, _ = multi.load_prepared(root, multi.read_table(table)[2])
    original = multi.trainer.collect_probabilities

    def only_validation(model, loader, device):
        assert set(loader.dataset.sequences) == set(validation.sequence)
        return original(model, loader, device)

    monkeypatch.setattr(multi.trainer, 'collect_probabilities', only_validation)
    bundle = multi.main(pooled_cli(table, root, tmp_path / 'models') + ['--withhold-test'])
    _, info = multi.trainer.load_bundle(bundle, multi.trainer.select_device('cpu'))
    assert info['test_metrics'] == {'test_evaluated': False}
    assert info['pooled_training']['test_evaluated'] is False
    assert 'per_species_test_metrics' not in info['pooled_training']
    assert not (bundle / 'test_metrics.json').exists()


def test_explicit_multiple_transcript_types_and_preflight(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import preflight_references as preflight
    table, root = inputs
    record = multi.read_table(table)[0]
    annotation = Path(record['annotation_path'])
    annotation.write_text(annotation.read_text().replace('\tmRNA\t601', '\tlnc_RNA\t601'))
    # Missing a supported exon-parent type must fail rather than silently drop annotations.
    out = root.parent / 'preflight'
    out.mkdir()
    with pytest.raises(ValueError, match='unsupported'):
        preflight.inspect_pair(record, out)
    record['transcript_feature'] = 'mRNA,lnc_RNA'
    from Bio import SeqIO
    fasta = Path(record['fasta_path'])
    records = list(SeqIO.parse(fasta, 'fasta'))
    from Bio.Seq import Seq
    for item in records:
        sequence = list(str(item.seq))
        for start, motif in [(200, 'GT'), (298, 'AG'), (798, 'AC'), (700, 'CT')]:
            sequence[start:start + 2] = motif
        item.seq = Seq(''.join(sequence))
    SeqIO.write(records, fasta, 'fasta')
    with annotation.open('a') as handle:
        handle.write('001\ttest\tmRNA\t1\t10\t.\t+\t.\tID=unused\n')
        handle.write('001\ttest\tmRNA\t20\t30\t.\t+\t.\tID=unused\n')
    result = preflight.inspect_pair(record, out)
    assert result['status'] == 'passed'
    assert result['unique_sites'] == 12
    assert result['duplicate_nonparent_ids'] == ['unused']
    assert set(result['known_anchor_examples']) == {'+_donor', '+_acceptor', '-_donor', '-_acceptor'}
    args = multi.parse_args(['prepare', '--table', str(table), '--prepared-dir', str(root), '--window', '8'])
    multi.prepare(args, [record])
    frame, _, source = multi.load_prepared(root, record)
    assert set(frame.strand) == {'+', '-'}
    assert source['preparation']['settings']['transcript_feature'] == 'mRNA,lnc_RNA'


@pytest.mark.parametrize('problem', ['duplicate_parent', 'unknown_strand', 'unknown_record'])
def test_preflight_stops_unsupported_annotations(inputs, tmp_path, monkeypatch, problem):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import preflight_references as preflight
    table, _ = inputs
    record = multi.read_table(table)[0]
    annotation = Path(record['annotation_path'])
    text = annotation.read_text()
    if problem == 'duplicate_parent':
        text += text.splitlines()[1] + '\n'
    elif problem == 'unknown_strand':
        text = text.replace('\t+\t', '\t?\t')
    else:
        text = text.replace('001\t', 'missing\t')
    annotation.write_text(text)
    with pytest.raises(ValueError):
        preflight.inspect_pair(record, tmp_path)


def test_preflight_requires_explicit_annotated_organelle_exclusion(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import preflight_references as preflight
    table, root = inputs
    record = multi.read_table(table)[0]
    with Path(record['annotation_path']).open('a') as handle:
        handle.write('MT\ttest\tregion\t1\t2000\t.\t+\t.\tID=MT;Name=MT;genome=mitochondrion\n')
    record['exclude_chroms'] = []
    with pytest.raises(ValueError, match='Organelle record needs explicit exclusion: MT'):
        preflight.inspect_pair(record, root)


def test_preflight_missing_pair_is_recorded_without_losing_other_inventories(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import preflight_references as preflight
    table, root = inputs
    first = multi.read_table(table)[0]
    Path(first['fasta_path']).unlink()
    out = root.parent / 'inventory'
    with pytest.raises(SystemExit) as error:
        preflight.main(['--table', str(table), '--output-dir', str(out)])
    assert error.value.code == 1
    report = json.loads((out / 'manifest.json').read_text())
    assert len(report['species']) == 4
    assert report['species'][0]['status'] == 'failed'
    assert report['species'][0]['fasta_sha256'] is None
    assert 'FileNotFoundError' in report['species'][0]['error']
    assert (out / 'delta/inventory.json').exists()
    with pytest.raises(FileExistsError):
        preflight.main(['--table', str(table), '--output-dir', str(out)])


def test_table_and_selection_validation(inputs):
    table, _ = inputs
    records = multi.read_table(table)
    assert len(multi.select_records(records, ['alpha'])) == 1
    for species in ([], ['unknown'], ['alpha', 'alpha']):
        with pytest.raises(ValueError, match='Selected species'):
            multi.select_records(records, species)
    table.write_text(table.read_text().replace('beta,', 'alpha,'))
    with pytest.raises(ValueError, match='unique species IDs'):
        multi.read_table(table)
