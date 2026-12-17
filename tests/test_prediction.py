"""
File: test_prediction.py
Description:
    Synthetic checks for scanning coordinates, coverage, motif screening,
    validation-only thresholds, frozen interval evaluation and preflight audits.
Example:
    python -m pytest -q tests/test_prediction.py
Output:
    Temporary fixtures and reports only; no biological performance evidence.
"""

from contextlib import closing
import csv
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pd = pytest.importorskip('pandas')
torch = pytest.importorskip('torch')
pytest.importorskip('Bio')
pytest.importorskip('sklearn')
pytest.importorskip('matplotlib')
from Bio import SeqIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_training as audit
import evaluate_intervals as evaluation
import scan_cnn as scan
import train_cnn as trainer

torch.set_num_threads(1)


class MotifFixture(torch.nn.Module):
    """Produces deterministic anchor-sensitive logits, without training."""

    def forward(self, inputs):
        """Recognizes canonical motifs only at the required anchor offsets."""
        radius = inputs.shape[2] // 2
        donor = inputs[:, 2, radius] * inputs[:, 3, radius + 1]
        acceptor = inputs[:, 0, radius - 1] * inputs[:, 2, radius]
        return torch.stack((torch.zeros_like(donor), donor * 8 - 2, acceptor * 8 - 2), dim=1)


class NonfiniteFixture(torch.nn.Module):
    def forward(self, inputs):
        return torch.zeros((inputs.shape[0], 3), device=inputs.device) * float('nan')


def write_csv(path, fields, rows):
    """Writes a small temporary fixture with a declared header."""
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def fixture(tmp_path):
    """Builds a trusted toy bundle and canonical/noncanonical both-strand sites."""
    bundle = tmp_path / 'model'
    bundle.mkdir()
    torch.jit.script(MotifFixture()).save(str(bundle / 'model.ts'))
    info = {
        'schema_version': 1, 'format': 'torchscript', 'artifact': 'model.ts',
        'artifact_sha256': trainer.file_sha256(bundle / 'model.ts'),
        'genome_id': 'fixture', 'species_name': 'Synthetic', 'assembly_id': 'test', 'model_version': 'tiny',
        'input': {'layout': 'NCL', 'dtype': 'float32', 'channels': list(trainer.BASES),
                  'sequence_length': 16, 'window': 8, 'orientation': 'transcript',
                  'alphabet': 'ACGT', 'ambiguous_bases': 'reject', 'padding': 'none'},
        'output': {'type': 'logits', 'label_order': trainer.LABEL_ORDER,
                   'score_transform': 'softmax', 'calibrated': False},
        'training': {'train_chromosomes': ['train'], 'validation_chromosomes': ['validation'],
                     'test_chromosomes': ['test']},
    }
    trainer.write_json(bundle / 'metadata.json', info)
    sequence = list('C' * 128)
    for start, bases in ((9, 'GT'), (29, 'AG'), (48, 'AC'), (70, 'CT'), (89, 'N')):
        sequence[start:start + len(bases)] = bases
    sequence = ''.join(sequence)
    fasta = tmp_path / 'genome.fna'
    fasta.write_text(''.join(f'>{chrom}\n{sequence}\n' for chrom in ('train', 'validation', 'test')))
    sites = []
    intervals = {}
    for chrom in ('validation', 'test'):
        intervals[chrom] = tmp_path / f'{chrom}.csv'
        write_csv(intervals[chrom], ['chrom', 'start', 'end', 'strand'],
                  [dict(chrom=chrom, start=1, end=128, strand=strand) for strand in ('+', '-')])
        for position, label, strand in ((10, 'donor', '+'), (31, 'acceptor', '+'),
                                        (50, 'donor', '-'), (71, 'acceptor', '-'),
                                        (110, 'donor', '+'), (105, 'acceptor', '-'),
                                        (1, 'donor', '+'), (90, 'acceptor', '+')):
            sites.append(dict(chrom=chrom, strand=strand, position=position, label=label))
    sites_path = tmp_path / 'sites.csv'
    write_csv(sites_path, evaluation.SITE_FIELDS, sites + sites[:1])
    return dict(bundle=bundle, info=info, fasta=fasta, sites=sites_path, intervals=intervals, sequence=sequence)


@pytest.mark.parametrize('strand', ['+', '-'])
@pytest.mark.parametrize('radius', [1, 4, 8])
def test_window_orientation_and_rolling_coverage(strand, radius):
    """Matches brute-force windows and preserves ambiguity/end coordinates on both strands."""
    sequence = 'ACGTNACGTACGTACGTACGT'
    region = scan.Interval('chr', 1, len(sequence), strand)
    for position, status, donor, acceptor, window in scan.iter_windows(sequence, region, radius, 'exhaustive'):
        center = position - 1 if strand == '+' else position
        expected = sequence[center - radius:center + radius]
        complete = center - radius >= 0 and center + radius <= len(sequence)
        if not complete:
            assert status == 'sequence_end' and window is None
        elif 'N' in expected:
            assert status == 'ambiguous' and window is None
        else:
            if strand == '-':
                expected = scan.reverse_complement(expected)
            assert status == 'scored' and donor and acceptor
            assert window == expected
            assert window[radius] == (sequence[position - 1] if strand == '+' else
                                      scan.reverse_complement(sequence[position - 1]))


def test_motif_scanning_exact_anchors_and_scope(fixture):
    """Finds both-strand GT/AG anchors, not a site elsewhere in the window."""
    sequence = fixture['sequence']
    expected = {(10, '+'): (True, False), (31, '+'): (False, True),
                (50, '-'): (True, False), (71, '-'): (False, True)}
    for (position, strand), motifs in expected.items():
        assert scan.canonical_motifs(sequence, position, strand) == motifs
        item = list(scan.iter_windows(sequence, scan.Interval('chr', position, position, strand), 8, 'motif'))[0]
        assert item[1] == 'scored' and item[2:4] == motifs
    row = next(scan.iter_windows(sequence, scan.Interval('chr', 12, 12, '+'), 8, 'motif'))
    assert row[1] == 'screened_out'


@pytest.mark.parametrize('device_name', ['cpu', 'mps'])
def test_batched_scans_match_and_coverage_has_no_gaps(fixture, tmp_path, device_name):
    """Batch size does not change scores; run-length coverage accounts for every anchor."""
    if device_name == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires an available MPS device')
    device = torch.device(device_name)
    model, info = trainer.load_bundle(fixture['bundle'], device)
    outputs = []
    with closing(SeqIO.index(str(fixture['fasta']), 'fasta')) as genome:
        regions = scan.read_intervals(fixture['intervals']['validation'], genome)
        for batch_size in (1, 7):
            out = tmp_path / f'scan_{batch_size}'
            out.mkdir()
            summary = scan.scan_intervals(model, info, genome, regions, out, 'exhaustive', batch_size, device)
            outputs.append(pd.read_csv(out / 'scores.csv'))
            coverage = pd.read_csv(out / 'coverage.csv')
            assert (coverage.end - coverage.start + 1).sum() == 256
            for _, group in coverage.groupby('interval_id'):
                assert group.iloc[0].start == 1 and group.iloc[-1].end == 128
                assert group.start.iloc[1:].tolist() == (group.end.iloc[:-1] + 1).tolist()
            assert summary['requested_strand_bases'] == 256
            assert summary['sequence_end'] == 30
            assert summary['ambiguous'] == 32
            assert summary['model_windows'] == 194
    pd.testing.assert_frame_equal(outputs[0], outputs[1], check_exact=False, rtol=1e-6)
    plus = outputs[0].query("strand == '+' and position == 10").iloc[0]
    assert plus.score_donor > 0.99
    assert plus.donor_canonical == 1 and plus.acceptor_canonical == 0


@pytest.mark.parametrize('rows', [
    [dict(chrom='validation', start=1, end=129, strand='+')],
    [dict(chrom='validation', start='1.5', end=10, strand='+')],
    [dict(chrom='unknown', start=1, end=10, strand='+')],
    [dict(chrom='validation', start=1, end=10, strand='?')],
    [dict(chrom='validation', start=1, end=10, strand='+'),
     dict(chrom='validation', start=10, end=20, strand='+')],
])
def test_invalid_intervals_rejected(fixture, tmp_path, rows):
    """Rejects ambiguous coordinate formats, bounds, unknown records and double counting."""
    path = tmp_path / 'invalid.csv'
    write_csv(path, ['chrom', 'start', 'end', 'strand'], rows)
    with closing(SeqIO.index(str(fixture['fasta']), 'fasta')) as genome:
        with pytest.raises(ValueError):
            scan.read_intervals(path, genome)


@pytest.mark.parametrize('position,label', [('1.5', 'donor'), (129, 'donor'), (10, 'none')])
def test_invalid_reference_sites_rejected(fixture, tmp_path, position, label):
    """Rejects rounded coordinates, out-of-record annotation and sampled-negative labels."""
    path = tmp_path / 'invalid_sites.csv'
    write_csv(path, evaluation.SITE_FIELDS, [dict(chrom='validation', strand='+', position=position, label=label)])
    with closing(SeqIO.index(str(fixture['fasta']), 'fasta')) as genome:
        regions = scan.read_intervals(fixture['intervals']['validation'], genome)
        with pytest.raises(ValueError):
            evaluation.read_reference_sites(path, regions, genome, 8)


def test_prediction_clis_accept_mps():
    """Both prediction entry points expose the shared MPS device selection."""
    common = ['--bundle', 'bundle', '--fasta', 'genome.fna', '--intervals', 'intervals.csv',
              '--output-dir', 'output', '--device', 'mps']
    assert scan.parse_args(common).device == 'mps'
    assert evaluation.parse_args(['select', *common, '--sites', 'sites.csv']).device == 'mps'


def test_operating_points_ties_unreachable_and_disabled():
    """Uses exact >= groups, highest-threshold ties and honest unreachable-target reporting."""
    thresholds = np.array([0.9, 0.8, 0.7])
    tp, calls = np.array([1, 1, 2]), np.array([1, 2, 4])
    points = evaluation.choose_operating_points(thresholds, tp, calls, 2, 0.99, 0.9)
    assert points['sensitive']['threshold'] == 0.7
    assert points['balanced']['threshold'] == 0.9
    assert points['selective']['threshold'] == 0.9
    unreachable = evaluation.choose_operating_points(thresholds, tp, calls, 3, 0.99, 0.9)
    assert unreachable['sensitive']['target_met'] is False
    assert unreachable['sensitive']['validation_scorable_recall'] == pytest.approx(2 / 3)
    empty = evaluation.choose_operating_points(np.array([]), np.array([]), np.array([]), 2, 0.99, 0.9)
    assert all(value['threshold'] is None for value in empty.values())
    no_precision = evaluation.choose_operating_points(np.array([0.5]), np.array([1]), np.array([10]), 1, 0.99, 0.9)
    assert no_precision['selective']['threshold'] is None


@pytest.mark.parametrize('device_name', ['cpu', 'mps'])
def test_selection_and_frozen_test_workflow(fixture, tmp_path, device_name):
    """Produces readable reports, counts screen misses and never reselects on test."""
    if device_name == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires an available MPS device')
    validation = tmp_path / 'selected'
    test = tmp_path / 'tested'
    common = ['--bundle', str(fixture['bundle']), '--fasta', str(fixture['fasta']),
              '--sites', str(fixture['sites']), '--device', device_name, '--batch-size', '7']
    evaluation.main(['select', *common, '--intervals', str(fixture['intervals']['validation']),
                     '--output-dir', str(validation)])
    policy_path = validation / 'thresholds.json'
    original = policy_path.read_bytes()
    policy = scan.load_threshold_policy(policy_path, fixture['bundle'], fixture['info'])
    assert policy['selection']['split'] == 'validation'
    assert policy['selection']['annotation_counts']['duplicate_sites'] == 1
    assert policy['profiles']['sensitive']['motif']['donor']['target_met'] is False
    screening = pd.read_csv(validation / 'screening.csv')
    donor = screening.query("strategy == 'motif' and label == 'donor' and stratum == 'all'").iloc[0]
    assert donor.annotated == 4 and donor.scorable_annotated == 3
    assert donor.screen_missed == 1 and donor.screening_recall == pytest.approx(2 / 3)
    evaluation.main(['test', *common, '--intervals', str(fixture['intervals']['test']),
                     '--thresholds', str(policy_path), '--output-dir', str(test)])
    assert policy_path.read_bytes() == original
    assert not (test / 'thresholds.json').exists()
    metrics = pd.read_csv(test / 'metrics.csv')
    assert len(metrics) == 2 * 3 * 2 * 3
    selected = metrics.query("strategy == 'motif' and profile == 'sensitive' and label == 'donor' and stratum == 'all'").iloc[0]
    assert selected.matched_reference == 2
    assert selected.recall_all_annotated == 0.5
    assert selected.recall_scorable_annotated == pytest.approx(2 / 3)
    assert selected.fraction_scorable_sent_to_cnn < 1
    missed = pd.read_csv(test / 'missed_sites.csv')
    assert {'sequence_end', 'ambiguous', 'screened_out'} <= set(missed.reason)
    predictions = pd.read_csv(test / 'predictions.csv')
    assert set(predictions.chrom) == {'test'}
    motif = predictions.query("strategy == 'motif'")
    assert motif.canonical.eq(1).all()
    assert 'Unmatched / scorable strand-kb' in (test / 'report.md').read_text()
    mutated = json.loads(original)
    mutated['profiles']['balanced']['motif']['donor']['threshold'] = float('nan')
    bad_threshold = tmp_path / 'nonfinite_policy.json'
    trainer.write_json(bad_threshold, mutated)
    with pytest.raises(ValueError, match='finite'):
        scan.load_threshold_policy(bad_threshold, fixture['bundle'], fixture['info'])
    mutated = json.loads(original)
    mutated['metadata_sha256'] = 'changed'
    trainer.write_json(bad_threshold, mutated)
    with pytest.raises(ValueError, match='does not match'):
        scan.load_threshold_policy(bad_threshold, fixture['bundle'], fixture['info'])
    mutated = json.loads(original)
    mutated['selection']['chromosomes'] = ['test']
    trainer.write_json(bad_threshold, mutated)
    with pytest.raises(ValueError, match='validation chromosomes'):
        scan.load_threshold_policy(bad_threshold, fixture['bundle'], fixture['info'])
    assert json.loads((test / 'runtime.json').read_text())['end_to_end_seconds'] > 0
    for profile in scan.PROFILES:
        for strategy in scan.STRATEGIES:
            for label in scan.SITE_LABELS:
                expected = policy['profiles'][profile][strategy][label]['threshold']
                measured = metrics.query('profile == @profile and strategy == @strategy and label == @label').threshold
                assert measured.isna().all() if expected is None else measured.eq(expected).all()
    with pytest.raises(FileExistsError):
        evaluation.main(['select', *common, '--intervals', str(fixture['intervals']['validation']),
                         '--output-dir', str(validation)])
    assert policy_path.read_bytes() == original
    # Scanner predictions must use the same class-specific motif gate and thresholds.
    scan_out = tmp_path / 'predicted'
    scan.main(['--bundle', str(fixture['bundle']), '--fasta', str(fixture['fasta']),
               '--intervals', str(fixture['intervals']['test']), '--strategy', 'motif',
               '--thresholds', str(policy_path), '--profile', 'sensitive', '--output-dir', str(scan_out)])
    expected_calls = predictions.query("strategy == 'motif' and profile == 'sensitive'")
    actual_calls = pd.read_csv(scan_out / 'predictions.csv')
    fields = ['chrom', 'strand', 'position', 'label']
    assert set(map(tuple, expected_calls[fields].values)) == set(map(tuple, actual_calls[fields].values))


def test_nonfinite_bundle_rejected(fixture):
    artifact = fixture['bundle'] / 'model.ts'
    torch.jit.script(NonfiniteFixture()).save(str(artifact))
    info = fixture['info']
    info['artifact_sha256'] = trainer.file_sha256(artifact)
    trainer.write_json(fixture['bundle'] / 'metadata.json', info)
    with pytest.raises(ValueError, match='nonfinite'):
        trainer.load_bundle(fixture['bundle'], torch.device('cpu'))


def test_holdout_and_policy_guards(fixture, tmp_path):
    """Rejects wrong chromosomes, target tuning on test and incompatible sidecars."""
    with closing(SeqIO.index(str(fixture['fasta']), 'fasta')) as genome:
        test_regions = scan.read_intervals(fixture['intervals']['test'], genome)
    with pytest.raises(ValueError, match='validation requires'):
        evaluation.check_holdout(fixture['info'], test_regions, 'validation')
    with pytest.raises(ValueError, match='recorded'):
        evaluation.check_holdout({}, test_regions, 'test')
    with pytest.raises(SystemExit):
        evaluation.parse_args(['test', '--bundle', 'm', '--fasta', 'f', '--intervals', 'i', '--sites', 's',
                               '--output-dir', 'o', '--thresholds', 'p', '--sensitive-recall', '0.9'])
    malformed = tmp_path / 'bad_policy.json'
    trainer.write_json(malformed, {'schema_version': 1})
    with pytest.raises(ValueError, match='does not match'):
        scan.load_threshold_policy(malformed, fixture['bundle'], fixture['info'])
    out = tmp_path / 'wrong_split'
    with pytest.raises(ValueError, match='validation requires'):
        evaluation.main(['select', '--bundle', str(fixture['bundle']), '--fasta', str(fixture['fasta']),
                         '--sites', str(fixture['sites']), '--intervals', str(fixture['intervals']['test']),
                         '--output-dir', str(out)])
    assert not out.exists()


def test_pooled_source_mapping_and_policy(fixture, tmp_path):
    """Map only verified original IDs; never weaken holdout or rewrite reference coordinates."""
    info = fixture['info']
    info['model_type'] = 'pooled'
    info['dataset'] = {'sources': [
        {'species_id': species, 'assembly_id': 'a', 'preparation': {'inputs': {'fasta': {
            'sha256': trainer.file_sha256(fixture['fasta'])}}}}
        for species in ('alpha', 'beta', 'gamma')]}
    info['pooled_training'] = {'species_splits': {'train': ['alpha'], 'validation': ['beta'], 'test': ['gamma']}}
    info['training'] = {f'{split}_chromosomes': [f'{species}/a/{record}'] for split, species, record in
                        [('train', 'alpha', 'train'), ('validation', 'beta', 'validation'), ('test', 'gamma', 'test')]}
    trainer.write_json(fixture['bundle'] / 'metadata.json', info)
    for species, assembly, digest in [(None, None, None), ('unknown', 'a', 'x'), ('beta', 'bad', 'x'), ('beta', 'a', 'x')]:
        with pytest.raises(ValueError):
            scan.source_identity(info, species, assembly, digest)
    common = ['--bundle', str(fixture['bundle']), '--fasta', str(fixture['fasta']),
              '--sites', str(fixture['sites']), '--source-assembly', 'a', '--batch-size', '7']
    selected = tmp_path / 'pooled_validation'
    evaluation.main(['select', *common, '--source-species', 'beta', '--intervals', str(fixture['intervals']['validation']),
                     '--output-dir', str(selected)])
    policy = scan.load_threshold_policy(selected / 'thresholds.json', fixture['bundle'], info)
    assert policy['selection']['chromosomes'] == ['beta/a/validation']
    assert policy['selection']['source']['species_id'] == 'beta'
    tested = tmp_path / 'pooled_test'
    evaluation.main(['test', *common, '--source-species', 'gamma', '--intervals', str(fixture['intervals']['test']),
                     '--thresholds', str(selected / 'thresholds.json'), '--output-dir', str(tested)])
    assert set(pd.read_csv(tested / 'predictions.csv').chrom) == {'test'}
    provenance = json.loads((tested / 'provenance.json').read_text())
    assert provenance['source'] == {'species_id': 'gamma', 'assembly_id': 'a', 'namespace': 'gamma/a/'}
    with pytest.raises(ValueError, match='one validation species'):
        evaluation.main(['select', *common, '--source-species', 'gamma', '--intervals', str(fixture['intervals']['test']),
                         '--output-dir', str(tmp_path / 'leak')])
    with pytest.raises(ValueError, match='verified source'):
        evaluation.check_holdout(info, [scan.Interval('test', 1, 128, '+')], 'test')


@pytest.mark.parametrize('sequence', ['', 'ACGT', 'N' * 40])
def test_empty_short_ambiguous_sequences(fixture, tmp_path, sequence):
    fasta = tmp_path / 'unusable.fa'
    fasta.write_text('>short\n' + sequence + '\n')
    args = ['--bundle', str(fixture['bundle']), '--fasta', str(fasta), '--output-dir', str(tmp_path / 'scan')]
    if not sequence:
        with pytest.raises(ValueError):
            scan.main(args)
    else:
        scan.main(args)
        summary = json.loads((tmp_path / 'scan' / 'summary.json').read_text())
        assert summary['model_windows'] == 0
        assert summary['requested_genomic_bases'] == len(sequence)
        assert summary['requested_strand_bases'] == 2 * len(sequence)
        assert pd.read_csv(tmp_path / 'scan' / 'scores.csv').empty


def test_pilot_selection_uses_only_declared_validation_rows(tmp_path):
    import run_scanner_pilot as pilot
    path = tmp_path / 'metrics.csv'
    write_csv(path, ['strategy', 'profile', 'stratum', 'label', 'f1_all_annotated'], [
        dict(strategy='exhaustive', profile='balanced', stratum='all', label='donor', f1_all_annotated=0.2),
        dict(strategy='exhaustive', profile='balanced', stratum='all', label='acceptor', f1_all_annotated=0.4),
        dict(strategy='motif', profile='balanced', stratum='all', label='donor', f1_all_annotated=1)])
    assert pilot.validation_score(path) == pytest.approx(0.3)
    assert pilot.interval_rows(1000000, 'chr', 250000) == [
        ['chr', 375001, 625000, '+'], ['chr', 375001, 625000, '-']]


def test_pooled_runner_positive_audit_and_first_pilot_gate(tmp_path):
    import run_pooled_scanner_pilot as pilot
    reference = tmp_path / 'sites.csv'
    features = tmp_path / 'windows.csv'
    fields = evaluation.SITE_FIELDS
    site = dict(chrom='c', strand='-', position=10, label='donor')
    write_csv(reference, fields, [site])
    write_csv(features, fields, [site, dict(site, label='none')])
    assert pilot.check_positive_sites(features, reference) == {'positives_checked': 1, 'mismatches': 0}
    write_csv(features, fields, [dict(site, position=11)])
    with pytest.raises(ValueError, match='disagree'):
        pilot.check_positive_sites(features, reference)
    within = tmp_path / 'within'
    within.mkdir()
    trainer.write_json(within / 'manifest.json', {'status': 'running'})
    plan = tmp_path / 'plan.json'
    trainer.write_json(plan, {'within_run': str(within)})
    with pytest.raises(ValueError, match='first end-to-end'):
        pilot.run(plan, tmp_path / 'pool')
    assert not (tmp_path / 'pool').exists()


def test_genomic_base_union_and_mb_denominators(fixture, tmp_path):
    assert scan.genomic_bases([scan.Interval('a', 1, 10, '+'), scan.Interval('a', 1, 10, '-'),
                               scan.Interval('a', 20, 30, '+'), scan.Interval('b', 1, 5, '+')]) == 26
    out = tmp_path / 'metrics'
    evaluation.main(['select', '--bundle', str(fixture['bundle']), '--fasta', str(fixture['fasta']),
                     '--sites', str(fixture['sites']), '--intervals', str(fixture['intervals']['validation']),
                     '--output-dir', str(out)])
    metrics = pd.read_csv(out / 'metrics.csv')
    assert metrics.evaluated_genomic_bases.eq(128).all()
    assert metrics.strand_position_opportunities.eq(256).all()
    assert (metrics.false_negatives == metrics.annotated - metrics.true_positives).all()
    np.testing.assert_allclose(metrics.false_positives_per_genomic_mb, metrics.false_positives * 1e6 / 128)
    assert (metrics.threshold_missed + metrics.screen_missed == metrics.false_negatives_scorable).all()


def test_output_failure_isolation(tmp_path):
    """A failed operation removes only its own reserved directory, never previous results."""
    existing = tmp_path / 'existing'
    existing.mkdir()
    (existing / 'keep').write_text('research')
    with pytest.raises(FileExistsError):
        with scan.new_output_directory(existing):
            pytest.fail('must not enter existing output')
    failed = tmp_path / 'failed'
    with pytest.raises(RuntimeError):
        with scan.new_output_directory(failed):
            (failed / 'partial').write_text('incomplete')
            raise RuntimeError('fixture failure')
    assert not failed.exists()
    assert (existing / 'keep').read_text() == 'research'


def test_pretraining_audit_reference_verification(tmp_path):
    """Preflight matches the trainer's holdouts and reports reference failures without edits."""
    rng = np.random.default_rng(42)
    fasta = tmp_path / 'genome.fna'
    rows, records = [], []
    for chrom in ('chr1', 'chr2', 'chr3'):
        sequence = ''.join(rng.choice(list('ACGT'), 120))
        records.append(f'>{chrom}\n{sequence}\n')
        for position, strand, label in ((25, '+', 'none'), (50, '-', 'donor'), (75, '+', 'acceptor')):
            rows.append(dict(chrom=chrom, strand=strand, position=position, label=label,
                             sequence=scan.anchored_window(sequence, position, strand, 8)))
    fasta.write_text(''.join(records))
    features = tmp_path / 'features.csv'
    pd.DataFrame(rows).to_csv(features, index=False)
    original = features.read_bytes()
    output = tmp_path / 'audit'
    audit.main(['--features', str(features), '--fasta', str(fasta), '--output-dir', str(output)])
    report = json.loads((output / 'audit.json').read_text())
    assert report['reference_checked'] and report['reference_mismatches'] == 0
    frame, _ = trainer.load_training_table(features)
    folds = trainer.build_chromosome_folds(frame)
    assert report['chromosomes']['test'] == folds[0]
    assert report['chromosomes']['validation'] == folds[1]
    assert features.read_bytes() == original
    rows[0]['sequence'] = 'T' * 16
    pd.DataFrame(rows).to_csv(features, index=False)
    failed = tmp_path / 'audit_mismatch'
    with pytest.raises(SystemExit) as error:
        audit.main(['--features', str(features), '--fasta', str(fasta), '--output-dir', str(failed)])
    assert error.value.code == 1
    assert json.loads((failed / 'audit.json').read_text())['reference_mismatches'] == 1
    assert len(pd.read_csv(failed / 'reference_mismatches.csv')) == 1


def test_complete_reference_preparation(fixture, tmp_path):
    """Exports both strands and retains annotated edge/ambiguous sites without a stale DB."""
    pytest.importorskip('gffutils')
    import prepare_scan_reference as preparation

    audit_path = tmp_path / 'audit.json'
    trainer.write_json(audit_path, {
        'status': 'software checks passed; manual biological review required',
        'features_sha256': 'synthetic', 'fasta_sha256': trainer.file_sha256(fixture['fasta']),
        'chromosomes': {'train': ['train'], 'validation': ['validation'], 'test': ['test']},
    })
    lines = ['##gff-version 3']
    for chrom in ('train', 'validation', 'test'):
        # Reused transcripts, end-context sites and an N-containing anchor.
        for index, (start, end, strand) in enumerate(((10, 31, '+'), (10, 31, '+'),
                                                      (50, 71, '-'), (2, 127, '+'), (90, 95, '+'))):
            ident = f'{chrom}_t{index}'
            lines.append(f'{chrom}\tfixture\tmRNA\t1\t128\t.\t{strand}\t.\tID={ident}')
            lines.append(f'{chrom}\tfixture\texon\t1\t{start - 1}\t.\t{strand}\t.\tParent={ident}')
            lines.append(f'{chrom}\tfixture\texon\t{end + 1}\t128\t.\t{strand}\t.\tParent={ident}')
    annotation = tmp_path / 'annotation.gff3'
    annotation.write_text('\n'.join(lines) + '\n')
    out = tmp_path / 'reference'
    args = ['--fasta', str(fixture['fasta']), '--annotation', str(annotation),
            '--audit', str(audit_path), '--output-dir', str(out)]
    preparation.main(args)
    sites = pd.read_csv(out / 'sites.csv')
    assert len(sites) == 3 * 8
    assert sites.position.eq(2).any() and sites.position.eq(90).any()
    minus = sites.query("chrom == 'validation' and strand == '-'")
    assert dict(zip(minus.label, minus.position)) == {'donor': 71, 'acceptor': 50}
    assert not list(out.rglob('*.gffdb'))
    assert not list(out.glob('annotation_*'))
    provenance = json.loads((out / 'provenance.json').read_text())
    assert provenance['counts']['duplicate_transcript_sites'] == 6
    regions = pd.read_csv(out / 'validation_intervals.csv')
    assert regions.chrom.eq('validation').all() and set(regions.strand) == {'+', '-'}
    with pytest.raises(FileExistsError):
        preparation.main(args)
    # Reference preparation must never silently reuse a different FASTA.
    bad = json.loads(audit_path.read_text())
    bad['fasta_sha256'] = 'different'
    trainer.write_json(audit_path, bad)
    with pytest.raises(ValueError, match='FASTA differs'):
        preparation.main([*args[:-1], str(tmp_path / 'wrong_reference')])


def test_annotation_relative_metrics_with_absent_classes(tmp_path):
    """Undefined precision/absent-class recall are null; unmatched rates use strand-kb."""
    scores_path = tmp_path / 'scores.csv'
    write_csv(scores_path, scan.SCORE_FIELDS, [
        dict(interval_id=1, chrom='test', strand='+', position=20, donor_candidate=1,
             acceptor_candidate=0, donor_canonical=1, acceptor_canonical=0,
             score_none=0.1, score_donor=0.8, score_acceptor=0.1)])
    sites = {('test', '+', 10, 'donor'): {'canonical': True, 'status': 'scorable'}}
    settings = {'donor': {'threshold': 0.5}, 'acceptor': {'threshold': None}}
    with (tmp_path / 'p.csv').open('w') as p, (tmp_path / 'm.csv').open('w') as m:
        predictions = csv.DictWriter(p, evaluation.SITE_FIELDS + ['score', 'threshold', 'canonical', 'strategy', 'profile', 'matched_reference'])
        missed = csv.DictWriter(m, evaluation.SITE_FIELDS + ['canonical', 'strategy', 'profile', 'reason'])
        rows = evaluation.assess_predictions(scores_path, sites, settings, 'motif', 'balanced',
                                              dict(requested_strand_bases=2000, scorable_strand_bases=1000,
                                                   fraction_scorable_sent_to_cnn=0.1, scan_seconds=0.1,
                                                   peak_process_rss_mib=100), predictions, missed)
    donor = next(row for row in rows if row['label'] == 'donor' and row['stratum'] == 'all')
    acceptor = next(row for row in rows if row['label'] == 'acceptor' and row['stratum'] == 'all')
    assert donor['unmatched_predictions'] == 1 and donor['precision'] == 0
    assert donor['unmatched_per_scorable_strand_kb'] == 1
    assert donor['unmatched_per_requested_strand_kb'] == 0.5
    assert acceptor['precision'] is None and acceptor['recall_all_annotated'] is None
