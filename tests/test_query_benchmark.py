"""Small synthetic regression checks; no local data/weights required."""
from contextlib import closing
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from test_prediction import fixture, NonfiniteFixture  # shared trusted synthetic bundle
import benchmark_queries as bench
import scan_cnn as scan
import evaluate_intervals as evaluation
import train_cnn as trainer
from Bio import SeqIO
import torch


def policy():
    return {'profiles': {p: {'exhaustive': {label: {'threshold': .5} for label in scan.SITE_LABELS}}
                         for p in scan.PROFILES}}


@pytest.mark.parametrize('device_name', ['cpu', 'mps'])
def test_request_agrees_with_scanner_and_evaluator(fixture, tmp_path, device_name):
    if device_name == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    device = torch.device(device_name)
    model, info = trainer.load_bundle(fixture['bundle'], device)
    sequence = fixture['sequence'][4:120]
    calls, coverage = bench.request(model, info, sequence.lower(), policy(), device, batch_size=7)
    assert sum(coverage.values()) == 2 * len(sequence)
    assert coverage['+:sequence_end'] == coverage['-:sequence_end'] == 15
    fasta = tmp_path / 'crop.fa'
    fasta.write_text(f'>query\n{sequence}\n')
    out = tmp_path / 'scan'
    out.mkdir()
    with closing(SeqIO.index(str(fasta), 'fasta')) as genome:
        intervals = scan.read_intervals(None, genome)
        summary = scan.scan_intervals(model, info, genome, intervals, out, 'exhaustive', 7, device)
    for profile in scan.PROFILES:
        expected = list(scan.selected_predictions(out / 'scores.csv', policy()['profiles'][profile]['exhaustive']))
        assert expected == calls[profile]
    # Map both original-strand anchors into crop; no strand-dependent inversion.
    original_rows = [dict(chrom='X', strand=s, position=p, label=l)
                     for s, p, l in [('+', 10, 'donor'), ('-', 50, 'donor'),
                                     ('+', 31, 'acceptor'), ('-', 71, 'acceptor'),
                                     ('+', 5, 'donor'), ('-', 120, 'acceptor'),
                                     ('+', 90, 'acceptor')]]
    sites = bench.query_sites(sequence, 5, original_rows, 8, fixture['sequence'])
    assert ('query', '-', 46, 'donor') in sites
    assert sites[('query', '+', 1, 'donor')]['status'] == 'sequence_end'
    assert sites[('query', '-', 116, 'acceptor')]['status'] == 'sequence_end'
    assert sites[('query', '+', 86, 'acceptor')]['status'] == 'ambiguous'
    class Sink:
        def writerow(self, row):
            pass
    existing = evaluation.assess_predictions(out / 'scores.csv', sites,
        policy()['profiles']['balanced']['exhaustive'], 'exhaustive', 'balanced', summary, Sink(), Sink())
    actual = bench.quality(calls['balanced'], sites, len(sequence))
    for a, b in zip(actual, existing):
        for ours, theirs in [('true_positives', 'true_positives'), ('unmatched', 'false_positives'),
                             ('precision', 'precision'), ('recall_all', 'recall_all_annotated'),
                             ('recall_scorable', 'recall_scorable_annotated'),
                             ('f1_all', 'f1_all_annotated'), ('f1_scorable', 'f1_scorable_annotated'),
                             ('unmatched_per_mb', 'false_positives_per_genomic_mb'),
                             ('sequence_end_annotated', 'sequence_end_annotated')]:
            assert a[ours] == b[theirs]


@pytest.mark.parametrize('strand', ['+', '-'])
@pytest.mark.parametrize('radius', [1, 8, 40, 160])
def test_crop_context_exclusions(strand, radius):
    n = 1000
    items = list(scan.iter_windows('A' * n, scan.Interval('q', 1, n, strand), radius, 'exhaustive'))
    positions = [p for p, status, *_ in items if status == 'scored']
    assert len(positions) == n - 2 * radius + 1
    assert positions[0] == radius + (strand == '+')
    assert positions[-1] == n - radius + (strand == '+')
    # No external reference context rescues a short query.
    short = list(scan.iter_windows('A' * (2 * radius - 1),
                                 scan.Interval('q', 1, 2 * radius - 1, strand), radius, 'exhaustive'))
    assert all(item[1] == 'sequence_end' for item in short)


def test_request_invalid_and_nonfinite(fixture):
    model, info = trainer.load_bundle(fixture['bundle'], torch.device('cpu'))
    for sequence in ('', 'AC GT', 'ACGT!', None):
        with pytest.raises(ValueError):
            bench.request(model, info, sequence, policy(), torch.device('cpu'))
    with pytest.raises(ValueError, match='nonfinite'):
        bench.request(NonfiniteFixture(), info, 'A' * 32, policy(), torch.device('cpu'))
    calls, coverage = bench.request(model, info, 'N' * 32, policy(), torch.device('cpu'))
    assert not any(calls.values()) and coverage['+:ambiguous'] == 17


def test_pooled_counts_and_undefined_stratum():
    sites = {('a', '+', 1, 'donor'): {'status': 'sequence_end', 'canonical': True},
             ('b', '-', 10, 'donor'): {'status': 'scorable', 'canonical': True}}
    calls = [dict(chrom='b', strand='-', position=10, label='donor', canonical=1),
             dict(chrom='a', strand='+', position=20, label='donor', canonical=1)]
    rows = bench.quality(calls, sites, 1000)
    assert rows[0]['precision'] == .5 and rows[0]['recall_all'] == .5
    assert rows[0]['recall_scorable'] == 1 and rows[0]['unmatched_per_mb'] == 1000
    assert rows[2]['recall_all'] is None and rows[2]['precision'] is None
