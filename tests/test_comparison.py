"""Matched anchors, crop orientation, overlap union, and validation-only choice."""
import importlib.util
from pathlib import Path
import random
import sys

from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import compare_architectures as comparison


def test_common_cohort_and_short_window_overlap():
    rng = random.Random(1)
    sequences = {chrom: list(''.join(rng.choices('ACGT', k=5000))) for chrom in ['train', 'val', 'test']}
    # Identical 40-base windows across train/test but distinct larger contexts.
    sequences['train'][999 - 20:999 + 20] = sequences['test'][999 - 20:999 + 20]
    genome = {chrom: SeqRecord(Seq(''.join(sequence)), id=chrom) for chrom, sequence in sequences.items()}
    rows = []
    for chrom in genome:
        for i, label in enumerate(comparison.trainer.LABEL_ORDER * 2):
            anchor, strand = 1000 + i * 500, '+' if i % 2 == 0 else '-'
            rows.append({'chrom': chrom, 'strand': strand, 'position': anchor, 'label': label,
                         'negative_type': 'background' if label == 'none' else None,
                         'sequence': comparison.build_dataset.get_window(genome[chrom], anchor, strand, 40)})
    frame = pd.DataFrame(rows)
    holdouts = {'test': ['test'], 'validation': ['val']}
    tables, changes = comparison.window_cohort(frame, genome, [20, 40, 80, 160], holdouts)
    assert changes['union_conflict_or_overlap_rows'] == 1
    assert 0 not in set(tables[160].source_row)
    for radius, table in tables.items():
        assert list(table.source_row) == list(tables[160].source_row)
        assert list(table[['chrom', 'strand', 'position']].itertuples(index=False)) == list(tables[160][['chrom', 'strand', 'position']].itertuples(index=False))
        for row in table.itertuples():
            assert row.sequence == comparison.build_dataset.get_window(genome[row.chrom], row.position, row.strand, radius)
        splits = comparison.trainer.split_by_chromosome(table, ['test'], ['val'])
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            assert not set(splits[a].sequence) & set(splits[b].sequence)
    corrupted = frame.copy()
    corrupted.loc[0, 'sequence'] = 'A' * 80
    with pytest.raises(ValueError, match='match FASTA'):
        comparison.window_cohort(corrupted, genome, [20, 160], holdouts)


def test_annotation_verification(tmp_path):
    path = tmp_path / 'annotation.gff3'
    path.write_text('##gff-version 3\n'
                    'c\tx\tmRNA\t1\t300\t.\t-\t.\tID=t\n'
                    'c\tx\texon\t1\t100\t.\t-\t.\tParent=t\n'
                    'c\tx\texon\t201\t300\t.\t-\t.\tParent=t\n')
    frame = pd.DataFrame([{'chrom': 'c', 'strand': '-', 'position': 200, 'label': 'donor',
                           'intron_start': 101, 'intron_end': 200}])
    assert comparison.verify_annotation(frame, path)['verified_positive_rows'] == 1
    frame.loc[0, 'position'] = 101
    with pytest.raises(ValueError, match='anchor differs'):
        comparison.verify_annotation(frame, path)


def test_selection_ignores_test_metrics():
    trials = [{'validation_macro_f1': 0.9, 'test_macro_f1': 0.1, 'name': 'best'},
              {'validation_macro_f1': 0.8, 'test_macro_f1': 1.0, 'name': 'worse'}]
    assert comparison.select_best(trials)['name'] == 'best'
    trials[0]['test_macro_f1'], trials[1]['test_macro_f1'] = 0, 100
    assert comparison.select_best(trials)['name'] == 'best'
