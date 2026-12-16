"""Small, offline checks for reusable species datasets and pooled training."""

import csv
import json
from pathlib import Path
import random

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


def test_gff2_rejected_before_processing(inputs):
    table, root = inputs
    record = multi.read_table(table)[0]
    Path(record['annotation_path']).write_text('##gff-version 2\n')
    with pytest.raises(ValueError, match='GFF3'):
        multi.main(['prepare', '--table', str(table), '--prepared-dir', str(root)])
    assert not root.exists()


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
