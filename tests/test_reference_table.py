"""The canonical inventory preserves historical reference settings and provenance."""

import csv
from pathlib import Path

from scripts.train_multi import read_table


ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def test_canonical_reference_table_preserves_all_panels_and_sources():
    canonical = rows('species_references.csv')
    by_species = {row['species_id']: row for row in canonical}
    assert len(by_species) == len(canonical)
    assert len(canonical) == 53
    assert sorted(path.name for path in ROOT.glob('species_references*.csv')) == [
        'species_references.csv']
    expected = {'c_elegans', 'c_briggsae', 'd_melanogaster', 'd_rerio', 'm_musculus'}
    for path in ('plant_reference_v001.csv', 'docs/reference_sources_v002.csv',
                 'docs/reference_sources_v003.csv'):
        for row in rows(path):
            expected.add(row['species_id'])
            assert all(by_species[row['species_id']][key] == value
                       for key, value in row.items())
    assert set(by_species) == expected
    # Extra provenance columns must remain compatible with the existing CLI loader.
    loaded = read_table(ROOT / 'species_references.csv')
    assert {record['species_id'] for record in loaded} == expected
    for record in loaded:
        for key in ('fasta_path', 'annotation_path'):
            assert Path(record[key]) == ROOT / by_species[record['species_id']][key]
