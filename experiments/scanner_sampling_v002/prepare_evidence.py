"""Run from repository root before scanning; no model predictions are read."""
import csv
from contextlib import closing
import json
from pathlib import Path
import sys

from Bio import SeqIO
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_cnn import file_sha256, split_by_chromosome

ROOT = Path('results/scanner_sampling_v002')
OUT = Path('experiments/scanner_sampling_v002')
REFERENCE = Path('results/scanner_pilot_v001/within/reference_w160/sites.csv')


def main():
    frames = {p: pd.read_csv(f'data/prepared/scanner_sampling_v002_{p}/c_briggsae/CGC2/windows.csv')
              for p in ('legacy', 'near')}
    keys = ['chrom', 'strand', 'position', 'label', 'sequence']
    def positives(frame):
        return sorted(map(tuple, frame.loc[frame.label != 'none', keys].values.tolist()))
    assert positives(frames['legacy']) == positives(frames['near'])
    splits = {p: split_by_chromosome(f, ['V'], ['X']) for p, f in frames.items()}
    for name in ('train', 'validation', 'test'):
        assert positives(splits['legacy'][name]) == positives(splits['near'][name])
    original = Path('data/prepared/scanner_pilot_v001_w160/c_briggsae/CGC2/windows.csv')
    regenerated = Path('data/prepared/scanner_sampling_v002_legacy/c_briggsae/CGC2/windows.csv')
    assert file_sha256(original) == file_sha256(regenerated)
    baseline = Path('results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42')
    metadata = json.loads((baseline / 'metadata.json').read_text())
    assert metadata['dataset']['sha256'] == file_sha256(original)
    assert metadata['training']['seed'] == 42
    assert metadata['input']['window'] == 160
    assert metadata['test_metrics']['test_evaluated'] is False
    report = {'legacy_byte_identical': True, 'dataset_sha256': file_sha256(original),
              'identical_positive_cohorts_before_and_after_overlap_removal': True,
              'baseline_model_sha256': file_sha256(baseline / 'model.ts'),
              'baseline_metadata_sha256': file_sha256(baseline / 'metadata.json'),
              'rows': {p: {s: dict(rows=len(f), positives=int((f.label != 'none').sum()))
                           for s, f in parts.items()} for p, parts in splits.items()}}
    with (OUT / 'cohort_check.json').open('x') as handle:
        json.dump(report, handle, indent=2)
    with closing(SeqIO.index('data/c_briggsae/genome.fna', 'fasta')) as genome:
        sequence = str(genome['X'].seq).upper()
    sites = pd.read_csv(REFERENCE)
    sites = sites.loc[sites.chrom == 'X']
    gene_midpoints = []
    with Path('data/c_briggsae/annotation.gff3').open() as handle:
        for line in handle:
            fields = line.rstrip().split('\t')
            if len(fields) == 9 and fields[0] == 'X' and fields[2] == 'gene':
                gene_midpoints.append((int(fields[3]) + int(fields[4])) // 2)
    def region(start, end, name):
        piece = sequence[start - 1:end]
        return dict(name=name, chrom='X', start=start, end=end,
                    annotated_sites=int(sites.position.between(start, end).sum()),
                    genes_by_midpoint=sum(start <= p <= end for p in gene_midpoints),
                    gc_fraction=(piece.count('G') + piece.count('C')) / len(piece),
                    ambiguous_bases=sum(piece.count(c) for c in set(piece) - set('ACGT')))
    historical = region(11087174, 11337173, 'historical')
    candidates = [region(s, s + 249999, 'tile') for s in range(1, len(sequence) - 249999, 250000)
                  if s + 249999 < historical['start'] or s > historical['end']]
    candidates.sort(key=lambda r: (r['annotated_sites'], r['gc_fraction'], r['start']))
    regions = [candidates[i] for i in (0, (len(candidates) - 1) // 2, len(candidates) - 1)]
    for r, name in zip(regions, ('sparse', 'median', 'dense')):
        r['name'] = name
    regions.append(historical)
    assert len({r['start'] for r in regions}) == 4
    assert all(a['end'] < b['start'] or b['end'] < a['start']
               for i, a in enumerate(regions) for b in regions[i + 1:])
    with (OUT / 'regions.json').open('x') as handle:
        json.dump({'rule': 'plan.json validation_regions; no predictions read',
                   'fasta_sha256': file_sha256(Path('data/c_briggsae/genome.fna')),
                   'sites_sha256': file_sha256(REFERENCE), 'candidate_tiles': len(candidates),
                   'regions': regions}, handle, indent=2)
    with (OUT / 'validation_intervals.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['chrom', 'start', 'end', 'strand'])
        for r in regions:
            for strand in ('+', '-'):
                writer.writerow([r['chrom'], r['start'], r['end'], strand])


if __name__ == '__main__':
    main()
