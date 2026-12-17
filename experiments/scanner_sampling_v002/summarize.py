"""Compact validation-only summaries; asserts per-region counts reconcile to evaluator."""
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import sys

from Bio import SeqIO
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from evaluate_intervals import read_reference_sites, safe_ratio, screening_metrics
from scan_cnn import read_intervals
from train_cnn import file_sha256

ROOT = Path('results/scanner_sampling_v002')
OUT = Path('experiments/scanner_sampling_v002')
TRUTH = Path('results/scanner_pilot_v001/within/reference_w160/sites.csv')


def main():
    regions = json.loads((OUT / 'regions.json').read_text())['regions']
    truth = defaultdict(list)
    with TRUTH.open() as handle:
        for r in csv.DictReader(handle):
            truth[r['chrom'], r['strand']].append(int(r['position']))
    for key in truth:
        truth[key] = sorted(set(truth[key]))
    def near(row):
        anchors = truth[row.chrom, row.strand]
        i = bisect_left(anchors, row.position)
        return any(abs(p - row.position) <= 160 for p in anchors[max(0, i - 1):i + 1])
    with closing(SeqIO.index('data/c_briggsae/genome.fna', 'fasta')) as genome:
        intervals = read_intervals(OUT / 'validation_intervals.csv', genome)
        sites, _ = read_reference_sites(TRUTH, intervals, genome, 160)
    rows = []
    for policy in ('legacy', 'near'):
        directory = ROOT / f'validation_{policy}'
        predictions = pd.read_csv(directory / 'predictions.csv')
        predictions['near_truth'] = [near(r) for r in predictions.itertuples()]
        original = pd.read_csv(directory / 'metrics.csv')
        for region in regions + [dict(name='pooled', start=1, end=10**12)]:
            pooled = region['name'] == 'pooled'
            local_sites = {k: v for k, v in sites.items() if region['start'] <= k[2] <= region['end']}
            calls = predictions.loc[predictions.position.between(region['start'], region['end'])]
            bases = 1000000 if pooled else region['end'] - region['start'] + 1
            for strategy in ('exhaustive', 'motif'):
                for profile in ('sensitive', 'balanced', 'selective'):
                    for screen in screening_metrics(local_sites, strategy):
                        label, stratum = screen['label'], screen['stratum']
                        subset = calls.loc[(calls.strategy == strategy) & (calls.profile == profile) & (calls.label == label)]
                        if stratum != 'all':
                            subset = subset.loc[subset.canonical == int(stratum == 'canonical')]
                        tp = int(subset.matched_reference.sum())
                        fp = len(subset) - tp
                        fn = screen['annotated'] - tp
                        if pooled:
                            match = original.loc[(original.strategy == strategy) & (original.profile == profile)
                                                 & (original.label == label) & (original.stratum == stratum)].iloc[0]
                            assert (tp, fp, fn) == (match.true_positives, match.false_positives, match.false_negatives)
                        rows.append(dict(policy=policy, region=region['name'], profile=profile,
                                         **screen, tp=tp, unmatched=fp, fn=fn,
                                         precision=safe_ratio(tp, len(subset)),
                                         recall_all=safe_ratio(tp, screen['annotated']),
                                         recall_scorable=safe_ratio(tp, screen['scorable_annotated']),
                                         f1_all=safe_ratio(2 * tp, len(subset) + screen['annotated']),
                                         unmatched_per_mb=1e6 * fp / bases,
                                         unmatched_within_160=int(((subset.matched_reference == 0) & subset.near_truth).sum()),
                                         genomic_bases=bases))
        for name in ('thresholds.json', 'runtime.json', 'provenance.json', 'metrics.csv'):
            destination = OUT / f'{policy}_{name}'
            with destination.open('xb') as handle:
                handle.write((directory / name).read_bytes())
    result = pd.DataFrame(rows)
    groups = ['policy', 'strategy', 'profile', 'label', 'stratum']
    counts = ['tp', 'unmatched', 'fn', 'annotated', 'scorable_annotated', 'unmatched_within_160']
    regional = result.loc[result.region != 'pooled'].groupby(groups)[counts].sum().sort_index()
    pooled = result.loc[result.region == 'pooled'].set_index(groups)[counts].sort_index()
    pd.testing.assert_frame_equal(regional, pooled)
    with (OUT / 'regional_metrics.csv').open('x') as handle:
        result.to_csv(handle, index=False)
    for policy in ('legacy', 'near'):
        source = Path(f'data/prepared/scanner_sampling_v002_{policy}/c_briggsae/CGC2/windows.sampling.json')
        with (OUT / f'{policy}_sampling.json').open('xb') as handle:
            handle.write(source.read_bytes())
    provenance = {'plan_sha256': file_sha256(OUT / 'plan.json'),
                  'intervals_sha256': file_sha256(OUT / 'validation_intervals.csv'),
                  'sites_sha256': file_sha256(TRUTH), 'test_evaluated': False,
                  'new_model_choice': 'Single predeclared seed; no further search or test evaluation.'}
    with (OUT / 'summary_provenance.json').open('x') as handle:
        json.dump(provenance, handle, indent=2)
    print(result.loc[(result.region == 'pooled') & (result.strategy == 'exhaustive') &
                     (result.profile == 'balanced') & (result.stratum == 'all'),
                     ['policy', 'label', 'tp', 'unmatched', 'precision', 'recall_all', 'f1_all',
                      'unmatched_per_mb', 'unmatched_within_160']].to_string(index=False))


if __name__ == '__main__':
    main()
