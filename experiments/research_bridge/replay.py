"""R01 saved-score joins and frozen-policy diagnostics; no inference or fitting."""
import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from provenance import BASE, HERE, ROOT, dump, load, sha

spec = importlib.util.spec_from_file_location('r01_f01_metrics', BASE / 'experiments/foundation_evaluation/metrics.py')
f01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f01)
SEEDS = (42, 73, 101)
LABELS = ('donor', 'acceptor')
ASSEMBLY = 'GCF_000002985.6'
CHROM = 'NC_003284.9'
KEYS = ('assembly', 'chromosome', 'crop_start', 'crop_end', 'position', 'strand', 'label')


def masks(position, strand, panel_start, length=10000):
    offset = (np.asarray(position) - panel_start) % length
    oriented = np.where(np.asarray(strand), length - 1 - offset, offset)
    short = (oriented >= 160) & (oriented <= length - 160)
    long = (oriented >= 640) & (oriented <= length - 640)
    return short, long


def frame(a, label, start, end, assembly=ASSEMBLY, chromosome=CHROM):
    n = len(a['position'])
    if a['position'].dtype.kind not in 'iu' or a['strand'].dtype != bool:
        raise ValueError('Invalid coordinate/strand types')
    if a['strand'].shape != (n,) or a['scores'].shape != (n, 2):
        raise ValueError('Invalid coordinate/score shapes')
    if any(a[k].shape != (n, 2) or a[k].dtype != bool for k in ('truth', 'canonical')):
        raise ValueError('Invalid label/motif schema')
    if not np.isfinite(a['scores']).all() or np.any((a['scores'] < 0) | (a['scores'] > 1)):
        raise ValueError('Nonfinite or out-of-range scores')
    p = a['position']
    if np.any((p < start) | (p > end)):
        raise ValueError('Coordinate outside panel')
    crop = start + ((p - start) // 10000) * 10000
    i = LABELS.index(label)
    index = pd.MultiIndex.from_arrays([
        np.repeat(assembly, n), np.repeat(chromosome, n), crop, crop + 9999,
        p, np.where(a['strand'], '-', '+'), np.repeat(label, n)], names=KEYS)
    if not index.is_unique:
        raise ValueError('Duplicate physical IDs')
    short, long = masks(p, a['strand'], start)
    return pd.DataFrame(dict(score=a['scores'][:, i], truth=a['truth'][:, i],
                             canonical=a['canonical'][:, i], short=short, long=long), index=index)


def align(reference, candidate):
    if not reference.index.is_unique or not candidate.index.is_unique:
        raise ValueError('Duplicate join IDs')
    ids = candidate.index.get_indexer(reference.index)
    if len(candidate) != len(reference) or np.any(ids < 0):
        raise ValueError('Identity mismatch')
    candidate = candidate.iloc[ids]
    for column in ('truth', 'canonical', 'short', 'long'):
        if not np.array_equal(reference[column], candidate[column]):
            raise ValueError(f'Identity/label/mask mismatch: {column}')
    return candidate


def transitions(short_call, long_call, keep):
    a, b, keep = (np.asarray(x, dtype=bool) for x in (short_call, long_call, keep))
    if a.shape != b.shape or a.shape != keep.shape or a.ndim != 1:
        raise ValueError('Transition shape mismatch')
    result = dict(n=int(keep.sum()), both=int((keep & a & b).sum()),
                  neither=int((keep & ~a & ~b).sum()), short_only=int((keep & a & ~b).sum()),
                  long_only=int((keep & ~a & b).sum()))
    assert result['n'] == sum(result[k] for k in ('both', 'neither', 'short_only', 'long_only'))
    return result


def key(record, start):
    crop = start + ((record['position'] - start) // 10000) * 10000
    return (ASSEMBLY, CHROM, crop, crop + 9999, record['position'], record['strand'], record['label'])


def metrics(data, meta, threshold, total_annotations, total_positions, bases):
    y = data['truth'].to_numpy(bool)
    call = data['score'].to_numpy() >= threshold
    tp, fp, n = int((call & y).sum()), int((call & ~y).sum()), int(y.sum())
    ranked = f01.ranking(y, data['score'].to_numpy(), data.index.get_level_values('position').to_numpy(),
                         (data.index.get_level_values('strand') == '-').astype(bool))
    return dict(**meta, threshold=threshold, **ranked, tp=tp, unmatched=fp,
                precision=tp / (tp + fp) if n and tp + fp else None,
                recall=tp / n if n else None, f1=2 * tp / (tp + fp + n) if n else None,
                unmatched_per_genomic_kb=fp / (bases / 1000), all_annotated_sites=total_annotations,
                recall_all_annotated=tp / total_annotations if total_annotations else None,
                excluded_annotations=total_annotations - n, total_positions=total_positions,
                coverage=len(data) / total_positions if total_positions else None)


def replay():
    provenance = load(HERE / 'provenance.json')
    if not provenance['passed']:
        raise ValueError('Verified provenance required')
    # Reverify immediately before score access; never regenerate old audits.
    for path, record in provenance['records'].items():
        if sha(BASE / path) != record['sha256']:
            raise ValueError(f'Input changed after provenance freeze: {path}')
    panels = [p for p in provenance['panels'] if p['role'] == 'assessment']
    historical = [r for r in load(BASE / 'experiments/foundation_data/systematic_disagreements.json')
                  if r['role'] == 'assessment']
    f02 = [r for r in load(BASE / 'experiments/foundation_errors/overlap.json')
           if r['role'] == 'assessment' and r['length'] == 10000 and r['motif'] == 'all'
           and r['context'] == 'all' and r['distance_to_half_open_query_boundary'] == 'all']
    policies = {seed: {name: load(BASE / entry['evaluation'] / 'policy.json')['thresholds']['balanced']
                       for name, entry in provenance['paths'][str(seed)].items()} for seed in SEEDS}
    rows, site_rows, metric_rows, summaries = [], [], [], []
    pooled = defaultdict(list)
    totals = defaultdict(lambda: [0, 0])
    for panel in panels:
        region, start, end = panel['region'], panel['start'], panel['end']
        saved = {}
        for seed in SEEDS:
            saved[seed] = {}
            for name, entry in provenance['paths'][str(seed)].items():
                with np.load(BASE / entry['evaluation'] / f'assessment_{region}.npz', allow_pickle=False) as z:
                    saved[seed][name] = {k: z[k] for k in z.files}
        for label in LABELS:
            inc = {seed: frame(saved[seed]['incumbent'], label, start, end) for seed in SEEDS}
            ref = inc[42]
            # Verify exact expected population without depending on saved row order.
            expected = {(int(p), s) for p in range(start, end + 1) for s in ('+', '-')}
            if set(zip(ref.index.get_level_values('position'), ref.index.get_level_values('strand'))) != expected:
                raise ValueError('Incomplete reference population')
            del expected
            inc = {seed: align(ref, value) for seed, value in inc.items()}
            y, short, long = (ref[k].to_numpy(bool) for k in ('truth', 'short', 'long'))
            if np.any(long & ~short):
                raise ValueError('Long eligibility outside short eligibility')
            inc_calls = np.stack([inc[seed]['score'].to_numpy() >= policies[seed]['incumbent'][label] for seed in SEEDS])
            groups = dict(shared_miss=short & y & ~inc_calls.any(axis=0),
                          shared_unmatched=short & ~y & inc_calls.all(axis=0))
            old = next(r for r in f02 if r['region'] == region and r['label'] == label)
            assert int(groups['shared_miss'].sum()) == old['annotation_by_recovered_seeds'][0]
            assert int(groups['shared_unmatched'].sum()) == old['unmatched_by_calling_seeds'][3]
            assert int((short & y).sum()) == old['eligible_annotations']
            for group, keep in groups.items():
                found = set(ref.index[keep].tolist())
                source = [r for r in historical if r['region'] == region and r['label'] == label and r['group'] == group]
                expected = {key(r, start) for r in source}
                if len(expected) != len(source) or found != expected:
                    raise ValueError(f'F03 disagreement identity mismatch: {region}/{label}/{group}')
                lookup = {key(r, start): r for r in source}
                for idx in np.flatnonzero(keep):
                    old_site = lookup[ref.index[idx]]
                    assert bool(long[idx]) == old_site['long_context_available']
                    for member, seed in enumerate(SEEDS):
                        assert float(inc[seed]['score'].iloc[idx]) == old_site['scores'][member]
                        assert policies[seed]['incumbent'][label] == old_site['thresholds'][member]
                summaries.append(dict(region=region, label=label, group=group, count=int(keep.sum()),
                                      long_eligible=int((keep & long).sum()), short_only=int((keep & short & ~long).sum())))
            for seed in SEEDS:
                models = dict(incumbent=inc[seed],
                              matched=align(ref, frame(saved[seed]['matched'], label, start, end)),
                              long=align(ref, frame(saved[seed]['long'], label, start, end)))
                calls = {name: value['score'].to_numpy() >= policies[seed][name][label] for name, value in models.items()}
                populations = dict(full_common=long, annotated_common=long & y, unannotated_common=long & ~y,
                                   **{group: keep & long for group, keep in groups.items()})
                for comparison, a, b in (('matched_vs_long', 'matched', 'long'),
                                         ('v006_vs_long_cross_cohort', 'incumbent', 'long'),
                                         ('v006_vs_matched_cross_cohort', 'incumbent', 'matched')):
                    for population, keep in populations.items():
                        rows.append(dict(seed=seed, region=region, label=label, comparison=comparison,
                                         population=population, **transitions(calls[a], calls[b], keep)))
                for group, keep in groups.items():
                    for idx in np.flatnonzero(keep):
                        site_rows.append(dict(zip(KEYS, ref.index[idx]), seed=seed, region=region, group=group,
                                              truth=bool(y[idx]), canonical=bool(ref['canonical'].iloc[idx]),
                                              long_eligible=bool(long[idx]), v006_input_bases=320, matched_input_bases=320,
                                              long_input_bases=1280 if long[idx] else None,
                                              **{name + '_score': float(value['score'].iloc[idx]) if name != 'long' or long[idx] else None
                                                 for name, value in models.items()},
                                              **{name + '_call': bool(value[idx]) if name != 'long' or long[idx] else None
                                                 for name, value in calls.items()}))
                for name, value in models.items():
                    for cohort, mask in [('common_long10kb', long)] + ([] if name == 'long' else [('short_only10kb', short & ~long)]):
                        for stratum in ('all', 'canonical', 'noncanonical'):
                            motif = np.ones(len(ref), bool) if stratum == 'all' else ref['canonical'].to_numpy() == (stratum == 'canonical')
                            data = value.loc[mask & motif]
                            meta = dict(seed=seed, region=region, label=label, model=name, cohort=cohort, stratum=stratum)
                            n_all, n_positions = int((y & motif).sum()), int(motif.sum())
                            metric_rows.append(metrics(data, meta, policies[seed][name][label], n_all, n_positions, end-start+1))
                            pool_key = (seed, label, name, cohort, stratum)
                            pooled[pool_key].append(data)
                            totals[pool_key][0] += n_all
                            totals[pool_key][1] += n_positions
        dump(ROOT / 'status.json', dict(last_region=region, transition_rows=len(rows), site_rows=len(site_rows)))
        print('joined assessment region', region, flush=True)
    summary = pd.DataFrame(summaries)
    overall = summary.groupby('group')[['count', 'long_eligible', 'short_only']].sum().to_dict('index')
    assert overall['shared_miss'] == dict(count=114, long_eligible=96, short_only=18), overall
    assert overall['shared_unmatched']['count'] == 100
    for (seed, label, name, cohort, stratum), parts in pooled.items():
        n_all, n_positions = totals[(seed, label, name, cohort, stratum)]
        metric_rows.append(metrics(pd.concat(parts), dict(seed=seed, region='pooled', label=label, model=name,
                                  cohort=cohort, stratum=stratum), policies[seed][name][label], n_all, n_positions, 600000))
    df = pd.DataFrame(rows)
    group_columns = ['seed', 'label', 'comparison', 'population']
    pooled_transitions = df.groupby(group_columns, as_index=False)[['n', 'both', 'neither', 'short_only', 'long_only']].sum()
    pooled_transitions['region'] = 'pooled'
    pd.concat([df, pooled_transitions], ignore_index=True).to_csv(HERE / 'transitions.csv', index=False)
    pd.DataFrame(site_rows).to_csv(HERE / 'disagreement_sites.csv', index=False)
    pd.DataFrame(metric_rows).to_csv(HERE / 'metrics.csv', index=False)
    summary.to_csv(HERE / 'disagreement_counts.csv', index=False)
    dump(HERE / 'results.json', dict(stage='research_bridge', decision='retain', population='exposed development assessment X, fixed10kb crops',
                                    disagreement_counts=overall, balanced_policies=policies,
                                    exact_f02_f03_ids_and_scores_reconciled=True, score_join=KEYS,
                                    all_real_data_conservation_checks_passed=True, new_inference=False,
                                    new_training=False, fallback_counted_as_long=False))
    print('complete', overall, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.parse_args()
    replay()
