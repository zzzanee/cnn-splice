"""Independent saved-summary and conservation checks; never rerun foundation audits."""
import argparse
import json

import numpy as np
import pandas as pd

from provenance import BASE, HERE, ROOT, dump, load, sha


def verify(record=False):
    provenance = load(HERE / 'provenance.json')
    assert provenance['passed']
    for path, record in provenance['records'].items():
        assert sha(BASE / path) == record['sha256'], path
    m = pd.read_csv(HERE / 'metrics.csv', keep_default_na=True)
    t = pd.read_csv(HERE / 'transitions.csv')
    sites = pd.read_csv(HERE / 'disagreement_sites.csv')
    counts = pd.read_csv(HERE / 'disagreement_counts.csv')
    assert not m.duplicated(['seed', 'region', 'label', 'model', 'cohort', 'stratum']).any()
    assert not t.duplicated(['seed', 'region', 'label', 'comparison', 'population']).any()
    assert not sites.duplicated(['seed', 'assembly', 'chromosome', 'crop_start', 'crop_end', 'position', 'strand', 'label']).any()
    assert (t.n == t[['both', 'neither', 'short_only', 'long_only']].sum(axis=1)).all()
    assert (m.excluded_annotations == m.all_annotated_sites - m.reference_sites).all()
    expected_f1 = (2 * m.tp / (m.tp + m.unmatched + m.reference_sites)).where(m.reference_sites > 0)
    assert np.allclose(m.f1, expected_f1, equal_nan=True)
    assert (sites[~sites.long_eligible][['long_score', 'long_call', 'long_input_bases']].isna()).all().all()
    common = m[m.cohort == 'common_long10kb']
    f01 = pd.read_csv(BASE / 'experiments/foundation_evaluation/ranking.csv')
    f01 = f01[(f01.role == 'assessment') & (f01.cohort == 'long10kb')]
    joined = common.merge(f01, on=['seed', 'region', 'label', 'model', 'stratum'], suffixes=('_new', '_old'), validate='one_to_one')
    assert len(joined) == len(common)
    for column in ('eligible_positions', 'reference_sites', 'ap', 'top_k_hits', 'top_k_hit_rate'):
        assert np.allclose(joined[column + '_new'], joined[column + '_old'], atol=1e-12, rtol=0, equal_nan=True), column
    old = pd.read_csv(BASE / 'experiments/foundation_evaluation/operating10kb.csv', dtype={'region': str})
    old = old[(old.role == 'assessment') & (old.scanner == 'hybrid') & (old.branch == 'long') & (old.profile == 'balanced')]
    long_rows = common[(common.model == 'long') & (common.region != 'pooled')]
    joined = long_rows.merge(old, on=['seed', 'region', 'label', 'stratum'], suffixes=('_new', '_old'), validate='one_to_one')
    assert len(joined) == len(long_rows)
    for column in ('tp', 'unmatched', 'reference_sites', 'eligible_positions', 'precision', 'recall', 'f1'):
        assert np.allclose(joined[column + '_new'], joined[column + '_old'], atol=1e-12, rtol=0, equal_nan=True), column
    for row in t.itertuples():
        if row.comparison != 'matched_vs_long' or row.population not in ('annotated_common', 'unannotated_common'):
            continue
        mm = common[(common.seed == row.seed) & (common.region == row.region) & (common.label == row.label) & (common.stratum == 'all')]
        field = 'tp' if row.population == 'annotated_common' else 'unmatched'
        assert int(mm[mm.model == 'matched'][field].iloc[0]) == row.both + row.short_only
        assert int(mm[mm.model == 'long'][field].iloc[0]) == row.both + row.long_only
    for row in counts.itertuples():
        d = sites[(sites.region == row.region) & (sites.label == row.label) & (sites.group == row.group)]
        assert len(d) == 3 * row.count and int(d.long_eligible.sum()) == 3 * row.long_eligible
        assert row.count == row.long_eligible + row.short_only
    pooled = common[(common.region == 'pooled') & (common.stratum == 'all')]
    differences = []
    for control in ('matched', 'incumbent'):
        a = pooled[pooled.model == control].set_index(['seed', 'label'])
        b = pooled[pooled.model == 'long'].set_index(['seed', 'label'])
        delta = b[['ap', 'top_k_hit_rate', 'f1', 'recall']] - a[['ap', 'top_k_hit_rate', 'f1', 'recall']]
        differences.append(dict(control=control, across_seed_class_mean=delta.mean().to_dict(),
                                per_seed_class_mean=delta.groupby('seed').mean().to_dict('index')))
    agreement = {}
    for group in ('shared_miss', 'shared_unmatched'):
        d = sites[sites.long_eligible & (sites.group == group)]
        calls = d.pivot(index=['assembly', 'chromosome', 'crop_start', 'crop_end', 'position', 'strand', 'label'], columns='seed', values='long_call').astype(bool)
        agreement[group] = dict(n=len(calls), called_by_any_long_seed=int(calls.any(axis=1).sum()),
                                called_by_all_long_seeds=int(calls.all(axis=1).sum()),
                                called_by_no_long_seed=int((~calls.any(axis=1)).sum()))
    summary = dict(full_common_ranking_and_frozen_policy_deltas=differences, long_seed_overlap=agreement,
                   uncertainty='Three exposed regions on one reference; seeds are not independent biology. No genome-wide confidence interval.')
    if record:
        dump(HERE / 'summary.json', summary)
    else:
        assert load(HERE / 'summary.json') == json.loads(json.dumps(summary))
    roles = load(HERE / 'roles.json')
    assert roles['execute_by_default'] is False and roles['assessment_is_independent'] is False
    for control in roles['controls'].values():
        for path_field, hash_field in [('model_path', 'model_sha256'), ('policy_path', 'policy_sha256')]:
            assert sha(BASE / control[path_field]) == control[hash_field]
    for resource in roles['data'].values():
        assert sha(BASE / resource['path']) == resource['sha256']
    outputs = {p.name: sha(p) for p in HERE.iterdir() if p.is_file() and p.name not in ('verification.json', 'completion.json', 'recipe.json', 'report.md')}
    result = dict(passed=True, unchanged_input_files=len(provenance['records']),
         f01_ranking_rows_reproduced=len(common), f01_long_operating_rows_reproduced=len(long_rows),
         exact_disagreement_seed_rows=len(sites), transition_rows=len(t),
         identities_masks_counts_and_policy_conservation=True, outputs_sha256=outputs,
         reserved_resources_opened=False, new_inference=False, new_fits=False)
    if record:
        dump(HERE / 'verification.json', result)
    else:
        assert load(HERE / 'verification.json') == result
    print('PASS: unchanged inputs, F01 ranking/long counts, exact disagreement IDs, masks, transitions and frozen roles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true', help='Record initial verification before completing a fresh run')
    args = parser.parse_args()
    verify(args.record)
