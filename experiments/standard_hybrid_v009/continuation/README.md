# v009b — Supplementary calibration and acceptance review

Read `report.md` and `recipe.json`. Original v009 files/criteria/verdict remain unchanged; this continuation has its own separately authorized7,200s clock. No v010 execution, training, architecture change, locked-test access or default change.

## Reproduction

Existing local ignored data/model/score artifacts and installed native Apple MPS environment are required. A clone alone is insufficient. Never overwrite this completed root or reset its clock. A separately authorized replication must use fresh experiment/results roots, a new invocation clock/deadline and corresponding root constants. From repository root, these are the executed stages:

```sh
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 120 focused-tests python -m pytest -q experiments/standard_hybrid_v009/continuation/test_continuation.py
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 300 prepare python -u experiments/standard_hybrid_v009/continuation/study.py prepare
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 900 calibrate python -u experiments/standard_hybrid_v009/continuation/study.py calibrate
# policy_selection.json and36 policy hashes are frozen BEFORE these comparisons.
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 1200 evaluate42 python -u experiments/standard_hybrid_v009/continuation/study.py evaluate --seed 42
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 1200 evaluate73 python -u experiments/standard_hybrid_v009/continuation/study.py evaluate --seed 73
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 1200 evaluate101 python -u experiments/standard_hybrid_v009/continuation/study.py evaluate --seed 101
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 120 diagnostic-tests python -m pytest -q experiments/standard_hybrid_v009/continuation/test_continuation.py experiments/standard_hybrid_v009/continuation/test_diagnostics.py
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 600 comparison-audit python -u experiments/standard_hybrid_v009/continuation/diagnostics.py audit
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 1200 score-diagnostics python -u experiments/standard_hybrid_v009/continuation/diagnostics.py scores
python experiments/standard_hybrid_v009/continuation/supervise.py --seconds 300 review-analysis python -u experiments/standard_hybrid_v009/continuation/review.py analyze
# Legacy generic-module imports need process isolation from continuation tests.
python experiments/standard_hybrid_v009/continuation/supervise.py --final --seconds 300 regression-isolated python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py experiments/standard_context_v008/test_standard_context_v008.py experiments/standard_hybrid_v009/test_standard_hybrid_v009.py experiments/standard_hybrid_v009/test_metrics_v009.py
python experiments/standard_hybrid_v009/continuation/supervise.py --final --seconds 120 supplementary-isolated python -m pytest -q experiments/standard_hybrid_v009/continuation/test_continuation.py experiments/standard_hybrid_v009/continuation/test_diagnostics.py
python experiments/standard_hybrid_v009/continuation/supervise.py --final --seconds 300 verify python -u experiments/standard_hybrid_v009/continuation/review.py verify
python experiments/standard_hybrid_v009/continuation/review.py finish
```

Prospective method definitions and selection rules are in `plan.md`, source hashes in `manifest.json`; descriptive diagnostics/review-only additions are frozen in `diagnostics_sources.json` and `review_sources.json`. No outcome-informed modification to the three calibration procedures, their selection rule or numerical gates is permitted. The supervisor reuses the bounded owned-process-group implementation, with this invocation's new clock and25min heavy-work reserve. Per-job budgets are also bounded by the earlier wall/monotonic remaining time.

## Output index

- `plan.md`, `clock.json`, `manifest.json`: prospective supplementary rules, original new deadline, input/source identities and original-file preservation hashes.
- `policy_selection.json`: TUNE-ONLY procedure choice and36 immutable fitted policy hashes; selection precedes all new selection/assessment comparisons.
- `thresholds.csv`, `tune_loro.csv`, `tune_region_transfer.csv`: full and regional thresholds, leave-one-region-out outcomes and single-region transfer. All5 profiles, seeds, classes and models preserved.
- `primary_comparisons.csv`, `all_gates.csv`, `gates_s*.json`: class/profile/branch metrics and complete mandatory A/B plus diagnostic C gates, including all unfavorable results.
- `paired_variability.csv`, `region_bootstrap.csv`: seed differences and descriptive3-region shared-block resampling; not independent biological confidence intervals.
- `pr.csv`, `pooled_matched_pr.csv`, `matched_budget_diagnostics.csv`: diagnostic achieved-recall and unmatched-budget comparisons; never deployment thresholds.
- `score_distributions.csv`, `error_summary.csv`, `reliability_summary.csv`, `reliability_seed101.svg`: annotation-relative distributions/calibration diagnostics with counts. Raw softmax is not a calibrated biological probability.
- `threshold_stability.csv`, `sensitivity_summary.csv`: seed/region threshold variability and fixed logit-threshold perturbations.
- `results.json`, `verification.json`, `completion.json`: compact classification/evidence/cost/clock/tests/original-preservation/cleanup.
- `recipe.json`: exact supported incumbent, primary research challenger, original/revised policies, A/B/C methodology and proposed user-reviewed v010 amendments. No plan sheet is automatically changed.
- `results/standard_hybrid_v009/continuation/`: large per-seed all-role evaluations/metric tables, calibration internals, per-profile sensitivity/reliability bins,36 policy files, compressed full PR curves and incremental owned-job logs/status.

Original v009 full-reference/length diagnostics and direct-inference fixtures remain at their original paths, unchanged and hash-verified. Reusing their native timings is valid only for the unchanged selected baseline scanner/policies; alternative policies are exploratory and have no new native runtime qualification.
