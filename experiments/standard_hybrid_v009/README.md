# Standard hybrid v009 — completed experiment

Read `report.md` for the decision, `recipe.json` for the exact retained v006 handoff to v010. **Do not automatically execute v010.** No production/default scanner changed.

## Reproduction

Run from repository root with the existing local Python/PyTorch/MPS environment. Large ignored local data, original reference files, all inherited score arrays and weights are required. This completed root is immutable: for a new authorized replication, first choose fresh experiment/results paths, record a new invocation clock/deadline, and point the scripts/supervisor to that fresh root. Never overwrite this run or reset its clock. The following are the actual stages used here (failed test/helper attempts and their fixes are documented in the report and preserved in job/failure logs):

```sh
python experiments/standard_hybrid_v009/supervise.py --seconds 180 focused-tests-one-thread python -m pytest -q experiments/standard_hybrid_v009/test_standard_hybrid_v009.py
python experiments/standard_hybrid_v009/supervise.py --seconds 300 prepare python -u experiments/standard_hybrid_v009/run.py prepare
python experiments/standard_hybrid_v009/supervise.py --seconds 900 parity python -u experiments/standard_hybrid_v009/run.py parity
python experiments/standard_hybrid_v009/supervise.py --seconds 600 screen42 python -u experiments/standard_hybrid_v009/run.py screen --seed 42
python experiments/standard_hybrid_v009/supervise.py --seconds 300 timing python -u experiments/standard_hybrid_v009/run.py timing
# Both repeats were allocated after seed42 passed the frozen screen.
python experiments/standard_hybrid_v009/supervise.py --seconds 600 screen73 python -u experiments/standard_hybrid_v009/run.py screen --seed 73
python experiments/standard_hybrid_v009/supervise.py --seconds 600 screen101 python -u experiments/standard_hybrid_v009/run.py screen --seed 101
python experiments/standard_hybrid_v009/finalize.py freeze-checks
python experiments/standard_hybrid_v009/supervise.py --final --seconds 300 verify-final python -u experiments/standard_hybrid_v009/finalize.py verify
python experiments/standard_hybrid_v009/supervise.py --final --seconds 300 regression-tests python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py experiments/standard_context_v008/test_standard_context_v008.py experiments/standard_hybrid_v009/test_standard_hybrid_v009.py experiments/standard_hybrid_v009/test_metrics_v009.py
python experiments/standard_hybrid_v009/finalize.py summarize
```

All jobs are owned process groups with per-job and absolute wall/monotonic limits, RSS/disk bounds, sampled state and cleanup. The hard cap is **10,800 seconds**, with heavy work stopping at least 25 minutes before the absolute deadline, not the older five-hour budget.

## Output index

- `plan.md`, `clock.json`: prospective protocol and original immutable deadline.
- `manifest.json`: model/weight/policy/score/reference/parent/source hashes, paths, settings and prior-file preservation hashes; no weights copied.
- `hybrid.py`: experiment-only actual routed both-strand complete request; not wired into defaults.
- `run.py`: outcome-free identity/alignment preparation, saved-score cropped replay, direct parity and combined-request timing.
- `seed{42,73,101}_gates.json`: compact gates, annotation totals and routing shares.
- `seed*_metrics.csv`: class/profile/motif/branch metrics, regions, eligible/all-site recall and unmatched/kb. Routed AP is intentionally unavailable; branch AP is comparable only on identical positions.
- `seed*_lengths.csv`: supported positive-site length strata with counts/achieved recall.
- `timing.json`: raw warm repetitions, cold model load, first warmups, execution counts and allocator readings.
- `final_checks.json`, `final_checks_sources.json`: real-model boundary/ambiguity fixtures, CPU/MPS reload and prior-file preservation checks, supplemental source freeze.
- `results.json`: decision, all gates, paired variability, actual job budgets/statuses, timing and cleanup.
- `recipe.json`: exact retained scanner/policies and research-only context lead for v010, with limitations.
- `results/standard_hybrid_v009/`: large per-seed JSON (including full-reference diagnostics), verified parity/boundary `.npz` fixtures, alignment records and all incremental job logs/status.

All data roles are exposed development X; no locked-test outcomes were opened, and no models were trained. Annotation-unmatched is not a verified biological error. Cross-cohort v006/v007 comparisons are scanner comparisons, not isolated architectural evidence.
