# F02 — Shared errors and equal-weight seed average

**Completed diagnostic; retain exact v006 mined32 seed42. No promotion or Max implementation. F03 not started.** F01 completed and all handoff output hashes were verified before F02. All three v006 seeds42/73/101 were available and verified against common roles, positions, strand, truth, motifs and context. No training/reproduction, new architecture/recipe, production change, locked outcomes, download/upload or commit/push.

## 1. Ranking: meaningful but development-only average gain

Predeclared arithmetic mean of aligned per-class scores, three equal weights; stable float64 accumulation (identical arrays remain unchanged). No different cohorts or long/short branches mixed. Alignment rejects missing/permuted/duplicate identities and inconsistent labels/motifs. Ensemble calibration reused the existing pooled per-class maximum-F1/highest-threshold tie and recall70/80/90/95 procedures, fit on **tune only**, policy saved/hashed before selection/assessment calculation. `policy_freeze.json` binds inputs, sources, policy identity and original timestamp. Balanced donor/acceptor thresholds .9632681210835775/.9723212917645773. No outcome-derived threshold replacement.

Primary10kb pooled class-mean deltas:

| Role/control | Mean AP delta | Mean top-k delta | Mean frozen F1 delta |
|---|---:|---:|---:|
| Selection/mean member metrics | +.020895 | +.017622 | +.020880 |
| Assessment/mean member metrics | +.015493 | +.017825 | +.020511 |
| Selection/representative seed42 | +.012660 | −.000880 | +.007049 |
| Assessment/representative seed42 | +.008234 | +.010511 | +.011823 |

Mean AP and F1 improve against **each** member on both selection/assessment; top-k does not uniformly improve (selection acceptor vs42 decreases .001761). Comparing with the arithmetic mean of member metrics is not the same as comparing with the strongest member. Full-reference ranking,1/2/10kb class/profile/motif/region denominators and all seed members are in `scorecard.csv`; paired deltas in `comparisons.csv`. F01 definitions used, and this single short branch legitimately has one common ranking scale. No literature or untouched-generalization claim.

## 2. Operating point: useful tradeoff, safeguards still fail

Assessment10kb balanced:

| Model | Donor AP / P / R / F1 | Donor TP/unmatched | Acceptor AP / P / R / F1 | Acceptor TP/unmatched |
|---|---|---|---|---|
| Seed42 | .918101/.831461/.834138/.832797 |518/105|.893675/.833061/.834426/.833743|509/102|
| Seed73 | .897960/.777293/.859903/.816514 |534/153|.889555/.806962/.836066/.821256|510/122|
| Seed101 | .898884/.854641/.785829/.818792 |488/83|.893594/.817742/.831148/.824390|507/113|
| Mean3 | .920846/.852273/.845411/.848828 |525/91|.907396/.811263/.873770/.841358|533/124|

Denominators621 donors/610 acceptors,1,161,720 eligible strand-positions per class,600 genomic kb. Mean3 unmatched/kb .151667 donor/.206667 acceptor. Acceptor recall gains vs seed42 .039344 cost22 additional unmatched (**+21.57%**, over the10% allowance). Selection acceptor unmatched116→146 (**+25.86%**). Selection donor recall against seed73 .850088→.827160 (−.022928), beyond .02. Selection donor unmatched vs101 75→103 (+37.33%). Predictive diagnostics pass only5/18 member×role×length comparisons; all adverse details in `diagnostic_gates.json`. No regional class F1 regression>.03; this does not cancel class recall or unmatched failures. Minimum mean AP-or-F1 gain≥.01 applied at10kb, unchanged safeguards on all crop lengths; no latency gate claim.

Whole-query coverage is unchanged68.10/84.05/96.81% for1/2/10kb, unscored ends explicitly excluded. On assessment10kb,13 donor and18 acceptor annotations are unscored; mean3 all-annotation recall525/634=.828076 and533/628=.848726 versus eligible recall .845411/.873770. Unsupported motif strata are unavailable, not zero.

## 3. Shared errors, regional variation and seed effects

Frozen balanced member policies,10kb. Eligible annotated sites recovered by0/1/2/3 seeds (missed by3/2/1/0):

| Role/class | Eligible annotations | Recovered by0 /1 /2 /3 | Unscored annotations |
|---|---:|---|---:|
| Selection donor |567|58 /41 /71 /397|30|
| Selection acceptor |568|64 /38 /64 /402|26|
| Assessment donor |621|55 /50 /58 /458|13|
| Assessment acceptor |610|59 /31 /65 /455|18|

Assessment **114/1,231 (9.26%)** eligible annotations are missed by all three. These account for54.55% of the average member's209 missed annotations; shared difficulty is not only one bad seed. Mean3 rescues0/55 shared donor misses and4/59 acceptor misses, without losing any annotation unanimously recovered by members. Thus110/114 shared misses remain. Changing the ensemble operating point and ranking are different mechanisms; rescues do not estimate an irreducible error floor.

Unannotated eligible strand-positions called by0/1/2/3 seeds (per-class denominators, not verified negatives):

| Role/class | Called by0 /1 /2 /3 | Union of calls |
|---|---|---:|
| Selection donor |1,160,950 /115 /43 /45|203|
| Selection acceptor |1,160,921 /99 /67 /65|231|
| Assessment donor |1,160,884 /132 /40 /43|215|
| Assessment acceptor |1,160,931 /78 /44 /57|179|

Assessment100 unmatched positions are called by all three;25.38% of the394-position union, or44.25% of average member unmatched count226. Mean3 retains **all100**. It introduces5 assessment acceptor unmatched calls called by no member at its own frozen threshold. These are expected possible effects of different tune-frozen operating points, not an averaging alignment defect. `ensemble_error_transitions.json` records regional transitions.

### Largest measured groups and rival explanations

1. **Canonical sites with ample context:** assessment shared misses94 canonical long-eligible (48 donor+46 acceptor),18 canonical short-only (7+11),2 noncanonical acceptor long-eligible. Canonical long-context errors dominate counts, so insufficient query context alone cannot explain remaining errors. The two noncanonical acceptors are both missed, but n=2 cannot support a population conclusion; donor noncanonical n=5 has no shared miss here.
2. **Shared canonical unmatched calls:** all100 assessment shared calls are canonical;83 long-eligible (34 donor+49 acceptor),17 short-only (9+8). Consensus/high score does not establish biological truth. Examples such as minus-strand donor3034515 and acceptor3114690 have all three scores≥.99 but lack the reference annotation. `high_confidence_examples.csv` contains deterministic top20 per role/region/class/group, capped—not a census or verified false-positive list.
3. **Near-query-end burden:** short-only eligible sites (<640 but≥160 bases from half-open transcript-oriented query boundaries) have18/124 shared misses (14.52%); long-eligible96/1,107 (8.67%). Descriptive association only: composition/site mix differs, not a causal context test. Positions below short-context eligibility are unscored, never counted as misses. `overlap.csv/json` conserve all denominators and fully partition motif/context/end-distance strata, separately for1/2/10kb (not independent samples across lengths).
4. **Region0 is not a universal failure hotspot:** F01 matched seed101 hybrid recall loss had17/22 net losses in selection region0. Here v006 selection donor/acceptor shared misses by region are14/18/26 and9/24/31; assessment20/14/21 and13/22/24. Region2 contributes most pooled shared misses (selection57/122; assessment45/114), while all regions contribute. These are counts, not equal-denominator rates; CSV retains rates. Region0 assessment donor mean3 vs42 F1−.004393/recall−.017937; acceptor F1−.000214. Not a general cure for regional variation.

Rival explanations: shared training-distribution/model biases, incomplete/alternative annotations, composition/site-subtype heterogeneity and calibration transfer. Distinguish them through prospective role/provenance and independent annotation/evidence audit, matched motif/context/site-level comparisons, and a separately authorized one-variable training study—not assumptions from confidence or correlation. These data cannot identify a fraction of performance variance caused by seed, calibration or region. Averaging is neither an oracle ceiling nor a direct estimate of all seed noise.

## 4. Deployment and handoff

Saved-score averaging establishes **no** three-model end-to-end latency. Historical seed42 scanner native MPS10kb1.0172s is only a single-member baseline; do not multiply it into a claimed measured ensemble cost or infer browser feasibility. No ensemble scanner/default/Max product implemented. Pass this diagnostic to Max: worthwhile predictive lead, but acceptor call-budget and latency validation remain unresolved.

**F03 handoff only:** retain v006 exact model/policy/seed42 in recipe.json. Prioritize data roles/provenance/annotation completeness and reservable prospective development evidence; shared canonical errors with full context are the largest observed remaining groups. Do not open locked outcomes or begin F03 here. Keep hybrid ranking/operating-point evidence separate; do not combine cohorts into an ensemble.

## Verification, one corrected defect, clock and reproduction

- Independent verification reloaded F01 completion, every inherited source/evidence identity and the tune-frozen ensemble policy; independently recomputed arithmetic averaging to2e-16 and exactly refit tune thresholds.
- **3,240 historical member operating rows** across all roles/lengths/regions/profiles/strata reproduce exactly (floating tolerance1e-12); all overlap histogram and exhaustive stratum partitions conserve denominators.
- Initial independent check detected zero-positive motif-stratum precision reported0 instead of unavailable by the reused general operating helper. Corrected locally in F02, added regression test, preserved original sources/freeze/scorecards under `results/foundation_errors/pre_precision_fix/`.129 precision entries became null; supported metrics/counts/policies/ranking unchanged. Policy timestamp/thresholds unchanged; correction and source hashes recorded in policy_freeze.json. Failed check/log remains saved; no interrupted scientific job or threshold rescue.
- Initial focused tests7 passed; corrected focused tests5 passed; final application+F01/F02 focused suite: **189 passed,140 warnings,2 subtests** in101.50s. F01 separately verified legacy v009/calibration contracts. No legacy production code changed.
- Owned process groups/guards enforced with existing supervisor, incremental state and bounded jobs; actual elapsed, final output hashes and zero-owned-process checks in completion.json. Start01:29:43.612638Z, deadline03:29:43.612638Z; finished early, final25min reserve untouched.

Reproduction entry points (from repository root, local ignored data required): `python experiments/foundation_errors/run.py calibrate`, then `evaluate`, `errors`, and `python experiments/foundation_errors/assess.py`. Supervise via `python experiments/foundation_evaluation/supervise.py --stage foundation_errors --seconds <bound> <unique_job> python <entrypoint> <action>`. Calibration refuses overwriting a freeze; use a fresh separately authorized output root/clock for a future replay, never reset this completed clock. Existing outputs are sufficient to reproduce compact tables without inference. Tests: `python -m pytest -q tests experiments/foundation_errors/test_diagnostic.py experiments/foundation_evaluation/test_metrics.py`.
