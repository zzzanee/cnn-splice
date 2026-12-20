# Consolidated F01/F02 research assessment

Session start2026-12-19T01:12:22Z; absolute deadline06:12:22Z. F01 individually capped at03:12:22Z; F02 started only after verified F01 completion at01:29:43.612638Z, individually capped at03:29:43.612638Z. Both completed early. Exact elapsed/cleanup hashes are in stage completion files and `results/foundation_session_completion.json`.

**Decision: retain v006 mined32 seed42 and original policies. Hybrid and mean3 remain research diagnostics, not supported replacements. No new model training/recipe/architecture, weight/default change, historical-conclusion revision, relaxed safeguard, locked-test access, external acquisition/upload, commit/push or F03+ execution.** All evidence is existing exposed C. elegans development data; three seeds are not independent biological replications.

## 1. Are existing evaluation methods reliably identifying better models?

**Measured:** the primary historical result is reproducible, not an evaluation-counting defect. F01 verified1,763 inherited identities and exactly replayed original10kb regional operating/ranking metrics. Long-context common-eligible assessment ranking improves mean AP+.036684 versus v006 and+.038849 versus matched short; new deterministic top-k agrees (+.048093/+.055032). Mean routed F1 gains also repeat. Yet seed101 matched acceptor recall genuinely drops473/568→451/568, while unmatched calls157→94. Precision/F1 improve while recall violates the frozen safeguard.

**Assessment:** the system can distinguish better ranking from an unacceptable deployed operating point **if reported separately**. Keep that safeguard, not an outcome-selected threshold rescue. Reliability for unseen regions/species is **not established**: current assessment is exposed development, only three blocks/role, incomplete provenance/homology separation, uncertain annotation completeness. A single F1/AP headline is insufficient; use F01's four-part ranking/operating-point/stability/deployment scorecard. Top-k here is not a comparable published benchmark.

## 2. How much instability relates to calibration, regions or seed?

**Measured:**17/22 net lost seed101 matched-hybrid acceptors come from selection region0 (77.3% of net loss; another region improves by1). Region0 recall drops9.77 points despite slightly higher F1. Historical assessment paired mean F1 gains have seed SD .00538 (actual vs incumbent) and .00650 (matched). A descriptive −.25 threshold-logit shift changes long selection acceptor recall by+.03414 on average but assessment by+.01587. Long acceptor threshold-logit seed SD .2604 and single-region SD .2484 are comparable in scale. Averaging v006 seeds adds1.55 AP/2.05 F1 points versus mean member assessment metrics, but does not resolve shared errors or all transfer failures.

**Not identifiable:** a causal percentage of variance due to each source. Seed score ranking, threshold selection and regional site mix interact; only three exposed regions and three fitted seeds cannot disentangle them. The threshold-shift diagnostic is not a deployable calibration improvement. Hypotheses that binary heads or normalization cure this remain untested.

## 3. What errors are consistently shared across models?

**Measured across the three verified v006 seeds, not every architecture:** on10kb assessment114/1,231 eligible annotations (55 donor,59 acceptor;9.26%) are missed by all three. This is54.55% of average-member missed count209. All three also call100 annotation-unmatched positions (43 donor,57 acceptor),25.38% of the394-position union and44.25% of average-member unmatched count226. All100 shared calls are canonical;94/114 shared misses are canonical and long-context eligible. Short-only shared miss rate18/124=14.52%, versus96/1,107=8.67% with long context available, a descriptive association—not a causal context test. Another31 annotations (13 donor/18 acceptor) are unscored ends, not model misses.

Region0 is not a universal error hotspot: region2 contributes45/114 shared assessment misses. High-confidence shared/discordant examples are saved with strand, exact position, motif class, scores and context; annotation discrepancies are **not verified biological errors**. Possible causes include shared training bias/model limitations, annotation incompleteness and regional heterogeneity; current evidence does not distinguish them.

## 4. Does averaging existing predictions meaningfully improve performance?

**Measured yes as a diagnostic, not a qualified scanner.** Equal-weight three-seed mean, with the original threshold procedure newly applied on tune only and frozen before evaluation:

| Assessment10kb comparison | Mean AP gain | Mean F1 gain |
|---|---:|---:|
| Mean3 vs mean member metrics |+.015493|+.020511|
| Mean3 vs representative seed42 |+.008234|+.011823|

Both class APs improve against every member, but not every top-k/region metric improves. Seed42 acceptor unmatched102→124 (+21.57%) fails the10% safeguard; selection donor recall vs73 loses2.29 points. Only5/18 predictive member×role×crop checks pass. Mean3 rescues just4/114 unanimous misses and retains all100 unanimously unmatched calls. Three-model complete-request latency was **not measured** and cannot be inferred from saved-score averaging or multiplying single-member timings. No Max/scanner implementation or promotion is justified.

## 5. Largest remaining limitation?

**Assessment, not a newly measured causal result:** the largest limitation to trustworthy research decisions is the lack of independent, prospectively separated evidence with fully audited provenance/annotation. The largest *observed residual error groups* are shared canonical misses/unmatched calls despite adequate context, not merely unlucky seeds. Architecture capacity, softmax coupling or incomplete labels could contribute, but none is established as the dominant cause. Do not claim a data audit or homology audit was completed here; that belongs to F03.

## 6. Research priorities

1. **Next authorization: F03 only**, to audit data limitations/roles/provenance and determine whether prospective development/independent evidence can be reserved without opening locked outcomes. Use shared-error IDs/rates as hypotheses, not verified label corrections.
2. Complete **F04** before making local-browser/runtime claims. Profile whole requests; saved scores establish no ensemble/browser timing.
3. Review F01–F04, then freeze common B01–B03 roles/comparison sequence. Make **one controlled conventional recipe change at a time**, paired with exact controls; no combined binary-head-plus-normalization attribution claim. Assess calibration on prospective development, never rescue known selection/assessment outcomes.
4. Keep B03 confirmation before architecture research. Mean3 can inform a separately authorized Max feasibility study only after call-budget and full-request cost questions are predeclared.

No stage beyond F02 was executed. These are recommendations, not authorization or new experiments.

## 7. Plans to reconsider before execution

- **v010–v013:** defer until the foundation/baseline queue is satisfied; keep current A/B mandatory, C explicitly cross-cohort diagnostic and numerical safeguards unchanged. Long input, receptive field, depth and head/context statistics remain confounded; planned isolating comparisons are still needed if later justified.
- **Calibration:** do not adopt plateau005 from its exposed predictive successes; it failed tune-transfer eligibility. Do not widen recall safeguards or choose a policy from these known outcomes.
- **Max/ensembling:** replace “cheap/free improvement” expectations with the measured ranking gain **and** unmatched-call failures; no runtime conclusion or development implementation here.
- **Opus proposals:** binary heads, normalization, negative sampling, dense inference and composition priors remain hypotheses. Shared canonical errors are not evidence that any one is the cure. Avoid an architecture bundle that prevents causal attribution.
- **v014/public superiority:** keep locked-test access sealed and separate. Current evidence neither supports an independent release claim nor comparison superiority against SpliceAI/SPLAM; no safeguard or plan was relaxed.

## Reports, reproducibility and limits

- [F01 report](../experiments/foundation_evaluation/report.md), [recipe](../experiments/foundation_evaluation/recipe.json), metric definitions/tests, full-reference/branch rankings, frozen operating scorecard, paired regional/seed/LORO deltas and exact primary reproduction.
- [F02 report](../experiments/foundation_errors/report.md), [recipe](../experiments/foundation_errors/recipe.json), tune-frozen policy, scorecards, overlap strata/denominators, high-confidence examples, ensemble error transitions and adverse diagnostic gates.
- F01 regression211 passed/2 subtests; inherited calibration diagnostics5 passed separately. Final F02 application+focused regression189 passed/2 subtests. Known140 warnings include environment compatibility warnings, not new scientific failures.
- One independent F02 verification initially found unsupported zero-positive motif-stratum precision encoded0 instead of null. Fixed locally, added a test, preserved pre-fix source/freeze/outputs and failed log, reran replay.129 precision presentations corrected; supported quality results, counts and policy unchanged. No scientific run interrupted.
- No external dependencies, expensive inference or new training needed. Historical native MPS complete-request timings reused only with verified unchanged scanner/policies; no browser or mean3 runtime claims. Exact elapsed/job cleanup and output identities are machine-readable in completion files. Large historical ignored artifacts remain necessary; a clone alone is not a reproduction bundle.
