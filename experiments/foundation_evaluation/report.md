# F01 — Evaluation and calibration review

**Completed; retain v006 mined32 seed42. F02 may proceed only after completion/recipe verification.** No promotion rule, historical conclusion, model, training recipe or production default changed. User addendum allows assessing missing-artifact reproduction, not initiating training without separate authorization; no artifacts were missing and no training was needed.

## 1. Ranking

1,763 historical files/identities verified, including both parent handoffs, role/reference manifests, nine model/weight/policy sets and every saved development score array. Prior exhaustive coordinate/truth/motif/real-context checks remain hash-bound. All original 10kb regional class/branch/stratum/profile metrics on selection/assessment reproduced exactly from arrays, not just rounded report values. `verification.json` contains exact evidence paths and SHA256s. Only tune/select/assessment X outcomes accessed; all are previously exposed development.

`metrics.py` defines AP and top-k on explicitly eligible, comparable strand-positions. k=annotated positives, hits among first k / k, descending scores then ascending (1-based genomic position, strand) ties; no positives means unavailable. Position identity includes strand. All-positive AP=1. Unsupported strata stay null. `ranking.csv` gives full-reference and 10kb common-long/native-short/fallback strata by region, class and seed. Hybrid branch scores are never pooled for ranking. Top-k is not proof of published-benchmark comparability.

Mean paired long-eligible donor/acceptor ranking gains, averaged over seeds/classes on pooled positions:

| Role | Long vs v006 (A ranking) AP / top-k | Long vs matched short (B ranking) AP / top-k |
|---|---|---|
| Selection | +0.060513 / +0.058713 | +0.058620 / +0.058045 |
| Assessment | +0.036684 / +0.048093 | +0.038849 / +0.055032 |

All three seeds have positive mean AP and top-k deltas in both comparisons/roles. These support better long-eligible ranking on these development regions, not independent biological validation or a pure architecture effect. A changes cohort as well; B retains longer input/depth/parameter confounding.

## 2. Frozen operating point

Exact primary reproduction, seed101 B selection10kb acceptor: **473/568 TP,157 unmatched →451/568 TP,94 unmatched**. Precision .750794→.827523, recall .832746→.794014 (−.038732), F1 .789649→.810422. Regional TP deltas **−17,+1,−6**, on 174/200/194 eligible annotations. Region0 recall .890805→.793103 despite F1 increasing .813648→.816568. Region0 contributes 17 of22 net lost acceptors; region1 improves by1. `primary_reproduction.json` and `operating10kb.csv` preserve exact counts.

Thus the recall safeguard is a real operating-point failure, not an AP defect or merely a cross-cohort comparison artifact. Reused matched-budget evidence shows attainable better recall from the long PR curve, not a prospectively validated replacement threshold. Original per-class/branch pooled tune max-F1 and all recall70/80/90/95 profiles remain frozen. Exact thresholds are inherited at policy paths/hashes in recipe.json; `frozen_scorecard.csv` includes all original 1/2/10kb roles/profiles/regions, denominators, eligibility, unmatched/genomic kb and all-annotation recall. Unscored positions are not negatives.

Calibration review is reused, not rerun as another policy contest: original pooled max-F1 heldout-tune F1 .84850131; macro-region .84851846 (+.00001715); plateau005 failed16 tune-transfer safeguards despite later passing exposed predictive gates. No post-outcome policy adopted. Threshold-stability, matched-budget and transfer evidence paths remain bound in verification.json.

## 3. Regional and seed stability

| Role/comparison | Mean routed F1 gain | Seed-mean range | Leave-one-region-out range across seeds/omissions |
|---|---:|---:|---:|
| Selection A | +.046666 | +.037747 to +.053307 | +.035335 to +.069578 |
| Selection B | +.049073 | +.039686 to +.055524 | +.030446 to +.059004 |
| Assessment A | +.042602 | +.038808 to +.048754 | +.035313 to +.052403 |
| Assessment B | +.050208 | +.045287 to +.057580 | +.041044 to +.057990 |

`paired_stability.json/csv` retains raw paired class deltas, exact pooled denominators and each omission, including C cross-cohort diagnostic. These gains exceed .01 descriptively but do not override any .02 class-recall or other safeguard. A/B/C identities are unchanged. Original A18/18 and B17/18 predictive checks remain; B seed101 recall failure persists. C is reported separately and is not an isolated routing effect.

Reused threshold logit SD across seeds vs single tuning regions: incumbent acceptor .4195 vs .4309; long acceptor .2604 vs .2484; long donor .4275 vs .5142. A −.25 logit threshold shift changes long selection recall by mean +.02922 donor/+.03414 acceptor, assessment +.02136/+.01587. Calibration transfer, regional heterogeneity and seed effects are each measurable; these data do **not** identify a causal percentage of instability attributable to each. No defensible new independent-unit interval from three exposed regions; historical descriptive block intervals are explicitly exploratory, not genome-wide confidence. Seeds are not biological replicates.

## 4. Deployment

Identity-verified historical complete native Apple M3/16GiB float32 MPS warm10kb medians: incumbent1.0172s, hybrid4.0051s, one warmup+three synchronized repetitions, batch128/one CPU thread, both strands including validation/encoding/call assembly. No timing rerun required because scanner/policies unchanged. This is not browser latency. Coverage at1/2/10kb is68.10/84.05/96.81% of requested strand-positions; no hybrid loss against short eligibility. Complete-route quality and long-eligible ranking remain separate from full-reference quality.

## Decision, limitations and verification

Supported: better long-eligible ranking and mean routed F1 on exposed panels; exact operating-point recall failure concentrated in region0. Inconclusive: robust out-of-region calibration, causal architecture explanation, how much instability is seed vs regional vs calibration. Unmeasurable here: untouched generalization, biological correctness of unmatched calls, browser cost. Retain all safeguards and v006; unchanged hybrid research-only.

Focused metric tests:3 passed. Application+v009+new metric regression:211 passed,140 warnings,2 subtests. Supplementary calibration/diagnostic contracts separately:5 passed. Generic legacy import names require isolated pytest processes. Tests cover ties, masks, empty/all-positive strata, strand IDs and invalid scores/IDs. No scientific job failed or was interrupted. Exact logs and process cleanup states under results/foundation_evaluation/jobs/; supervisor terminates owned groups and guards and bounds memory/time.

Reproduce from repository root (read-only historical artifacts required):

```sh
python experiments/foundation_evaluation/supervise.py --seconds 600 verify_REPLAY python experiments/foundation_evaluation/run.py verify
python experiments/foundation_evaluation/supervise.py --seconds 900 replay_REPLAY python experiments/foundation_evaluation/run.py replay
python experiments/foundation_evaluation/supervise.py --seconds 120 stability_REPLAY python experiments/foundation_evaluation/run.py stability
```

A fresh separately authorized output root/clock is required for any later session; never reset the completed clock or overwrite outputs. Core entry points accept no fit/training operation. Saved compact output hashes and final clock/cleanup checks are in completion.json. F01 invocation start01:12:22Z, hard deadline03:12:22Z; finished early. No locked outcomes, external data, new dependencies, commits/pushes or F03+ execution.
