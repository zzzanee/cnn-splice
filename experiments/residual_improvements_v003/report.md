# Residual improvements v003 — no promotion

**Keep the historical residual seed-42 recommendation.** Three fits tested changes
to loss, negative sampling and checkpoint selection. None provided enough evidence
to replace the control. All used residual preset 1: 42,531 parameters, radius 160,
320-base input and one inference model.

The run started from a clean tree at `25730f6ca7a1efc9fdf942e033f3b78eb16a5116`
(see `evidence/environment.json`). Existing datasets, bundles and reports were kept,
and the frozen input hashes still match. No new dependency or external compute was used.

## Decision and study design

[Plan](plan.md), [exact input hashes](inputs.json), [execution code hashes](execution_code_hashes.json).
Numerical gates were frozen before fitting: mean donor/acceptor F1 +.01; class
F1 loss <=.005, recall loss <=.01; unmatched/Mb increase <=10% per class and pooled;
no regional class F1 loss >.03; no persistent >10% inference slowdown. A matched
seed-73 repeat with positive mean gain and the same safety gates was required.
Zero baseline unmatched permits only zero candidate unmatched; undefined primary
metrics block promotion. These are engineering, not biological validation standards.

- **Focal gamma 2, window selection:** rejected. Both classes lose recall/F1.
- **12.5% near-boundary quota, CE/window selection:** promising but **inconclusive**.
  Seed42 passes every quality/timing gate, but has no matched second-seed result.
- **Scanning checkpoint selection within focal fits:** rejected. Seed42 fails;
  seed73 improves mean F1 but increases donor unmatched/Mb by 33.3%, failing its gate.
  Mean gain is not directionally consistent across seeds.

The repeat was allocated **before assessment** to the strongest candidate on the
fixed selection panel: focal/scanning, not quota. This ranking did not generalize
to the assessment panel. We did not reopen selection after seeing assessment,
retroactively repeat quota, or silently extend the budget. The frozen plan deliberately
left the fourth authorized fit slot unused and required at least 15 minutes remaining
to start a repeat. Only 9.84 minutes remained at completion, insufficient for that rule.
There is no robust quota-gain claim and no newly recommended configuration/bundle.

## Methods and comparability

Baseline legacy CSV SHA256:
`c5660fa90e7d8f7cb9f15a8ae7ddc1e0af130c540b026b7476a04bf3d22da9af`.
It matches both historical seed42/73 metadata. Their already available CE models
were reused, not refitted. Residual preset/context, Adam .001, batch128, max20 epochs,
patience4, CPU threads1, MPS and I–IV/X/V assignments were fixed. Focal uses exactly
the same CSV and seed as CE. All training used `--withhold-test`; no test inference
occurred. V rows are read only by existing dataset/overlap preparation guards.

Frozen full-record-context, both-strand X panels:

| Role | 1-based inclusive coordinates | Bases | Donors / acceptors |
|---|---|---:|---:|
| Threshold tuning | 11087174–11137173 | 50,000 | 51 / 52 |
| Checkpoint/candidate selection | 6250001–6300000 | 50,000 | 30 / 30 |
| Dense assessment | 250001–350000 | 100,000 | 158 / 159 |
| Median assessment | 14250001–14350000 | 100,000 | 90 / 88 |

Each model/epoch independently tunes class thresholds on **tune only**, using the
existing tied-score balanced maximum scorable-F1 rule (higher threshold wins ties).
Sensitive .99 recall and selective .90 precision thresholds are also saved, but the
primary assessment is balanced/exhaustive. Motif thresholds in these sidecars are
explicitly disabled: motif scanning was not tested. Thresholds are hash-bound to
exact model and metadata and pass the normal inference loader's contract.
No thresholds are selected on selection/assessment anchors. No V tuning, scoring,
other-species search, or new biological non-site labels were introduced.

All 15 focal42 epochs were scanned on tune/selection; the selection panel chooses
**epoch8** versus window macro-F1 **epoch11**. On selection, mean F1 was baseline
.64204, focal/window .60380, quota/window .63821, focal/scan .65980. The repeat
scans all 16 focal73 epochs, choosing **epoch6** versus window-selected epoch12.
Ties favor earlier epochs. Early stopping itself remains window-F1 based: this is
an offline comparison within that fixed trajectory, not scanning-based early stopping
or a CE scanning-selector comparison. No extra fit was needed for checkpoint testing.
`frozen_choice.json`, per-epoch selection evidence and filesystem order checks show
that candidate/epoch choice preceded assessment. Seed73 focal/window was exported
but not separately scanned; only the predeclared winning procedure was repeated.

**Every C. briggsae chromosome was already trained on or consulted.** These disjoint
X panels separate this experiment's tuning/selection/assessment, but are still
previously consulted development regions, NOT independent validation/test data.
The sparse 60-site selection panel and 103-site tuning panel are small and evidently
not representative of all assessment behavior. No genome-wide performance is inferred.

## Sampling audit

Only the reserved quota changes from the existing near-boundary policy: **12.5%
near, 37.5% background, 25% GT, 25% AG**, rather than 25/25/25/25. The removed
12.5% goes entirely to background. Integer counts: hard=round(N*.5), GT=floor(hard/2),
AG=remainder, near=round(N*.125), background=remainder. The API caps rounded near
at the remaining count for small edge-case counts; this has no effect here.

| Category | Negatives |
|---|---:|
| Background | 74,589 |
| GT decoys | 49,726 |
| AG decoys | 49,726 |
| Near-boundary draws, offsets 1..160 | 24,863 |
| **Total** | **198,904** |

There are still 198,904 positives. Complete same-strand donor AND acceptor anchors
are excluded before positive context/ambiguity filtering; no negative is at true
same-strand distance zero. Full contexts, orientation/coordinate handling, ACGT-only
windows, explicit chromosome exclusions, positive-sequence exclusion, negative
sequence deduplication and whole-chromosome/exact-overlap safeguards remain.
Other categories can also land near truth: **52,260 / 198,904 (26.27%)** negatives
are actually within 1..160; 146,644 are farther. Thus 12.5% is a category quota,
not the observed fraction of all near-site negatives. No predictions were mined.

[Full category/chromosome/strand/distance audit](evidence/windows.sampling.json),
[manifest](evidence/manifest.json), [cohort assertions](evidence/cohort_check.json).
New CSV SHA256: `eac4ab6f8d065307f641aae9cec2eb938781fcf2ebdfbb4fc83ff4376a5c594d`.
Positive rows match legacy exactly before AND after overlap removal:

| Partition | Legacy total rows | Quota total rows | Identical positive rows |
|---|---:|---:|---:|
| Train I–IV | 236,234 | 238,004 | 118,931 |
| Window validation X | 85,302 | 83,179 | 40,894 |
| Unscored historical V | 76,051 | 76,404 | 38,858 |

**Confound:** window-validation negatives change, so checkpoint selection can change.
This is an end-to-end preparation-policy comparison, not an isolated training-only
intervention. There was no same-panel 25%-quota model control in this frozen run;
the earlier 25% report uses different regions/threshold tuning and is not a direct
dose-response comparison. Do not attribute the measured gain solely to quota size.

## Continuous assessment results

Precision/unmatched counts are **annotation-relative**; unmatched predictions are
not proven biological false positives. Scores are not calibrated probabilities.
Assessment denominator = **0.2 genomic Mb**, not .4 strand-Mb. Each class has
400,000 requested AND scorable strand-positions. All **248 donors / 247 acceptors**
are scorable for every candidate; sequence-end and ambiguity annotation/context
losses are zero. Thus all-site and scorable-site recall/F1 coincide here. Interior
full-record context does not establish performance on short cropped queries.

| Candidate / seed | Donor P / R / F1 | Acceptor P / R / F1 | Mean F1 | Unmatched/Mb D / A |
|---|---|---|---:|---:|
| Legacy CE / 42 | .7018 / .7782 / .7380 | .7520 / .7733 / .7625 | **.7503** | 410 / 315 |
| Focal, window / 42 | .7265 / .6532 / .6879 | .7510 / .7449 / .7480 | .7179 | 305 / 305 |
| Quota .125, CE / 42 | .8233 / .7702 / .7958 | .7765 / .8016 / .7888 | **.7923** | 205 / 285 |
| Focal, scan / 42 | .8621 / .6048 / .7109 | .8613 / .6032 / .7095 | .7102 | 120 / 120 |
| Legacy CE / 73 | .8065 / .5040 / .6203 | .7273 / .7449 / .7360 | .6782 | 150 / 345 |
| Focal, scan / 73 | .7980 / .6371 / .7085 | .7391 / .7571 / .7480 | .7283 | 200 / 330 |

Quota42 mean gain **+.04208**, class F1 gains +.05778 / +.02637; recall changes
−.00806 / +.02834; combined unmatched/Mb **725 → 490**. These pass single-seed
engineering gates, not the required replication gate. Within the same focal42 fit,
scanning rather than window checkpoint selection changes mean F1 **−.00772** on
assessment, despite improving the selection-panel score. Matched CE-to-focal/scan
mean changes are **−.04005 (42)** and **+.05009 (73)**: not consistent.
[Exact gates/failures](evidence/gates.json), [all counts and metrics](evidence/metrics.csv).

Per-region all-site F1, donor / acceptor, with pooled **tune** thresholds, never retuned:

| Candidate / seed | Dense | Median |
|---|---|---|
| Legacy CE / 42 | .7687 / .7723 | .6944 / .7475 |
| Focal, window / 42 | .7122 / .7500 | .6528 / .7447 |
| Quota .125 / 42 | .8041 / .8105 | .7831 / .7551 |
| Focal, scan / 42 | .6957 / .7126 | .7337 / .7044 |
| Legacy CE / 73 | .6109 / .7591 | .6341 / .7005 |
| Focal, scan / 73 | .6985 / .7692 | .7241 / .7164 |

Quota42 has no regional F1 deterioration. Focal42's dense donor and focal/scan42's
dense donor/acceptor and median acceptor losses exceed .03 and block promotion.
[Regional P/R/F1, TP/unmatched/FN, rates and strata](evidence/regional_metrics.csv).

Canonical strata (246 donors, 247 acceptors):

| Candidate / seed | Canonical donor P / R / F1 | Canonical acceptor P / R / F1 |
|---|---|---|
| Legacy CE / 42 | .8197 / .7764 / .7975 | .7764 / .7733 / .7748 |
| Focal, window / 42 | .8564 / .6545 / .7419 | .7572 / .7449 / .7510 |
| Quota .125 / 42 | .8253 / .7683 / .7958 | .7765 / .8016 / .7888 |
| Focal, scan / 42 | .8922 / .6057 / .7215 | .8613 / .6032 / .7095 |
| Legacy CE / 73 | .9254 / .5041 / .6526 | .7797 / .7449 / .7619 |
| Focal, scan / 73 | .8263 / .6382 / .7202 | .7857 / .7571 / .7711 |

Only **two noncanonical donors**: matched baseline42/focal42/quota42/focal-scan42/
baseline73/focal-scan73 recover 2/1/2/1/1/1, respectively. Too few for a detection
claim. There are **zero noncanonical reference acceptors**; recall is undefined.
All noncanonical precision/F1/call counts, including null zero-denominator cases,
remain in the CSVs. Strata do not establish annotation completeness.

## Resource use and inference timing

Hard bounds: <=4 fits, 60 minutes experimental execution, 8 GiB process RSS,
4 GiB new artifacts. **Actual: 3 fits, 3,009.47 s = 50.16 min, 1.345 GiB maximum
sampled process RSS, 1,406,333,980 bytes (~1.310 GiB) local experiment artifacts**;
compact evidence/logs add less than 1 MiB. No bound was extended or hit.
Serial jobs; parent sampled each worker/child RSS and artifact sizes once/second,
terminating the process group on a bound. `resources.json` has successful status;
`process_identity.json` maps sampled PIDs. Sampling can miss transient peaks; process
RSS is not isolated MPS allocation, serving memory, aggregate system RAM, or system
swap monitoring. MPS uses unified memory. Other host applications were present.

| New fit | Epochs / window-selected | Sum epoch seconds | Whole subprocess seconds | Peak sampled RSS GiB | Normal bundle bytes |
|---|---:|---:|---:|---:|---:|
| Focal42 | 15 / 11 | 751.79 | 758.71 | 1.325 | 398,602 |
| Quota42 | 13 / 9 | 655.76 | 662.60 | 1.345 | 398,485 |
| Focal73 | 16 / 12 | 811.59 | 818.56 | 1.309 | 398,660 |

Preparation 26.46 s. Historical baseline42 training = 529.8 epoch seconds (11 epochs,
selected7); baseline73 = 428.3 (9 epochs, selected5), not new or synchronized runs.
Some focused CPU tests ran concurrently with training; these are cost accounting,
not an isolated training-speed benchmark. Every inference timing below occurred
after fitting, without concurrent test execution. Full tests ran after experiments.
[Artifact sizes/hashes](evidence/artifact_index.json), per-scan runtime evidence and
training histories are preserved. Offline epoch exports are inference-only evidence
bundles, not promoted normal training releases.

Fixed query **X:252001–262000**, both strands, cropped query context, MPS, batch128,
one CPU thread, one complete untimed warmup/model, **three synchronized interleaved
requests/model**. Same `benchmark_queries.request` as the original benchmark:
encoding/context validation, all three exhaustive profile call lists and coverage;
no FASTA/truth lookup or CSV I/O in timed requests. Input/config fixed by plan.

| Model | Median seconds | Ratio to original residual42 |
|---|---:|---:|
| Original residual42 | 1.11455 | 1.0000 |
| Focal42 window | 1.10677 | .9930 |
| Quota42 window | 1.10183 | .9886 |
| Focal42 scan | 1.09510 | .9825 |
| Focal73 scan | 1.10990 | .9958 |
| Legacy73 | 1.11181 | .9975 |

No candidate slowdown exceeds 10%; no repeat-timing investigation was triggered.
These tiny differences are not claimed speed gains. Exact triplicates are in
[evidence/timing.json](evidence/timing.json). Only this 10kb query/device was timed,
not concurrency, a website, HTTP overhead, large inputs, or deployment hardware.

## Code, artifacts and reproduction

Changed production-adjacent files only for useful **opt-in reproduction**, not new
inference/default behavior:
- `scripts/train_cnn.py`: stable CE-based focal loss, gamma validation, loss metadata,
  opt-in epoch weights, fail-fast nonfinite loss; CE/window-F1 defaults preserved.
- `scripts/build_dataset.py`: configurable near quota, quota validation/rounding,
  audit fractions; legacy and existing .25 defaults preserved.
- `scripts/train_multi.py`: prepare/per-species/pooled CLI forwarding and provenance.
- `docs/scanner_pilot.md`, `tests/test_architectures.py`,
  `tests/test_residual_improvements.py`; this versioned plan/runner/exporter/evidence.
No scanning-selector production API, model wrapper, new dependency or inference
architecture was added. Reproduction opt-ins are not endorsements of rejected methods.
Old bundle files/hashes remain unchanged; four CPU synthetic windows have **bit-identical
logits and scores** under the original HEAD trainer and current loader
(`evidence/legacy_parity.json`). Existing CPU/MPS export/scanner tests also pass.

Let `R=results/residual_improvements_v003` and
`B=results/scanner_pilot_v001/within/models/c_briggsae/CGC2`:

| Candidate | Exact bundle directory | Exact threshold path |
|---|---|---|
| Baseline42 | `$B/residual_w160_s42` | `$R/scans/baseline_s42/tune/thresholds.json` |
| Focal42 window | `$R/models/c_briggsae/CGC2/focal_s42` | `$R/scans/focal_s42/tune/thresholds.json` |
| Quota42 | `$R/models/c_briggsae/CGC2/quota_s42` | `$R/scans/quota_s42/tune/thresholds.json` |
| Focal42 scan | `$R/epoch_bundles/focal_s42/epoch_008` | `$R/scans/focal_s42/epoch_008/tune/thresholds.json` |
| Baseline73 | `$B/residual_w160_s73` | `$R/scans/baseline_s73/tune/thresholds.json` |
| Focal73 scan | `$R/epoch_bundles/focal_s73/epoch_006` | `$R/scans/focal_s73/epoch_006/tune/thresholds.json` |

Each directory contains **`model.ts` and `metadata.json`**. Normal window-selected
bundles additionally contain `weights.pt` and history. Focal73 window bundle, not
assessed separately: `$R/models/c_briggsae/CGC2/focal_s73/`. Every exact model,
metadata and policy hash/path is in [evidence/models.json](evidence/models.json).
Small metadata/policy copies in evidence are not standalone binary bundles.
Large local assets remain ignored and are not available in a clone.
The unchanged historical recommended threshold sidecar is
`experiments/scanner_pilot_v001/evidence/within_selected_thresholds.json`.
New baseline tune thresholds above are comparison policies, not silent replacements.

Run from the repository root, using **new destinations**, with frozen local assets:

```bash
python3 experiments/residual_improvements_v003/run.py results/residual_improvements_REPRO_v001
python3 experiments/residual_improvements_v003/summarize.py \
  results/residual_improvements_REPRO_v001 experiments/residual_improvements_REPRO_evidence_v001
# Exact preparation/fit arguments: evidence/commands.jsonl; all scans: run.py.
```

Standard inference with the unchanged recommendation (arbitrary user FASTA):

```bash
python3 scripts/scan_cnn.py \
  --bundle results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42 \
  --thresholds experiments/scanner_pilot_v001/evidence/within_selected_thresholds.json \
  --fasta YOUR_QUERY.fa --output-dir results/query_NEW_v001 \
  --strategy exhaustive --profile balanced --batch-size 128 --device mps
```

For **experimental, unpromoted quota42 inference**, replace those two options with:

```bash
--bundle results/residual_improvements_v003/models/c_briggsae/CGC2/quota_s42 \
--thresholds results/residual_improvements_v003/scans/quota_s42/tune/thresholds.json
```

No independently validated/experimental-recommended release was created. Reproduction
may choose different epochs on another backend; no bitwise MPS retraining guarantee.
The runtime-limited runner refuses existing roots; partial work must not be resumed
as if complete. The summary exporter expects completed assessment evidence.

## Checks and remaining limits

- Preflight: **95 passed**, 54 upstream warnings (10.39 s).
- Final focused: **116 passed**, 86 upstream warnings (12.24 s).
- Full: **181 passed, 2 subtests passed**, 140 upstream warnings (101.42 s).
- No test failures. Warnings are existing TorchScript script/load future warnings
  under Python3.14, not hidden or suppressed. Logs: `preflight_tests.txt`,
  `focused_tests.txt`, `full_tests.txt`.
- CLI help checks (trainer, prepare, per-species, pooled, dataset, runner), Python
  compilation and `git diff --check` passed. Integrity/order assertions passed.
- Focused tests cover extreme focal logits/finite gradients, gradcheck, gamma-zero
  CE/gradient equality, invalid gamma/quotas, CLI forwarding, exact quota counts,
  reproducibility/complete true-anchor exclusion, small-count rounding, saved versus
  selected weights, metadata/export, no test scoring, validation-panel membership,
  panel overlap, checkpoint ties, undefined metrics and zero-baseline unmatched gates.

No independent chromosome/species test, homology control beyond existing exact-sequence
guards, annotation-completeness validation, calibrated probabilities, larger random
region sample, quota73 repeat, same-panel .25 control, CE epoch scanning trajectory,
scanning-based early stopping, or deployment/concurrency benchmark. Historical seed42
was previously selected, not newly randomized. Two seeds of the rejected scanning
procedure do not validate a quota change. Further study needs a new frozen plan/budget;
do not convert this single-seed promising result into an established improvement.
