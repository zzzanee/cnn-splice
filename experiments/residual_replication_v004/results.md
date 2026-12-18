# Residual replication v004 — completed, no promotion

**Keep the historical residual42 recommendation.** All four fits completed, but
better F1 came with increases in annotation-unmatched calls that exceeded the
study's safety limits. Neither sampling quota earned a recommendation. The
architecture and production defaults are unchanged; no best seed was picked.

## What changed
Only new experiment-local files under `experiments/residual_replication_v004/`,
plus ignored outputs under `results/residual_replication_v004/`. Existing modified
`docs/scanner_pilot.md`, three training/preparation scripts, architecture tests,
untracked v003 and residual tests were preserved. No push, upload, download, paid
compute, dependency, website, production change, or other-species evaluation.

- `plan.md`: original frozen protocol plus append-only branch amendment.
- `identities.json`: verified source/model/data hashes; `execution_hashes.json`
  and `controls_execution_hashes.json`: code identities before each fitting phase.
- `run.py`: reuses v003 fitting/scanning/gates/timing patterns; fixed-cohort controls.
- `supervise.py`, `test_experiment.py`: bounded local execution and focused checks.
- `finalize.py`: one-shot bundle/threshold verification and evidence export.
- `status.md`, `manifest.json`: recovery, exact commands, fits and owned process groups.
- `evidence/`: full metrics, regional metrics, hashes, export checks and artifact index.

## Historical record verified
All v003 input hashes still matched. Legacy42/73/101 data hashes matched metadata;
model artifact hashes also matched. Architecture/context/optimizer/splits/selection
settings matched the required residual preset1, 42,531 parameters, radius160/320bp,
Adam .001, batch128, max20 epochs, patience4, threads1 MPS, I-IV/X/V assignments.
Historical legacy73 was therefore reusable for the first comparison, not controls.
The historical seed42 result was .7503→.7923 mean F1, donor .7380→.7958, acceptor
.7625→.7888; recalls −.00806/+.02834, unmatched/Mb725→490. No discrepancy found.
The earlier frozen selection chose focal/scanning for replication; that history
was not rewritten. Quota42 changed validation negatives and had no same-panel
25% control. This run's historical-policy repeat retains that checkpoint confound.

## Primary continuous both-strand assessment
All thresholds separately selected on **X:11087174–11137173 only**, using the
historical tied-score maximum scorable-F1/higher-threshold tie rule. Balanced
exhaustive profiles applied unchanged to assessment. No scanning checkpoint search.
Assessment: **X:250001–350000 and X:14250001–14350000**, full chromosome context,
0.2 genomic Mb, both strands. Existing assessment outcomes were already known.
These are development replication/adaptive controls, NOT an independent test.
No V prediction/scoring, threshold tuning on V, or new species search occurred.

Every row below has **42,531 parameters**. Latencies are median seconds for the
fixed cropped 10kb X:252001–262000 query, same MPS/batch128/threads1 settings,
one full warmup/model, three synchronized interleaved repeats. R and C identify
separate timing sessions; compare ratios within session, not absolute small differences.

| Comparison/model | Donor P / R / F1 | Acceptor P / R / F1 | Mean F1 | Unmatched/Mb D / A (pooled) | 10kb s |
|---|---|---|---:|---|---:|
| R: original42 reference | .7018 / .7782 / .7380 | .7520 / .7733 / .7625 | .7503 | 410 / 315 (725) | 1.0755 |
| R: matched legacy73 | .8065 / .5040 / .6203 | .7273 / .7449 / .7360 | .6782 | 150 / 345 (495) | 1.0745 |
| R: historical-policy quota12.5 / 73 | .8075 / .7782 / .7926 | .6604 / .8583 / .7465 | .7695 | 230 / 545 (775) | 1.0762 |
| C: original42 timing reference | — | — | — | — | 1.0847 |
| C: controlled legacy73 | .7432 / .4435 / .5556 | .7933 / .6680 / .7253 | .6404 | 190 / 215 (405) | 1.0664 |
| C: controlled quota12.5 / 73 | .8762 / .7419 / .8035 | .7890 / .7571 / .7727 | .7881 | 130 / 250 (380) | 1.0808 |
| C: controlled quota25 / 73 | .7951 / .7823 / .7886 | .8058 / .7895 / .7975 | .7931 | 250 / 235 (485) | 1.0800 |

No slowdown >10% occurred, so no repeat-timing investigation was triggered. These
~1% variations are not evidence of speed gains. One query/device is not a serving,
concurrency, genome-wide or deployment benchmark. Normal new bundles are ~398KB.

### Safety checks and decisions
- **First required repeat:** mean F1 +.09137 and positive class F1/recall changes,
  but donor unmatched +53.33%, acceptor +57.97%, pooled +56.57%. Fails all unmatched
  safety gates. This is a completed **scientific safety-gate failure**, not missing
  evidence or infrastructure failure. It does not establish a safe replicated gain.
- **Training-only .125 vs controlled legacy:** mean F1 +.14770; pooled unmatched
  falls405→380 and donor190→130, but acceptor215→250 (+16.28%) blocks promotion.
- **Training-only .25 vs controlled legacy:** mean F1 +.15267; donor190→250
  (+31.58%) and pooled405→485 (+19.75%) block promotion. Acceptor215→235 (+9.30%)
  passes its individual unmatched gate.
- Neither controlled policy loses class F1/recall or >.03 regional class F1.
  The historical-policy repeat's median-region acceptor F1 drops .0105, within .03.
- **.125 vs .25:** .125 mean F1 is .00497 lower; donor F1 .01488 higher, acceptor
  .02482 lower. Descriptive only, not a declared promotion comparison. There is no
  demonstrated smaller-quota advantage and only one controlled training seed.

Gates also require undefined primary metrics to block, zero unmatched baseline to
allow only zero candidate unmatched, and separate per-class and pooled checks.
No favorable pooled average overrides a failed required safety gate. No threshold
was adjusted after seeing failure. Success-only seed101/broader assessment branch
was correctly NOT executed. Architecture exploration was deliberately skipped.

### Per-region all-site F1 (donor / acceptor)
| Model | X:250001–350000 | X:14250001–14350000 |
|---|---|---|
| original42 | .7687 / .7723 | .6944 / .7475 |
| legacy73 | .6109 / .7591 | .6341 / .7005 |
| historical-policy .125/73 | .8027 / .7847 | .7772 / .6900 |
| controlled legacy73 | .5310 / .7418 | .5882 / .7000 |
| controlled .125/73 | .7986 / .7891 | .8114 / .7474 |
| controlled .25/73 | .7789 / .8108 | .8042 / .7772 |

`evidence/regional_metrics.csv` contains per-region precision/recall/F1, all counts,
strata and denominators, not just F1. No regional thresholds were retuned.

### Coverage and canonical strata
Every model: **248/248 all/scorable donors, 247/247 acceptors**; dense158/159 and
median90/88. Each class has400,000 requested/scorable strand-positions. Annotated
sequence-end and ambiguity losses are **zero**, and all opportunity positions are
scorable. All-site and scorable recall/F1 therefore coincide here. This does not
establish performance on short cropped queries or ambiguous contexts.

Canonical donor denominator246; canonical acceptor denominator247:
| Model | Canonical donor P / R / F1 | Canonical acceptor P / R / F1 |
|---|---|---|
| original42 | .8197 / .7764 / .7975 | .7764 / .7733 / .7748 |
| legacy73 | .9254 / .5041 / .6526 | .7797 / .7449 / .7619 |
| historical-policy .125/73 | .8136 / .7805 / .7967 | .6604 / .8583 / .7465 |
| controlled legacy73 | .9646 / .4431 / .6072 | .8333 / .6680 / .7416 |
| controlled .125/73 | .8756 / .7439 / .8044 | .7890 / .7571 / .7727 |
| controlled .25/73 | .7942 / .7846 / .7894 | .8058 / .7895 / .7975 |

Only **two noncanonical donors**: original42 recovers2; all other models recover1.
Noncanonical donor calls original42/legacy73/repeat.125/controlled legacy/.125/.25:
42/21/3/35/1/1. Thus tiny strata must not be used for a biological gain claim.
Zero noncanonical reference acceptors: recall undefined; annotation-relative
noncanonical acceptor calls8/17/0/10/0/0. Null metrics remain null in full CSVs.
Annotation-unmatched calls are **not proven biological false positives**; scores
are uncalibrated softmax scores, not calibrated probabilities.

## Fixed-cohort construction and leakage audit
Preserved raw positives across all three policies. Fixed validation = legacy X,
filtered against **union of all three V cohorts**; fixed unscored V union101,441
complete-row-deduplicated rows. Same validation85,300 rows for all controls;
union guards removed two additional validation negatives, no positives. V sequences
are consulted only by predeclared overlap safeguards, never scored. No guards weakened.

| Source | Original-policy retained train | Controlled retained train | Train removal from raw | Retained train positives |
|---|---:|---:|---:|---:|
| legacy | 236234 | 236226 | 212 | 118931 |
| .125 | 238004 | 237997 | 211 | 118931 |
| .25 | 237761 | 237755 | 210 | 118931 |

Common validation positives40,894; V positives38,858. Raw AND retained positives
identical; fixed validation/test tables identical; pairwise cross-split sequence
and chromosome disjointness asserted. Training negatives alone differ, including
policy-associated training row counts (not forced equal). Union safeguards cost
8/7/6 additional training negatives relative to original-policy splitting.
Complete truth-anchor exclusion, chromosome exclusions, positive-sequence exclusion,
ACGT/full context, negative deduplication and sampling quotas inherited unchanged
from hash-verified preparations and tested implementations. No prediction mining.
Full counts/data SHA256: `results/residual_replication_v004/controls/controlled_cohorts.json`.
The controlled baseline differs from historical legacy73 and was properly refitted.
Large sensitivity after small cohort/checkpoint changes cautions against causal
claims based on end-to-end or single-seed F1 alone. No further post-hoc fit pursued.

## Resources, limits, tests and export verification
Serial jobs. Inspection began2026-12-17T05:20:44Z; work completed in about63minutes,
far before the10h maximum and14:20:44Z finalization cutoff. Four fits used the entire
finite fit cap; failed fits0. Fit subprocess times664.50/398.60/753.92/764.43s;
total43.02min. Repeat stage785.89s; controls stage2100.70s including evaluation/timing.

| Fit | Epochs / selected | Sum epoch seconds | Subprocess seconds |
|---|---:|---:|---:|
| historical-policy .125/73 | 13 / 9 | 657.92 | 664.50 |
| controlled legacy73 | 8 / 4 | 391.55 | 398.60 |
| controlled .125/73 | 15 / 11 | 746.06 | 753.92 |
| controlled .25/73 | 15 / 11 | 756.62 | 764.43 |

Maximum sampled aggregate fitting-worker/group RSS **3,064,119,296 bytes (2.854GiB)**,
versus reduced6GiB limit. New artifacts about1.025GB (~.955GiB), versus6GiB limit;
~269GiB disk free. RSS sampled every2s; artifacts/disk every30s. Sampling misses
instantaneous peaks; process RSS does not isolate all MPS unified-memory allocations.
No fit/test concurrency. Other user apps remained running and untouched.

- Preflight21 passed; control preflight3 passed; final focused3 passed.
- Full suite184 passed,2 subtests passed,140 warnings (107.32s).
- After supervisor ledger/test-isolation correction, full suite rerun:
  **184 passed,2 subtests passed,140 warnings (105.79s)**. No failures.
- Warnings are TorchScript script/load FutureWarnings on Python3.14; preserved,
  not suppressed. Exact final log: `results/residual_replication_v004/jobs/final_full_tests/output.log`.
- Python compilation and `git diff --check` passed.
- Six distinct normal bundles verified: 42,531 parameters, CPU weights-versus-
  TorchScript reload parity; normal hash-bound threshold loader accepted every
  sidecar. Historical42/73 logits bit-identical through HEAD/current loaders on
  four fixed synthetic windows. All FOUR new exports explicitly record
  `test_evaluated=false`, CE and window-validation macro-F1 checkpoint selection.
  No new inference contract or default behavior was needed.
- Supervisor self-check: short timeout, TERM-ignoring parent, owned child cleanup,
  retained partial log, normal/failure states, overwrite rejection. Final correction
  preserves nested owned-job ledger entries and isolates test manifests; tested.

Implementation deviations: scans are bounded as part of3000s repeat /6600s controls
supervised stage deadlines, rather than a separate1800s deadline for each scan.
Each fit separately had1800s timeout and all stages the absolute cutoff. No bound
was hit. Scientific protocol/fit allocation/gates unchanged. Initial script hashes
remain preserved; final hashes separately recorded. Supervisor RSS monitoring covers
worker process groups; all fitting descendants remained in those groups. Infrastructure
self-checks create separate groups; their own limits/cleanup apply, and tiny nested
self-check RSS is not included in the outer test-group measurement.

## Exact identities and reproducibility
`evidence/models.json` lists exact model, metadata, weights, threshold paths and
full SHA256s for all six distinct assessed bundles. `evidence/artifact_index.json`
lists immutable new datasets, predictions, scores, measurements and logs. Job-state
files remain outside that frozen index because they are mutable during verification.
`manifest.json` records exact commands, states, PIDs/PGIDs, resources and artifact links.

Unchanged recommendation:
- Model `results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42/model.ts`
  SHA256 `d659decffed46d5c429327c9bbef6e1c7a0209e44167f490d166b669e156592d`
- Metadata same directory `metadata.json`
  SHA256 `05bb4c13568060618d80ee7e1c9cda9959a9979b1ad0f39e043455bb704579f9`
- Threshold `experiments/scanner_pilot_v001/evidence/within_selected_thresholds.json`
  SHA256 `6bcf8062a28150c580c46e6feea0dd39771caa811a3f93cd1746afd82188b0b0`

Required repeat candidate (UNPROMOTED):
- Directory `results/residual_replication_v004/repeat/models/c_briggsae/CGC2/quota_s73/`
- `model.ts`: `846c65a1bd59f49d5cba8ed1c1ff3c8698d93712ec9b50c3b9addebb37550c43`
- `metadata.json`: `9bed8350780116456df85d310b3746bca1cdb152767f1441ecb79364dc82b61f`
- Threshold `results/residual_replication_v004/repeat/scans/quota_s73/tune/thresholds.json`:
  `c999149c4f9d63a8f676d8b5b06418618e24905693806bb99fbcafaaa314c766`

Exact executed stage commands (do NOT rerun into existing paths):
```bash
python3 experiments/residual_replication_v004/supervise.py --seconds 3000 \
  results/residual_replication_v004/jobs/repeat \
  python3 experiments/residual_replication_v004/run.py --stage repeat
python3 experiments/residual_replication_v004/supervise.py --seconds 6600 \
  results/residual_replication_v004/jobs/controls \
  python3 experiments/residual_replication_v004/run.py --stage controls
```
Runner deliberately refuses existing destinations and exhausted fit cap. Reproduce
in a fresh versioned experiment with a new frozen manifest/paths, not by resetting
this completed manifest. Exact individual fit argv in `repeat/commands.jsonl` and
`controls/commands.jsonl`; reuse frozen data hashes and substitute NEW output dirs.
For example, the first required fit's standalone reproduction is:
```bash
python3 scripts/train_cnn.py --train \
  --features results/residual_improvements_v003/prepared/c_briggsae/CGC2/windows.csv \
  --output-dir results/quota73_REPRO_NEW_v001/models \
  --genome-id c_briggsae --species-name 'Caenorhabditis briggsae' \
  --assembly-id CGC2 --model-version quota_s73 --architecture residual \
  --training-seed 73 --split-file results/scanner_pilot_v001/within/splits.json \
  --epochs 20 --patience 4 --learning-rate .001 --batch-size 128 \
  --cpu-threads 1 --device mps --withhold-test --log-every 1000
```
That standalone command is not independently resource-supervised; use a fresh
bounded experiment plan/runner before leaving reproduction unattended. Backend
nondeterminism can change selected epochs; no bitwise MPS retraining guarantee.

Normal inference with historical recommendation (new output destination):
```bash
python3 scripts/scan_cnn.py \
  --bundle results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42 \
  --thresholds experiments/scanner_pilot_v001/evidence/within_selected_thresholds.json \
  --fasta YOUR_QUERY.fa --output-dir results/query_NEW_v001 \
  --strategy exhaustive --profile balanced --batch-size 128 --device mps
```
For unpromoted repeat inference replace bundle/thresholds with the candidate paths
above. No deployed or newly recommended configuration was changed.

## Cleanup and recovery
All supervised scientific/test/verification jobs ended successfully, with **no
surviving live owned processes** in recorded groups. Final process check found no
training/v004 workers. `manifest.json:owned_jobs` is empty. No cleanup failure.
Recovery paths: `experiments/residual_replication_v004/status.md`, `manifest.json`,
`plan.md`, this report, and `results/residual_replication_v004/jobs/*/state.json`.

Skipped: success-only seed101/broader panel and architectures, as the frozen branch
required. No independent biological validation, calibration, homology control beyond
existing exact-sequence guards, annotation-completeness study, genome-wide inference,
or deployment testing. All consulted C. briggsae regions remain development evidence.
