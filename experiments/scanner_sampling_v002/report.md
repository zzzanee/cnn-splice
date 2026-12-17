# Near-boundary sampling v002 — paired validation, mixed result

## Scope and frozen design

Started at clean HEAD `4ffa606f7b477691235ead5454102ca6a7ae7603`; recent history
confirmed the scanner pilot. No reset, amend, rebase, push or upload. Old artifacts
were neither edited nor replaced. `plan.json` was written before fitting. This is
one predeclared seed-42 comparison, not a search until improvement.

Local host: Apple M3, 16 GiB memory, MPS available, 273 GiB disk free. Authorized
bounds: at most two training jobs, 60 minutes, 8 GiB process RSS, 4 GiB new artifacts;
actual baseline reuse meant only **one** new training job. No detached jobs remain.

## Sampling fix

`build_dataset.py` and `train_multi.py prepare` now accept
`--negative-policy near-boundary --near-boundary-distance 160`. At hard fraction
0.5 the explicit quotas are 25% background, 25% transcript-oriented GT decoys,
25% AG decoys, 25% near-boundary examples. Rounded integer quotas retain total
negative count equal to positive count. Near draws select a sorted unique supported
truth anchor uniformly, then sign and offset uniformly in 1..160; rejected draws
are retried under the existing attempt limit. Background/motif draws can also be near.
Sampling distance is independent of the 160-base context radius.

Complete `(chromosome, strand, 1-based anchor)` truth is recorded **before** positive
length/ambiguity filtering. Both donor and acceptor anchors are excluded from negatives
on their actual strand. Near non-sites are eligible. Existing chromosome exclusions,
ACGT-only full contexts, positive-sequence exclusion, negative sequence deduplication,
whole-chromosome splits and cross-split exact-sequence filtering remain. This supports
the existing direct-exon-gap semantics (gaps >=2 bases), not trans-splicing. These are
**annotation-relative negatives**, not demonstrated biological non-sites.

The new policy is opt-in; `legacy` remains the backward-compatible default. Each
preparation writes an exclusive-create `.sampling.json` audit by category, chromosome,
strand and same-strand truth-distance band. At radius 160 both complete datasets have
198,904 positives and 198,904 negatives. New negatives comprise **49,726 per category**;
73,270 negatives are within 1..160 bases of same-strand truth, versus zero for legacy.
No exact true anchors are negative. Committed `*_sampling.json` contains all counts.

## Comparability

Legacy regeneration through current code was byte-identical to the original CSV:
`c5660fa90e7d8f7cb9f15a8ae7ddc1e0af130c540b026b7476a04bf3d22da9af`.
It matches the original seed-42 model's metadata, so that model is reused, not refitted.
Model construction and metadata hyperparameters were checked against the new model:
residual preset 1, 320 bases, Adam 0.001, batch 128, at most 20 epochs, patience 4,
one CPU thread, MPS, training seed 42. New fit stopped after 11 epochs; window validation
macro F1 was 0.978353 versus baseline 0.981180. No trainer/test prediction evaluation
was enabled (`--withhold-test`). `cohort_check.json` records source/model hashes.

Train I–IV / validation X / historical test V assignments are unchanged. **All positive
rows are identical before AND after overlap filtering:** train 118,931; validation
40,894; test 38,858. Retained total rows legacy/new: train 236,234/237,761;
validation 85,302/83,128; test 76,051/76,698. Negative chromosome allocations differ
because the preparation policy differs. Both train and balanced-window validation
negatives change, so checkpoint selection is also affected: this compares preparation
policies, not an isolated training-only negative intervention. Prepared test rows
exist for the unchanged overlap guard, but were never scored in this experiment.

## Broader validation and independence

Before fitting, the plan fixed the region-selection algorithm using annotation counts
and GC, without predictions. Realized regions were saved before either new scan.
X was tiled at 250 kb; tiles overlapping the historical interval were excluded.
Minimum, median and maximum annotated-site-density ranks were selected, with GC/start
tie-breakers, plus the original midpoint interval. Site density is a transcript-boundary
proxy for gene density; gene-midpoint counts below independently describe the result.
Both strands, nonoverlapping anchors, full-record context; no whole-genome scores.

| Region (X, 1-based inclusive) | Genes by midpoint | Sites | GC |
|---|---:|---:|---:|
| sparse 6,250,001–6,500,000 | 16 | 117 | 35.45% |
| median 14,250,001–14,500,000 | 40 | 449 | 37.73% |
| dense 250,001–500,000 | 57 | 901 | 37.15% |
| historical 11,087,174–11,337,173 | 36 | 612 | 38.01% |

These span different densities/compositions, but are not a random genome-wide sample.
All are **development validation on already consulted X**, not independent tests.
V's previously opened interval remains historical evidence; even a different V region
would not be an untouched chromosome test. No defensible fresh C. briggsae test remains:
I–IV were trained on, X was developed on, V was consulted. D. rerio remains unopened
but is a different, untrained transfer question, not a substitute within-species test.
**No fresh test was run or invented.** Further model/policy changes would require a
new predeclared design; do not tune on V or call these results an independent gain.

## Continuous validation results

Thresholds are separately selected for each model from the same pooled four regions.
Primary: exhaustive, balanced F1. Denominator **1 genomic Mb**, not 2 strand-Mb;
2,000,000 scorable strand-positions/class. All **1,041 donors / 1,038 acceptors** are
scorable: all-site and scorable-site recall/F1 coincide. Precision/unmatched counts
are annotation-relative. These are NOT the original chromosome-V test results.

| Policy | Class | TP | Unmatched | FN | Precision | Recall | F1 | Unmatched/Mb | Unmatched within 160 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | donor | 828 | 347 | 213 | .7047 | .7954 | .7473 | 347 | 217 |
| new | donor | 829 | 186 | 212 | .8167 | .7963 | .8064 | 186 | 21 |
| legacy | acceptor | 785 | 270 | 253 | .7441 | .7563 | .7501 | 270 | 137 |
| new | acceptor | 700 | 157 | 338 | .8168 | .6744 | .7388 | 157 | 31 |

Mean class F1: **.7487 → .7726**. Donor improvement is measured, but acceptor recall
fell 8.19 percentage points and acceptor F1 worsened. This is not an unconditional
promotion. Near-boundary unmatched calls fell substantially, consistent with the
hypothesis, but one seed, changed checkpoint cohorts and independently selected
thresholds do not prove causation or establish cross-genome robustness.

Per-region F1 (donor / acceptor), using the **pooled** thresholds, never reselecting:

| Region | Legacy | New |
|---|---|---|
| sparse | .5967 / .6415 | .6887 / .6897 |
| median | .7529 / .7598 | .8315 / .7671 |
| dense | .7581 / .7391 | .7908 / .6917 |
| historical | .7699 / .7851 | .8374 / .7915 |

The dense region's acceptor deterioration matters. These historical-region results
use new pooled-validation thresholds and must not be mistaken for the old midpoint-only
policy results. `regional_metrics.csv` contains all counts/rates, all/canonical/
noncanonical strata, per-region denominators and near-boundary errors for both strategies
and all profiles. Its pooled counts reconcile exactly with existing evaluator metrics.

Canonical donor recall: **820/1,030 for both models**; noncanonical donor recall
8/11 → 9/11 (too few for a stable claim). All 1,038 acceptors are canonical, so
noncanonical acceptor recall is undefined. Motif gating excludes all 11 noncanonical
donors regardless of score; exhaustive does not. No excluded contexts are hidden
from all-site denominators.

## Use-case thresholds, validation only

Reuse documented targets rather than invent biological standards: **discovery** uses
`sensitive`, scorable recall >=99%; **high-confidence** uses `selective`,
annotation-relative precision >=90%, maximizing attainable recall under that constraint.
No unmatched/Mb cap was stipulated. The name high-confidence does not mean calibrated
scores or a biological specificity guarantee. New-model exhaustive profiles:

| Profile | Class | Score threshold | Precision | Recall all/scorable | Unmatched/Mb | Target met? |
|---|---|---:|---:|---:|---:|---|
| discovery | donor | .2516631484 | .1056 | .9904 | 8,730 | yes |
| discovery | acceptor | .4720764756 | .1848 | .9904 | 4,534 | yes |
| high-confidence | donor | .9994587302 | .9003 | .5466 | 63 | yes |
| high-confidence | acceptor | .9997815490 | .9013 | .3960 | 45 | yes |

Discovery generates many unmatched calls; high-confidence misses most acceptors.
Targets apply to pooled validation, not every region or future sequences. Both legacy
exhaustive target profiles also met their targets. **Motif discovery donor target is
unmet for BOTH models:** best recall 1,030/1,041 = .989433, below .99. It is reported
as unmet in each policy; no target or truth denominator was relaxed. Other motif
sensitive/selective targets were met. Full strategy/profile metrics are committed.

`near_thresholds.json` is the exact evaluator-generated policy, bound to new model
SHA-256 `47e1b6c086b99fe57f4f541fb591658f74c0047e8af1199c8a1891c88fa46dbb`
and metadata SHA-256 `8087711812981b7293546dab5039b9b9ef51284882a660e8504cc0d507af5cc5`.
Use full saved values, not rounded report values. It cannot be used with baseline weights.
Neither policy nor model is retuned on test outcomes; there were no new test outcomes.

## Reproduction, checks and resources

`commands.sh`, `prepare_evidence.py`, `summarize.py`, `plan.json`, `regions.json`,
input/model hashes and compact evidence reproduce the comparison. Use **new versioned
roots**; recipes deliberately refuse overwrites. Old pilot weights and references must
exist locally; they are not shipped. Large artifacts remain ignored under:

- `data/prepared/scanner_sampling_v002_{legacy,near}/`
- `results/scanner_sampling_v002/` (models, scans, audits, persistent logs)

One initial audit used the misleading old `within_splits.json` (C. elegans accessions)
and failed safely on unknown chromosomes, before fitting. Failed directory/log remain
preserved. The fresh `audit_near_v002` used the verified actual pilot split I–IV/X/V
and passed. No validation guard was bypassed. Focused tests initially caught error-message
precedence on duplicate outputs; fixed before fitting, with overwrite protection retained.

Final focused suite: **41 passed** (9.11 s). Final full suite: **149 passed,
2 subtests passed** (99.14 s); 130 existing upstream Python-3.14/TorchScript warnings.
Diff whitespace checks (with standard CSV CRLF allowed) and shell-recipe syntax checks passed.
Committed CSV copies retain their exact original bytes, including CRLF where emitted,
so interval provenance hashes remain valid. Persistent logs record the
initial failures and successful final runs separately.

Focused checks cover complete truth despite edge/ambiguous positive filtering, exact
site rejection and adjacent-site eligibility on both strands, opposite-strand coordinates,
reproducible API and byte-identical CLI regeneration, quotas, audit totals, explicit
exclusions and caller provenance. The evidence scripts also assert identical positive
cohorts, baseline identity and exact regional/pool count reconciliation.

Timed local preparation: legacy 60.11 s, new 25.95 s; training 535.60 s wall;
validation workflows 147.22 s / 147.29 s. Training peak process RSS **1.35 GiB**;
no per-process swaps reported by `/usr/bin/time -l`. Process RSS is not isolated MPS
allocation and this is not continuous system-swap monitoring. Total large artifacts
about **1.18 GiB**, well below the bound; no downloads, paid compute or uploads.
Training plus preparation/scans took 15.3 minutes (excluding tests/audits/reporting).

Limitations: one seed (the reused baseline seed was selected in the earlier pilot,
not a newly randomized independent replicate), annotation incompleteness, no homology control beyond existing
exact-sequence guards, restricted region selection, changed window-validation negatives,
no independent new test or whole-genome estimate. No architecture search, pooled training,
multilabel outputs, trans-splicing or scanner-mistake mining was added.
