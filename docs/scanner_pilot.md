# Experimental FASTA scanner

This repository release adds the existing local scanner/evaluator to version control
and connects pooled source provenance without weakening chromosome holdouts.
It is a **research pilot**, not a validated biological predictor. No weights, genomes,
annotation databases, or hosted release are included. See [completed evidence and
blockers](../experiments/scanner_pilot_v001/report.md).

## Near-boundary sampling follow-up

The [paired sampling experiment](../experiments/scanner_sampling_v002/report.md)
adds an explicit opt-in policy, not a new architecture or prediction-mined negatives:

```bash
python scripts/train_multi.py prepare --table species_references.csv \
  --species c_briggsae --prepared-dir data/prepared/NEW_near \
  --window 160 --seed 42 --hard-negative-fraction 0.5 \
  --negative-policy near-boundary --near-boundary-distance 160
```

At these settings negatives are 25% random background, 25% GT, 25% AG and 25%
near-boundary offsets. Every actual supported same-strand annotation anchor is
protected before positive context filtering. Other annotation-unmatched anchors,
including nearby ones, are eligible; annotations are not assumed complete. Sampling
distance is independent of input radius. `windows.sampling.json` records category,
chromosome, strand and distance-band counts. `legacy` remains the default to preserve
old preparation recipes; choose the new policy explicitly. New sampling improved
pooled donor F1 but reduced acceptor recall/F1 in the one-seed follow-up; it is not
an unconditional model promotion. Discovery/high-confidence reuse sensitive/selective
profiles with the existing 99% recall / 90% annotation-relative precision targets.

## Residual training experiments

[v003](../experiments/residual_improvements_v003/report.md) tested loss, sampling
and checkpoint-selection changes. The options below reproduce those experiments;
they do not change the recommended model or training defaults:

- `train_cnn.py` and `train_multi.py per-species|pooled`: `--loss focal
  --focal-gamma 2` uses unweighted multiclass focal loss. Gamma zero equals
  cross-entropy; gamma must be finite and nonnegative. Default is still
  `--loss cross-entropy`. Exported training metadata records loss and gamma;
  old bundles need no new fields and inference is unchanged.
- Preparation: `--negative-policy near-boundary --near-boundary-fraction .125`
  reserves 12.5% near-boundary, leaves GT/AG quotas unchanged, and gives the
  remainder to background (37.5% at hard fraction .5). Default near fraction is
  still .25. Hard and near fractions must sum to at most one. Counts are rounded,
  with near capped at the quota remaining after hard negatives. Audits/manifests
  record fractions. Changing validation negatives can change checkpoint selection.
- `--save-epoch-weights` retains `epoch_NNN.pt` for offline development comparisons.
  It does **not** change window-macro-F1 checkpoint selection or early stopping,
  and does not trigger scanning. Use `--withhold-test` during candidate training.
  The versioned experiment runner rejects test chromosomes and overlapping
  development panels; thresholds, checkpoint choice, and assessment use disjoint
  X anchors. No scanning selector is added to production training defaults.

You'll need the original local datasets and model bundles; weights are not included.
Use a fresh output directory:

```bash
python3 experiments/residual_improvements_v003/run.py results/residual_improvements_REPRO_v001
```

The runner stops at 60 minutes, 8 GiB process RSS or 4 GiB of new artifacts and
keeps partial outputs. Chromosome X was already used during development, so these
results are not an independent test.

## Contract

- Use only trusted local TorchScript bundles. Hash checks detect changes, **not malicious models**.
  Train your own weights, or obtain the exact externally stored bundle described by an
  experiment manifest. Keep `model.ts` and `metadata.json` together. A threshold policy
  works only with its exact model **and metadata** hashes; it is not a generic preset.
- Inputs are arbitrary DNA FASTA, with unique record IDs. By default every record is
  scanned on both strands. Empty FASTA/records are rejected; short/ambiguous records
  produce coverage diagnostics, possibly no scores. There are no downloads or repairs.
- A radius W requires exactly 2W A/C/G/T bases. Incomplete contexts at sequence ends
  and contexts containing any other symbol are unscorable. Case is normalized; bases
  are never removed, padded, or shifted. The minimum usable record length is 2W.
- All intervals/outputs use **original record IDs and 1-based inclusive coordinates**,
  not BED. A donor is the first intronic base in transcription order; an acceptor is
  the last. Minus-strand windows are reverse-complemented: donor coordinates are at
  the higher end of the intron and acceptors at the lower end. The anchor occupies
  zero-based window index W on either strand.
- Softmax outputs are scores, not calibrated probabilities. Donor and acceptor calls
  use separate `>=` thresholds and may both be emitted at one anchor. There is no
  exon pairing, transcript reconstruction, isoform prediction, or functional validation.
- Exhaustive scanning scores every scorable strand-position. `--strategy motif` only
  allows transcript-oriented GT donors / AG acceptors. It cannot discover excluded
  noncanonical sites, even if the other class causes that window to be scored.
- New output directories are mandatory. Failed scanner outputs are removed by its
  directory guard; the pilot runner separately preserves logs and failed status.
  No CLI resumes partial training or preparation. Never reuse a run/version/root.

## Small CLI workflow

Run from the repository root, with dependencies in `requirements.txt`. CPU works;
use `--device mps` only after verifying the local accelerator. The local evidence
used one CPU thread, sequential jobs, batch 128, and an 8 GiB process-RSS stop.
The bounded runner uses POSIX `ps` to monitor RSS; sampled RSS is not an exact peak.
Python 3.14 currently warns that TorchScript is unsupported upstream, although local
round trips pass. Python 3.12 remains the conservative recommendation.

### 1. Inventory and prepare

Use the [canonical reference table](../species_references.csv) for all available
species and source metadata. It replaces the versioned species tables; historical
plans and evidence retain their original filenames. The original animal cohort was
`c_elegans c_briggsae d_melanogaster d_rerio m_musculus`; select species explicitly
when reproducing preparation or per-species training so the cohort does not expand.
The preflight command below inventories the full canonical table. The table is tracked;
the FASTA and annotation files are not. Training/benchmarks are nuclear-only: C. elegans explicitly excludes
`NC_001328.1`; the other supplied animal pairs were already filtered upstream (including
C. briggsae `MtDNA` and zebrafish/mouse `MT`), with excluded IDs in their source manifests.
The optional plant pair also excludes mitochondria/plastids upstream. These exclusions
are not inferred from record names. An arbitrary new FASTA is **not** automatically
organelle-filtered: restrict it explicitly if needed.

Paths are relative to each table. `GCF_000001215_4` is a safe path
identity for accession `GCF_000001215.4`, not a different assembly.

```bash
python scripts/preflight_references.py --table species_references.csv \
  --output-dir results/reference_preflight_NEW
# This table currently reports D. melanogaster as failed: mixed-strand trans-splicing.
# Inspect every inventory.json. Do not train failed species or silently remove their exons.

python scripts/train_multi.py prepare --table species_references.csv \
  --species c_briggsae --prepared-dir data/prepared/NEW_w40 \
  --window 40 --seed 42 --hard-negative-fraction 0.5
# Repeat into a different root with --window 160 for the residual/320-base candidate.
```

Preflight checks all feature bounds, original sequence IDs, explicit exclusions,
exon/parent coordinate and strand relationships, and independent site derivation.
Intron inference uses **direct exon-parent relationships**, not recursively collected
exons from nested RNA features. The first pooled attempt caught and stopped a violation
of this rule before training; its artifacts remain separate from the corrected run.
It checks both-strand anchored contexts at radii 40/160 against the builder and exact
canonical anchor motifs. Every exon must have a supported explicit parent type.
It does not authenticate providers or establish annotation completeness. Missing
original C. elegans release/download provenance remains unknown, not invented.

Training removes exact cross-split sequence duplicates with test > validation > train
priority. That uses test *sequences* for a predeclared deduplication guard, not their
model scores; it does **not** eliminate homology leakage. Radius-specific negative
sampling and retained anchors can differ even with the same preparation settings.

### 2. Audit and train without exposing test outcomes

For the C. briggsae pilot, freeze this split before training:

```json
{"test": ["V"], "validation": ["X"]}
```

```bash
python scripts/audit_training.py \
  --features data/prepared/NEW_w40/c_briggsae/CGC2/windows.csv \
  --fasta data/c_briggsae/genome.fna --split-file splits.json \
  --output-dir results/NEW_audit

python scripts/train_multi.py per-species --table species_references.csv \
  --species c_briggsae --prepared-dir data/prepared/NEW_w40 \
  --split-file splits.json --model-version cnn_w40_s42_NEW \
  --output-dir artifacts/NEW --architecture cnn --training-seed 42 \
  --epochs 20 --patience 4 --learning-rate 0.001 --batch-size 128 \
  --cpu-threads 1 --device mps --withhold-test
```

`--withhold-test` exports validation-selected weights but never scores test loaders;
metadata marks `test_metrics.test_evaluated=false`. This differs from standalone
`--validation-only`, which saves a selected checkpoint but no inference bundle.
Without either flag the historical training behavior still scores tests automatically.
Use `--withhold-test` for **every** candidate and training seed during selection.

Pooled training also supports this flag. An **unexecuted alternative-split template**,
requiring a new predeclared plan, all passed prepared sources and a resource pilot:

```bash
python scripts/train_multi.py pooled --table species_references.csv \
  --prepared-dir data/prepared/NEW_w40 --pool-id animals_NEW \
  --train-species c_elegans m_musculus --validation-species c_briggsae \
  --test-species d_rerio --architecture cnn --training-seed 42 \
  --model-version cnn_w40_s42_NEW --output-dir artifacts/NEW \
  --epochs 20 --patience 4 --batch-size 128 --device mps --withhold-test
```

This is not the original five-species split and is **not a completed experiment**.
The audited four-species attempt stopped before training: mouse has 19 physical
anchors annotated as both donor and acceptor, incompatible with the current exclusive
three-class labels. No annotation role was silently discarded. See the report for
coordinates/hashes and the representation-policy decision required before another run.
Pooled members must have compatible lengths. Equal-count training-species subsampling
uses seed 42; validation/test species are not balanced. Trainer metadata records
actual species groups, chromosome namespaces, overlap removals and class counts.

### 3. Prepare complete benchmark truth

```bash
python scripts/prepare_scan_reference.py --fasta data/c_briggsae/genome.fna \
  --annotation data/c_briggsae/annotation.gff3 --audit results/NEW_audit/audit.json \
  --transcript-feature mRNA --output-dir results/NEW_reference
```

Use the table's full comma-separated transcript types for other sources, not an
accidental mRNA-only subset. This utility rebuilds a temporary annotation DB and
exports all deduplicated supported exon-gap sites on audited chromosomes, including
noncanonical motifs, ambiguous contexts and sequence ends. Gaps shorter than two
bases or overlapping exons are outside the existing builder's supported semantics;
preflight counts them. **A filtered positive training CSV is not scanning truth.**

The bounded runner verifies these DB-derived sites exactly against independently
parsed preflight sites. It then uses predetermined midpoint intervals rather than
selecting regions from predictions. Full chromosome interval CSVs are also exported.
Full-record context is retained around requested anchors; whole chromosomes/species
separate training from validation/test, so interval borders do not introduce leakage.

### 4. Select validation thresholds, freeze, then test once

```bash
B=artifacts/NEW/c_briggsae/CGC2/cnn_w40_s42_NEW
python scripts/evaluate_intervals.py select --bundle "$B" \
  --fasta data/c_briggsae/genome.fna --sites results/NEW_reference/sites.csv \
  --intervals results/NEW_reference/validation_intervals.csv \
  --output-dir results/NEW_validation --device mps

# Freeze architecture/radius, representative seed, model/metadata/policy hashes first.
python scripts/evaluate_intervals.py test --bundle "$B" \
  --fasta data/c_briggsae/genome.fna --sites results/NEW_reference/sites.csv \
  --intervals results/NEW_reference/test_intervals.csv \
  --thresholds results/NEW_validation/thresholds.json \
  --output-dir results/NEW_test --device mps
```

These manual commands scan entire held-out chromosomes, unlike the bounded pilot's
250 kb intervals. Measure a small predeclared pilot before scaling: scores are large.
Both strategies are evaluated; policies have independent donor/acceptor thresholds
for sensitive, balanced and selective profiles. Sensitive targets 99% scorable-site
recall, reporting best reachable recall if impossible. Balanced maximizes validation
scorable F1. Selective targets 90% annotation-relative precision and disables a class
with a null threshold when no threshold qualifies. These are **targets, not promises**.

Pooled evaluation adds `--source-species c_briggsae --source-assembly CGC2` for selection
and the corresponding **test** source for test mode. Original FASTA IDs/coordinates
and original reference CSVs stay unchanged. The evaluator verifies the source's
FASTA hash against preparation provenance, constructs the bundle namespace solely
for holdout checks, and records source identity in `provenance.json`. Unknown
species/assemblies, wrong FASTA hashes/records, training chromosomes and mismatched
policies are rejected. Selection currently supports **exactly one validation species**;
multiple validation species are explicitly rejected, with no implicit aggregation.
A nematode-selected policy transferred to a vertebrate has not been validated here.

### 5. Scan a new FASTA

```bash
# Scores only, both strands of every FASTA record:
python scripts/scan_cnn.py --bundle "$B" --fasta new_sequence.fa \
  --output-dir results/NEW_scores --device cpu

# Calls using the policy for these exact weights and metadata:
python scripts/scan_cnn.py --bundle "$B" --fasta new_sequence.fa \
  --thresholds results/NEW_validation/thresholds.json --profile balanced \
  --strategy exhaustive --output-dir results/NEW_calls --device cpu
```

No threshold selection occurs on a new FASTA. Source biology is not inferred:
scan provenance identifies the input by FASTA hash and original record IDs. Threshold
transfer to new species/assemblies is unproven. Optionally restrict anchors using
`--intervals` with header `chrom,start,end,strand` (not BED). Same-strand overlaps,
unknown records, noninteger coordinates and out-of-bounds intervals are rejected.
Opposite strands may cover the same genomic bases.

## Outputs and interpretation

- `scores.csv`: `interval_id,chrom,strand,position`, per-class candidate/canonical
  flags, and `score_none,score_donor,score_acceptor`; one row per scored strand-position.
- `predictions.csv`: scanner calls have `chrom,strand,position,label,score,threshold,
  canonical,profile`; interval evaluation adds strategy and annotation-match flags.
- `coverage.csv`: run-length encoded `interval_id,chrom,strand,start,end,status`, with
  scored, sequence_end, ambiguous or screened_out status. Unscored is not a negative.
- `metrics.csv`: annotation-relative TP/FP/FN, all/scorable precision/recall/F1,
  canonical/noncanonical strata, motif versus threshold losses, unscorable annotation
  counts, genomic-base and strand-position denominators, FP/calls per genomic Mb.
  Undefined rates are empty CSV fields / JSON nulls, not invented zeros.
- `screening.csv` and `missed_sites.csv` separate motif losses, ambiguous/end contexts,
  disabled classes and threshold misses. `summary.json` includes windows/s and score/
  coverage bytes; `runtime.json` includes end-to-end workflow time and lifetime peak
  RSS. `provenance.json` binds inputs, model, source identity, policy and intervals.

**Per genomic Mb counts the union of requested original bases once, even when both
strands are scanned.** Strand-kb rates are separately named: both strands of 1 kb
contribute 2 strand-kb. Strand-position opportunities are per class, not multiplied
again by the two output classes. An annotation-unmatched prediction is not proven
biologically false. Precision and FP are always annotation-relative.

Scan time includes generation, encoding, inference and score/coverage I/O; whole-
workflow time additionally includes loading, hashing and reporting, excluding Python
startup/imports. RSS is process-lifetime high water, not device-only memory; MPS uses
unified memory. Scanning retains a full chromosome plus bounded encoded batches;
threshold selection retains one class's candidate scores and annotations in memory.
This is not a bounded-memory whole-genome stream or a calibrated deployment benchmark.

## Reproducing the bounded run

The immutable plans, exact intervals, compact inventories, validation results, frozen
selection and final aggregate metrics live under `experiments/scanner_pilot_v001/`.
Large local outputs are under `results/scanner_pilot_v001/` and `data/prepared/`.

```bash
python scripts/run_scanner_pilot.py \
  --plan experiments/scanner_pilot_v001/valid_species_plan_v003.json \
  --output-dir results/scanner_pilot_v001/within
```

This exact launch refuses existing outputs/prepared species. To rerun, copy the plan
to a **new version**, change its prepared-root prefix and output directory, obtain and
hash the same references, and rerun preflight. Do not edit a plan during a run.
The runner checks code/plan/table hashes between stages, monitors memory/disk/wall
budgets, preserves failed status/logs, and never treats a background launch as success.
The separate `run_pooled_scanner_pilot.py` attempted `pooled_plan_v005.json` and then
`pooled_plan_v006.json` in different roots; both are recorded **failed before training**.
It validates source hashes, estimates scaling costs, checks every retained positive
against independent annotation, and requires a completed within pilot before scaling.
Do not relaunch failed plans or remove the label guard; make the required annotation-
representation decision and create new plans/roots. A timed-out full CPU smoke is
also explicitly failed; a fresh 10 kb CPU query completed with original-coordinate
MPS parity. CPU scanning is substantially slower on this host.
Its frozen selection file precedes test scoring. No alternative pooled experiment,
new architecture grid, background upload, paid compute, or automatic recovery occurs.
