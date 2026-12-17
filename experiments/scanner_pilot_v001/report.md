# Experimental scanner pilot v001 — partial biological deliverable

**Completed:** a reproducible C. briggsae chromosome-holdout training/continuous-scan
pilot, three seeds of the validation-selected configuration, frozen test evaluation,
and real-FASTA CPU/MPS compatibility checks. **Not completed:** pooled biological
training/evaluation. Its audits stopped before training rather than discard valid
annotations or weaken leakage guards. No hosted release, push, upload, paid compute,
raw references or model binaries are part of this deliverable.

The CLI is ready for **trusted-local-model experimental use**, not biological
validation, calibrated probabilities, transcript reconstruction or broad species transfer.
See [workflow and output contract](../../docs/scanner_pilot.md).

## References actually inspected

| Species | Local assembly/release evidence | Input audit | Training/benchmark status |
|---|---|---|---|
| C. elegans | Legacy WBcel235 identity; versioned chromosome accessions/lengths agree between FASTA/GFF3; original download URL/annotation release unknown | Passed after distinguishing duplicate non-parent features | Corrected radius-40 preparation/audit passed; no new model |
| C. briggsae | CGC2, CaeNDR 20261102, recorded public source URLs | Passed | **Completed within-species pilot** |
| D. melanogaster | GCF_000001215.4, FlyBase 6.54 via RefSeq | **Stopped:** mixed-strand trans-splicing, e.g. `rna-NM_176521.1` | No preparation/training |
| D. rerio | GRCz11 / GCA_000002035.4, Ensembl 116 | Passed | No prepared cohort or model/test predictions; future test remains unopened |
| M. musculus | GRCm39 / GCA_000001635.9, Ensembl 116 | Coordinate/context preflight passed | Radius-40 preparation completed; exclusive-label audit failed before training |
| A. thaliana | TAIR10 / GCA_000001735.1, Ensembl Plants 63 | Passed | Optional separate inventory only |

`species_references_v001.csv` and `plant_reference_v001.csv` use portable paths.
The older root `genomes_table.csv` was not repurposed. Accession `GCF_000001215.4`
is represented by safe path ID `GCF_000001215_4`, not a substituted assembly.
`evidence/reference_inventory.json` records raw input/source hashes, original FASTA
IDs and annotation sequence IDs, bounds, feature/parent counts, supported unique
site counts, both-strand anchor examples (DNA replaced by hashes), and source URLs.
C. elegans provenance remains incomplete; file matching is not provider authentication.

**Nuclear-only training/benchmark:** C. elegans explicitly excludes mitochondrial
`NC_001328.1`, verified from its annotation `genome=mitochondrion` region. The other
local pairs were already filtered upstream; source manifests record excluded IDs
(including C. briggsae `MtDNA`, mouse/zebrafish `MT`, plant `Mt`/`Pt`). Their actual
retained ID lists were checked. Absent original unfiltered files were not independently
reaudited. The arbitrary-FASTA scanner does **not** guess organelle IDs or remove them
automatically: restrict a new input explicitly when needed.

## Frozen design and provenance

- Original five-species plan: train C. elegans / D. melanogaster / M. musculus,
  validate C. briggsae, test D. rerio. D. melanogaster stopped at preflight.
- Independently valid within pilot: C. briggsae train **I, II, III, IV**;
  validation **X**; test **V**. These are actual trainer assignments, not random
  window splits. No previous C. briggsae model outcomes were used to choose them.
- Validation interval: **X:11,087,174–11,337,173**; test interval:
  **V:9,941,270–10,191,269**; both strands, 1-based inclusive. Each is 250,000 unique
  genomic bases / 500,000 strand-position opportunities per class. Intervals were
  centered deterministically using record lengths before predictions. Full-record
  context and whole-chromosome separation avoid interval-boundary training leakage.
- Radius 40 means 80 bases; radius 160 means 320 bases, freshly extracted from FASTA.
  Seed 42, hard-negative fraction 0.5, Adam learning rate 0.001, batch 128,
  at most 20 epochs, patience 4, MPS, one CPU thread. No BiGRU search or learning-rate tuning.
- Both preparations contain **397,808 rows**: 198,904 none, 99,238 donor, 99,666 acceptor.
  Exact sequence overlap is removed with test > validation > train priority; it does
  **not** remove homology. Continuous scans keep natural sequence repeats.
- Actual retained training/validation/test rows: radius 40 **237,752 / 83,323 / 76,205**;
  radius 160 **236,234 / 85,302 / 76,051**. Different radii have different sampled
  negative anchors/retention, not a matched-cohort architecture-only comparison.
- Seed-42 configuration selection: highest mean donor/acceptor balanced **exhaustive
  continuous-validation F1 over all annotated sites**; tie favors the first candidate.
  Repeat only the winner with seeds 73/101; highest same validation metric selects
  the representative seed, tie lower seed. No test performance enters either choice.
- `--withhold-test` prevented automatic window-test scoring for every trained model.
  Selected model/metadata/policy hashes were frozen before the single interval test.
  Bundle `test_evaluated=false` describes withheld *trainer window tests*; interval
  test evidence is separate and does not edit metadata or invalidate the policy.

Plans were written before their respective jobs. `plan.json` is the initial design;
`valid_species_plan_v002.json` was superseded before training after an overly strict
preflight check rejected duplicate features with no exon children. `v003` is the
completed within plan. Pooled `v004` was superseded by deadline-aware `v005`; `v005`
and direct-exon retry `v006` both stopped before pooled training. These are audit/design
revisions, not a test-driven model search. The legacy C. elegans test chromosome had
already influenced development and is **not** an independent test in this project.

## Completed validation-selected models

| Architecture / radius | Seed | Epochs | Training seconds* | Window validation macro F1 | Continuous validation mean donor/acceptor F1 |
|---|---:|---:|---:|---:|---:|
| CNN / 40 | 42 | 8 | 43.3 | 0.962073 | 0.641939 |
| Residual / 160 | **42** | 11 | 529.8 | 0.981180 | **0.781723** |
| Residual / 160 | 73 | 9 | 428.3 | 0.980137 | 0.734776 |
| Residual / 160 | 101 | 16 | 768.0 | 0.980463 | 0.767868 |

*Sum of training-history epoch durations, not preparation or whole-workflow time.
This compares architecture **and context and radius-dependent sampling**, not an
isolated architecture gain. Three seeds measure training variability on this one
fixed validation interval, not uncertainty across independent genomes.

Selected external/local bundle (ignored, **not included with a clone**):

```text
results/scanner_pilot_v001/within/models/c_briggsae/CGC2/residual_w160_s42/
```

Model SHA-256: `d659decffed46d5c429327c9bbef6e1c7a0209e44167f490d166b669e156592d`.
The compact `evidence/within_selected_thresholds.json` is usable **only** with that
exact model and its recorded metadata hash, not other weights. Reproduce your own
bundle using the plan and new immutable output paths; do not imply weights ship here.

## Frozen continuous test results

Precision/FP are **annotation-relative**: unmatched predictions are not proven
biological false positives. Both classes have 283 annotated sites; all are scorable
in this interior test interval, so all-site and scorable-site recall are identical.
No ends/ambiguous contexts were excluded from these test denominators.

| Strategy | Profile | Class | Precision | Recall (all/scorable) | F1 | TP | FP | FN | FP / genomic Mb |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exhaustive | sensitive | donor | 0.1434 | 0.9682 | 0.2498 | 274 | 1,637 | 9 | 6,548 |
| Exhaustive | sensitive | acceptor | 0.2498 | 0.9647 | 0.3968 | 273 | 820 | 10 | 3,280 |
| Exhaustive | balanced | donor | 0.7820 | 0.7350 | 0.7577 | 208 | 58 | 75 | 232 |
| Exhaustive | balanced | acceptor | 0.7828 | 0.7385 | 0.7600 | 209 | 58 | 74 | 232 |
| Exhaustive | selective | donor | 0.8897 | 0.4558 | 0.6028 | 129 | 16 | 154 | 64 |
| Exhaustive | selective | acceptor | 0.9116 | 0.4735 | 0.6233 | 134 | 13 | 149 | 52 |
| GT/AG motif | sensitive | donor | 0.1123 | 0.9647 | 0.2012 | 273 | 2,158 | 10 | 8,632 |
| GT/AG motif | sensitive | acceptor | 0.2920 | 0.9647 | 0.4483 | 273 | 662 | 10 | 2,648 |
| GT/AG motif | balanced | donor | 0.8269 | 0.7597 | 0.7919 | 215 | 45 | 68 | 180 |
| GT/AG motif | balanced | acceptor | 0.7857 | 0.7385 | 0.7614 | 209 | 57 | 74 | 228 |
| GT/AG motif | selective | donor | 0.8818 | 0.6855 | 0.7714 | 194 | 26 | 89 | 104 |
| GT/AG motif | selective | acceptor | 0.9116 | 0.4735 | 0.6233 | 134 | 13 | 149 | 52 |

**Per genomic Mb counts requested original genomic bases once, not strand-bases.**
The denominator is 0.25 Mb for every row above. `evidence/aggregate_metrics.csv`
contains exact thresholds, predictions/Mb, all/scorable F1 and recall, TP/FP/FN,
strand denominators, annotation end/ambiguity counts, motif/threshold losses and
canonical/noncanonical strata for **every evaluated model/profile/strategy**.
Balanced exhaustive calls: donor **1,064/Mb**, acceptor **1,068/Mb**.

All selected validation sensitive/selective targets were attainable; no selected
classes were disabled. Test sensitive recall nevertheless fell below 99%, and
selective donor precision fell below 90% for both strategies. **No retuning occurred.**
Validation targets are not deployment guarantees; null/disabled and unreachable-target
behavior is exercised by tests rather than invented here.

There are **277 canonical and 6 noncanonical donors**. Balanced exhaustive recall:
206/277 canonical and **2/6 noncanonical**. Motif screening excludes all six
noncanonical donors (screening coverage 277/283), counted separately from threshold
losses. All 283 acceptors are canonical; noncanonical-acceptor recall is undefined,
not zero and not evidence of detection. Motif profiles have their own validation-only
thresholds, so their calls need not be subsets of exhaustive-profile calls.

## Runtime, memory and storage

Fresh completed test workflow, MPS, batch 128, one CPU thread:

| Strategy | Model windows | Fraction of scorable positions | Scan seconds* | Windows/s | Score + coverage bytes |
|---|---:|---:|---:|---:|---:|
| Exhaustive | 500,000 | 1.000000 | 28.934 | 17,280 | 43,473,005 |
| GT/AG motif | 47,034 | 0.094068 | 3.041 | 15,468 | 7,224,056 |

*Generation, reading, encoding, inference and scan I/O; excludes model load/hashing/
metrics. The whole evaluation workflow took **36.398 s**, lifetime peak process RSS
**858.25 MiB**. Strategies ran in fixed order; RSS includes dependencies and preceding
work, not isolated strategy/device allocations. MPS uses unified memory.

Linear extrapolation of this interval's output density to all 106,780,945 nuclear
C. briggsae bases gives approximately **18.6 GB exhaustive / 3.1 GB motif** for score
and coverage files alone, excluding prediction/report files. This is a storage
projection, **not a completed whole-genome scan**, and assumes similar motif/context
composition. Full-chromosome outputs were deliberately not generated.

The within pipeline took **2,163.6 s (36.1 min)** including preparation, four models,
validation/test scans and CLI smoke. Failed pooled attempts took **85.1 s** and
**523.5 s**. The largest sampled child RSS was **4.12 GiB** (mouse preparation), below
the 8 GiB stop. Initial host: Apple M3, 16 GiB RAM, 8 logical CPUs, about 283 GiB free.
New artifacts remained below the 20 GiB envelope; no paid/external compute was used.
A small **13.7 MiB system swap usage** was observed after mouse preparation; system
swap was not continuously profiled. Exact package versions/limits: `environment.json`.

## Real-data compatibility checks and tests

- Baseline suite before edits: **129 passed**, 2 subtests; no pre-existing failures.
- Final full suite: **146 passed**, 2 subtests, 130 upstream TorchScript/Python-3.14
  warnings; **99.97 s** pytest time. All documented entry-point `--help` checks passed.
- Batch-128 CPU/MPS finite forward/backward parity passed for both candidates;
  exports verify original-device/CPU parity (rtol 1e-4, atol 1e-5) and scripted reload.
- Final direct-exon builder regenerated both complete C. briggsae training CSVs into
  **new roots, byte-identical** to the trained cohorts. The full reference utility
  also regenerated the same complete 198,904-site truth, matching independent parsing.
- An arbitrary new-record FASTA containing a deterministic 10 kb prefix of the already
  opened test interval scanned successfully on CPU with the exact frozen policy.
  **19,362 scorable both-strand windows** matched original-coordinate MPS scores;
  maximum absolute difference **1.0133e-6**, within rtol 1e-4 / atol 1e-5. The 638
  query-end positions were unscorable, not padded or counted as confident negatives.
  This is a compatibility smoke, **not a new independent biological performance result**.
- An earlier full-250-kb CPU smoke hit the harness's 300 s foreground timeout. It did
  **not** complete; partial outputs/logs remain labeled failed and were not resumed.
  The fresh 10 kb smoke took **26.27 s** end-to-end (739 windows/s scan throughput,
  463.47 MiB lifetime peak RSS). CPU deployment can be much slower than MPS.

Tests cover both-strand anchors, nested exon-parent relationships, explicit organelle
exclusion, complete truth including ambiguous/edge/noncanonical annotations, pooled
source mapping, wrong species/assembly/FASTA/records, policy/holdout rejection,
no test scoring during selection, empty/short/ambiguous FASTA, nonfinite outputs,
overwrite protection and old/new bundle round trips. Synthetic passing tests alone
are not the biological evidence; the continuous C. briggsae test above is separate.

## Why pooled biological validation stopped

1. Original five-species split: D. melanogaster includes trans-spliced, unknown-strand
   transcripts with exons on both strands. Those cannot be treated as ordinary
   same-strand exon gaps. That species stopped; no silent chromosome renaming,
   guessed mitochondrial exclusion, replacement reference or large download occurred.
2. Predeclared four-species alternative: train C. elegans / M. musculus, validation
   C. briggsae, test D. rerio. First attempt caught recursive descendant-exon traversal:
   **225,469** C. elegans retained positive windows versus **225,213** independently
   supported sites. Shared `get_introns` now uses **direct** exon children; regression
   tests and the real-data retry agree exactly. Failed roots were retained, not resumed.
3. Corrected retry passed C. elegans preparation/window/annotation audits, then mouse's
   exclusive-label guard found **19 physical anchors that are both donor and acceptor**:
   **38 conflicting positive rows out of 1,528,554 rows**. These are valid alternative
   annotation roles, not automatically bad reference data. `evidence/mouse_conflicting_labels.csv`
   records coordinates, roles, sequence hashes and anchor motifs without DNA windows.
   The current three-class single-label target cannot represent both labels. The run
   stopped **before any pooled fit, checkpoint selection, thresholds or D. rerio predictions**.

Do not fix this with arbitrary `drop_duplicates`, by choosing one biological role,
or by disabling the validator. A follow-up must explicitly choose/test a multilabel
formulation or a **predeclared training-only exclusion** of dual-role anchors, retain
both in complete scanning truth, record removed counts and rebuild in new immutable
roots. No such policy was silently applied here. Related nematode validation versus
vertebrate test transfer remains **unmeasured**; one eventual split would not establish
broad phylogenetic generalization.

Exact blocker reproduction (expected to fail, no training):

```bash
python scripts/audit_training.py \
  --features data/prepared/scanner_pilot_v002_w40/m_musculus/GRCm39/windows.csv \
  --fasta data/m_musculus/genome.fna --output-dir results/mouse_label_audit_NEW
```

Do not blindly relaunch failed plans against existing roots. After the representation
policy is decided, copy `pooled_plan_v006.json` to a new version, choose unused prepared/
output paths and a new authorized deadline, rerun all source/dataset audits, then use
`run_pooled_scanner_pilot.py --plan NEW_PLAN --output-dir NEW_OUTPUT`. The CLI guide
contains the exact component commands. No untouched test needs replacing: D. rerio
model predictions were never generated.

## Interpretation and follow-up

The 0.981 window validation F1 versus approximately 0.759 balanced continuous test F1
shows why prepared balanced windows are not a genome-scanning accuracy estimate.
In **validation only**, 55/76 unmatched balanced exhaustive donor calls and 40/71
acceptor calls were within 160 bases of an annotated same-strand boundary (either
class). Training negatives exclude this band. Auditing this sampling mismatch and
adding training-chromosome near-boundary decoys is a reasonable next controlled
experiment, not proof of a cause and not permission to tune on chromosome V.

Midpoint intervals can be unrepresentative; recall for six noncanonical donors is
unstable. Annotation-relative precision cannot establish biological specificity.
Homology leakage, other species' within-chromosome performance, pooled transfer,
full chromosomes, larger contexts, calibration and architecture-only gains remain
unproven. None are disguised as completed results.

## Artifact map

- Committed compact provenance/metrics: `evidence/`, immutable plans here, portable
  species tables, tests, CLI documentation. No raw windows or model binaries.
- Completed local large artifacts: `results/scanner_pilot_v001/within/`,
  `data/prepared/scanner_pilot_v001_w{40,160}/c_briggsae/CGC2/`.
- Preserved failed attempts: `results/scanner_pilot_v001/pooled/`,
  `results/scanner_pilot_v001/pooled_v002/` and their immutable prepared namespaces.
- Final-code checks: `results/scanner_pilot_v001/final_reference_smoke/`,
  `new_query_cpu_smoke_v002/`, `data/prepared/scanner_final_code_smoke_w{40,160}/`.
- Persistent logs: `results/scanner_pilot_v001/*.log` and each run directory.
  Compact manifests record commands, code/input hashes, seeds, splits, statuses,
  durations, memory observations and outputs. `evidence/artifact_index.json` records
  relative paths, sizes and hashes for local artifacts; these paths are not downloads.
  Derived compact CSV copies normalize line endings to LF without changing records;
  the index hashes refer to original local artifact bytes.
