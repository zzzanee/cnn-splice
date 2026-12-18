# Model experiment v005 — completed screens, no promotion

**Keep the README's residual/radius-160 recommendation.** Attention improved
precision, AP and balanced F1 in the matched full-data development assessment,
but took about 15% longer on MPS. It also lost too much recall under the rules set
before evaluation. Gains varied across screening seeds, and there is no independent
holdout. Attention is worth further study, but not a change to the default.

All six required models completed real-data training/validation screens and usable
saved artifacts. The user-authorized SpliceBERT-510 supplement also completed.
The original four-hour ceiling was explicitly extended by the user after confirmed
host sleep interrupted the optional full-data follow-up. The extension completed
that exact-recipe recovery and missing CPU timings, not another architecture sweep.
Original plans, deadlines, incomplete work and logs remain preserved. There are
**13 completed scientific fits and one preserved interrupted attempt**; every native
CPU/MPS1/10 kb timing matrix completed. All nine representative saved artifacts/CLI
routes were verified. No experiment-owned worker or caffeinate process remains.

## Deliverables

- [Measured model/status table](measured_table.md): one row per required preset,
  plus separately labeled context/full-budget/recovery trials.
- [Results CSV](results.csv): configuration, parameter/trainable counts, actual
  budgets, sampled-window or dense diagnostics, exhaustive AP, P/R/F1, unmatched/kb,
  thresholds, coverage, timing and artifact paths. The complete `results.json`
  export remains local and ignored; it also includes the detailed motif strata.
- [Commands/loading/reproduction](README.md), [initial plan](plan.md),
  [510 amendment](amendment_510.md), [midpoint allocation](midpoint.md),
  [completion authorization](completion_authorization.json), [recovery protocol](extension.md).
- `manifest.json` and `artifact_index.json`: final source/data/artifact identities,
  owned-job ledger, resource observations and incomplete attempts.
- Large local artifacts: `results/model_comparison_v005/`. These ignored references,
  cohorts and binaries do **not** ship with a clone; retain a separate backup.

No existing dirty source, untracked work, prior bundle, threshold or default was
replaced. Starting identities/status are in `initial.json`; actual inventory and
environment are in `inventory.json` and `environment.json`. No website, deployment,
upload, paid compute or automatic promotion was performed.

## How to compare the results

There are two distinct matched comparisons:

1. **Required screening cohort:** residual, local attention, scratch Transformer,
   frozen SpliceBERT-320 share exactly 24,001 train and 12,000 validation rows and
   six epochs/1,128 updates. SpliceBERT-510 uses real longer contexts at those same
   rows, with zero unsupported examples. The dense pair shares its own chunks,
   masks and scored-base budget. Its diagnostic F1 is not a balanced-window metric.
2. **Supplementary full-budget CNN pair:** fresh residual and attention fits use
   272,338 train/78,132 validation rows, 12 epochs/25,536 updates each. Compare these
   two rows with each other, not with the smaller BERT/Transformer screens.

The historical **0.977682 sampled-window test F1** is not a result of this study,
not the new matched control, and not independent continuous-scan evidence.

### Frozen development assessment: balanced thresholds

Both strands of V:10,000,001–10,100,000, full-reference context, 100 genomic kb,
200,000 eligible strand-positions per class. All 100 donors and 103 acceptors are
scorable. P and unmatched calls are annotation-relative, not biological specificity.

| Matched budget / model | Donor AP | Acceptor AP | Donor P / R / F1 | Acceptor P / R / F1 | Unmatched/kb D / A |
|---|---:|---:|---|---|---|
| Screen residual /42 | .5715 | .6442 | .5229 / .5700 / .5455 | .4815 / .7573 / .5887 | .52 / .84 |
| Screen attention /42 | .6410 | .6678 | .5567 / .5400 / .5482 | .5600 / .6796 / .6140 | .43 / .55 |
| Full residual /42 | .7747 | .6872 | .5205 / .7600 / .6179 | .4563 / .7087 / .5551 | .70 / .87 |
| Full attention recovery /42 | .8145 | .7675 | .7692 / .7000 / .7330 | .7419 / .6699 / .7041 | .21 / .24 |

Full attention raises mean class F1 **.5865 → .7185** and lowers pooled unmatched
calls **1.57 → .45 per genomic kb**, but donor recall falls **.0600** and acceptor
recall **.0388**. Its validation acceptor-recall loss also exceeded the predeclared
.02 bound. Better F1/AP does not override that failure. No threshold was retuned.
The interrupted original full attention fit is not substituted for the completed
recovery or presented as a completed 12-epoch comparison.

All final reference sites are canonical. Noncanonical-reference recall/AP are null,
not zero and not evidence of detection. Balanced noncanonical calls, donor/acceptor:
screen residual 5/6; screen attention 5/7; full residual 44/68; full attention 4/7.
Much of full attention's precision gain reflects suppressing these annotation-unmatched
noncanonical calls; canonical-only F1 does not improve in this panel. Full strata and
counts remain in JSON/CSV. This cannot establish noncanonical biological validity.

### Shared validation recall target: 90%

Each class's threshold was chosen on the original tuning panel only, then frozen.
Targets were attainable there; achieved final recall is below 90% for these models.
Those are transfer outcomes, not permission to retune.

| Budget / model | Final recall D / A | Final unmatched/kb D / A |
|---|---|---|
| Screen residual | .8100 / .7961 | 1.95 / 1.35 |
| Screen attention | .8700 / .8058 | 1.67 / 1.31 |
| Full residual | .7500 / .7087 | .55 / .87 |
| Full attention recovery | .6800 / .7087 | .18 / .37 |

A target profile need not have a lower threshold than the F1-maximizing profile;
the tuning panel has only 29 reference sites of each class. Calibration/region
sensitivity is substantial. Policies and exact thresholds are retained verbatim.

### Screening and repeated seeds

Continuous selection uses X:8,000,001–8,050,000, with thresholds tuned separately
on X:4,000,001–4,050,000. Both panels are 50 kb and have complete shared coverage.
See the measured table for every required model's exhaustive AP and F1.

- Dense residual and the two-level U-Net were much faster but not quality-competitive
  under this fixed budget. Only 1,243 positive core occurrences were available per
  dense training epoch, versus 11,935 positive anchored rows. These results do not
  reject adequately trained dense architectures or deeper/wider-context U-Nets.
- The scratch Transformer did not match residual quality and was slower. Its two
  layers/width64/4-head preset received the same anchored example/update budget,
  not an exhaustive tuning opportunity.
- Across seeds 42/73/101, mean selection donor/acceptor F1 was residual
  **.4610 ± .0438**, attention **.5063 ± .0481** (sample SD over training seeds).
  Paired mean-F1 changes were **+.1210, +.0257, −.0108**. Window F1 improved for
  attention in all three seeds; continuous gains were not directionally consistent.
  Seed42 was fixed in advance, not selected after inspecting repeat results.
- Full-budget fits have only one completed seed each. The failed partial plus its
  same-seed recovery are not independent replicates. No BERT seeds73/101 were
  attempted after both presets failed the option gate.

### Was SpliceBERT-510 worthwhile?

Same examples, labels and seed; no padding/truncation or anchor shift:

| Frozen backbone input | Sampled validation macro F1 | Selection AP D / A | Selection F1 D / A | Acceptor selection recall |
|---|---:|---|---|---:|
| 320 bases | .97345 | .5795 / .5495 | .6071 / .5679 | .6970 |
| 510 bases | .97632 | .5903 / .5685 | .6000 / .6866 | .6970 |

510 gives a modest window-F1 gain and a clearer acceptor precision/F1 gain, not a
uniform improvement across roles. Mean selection F1 rises **.5875 → .6433**.
Both lose acceptor recall relative to the screen residual's .7576, so neither
passes the original higher-compute gate or advances to final assessment. They
remain **completed real-data screens**, not blocked checkpoints or failed training.
At roughly 192/314 seconds per 10 kb MPS request, neither earns a default scan role
on this machine. No post-assessment fine-tuning or threshold search was added.

## Warm scan time and coverage

All numeric medians and raw triplicates are in `results.json`/`timings/*.json`; the
model table includes native CPU and MPS 10 kb medians. Apple M3, 16 GiB unified RAM,
8 logical CPUs; torch CPU threads=1, float32. Anchored batch128; dense batch1/core1024.
No competing training/heavy experiment ran during formal timing. Existing user apps
were left running; power/thermal state was not controlled. Earlier timings preceded
the sleep incident; completion timings ran on AC power. Do not extrapolate to a server.

Requests include uppercase/validation, encoding or equivalent token-ID mapping,
both strands, coverage, exhaustive scores and balanced/90%-target call assembly.
They exclude loading, startup, reference lookup and disk I/O. One complete untimed
warmup, then three synchronized requests; medians only, no tail-latency claim.
No score or embedding cache is reused between requests. Dense inference really uses
chunks, not repeated anchored windows.

- Screen residual/attention 10 kb MPS: **1.020 / 1.164 s**; CPU **26.633 / 26.388 s**.
- Full residual/attention 10 kb MPS: **1.078 / 1.237 s**; CPU **28.457 / 28.788 s**.
  The ~1% CPU differences are not claimed speed gains.
- Dense residual/U-Net 10 kb MPS: **.0455 / .0518 s**; CPU **.0521 / .0419 s**,
  with the same required-model eligible positions, but substantially worse quality.
- Scratch Transformer 10 kb MPS/CPU: **10.621 / 32.191 s**.
- SpliceBERT-320 10 kb MPS/CPU: **191.671 / 612.798 s**; SpliceBERT-510:
  **313.977 / 1107.158 s**. Every native1/10 kb CPU/MPS matrix completed its warmup
  and three repetitions; no partial request is used as a median.

Identical crops start at X:8,000,001, lengths 1/10 kb; sequence SHA256s are retained.
Required320 models score 1,362/19,362 strand-positions, excluding638 query-end
positions. Native510 scores982/18,982, excluding1,018: **49.1% vs68.1% coverage on
1 kb**, and94.91% vs96.81% on10 kb. Unscored is not negative.
Additional shared-radius255 MPS timings: residual .0532/1.0018 s at1/10 kb;
BERT320 **7.9868 s at1 kb** over the same982 positions, versus native510 **16.4613 s**.
Thus shorter coverage cannot masquerade as a speed gain. Direct BERT320/510
shared-position 10 kb request timing was not additionally repeated; native counts
and per-eligible-position throughput are supplied. These are cropped-query timings,
not the full-reference-context AP above. No cropped-query quality is substituted.

### Complete request medians (seconds)

| Preset / budget | CPU1 kb | CPU10 kb | MPS1 kb | MPS10 kb |
|---|---:|---:|---:|---:|
| Residual control | 1.868 | 26.633 | 0.073 | 1.020 |
| Residual + local attention | 1.851 | 26.388 | 0.085 | 1.164 |
| Dense residual | 0.006 | 0.052 | 0.007 | 0.046 |
| 1D U-Net | 0.005 | 0.042 | 0.008 | 0.052 |
| SpliceBERT frozen /320 | 44.622 | 612.798 | 11.704 | 191.671 |
| DNA Transformer | 2.269 | 32.191 | 0.728 | 10.621 |
| SpliceBERT frozen /510 (supplement) | 56.217 | 1107.158 | 16.461 | 313.977 |
| Residual / full matched | 2.032 | 28.457 | 0.074 | 1.078 |
| Local attention / full recovery retry | 2.020 | 28.788 | 0.090 | 1.237 |

## Cohort, leakage and model contracts

Matching local C. elegans WBcel235 FASTA/GFF3, with incomplete original provider/
release provenance. All446,803 mother-cohort320-base rows were verified against
reference context; sampled sequences, labels, chromosomes, strands, positions and
negative categories were joined back to the mother cohort exactly. No resampling.
Train I–IV; validation X=`NC_003284.9`; assessment V=`NC_003283.11` was already used
in development. **Every final result is frozen development assessment, not an
independent test.** C. briggsae consulted regions were not reused as a fresh holdout.

Complete supported truth:225,213 deduplicated annotation sites, equal to independent
preflight derivation and bound to matching FASTA/GFF hashes, not retained positive
windows. Supported direct exon-parent/gap>=2 semantics inherited; mitochondrion
excluded. Annotation-unmatched background is not verified biological negative.
Coordinates remain original1-based inclusive; donor/acceptor are first/last intronic
bases in transcription order. Match tolerance is exactly zero bases and original strand.

Full-cohort follow-up excludes eight historical none rows overlapping additional
supported truth:6 train,1 validation,1 unscored test. No positive relabeling or negative
resampling. Full train/validation counts272,338/78,132; unscored test96,325. Both CNNs
get12 epochs, Adam.001,batch128,25,536 updates and3,268,056 example presentations.
Best full-window validation F1 checkpoint: residual epoch7 (.985337), attention
recovery epoch4 (.984078). Dense budgets and filters are detailed in the plan/data manifest:
1,024/64 chunks,1344 input/1024 core,6 epochs,batch16,384 updates,6,291,372 scored
presentations; weighted CE[1,20,20]. Train labels1,047,319 none/615 donor/628 acceptor,
14 excluded positions; validation65,485/25/26 with no exclusions. Uniform chromosome,
strand and4-grid starts; no sampled ambiguity/duplicate-key rejections occurred.

Chromosome separation prevents held-out context entering training. Exact SHA256
320-context safeguards cover prepared windows, chunks and frozen panels with
held-out priority. They do not eliminate homology or all shorter identical effective
contexts. Conflicting sequence labels are excluded from dense supervision. Physical
dual-role anchors are jointly excluded, not resolved by discarding one role:0 here,
synthetically tested. Full tracks use complete supported annotation for both dense
models. Training chunks with ambiguity are rejected; inference ambiguities are
zero-encoded only outside valid neighborhoods and affected outputs are excluded.
Sequence ends are not repaired or padded for scoring.

| Architecture | Actual construction / effective context | Native halo / grid |
|---|---|---|
| Residual | Six32-channel blocks, dilations1/2/4/8/16/32, anchor/mean | Anchored320 |
| Attention | Same stack;4 heads, signed offsets−64..+64; anchor update; unchanged mean | Anchored320 |
| Dense residual | Same features, pointwise3-class head, no global mean | RF259;129 /1 |
| U-Net | Channels32/64/128;2 pools; nearest upsample; skips; double3 convolutions | RF44;23 /4 |
| DNA Transformer |2 layers,width64,4 heads,FF128; learned anchor-relative positions; anchor/mean | Global320 |
| SpliceBERT | Published6x512,16 heads; frozen encoder, trained anchor/mean head | Global320/510 +2 specials |

Residual RF=7+4*(1+2+4+8+16+32)=259. U-Net dependency offsets by phase0..3:
[-22,+21],[-23,+20],[-20,+23],[-21,+22]. Conservative160 halos/shared320 coverage
exclude internal-padding effects. U-Net right padding and right cropping preserve
indices; global transcript-oriented record grid is fixed. Plus index=position−1,
minus index=record_length−position. Chunk-size/boundary changes preserve valid scores.
Cropped queries start their own grid, so U-Net crop/reference grid phases need not match.
The dense models differ from the anchored CNN in supervision, head, loss weighting,
readout and effective context; they are **not mathematically equivalent**.

Artifacts use an explicit experimental-v1 loader: one-hot[N,4,L], anchored[N,3]
versus dense[N,3,L]. Token-ID/special-token conversion is inside BERT's saved graph.
No old-bundle validation was disabled; old loader/scanner behavior remains unchanged.
CLI output streams100 kb anchor blocks while preserving full-record context. Exact
loading, scanning and rerun commands are in README and per-job states.

## Pretrained identity and verification

Official DOI10.5281/zenodo.7995778, `models.tar.gz/SpliceBERT.510nt`, record license
CC-BY-4.0. Archive SHA256
`2d07fb041c3784a538559c368805ae84ca3daeb888772aa3bbe82f48dd576662`,
MD5 `a51911d7d59fa6f0b07db4abaa820d84`; all six checkpoint/tokenizer file hashes checked.
Tokenizer revision is the same immutable archive. Stock BertModel/BertTokenizer,
no remote model code. All101 frozen backbone tensors in each fit are bit-identical
to the published checkpoint. Reported pretraining: primary RNA from72 vertebrates;
exact sequence exposure/homology was not audited. Original pretraining cost excluded.

A/C/G/T IDs6/7/8/9; CLS2,SEP3.320+2=322 and510+2=512 tokens; anchor base160→token161,
base255→token256. Mean excludes specials. No truncation, padding or shift. All36,001
screen rows support real510 contexts, with central320 equality. The source warns
against non510 inputs without fine-tuning; both results remain separately reported.
Only65,795 of19,249,411 parameters train; low trainable count does not mean cheap inference.

CPU/MPS saved-weight reconstruction and CLI checks passed for all seven primary
presets and both completed full models. Weight-versus-script maximum logit error0;
maximum CPU/MPS score error1.014e−5. Dense valid-boundary score differences were0 in
real saved-artifact checks; synthetic checks use atol2e−6/rtol2e−5 and exercise both
strands, ambiguity, ends, odd/even lengths and shifted/grid-aligned boundaries.
Legacy loader logits remained bit-identical on fixed synthetic windows.

Final production+new suite: **209 passed,2 subtests,168 warnings** in105.37 seconds;
focused suite28 passed. Python compilation and Git diff whitespace checks passed.
Root discovery additionally found two preserved v004 failures (expired absolute
cutoff/cleanup permission behavior), reproduced alone, not hidden or edited. Initial
root collection also exposed dependency tests/duplicate basenames; experiment-local
hidden dependency/source directories and a unique test basename fixed discovery.
Warnings are retained TorchScript/Python3.14 and stock trace warnings.

Infrastructure failures, not scientific losses: first BERT CPU trace captured a CPU
mask constant and failed MPS; repaired with like-created masks, original CPU-only
bytes preserved, every weight/buffer bit-identical, batches1/2/7 checked. Undefined
U-Net donor diagnostic precision was corrected to null after confirming zero calls;
original zero-division CSV retained, F1/checkpoint unchanged. Early dense provenance
repeated the anchor batch argument128; final audit records actual dense batch1 and
preserves original metadata. No scores or thresholds change in that correction.

## Clock, resources, recovery and remaining limits

Original start15:40:39Z, deadline19:40:39Z on2026-12-17. Power logs confirm sleep
18:48:55Z, maintenance wake19:13:57Z, user wake19:25:58Z. The original full attention
fit stopped after3 completed epochs, preserving best weights/history. Missing Adam
state prevents claiming exact continuation. User then explicitly authorized completion
extension, ceiling23:40:39Z, no additional model search. AC power and an owned temporary
caffeinate process protected recovery; no system sleep settings were changed.

Recovery restarted the identical full attention recipe from scratch once, in a new
`attention_retry_s42` directory. The baseline assessment had already been seen;
this is disclosed infrastructure recovery, **not blind independent replication**.
Original baseline-only selection is archived; retry checkpoint/thresholds were frozen
before its assessment. Nothing was retuned from final outcomes. Later source edits
only collate the retry and authorized timing extension; scientific code hashes stay fixed.

Actual machine: Apple M3,16 GiB RAM,8 logical CPUs, ample local disk. Worker RSS guards
leave headroom rather than inherit the earlier comparison's8-GiB-machine assumption.
RSS is process-lifetime/sampled host memory, not isolated device memory. MPS current/
driver samples overlap unified memory and may miss peaks; do not add them to RSS.
A rejected FP16 step probe was slower and reached~7.21GiB driver allocations. All
scientific fits/scans stayFP32. Swap snapshots rose~14MiB→~1.9GiB during setup/probing;
individual-job attribution is not isolated. Exact final bytes, memory, swap, elapsed
time, hashes and zero-live-owned-job check are in the final manifest/index.
Finalization was at approximately21:58Z: **6h17m elapsed**, not a claimed four-hour
completion, and well before the user-authorized23:40:39Z ceiling. Local outputs total
**1.692 GB (1.576 GiB)** including optional dependencies; maximum sampled supervised
process-tree RSS **2.876 GiB**, not GPU-only memory. About269 GiB disk remains free.
All36 protected starting source files are byte-identical. The interrupted attempt's
three completed epochs/checkpoint and every timeout/failure log remain indexed.

No fine-tuning, dense attention, further loss/sampling/window sweeps,50/100 kb timing,
second-species evaluation, serving/concurrency benchmark, annotation-completeness
validation or calibration study. No untouched holdout, homology elimination, universal
architecture ranking or deployment SLA is established. The completed full pair is
single-seed; repeated full fits were not added under the extension.

## Recommendation

Use residual/radius160 as the future application's research default **pending an
untouched validation study and actual hosting requirements**. Keep current production
choices unchanged. Attention is a promising precision-oriented research option at a
modest MPS premium, but does not earn a validated higher-compute mode under the frozen
recall gate. Dense presets are fast but underperform here; BERT's quality gains do not
justify minute-scale interactive requests on this export/hardware. Optimized backends
or different hardware could change costs; they were not benchmarked.
