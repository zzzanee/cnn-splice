# Four-hour model experiment v005 — frozen initial plan

Coordinator: this single agent. Start 2026-12-17 15:40:39Z; hard stop 19:40:39Z.
No existing source, dirty work, untracked file, bundle, default or threshold is replaced.
New code/evidence: experiments/model_comparison_v005; large outputs: results/model_comparison_v005.
Initial hashes/status: initial.json. Serial accelerator scheduling; <=8 GiB worker RSS,
<=12 GiB new disk, >=30 GiB disk free, despite actual 16 GiB unified RAM / 273 GiB free.
Reserve final 30 minutes for evaluation/reporting. Check elapsed allocation around midpoint.
Checkpoint/dependency acquisition capped at 10 minutes, 180-second download timeout;
optional packages isolated under results/.../optional. Only published upstream Zenodo
7995778 weights, expected stock BERT/tokenizer, no remote model code execution.

## Frozen inputs and splits
Prefer available C. elegans WBcel235 matched cohort, not C. briggsae. Reuse
results/architecture_comparison_v001/{windows_w160,screen_w160}.csv, splits.json,
provenance.json after hash/context checks. Same ~24k train/~12k validation eligible
anchors and historical negatives for all anchored screens. Test rows used only by
existing exact-sequence guards. Train I–IV; validation X NC_003284.9; assessment V
NC_003283.11, previously consulted, **frozen development assessment**, not independent test.
No old fit is a matched control: refit residual seed42. Historical fit is context only.
Complete truth: pooled_v002/reference_c_elegans_w40/sites.csv verified against
preflight_v002/c_elegans/sites.csv and matching FASTA/GFF hashes; includes all
supported direct exon-parent types, not retained windows or just mRNA positives.
Mitochondrion excluded. Source release/download provenance remains incomplete.

Full-reference-context both-strand panels, 1-based inclusive, fixed without predictions:
- Threshold tuning X:4000001–4050000 (50 kb).
- Candidate selection X:8000001–8050000 (50 kb).
- Final assessment V:10000001–10100000 (100 kb).
Thresholds: existing tied-score highest-threshold max-F1 rule, plus shared .90 recall
target (highest qualifying threshold), independently donor/acceptor. No retuning final.
AP exhaustive, per class, over shared eligible strand positions. Canonical strata
and annotation-relative unmatched/kb use union genomic requested bases once.

## Fits and inference
Anchored residual, local attention (4 heads, offsets -64..64 with signed embedding,
anchor residual update; mean unchanged), scratch Transformer (2x64,4 heads, FF128,
learned anchor-relative position; anchor/mean), frozen SpliceBERT head: Adam .001,
batch128 (backbone encoding may microbatch), seed42, six complete epochs over the
fixed train screen; checkpoint highest sampled validation macro F1, earlier tie.
Same examples/updates; frozen BERT embeddings may be cached, counts still explicit.
No loss/sampling/selection sweep. No fine-tuning until all core work complete.

Dense residual (same feature family, pointwise 3-class conv) and 2-level U-Net
(channels32/64/128, double3 convs, maxpool2, nearest upsample/skip, grid4) share
1024 training chunks and 64 validation chunks, core1024 plus halo160 each side,
1344 input bases. Deterministic seed42 uniform coordinates/strand, train chromosomes
only, validation X only, no repeated chunk key. Six epochs, batch16, Adam .001,
weighted CE [1,20,20], ignored invalid/conflicting outputs. Full annotation tracks,
operational background elsewhere. Context may not cross split chromosomes.
ACGT-only model input: chunks containing ambiguity rejected and replacement counts
recorded; ends not padded. Shared output eligibility requires full 320-base anchored
context; exact-sequence conflicting labels excluded, cross-split 320-base identities
removed with test > validation > train priority. Dense chunks also exclude all
anchored holdout sequences from training, all anchored test sequences from validation.
Record full counts and safeguards; these do not eliminate homology leakage.
Dense validation selects highest scored-base macro F1; not anchored supervision.
Dense RF129 halo for residual (259 RF); U-Net RF/grid derived and tested before fit.
Chunk-boundary inference must use fixed transcript-oriented record grid, no internal
padding-contaminated scores; valid halos only. Conservative160 halo shared scanner
policy allows identical 320-base coverage across models; grid alignment explicit.

## Selection, repeats, timing
Complete every feasible seed42 real-data screen first. Scan validation with saved
artifacts. Rank candidates by mean donor/acceptor continuous selection F1, require
neither class F1 >.02 below control. Higher-compute option requires mean +.01 and
neither class recall >.02 below baseline at balanced thresholds; default replacement
also requires <=baseline latency. These are screening engineering rules, not promotion.
Freeze all completed candidate checkpoints and thresholds before final assessment;
report all outcomes, including failures, without changing ranking. Seed42 is fixed
representative (never best-seed selection). If measured times permit, repeat baseline
and strongest candidate seeds73/101, with same budgets and all attempts reported.

Warm complete cropped 1/10kb requests: fixed validation X:8000001 onwards, both strands,
encoding/token mapping, coverage and call assembly, shared eligible policy. One full
warmup then three synchronized repetitions, CPU threads1 and MPS, batch128 anchored,
core1024 dense. No competing training. Excludes model loading/startup/disk/truth lookup.
Median latency, genomic and shared strand-position throughput; no tail claim with n3.
RSS lifetime high water named as such; MPS current/driver snapshots not isolated peak
or additive host/device totals. Additional 50/100kb/repeats only after core completion.

Tests: forward/backward, export/reload, legacy loader parity, alignment both strands,
odd/even/ambiguity/end cases, grid and chunk invariance with stated tolerance.
Final selection manifest before assessment contains configurations/artifact hashes,
thresholds/intervals/representative seed. Failures retained, never presented as fits.
