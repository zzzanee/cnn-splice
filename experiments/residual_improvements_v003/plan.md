# Frozen residual improvement plan v003

Frozen before any fit or candidate scoring. Exact input identities and SHA256s:
`inputs.json`. Baseline: legacy residual_w160_s42 (42,531 parameters), matched
seed73 baseline available. Legacy CSV hash matches baseline metadata. No old
outputs will be changed. New large outputs: results/residual_improvements_v003/.

## Fixed design
Residual preset1, radius160, one model; train I–IV, window validation X, historical
V withheld with --withhold-test. Adam .001, batch128, max20 epochs, patience4,
MPS, CPU threads1. Positive extraction and overlap guards unchanged.
1. Focal gamma2, seed42, same legacy CSV; save every epoch's weights.
2. Near-boundary quota .125 instead of .25, CE seed42. Redistribute removed
   .125 entirely to background: background37.5%, GT25%, AG25%, near12.5%.
   Hard count round(N*.5), GT floor(hard/2), AG remainder, near round(N*.125),
   background remainder. Total negatives equals positives. Distance160. Audit
   complete true-anchor exclusion and identical positives before/after overlap.
   Window validation negatives change: explicitly a sampling-policy comparison,
   including its checkpoint-selection confound, not training-only isolation.
3. Offline scanning selection among ALL saved focal42 epochs versus that SAME
   fit's window-selected epoch. No early-stopping change. No combined fit.
4. Repeat the strongest isolated candidate at seed73 using existing matched
   legacy73. Rank by selection-panel mean donor/acceptor all-site F1, tie listed
   order (focal/window, quota/window, focal/scan). Repeat only if >=15 minutes
   remain; otherwise mark replication incomplete. At most 3 planned new fits;
   fourth authorized slot deliberately unused. Repeat scan selection if winner
   is focal/scan; otherwise use window selection. No search after failures.

## Panels and protocol
Frozen CSVs tune/select/assess contain both strands, full chromosome context:
- Tune: X:11087174–11137173 (50kb historical region).
- Checkpoint/candidate selection: X:6250001–6300000 (50kb sparse region).
- Assessment: X:250001–350000 and X:14250001–14350000 (200kb total).
These are disjoint anchors on previously consulted development chromosome X;
not independent tests; adjacent contexts can overlap at edges. Never score V or
another species. No assessment results opened until candidate/epoch choice frozen.
For each model/epoch use existing tied-score threshold algorithm on tune only:
exhaustive balanced maximizes scorable F1 separately by class, ties higher score;
sensitive .99 recall/selective .90 precision retained for provenance. Fixed
thresholds applied unchanged to selection and assessment. Selection maximizes
mean all-site donor/acceptor F1, ties earlier epoch. Reuse focal checkpoints;
baseline has only original window-selected weights, so no CE scan-selection claim.

Report exact-position P/R/F1 each class, mean F1, annotation-relative unmatched/Mb
(genomic, not strand Mb), per-region and canonical/noncanonical strata, all/scorable
truth and end/ambiguity losses. Undefined denominator -> null; no promotion if a
primary class metric undefined. Baseline zero unmatched -> candidate must also be
zero (per class and pooled). Noncanonical small counts descriptive only.

## Frozen promotion criteria
Seed42 assessment: mean F1 gain >=.01; neither class loses >.005 F1 or >.01 recall;
unmatched/Mb increases <=10% both pooled and per class. Any per-region class F1
loss >.03 blocks promotion (unless a documented input/data error, not explained
away by biology). Seed73 mean gain must be positive, with same class/recall/
unmatched and regional safety gates. Require completed fair repeat for recommendation.
Timing: fixed 10kb X:252001–262000 query, both strands, batch128 MPS threads1,
one full warmup and 3 synchronized repeats/model, original baseline interleaved;
>10% median slowdown requires another triplicate; persistent >10% blocks promotion.
Scores uncalibrated; unmatched calls not proven biological false positives.

## Budget and stopping
Host checked first: Apple M3, 8 logical CPUs, 16GiB RAM, 272GiB disk free;
MPS available. Other applications occupy memory: serial jobs only.
60-minute TOTAL experimental execution wall budget starts on runner invocation,
including preparation, fits, scans, timing; maximum4 fits (planned3), process RSS
8GiB (sample each second), new artifacts4GiB across experiment roots. Monitor
parent/children; stop process group on any bound, retain partial files/logs/status.
Reserve no extra compute after deadline. Tests/docs are not experimental execution.
Refuse existing output root and verify frozen hashes. Abort on invalid data,
cohort mismatch, nonfinite loss or missing resource monitoring. Check disk each
second; no downloads/dependencies/uploads. Historical training costs separate.
If incomplete or no candidate passes, retain historical recommendation. Retained
opt-ins are reproduction capabilities only, not recommended defaults.
