# Frozen protocol v004
Frozen 2026-12-17, before any fit. Inspection start 05:20:44 UTC.

## Identities and hypothesis
Exact SHA256s and byte sizes: identities.json (historical v003 inputs reverified).
Reuse quota CSV results/residual_improvements_v003/prepared/c_briggsae/CGC2/windows.csv
(eac4ab6f8d065307f641aae9cec2eb938781fcf2ebdfbb4fc83ff4376a5c594d), prepared seed42,
near-boundary .125, hard .5, distance160; positive/overlap audit in v003.
Legacy data c5660fa90e7d8f7cb9f15a8ae7ddc1e0af130c540b026b7476a04bf3d22da9af.
Legacy residual_w160_s42/s73/s101 at results/scanner_pilot_v001/within/models/c_briggsae/CGC2/;
metadata/data/model hashes verified; same 42531-parameter preset1, 320bp, CE,
Adam .001, batch128, max20, patience4, threads1 MPS, I-IV train/X validation/V unscored.
Historical defaults unchanged. First fit: quota_s73 using exact v003 preparation and
window-validation macro-F1 checkpoint selection. Hypothesis: quota policy gain repeats.
Existing legacy73 is equivalent; no baseline refit needed for first comparison.

## Evaluation and gates
Reuse v003 run.py measure/timing and summarize.py gates; no epoch scanning/selection.
Tune X:11087174-11137173, both strands, full chromosome context; balanced exhaustive
per-class tied-score max scorable F1, higher threshold wins ties, .99/.90 secondary
profiles retained. Assess X:250001-350000 and X:14250001-14350000, both strands.
No use of old selection panel for model choice. All assessment outcomes already known:
this is development replication, never an independent test. No scoring V or another species.
Seed42 historical quota must pass >=.01 mean all-site F1 gain. Seed73 must have positive
mean gain AND same safety gates: neither class F1 loss >.005 or recall loss >.01;
unmatched/genomic-Mb increase <=10% per class and pooled; no region/class F1 loss >.03.
Zero baseline unmatched permits only zero candidate unmatched. Undefined primary
precision/recall/F1 or regional F1 blocks promotion. No biological false-positive claim;
scores uncalibrated. Successful policy replication retains changed-validation confound.
Report all/scorable denominators, end/ambiguity losses and canonical strata/counts.
Timing: v003 fixed cropped X:252001-262000 both-strand query, batch128 MPS threads1,
one full warmup and three synchronized interleaved runs each against original residual42.
Any >10% median slowdown triggers another triplicate; persistent >10% blocks promotion.

## Conditional finite branches
If first repeat passes: fit quota seed101 (matched verified legacy101); apply positive
mean gain and identical safety gates on old assessment. Before those scans, freeze broader
assessment now: X:350001-500000, X:14350001-14500000, X:6300001-6500000 (0.5Mb), both
strands, disjoint anchors from tune/old assessment. Assess matched seeds42/73/101 with
unchanged tune thresholds; >=.01 mean gain required pooled over this panel EACH seed,
all class/recall/unmatched/regional gates apply EACH seed. These previously consulted
regions were not used to choose candidates in this run, but adjacent contexts overlap.
No best-seed selection: only seed42 normal quota bundle could be experimental recommended
if ALL required comparisons and timing pass. No refitting after outcomes.
If repeat scientifically fails gates: controlled train-only comparison seed73, three new
fits legacy/.125/.25. Fixed validation = legacy X; fixed unscored V = union of all three
raw V cohorts, deduplicated complete rows. Apply existing test>validation>train exact
sequence guards against this union for every fit. Training rows from each raw I-IV
cohort; positives identical before/after guards required; audit all row removals and hashes.
Validation/test tables must be identical across constructed CSVs; do not weaken guards.
Evaluate same tune/assessment and same gates (.01 mean gain for both quota-vs-legacy
comparisons; additionally report .125-vs-.25 descriptively). Single-seed controls cannot
promote. No fallback if initial repeat is infrastructure/resource/missing-evidence inconclusive.
No architecture work: intentionally skipped to prioritize replication and controls.

## Bounds and execution
Fit cap FOUR including failures: first1, success branch1 (2 total), failure branch3
(4 total). Existing fit timing 429-819s; conservative 30min per fit plus 20min evaluation;
no fit starts unless >=50min before finalization cutoff. Stop on failed fit (no automatic
scientific retries), invalid cohorts, nonfinite loss, unavailable monitoring, or limits.
10h TOTAL includes inspection/tests/reporting; absolute deadline 2026-12-17T15:20:44Z;
finalization cutoff 14:20:44Z (last60min minimum reserved). In practice stop much earlier
when finite plan done. Supervisor per-command deadlines: fit1800s, scans1800s, tests600s;
all additionally capped at finalization cutoff. Aggregate sampled process-group RSS6GiB
(reduced from8 due other host apps), new artifacts6GiB across experiment/results roots,
minimum free disk20GiB. Serial intensive jobs; sample ps RSS every2s, disk/artifacts every30s.
Sampled peaks do not capture instantaneous peaks or all unified GPU allocations.
Supervisor starts new owned process group, TERM then KILL after5s including descendants,
records PID/PGID, command, status, returncode, limit and partial logs. No detached jobs.
Self-check timeout/descendant cleanup/log retention and normal/failure state before real fit.
Atomic same-directory replace for mutable state only; frozen files/results exclusive-create.

Commands: python3 experiments/residual_replication_v004/run.py ROOT --stage repeat|confirm|controls
runs serially under experiment-local supervisor; full logs/results in new ROOT, status and
manifest here updated before/after phases. Self-check and tests likewise supervised.
Code and exact command ledger hashed/recorded before jobs. Recovery: read status/manifest,
verify process groups and completion artifacts; never rerun an existing destination.
Bounded phases, focused summaries only, blocking waits, no nested agents or session machinery,
no automatic next cycle. Do not depend on usage renewal; stop safely if uncertain.

## Amendment A — 2026-12-17T05:40Z, before controlled fits
Seed73 repeat completed scientifically: mean F1 +.09137 but unmatched/Mb
150→230 donor and345→545 acceptor (pooled495→775), failing all unmatched safety
gates. Trigger the predeclared fixed-validation control branch; no seed101 or
broader-success branch. These controls are adaptive investigation of the failed
safety repeat, not independent confirmation. No promotion possible this run.
Before fits, strengthen audit implementation (not design): assert raw positive
cohorts identical, record original-policy retained rows and common-union guard
retained positives. Preserve original execution_hashes.json and add controls hashes.
