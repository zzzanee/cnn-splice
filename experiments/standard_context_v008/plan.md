# v008 prospectively frozen plan

Invocation clock: `results/standard_context_v008/clock.json`; five-hour protocol limit (stricter than user soft 12h). Heavy stop 25 minutes before deadline. Only this stage executes. No defaults, prior inputs, policies or artifacts modified. No locked test access.

## Comparison and roles

Inherit v007 retained architecture: 320nt input, 32 channels, dilations 1/2/4/8/16/32, anchor+global mean, CE, capped model-mined background. Primary candidate adds anchor-only radius64/four-head signed-offset attention exactly as historical v005. Mandatory efficient alternative: radius64 local mean plus learned 32->32 residual projection; unchanged global mean/head. No global Transformer. Do not sweep radii/heads without evidence; confirmation takes priority.

Reuse verified v007 matched 272275/69898-row cohorts (real1280 eligibility, center320 cropped identically). Reuse compatible seed42 v007 control fit, policy, all three exposed development-role scores and timing only after hashes/budgets/positions verified. Fit other models fresh on the same rows; independent initialization seeds42/73/101, shuffle42, 12 complete epochs, Adam .001, batch128, float32 MPS, one CPU thread. Checkpoint sampled validation macro-F1, earliest tie. Never count partial fits. No extra24-epoch requirement: v007 explicitly retained the12-epoch recipe; here replication on that full budget is prioritized over variants.

Train I–IV; sampled validation X; tune/selection/assessment are inherited disjoint three200kb X panels per role, coordinates in v006 panel_manifest.json. All previously exposed development; assessment is frozen development evidence, not untouched. Reuse v006 exact320-context exclusion masks. Assert reference hashes, cohort provenance, central sequences and identical position/strand/truth/canonical arrays. No homology independence claim. Provider provenance/annotation completeness limitations inherited. Historical v005/v006 attention diagnostics separate calibration changes from retraining, not matched evidence for new fits.

## Selection, safeguards and stopping

Tune only per-class maximumF1 (highest-threshold ties) plus highest feasible recall70/80/90/95 profiles, then freeze. No motif gating. Primary selection: inherited all-site balanced gates: mean AP OR F1 gain>=.01; each-class AP/F1/recall loss<=.02; each-class and pooled unmatched count increase<=10%; each-region/class F1 loss<=.03. Absolute warm complete native MPS10kb median<=5s; same coverage required. Relative10% latency requirement remains prospectively relaxed as in v007. All safeguards mandatory.

Screen attention and pooling seed42. Prefer highest meanAP passing candidate, then meanF1, attention first on exact tie. If neither passes, retain inherited control and finish early; no speculative sweep. Otherwise reserve paired seeds73/101 control+selected candidate before extra variants. For promotion require all three matched seed gates on selection and frozen assessment, positive meanAP or meanF1 gain>=.01 in each seed, identical coverage, latency compliance and CPU TorchScript/MPS reload parity. Report per-seed deltas, mean and sampleSD. If repeats cannot finish or evidence weak, retain inherited v006 artifact/policy; do not pick best seed. Freeze candidate, trial IDs and model/policy hashes before assessment; assessment never authorizes retraining or threshold changes.

Report all profiles, per-class AP/P/R/F1/achieved recall/thresholds, unmatched/genomic kb, eligible/reference counts, canonical-only and supported noncanonical strata. Compare precision at achieved recall (including diagnostic fixed-recall PR points, explicitly not deployable recalibration). Stratify length/region using annotation with counts; inspect highest-confidence annotation-unmatched calls without calling them biological errors. Unsupported truth is unavailable, never zero recall. Full-reference metrics separate from cropped timing/query ends.

## Resources and checks

Before fits run focused offset/anchor/boundary/export/timeout tests and serial native MPS preflight. Measure complete warm1kb/10kb requests including validation, encoding, both strands, scoring, motifs, coverage and all five call lists: one warmup, three synchronized repetitions, medians, raw samples, startup/load separate. Preflight plus actual elapsed epoch/scan throughput govern job admission. Existing local dependencies only. Reuse v007 owned-process-group supervisor with v008 root, wall/monotonic clocks, resource guards, logs/status/checkpoints and cleanup. No concurrent heavy jobs. Bound final tests and verification too.

Save scripts, tests, report, machine-readable results/recipe/manifest here; large outputs under results/standard_context_v008. Hash protected inherited files before/after; verify complete fits/reloads, record actual budgets/failures/skips/elapsed/deadline/owned cleanup. Handoff only to v009; never execute it.
