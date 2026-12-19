# v009b — Hybrid calibration, stability and acceptance review

## Final supplementary classification: ACCEPTED WITH REVISIONS

**v006 remains the supported incumbent; the unchanged hybrid is the primary research challenger. Original v009 rejection, artifacts, policies and numerical acceptance rules are unchanged. v010 was not executed.**

This separately authorized continuation is outcome-informed exploratory development. Original v007/v009 selection/assessment and recall90 observations were known before this plan. No independent confirmation, biological validation or deployment authorization is claimed. No training, architecture change, locked-test access or production change occurred.

## 1. Independent audit and legitimate comparisons

All original saved metrics, counts, AP and gate outcomes were independently reconstructed from the nine hash-verified model score sets, on identical strand-aware1/2/10kb crops. Baseline reproduction is exact across all three seeds, selection/assessment, regions, classes, branches, motifs and five profiles. Original reference/context/coordinate checks, real cropped-inference parity and9 CPU/MPS reloads were reused only after identities were verified.

| Question | Legitimate inference | Supplementary role | Baseline predictive gates |
|---|---|---|---:|
| A: actual hybrid vs actual v006 | Scanner-level deployment comparison; short/long cohorts differ | Mandatory |18/18 PASS |
| B: v007 matched hybrid vs v007 short | Matched context/backbone comparison; input, depth and parameter count remain confounded | Mandatory |17/18 PASS |
| C: actual hybrid vs v007 short | Cross-cohort scanner diagnosis, not isolated routing/architecture effect | Descriptive, not independent veto | All original failures preserved below |

At1kb both hybrids execute only their own short models: actual hybrid==v006; matched hybrid==v007 short, exact scores/calls/eligibility. Therefore the C1kb failures are pre-existing differences between trained short scanners, not harmful long routing. Excluding C as a veto does NOT remove B seed10110kb acceptor recall failure. Original v009 used C as mandatory and retained v006; that original frozen outcome is not rewritten.

| Original claim | Independently verified |
|---|---|
| Mean assessment10kb F1 gain vs v006 | +0.04260164 = +4.2602 percentage points |
| Annotation-unmatched reduction vs v006 | 30.53097345%; pooled class/seed counts, not verified biological errors |
| Positive seed gains | +.0388084, +.0487540, +.0402425 |
| Short scanning coverage | Identical;1/2/10kb=68.10%/84.05%/96.81% of requested strand-positions |
| Complete warm native MPS10kb median | 4.005112s, identity-verified original measurement reused |
| Incumbent gates |9/9 selection +9/9 assessment across all seeds/crop lengths |

### Known unfavorable C comparisons (not discarded)

- Seed73 select 1000nt: donor unmatched limit, acceptor unmatched limit, pooled unmatched limit.
- Seed73 select 2000nt: donor unmatched limit.
- Seed73 select 10000nt: short acceptor AP safeguard.
- Seed73 assessment 1000nt: donor unmatched limit, pooled unmatched limit, region0 donor F1 safeguard.
- Seed73 assessment 2000nt: donor unmatched limit.
- Seed101 select 1000nt: donor recall safeguard, acceptor f1 safeguard, acceptor recall safeguard, region2 donor F1 safeguard, region2 acceptor F1 safeguard.
- Seed101 select 2000nt: acceptor recall safeguard.
- Seed101 select 10000nt: acceptor recall safeguard.
- Seed101 assessment 1000nt: donor recall safeguard, acceptor recall safeguard.
- Seed101 assessment 2000nt: acceptor recall safeguard.

## 2. Prospective calibration review, with tune-only choice

Exactly three new transparent procedures were frozen before new comparisons: equal-region macro-F1, lowest threshold within.005 macro-F1 of optimum (plateau005), and minimax regional F1. Thresholds remain per model/seed/class/branch. All use ONLY the same three full-reference tune panels. Recall70/80/90/95 thresholds remain unchanged. No seed-specific exception, probability rescaling or routing change.

All full-tune and leave-one-tune-region-out policies were saved/hashed before selection/assessment evaluation. Procedure choice used heldout tuning regions only. Eligibility required per-artifact/class recall/F1/unmatched safeguards and regional F1 safeguards; if within.002 mean heldout F1 of the best eligible procedure, prefer the simpler original procedure. Assessment never chose or revised a policy.

| Procedure | Mean heldout tune F1 | Stability eligibility | Chosen? |
|---|---:|---|---|
| baseline | 0.84850131 | PASS | True |
| region_macro_f1 | 0.84851846 | PASS | False |
| region_plateau005 | 0.84630620 | FAIL (16 checks; unmatched budgets) | False |
| region_minimax_f1 | 0.84810993 | FAIL (9 checks; unmatched/recall) | False |

**Selected calibration remains the original pooled max-F1.** Macro-region F1 improved LORO mean only+.00001715, well inside the frozen.002 simplicity tolerance. Plateau005 increased annotation-unmatched counts by>10% in16 of18 artifact/class pooled LORO checks. Minimax also failed stability checks. Three tune regions do not justify replacing max-F1 with a robustly demonstrated alternative.

### Original versus revised frozen predictive outcomes

All candidates were frozen before replay; these results are reporting, not a second selection step. “A/B passed” counts18 checks/category over both roles,3 seeds and3 crop lengths. Alternative-policy timings were NOT measured or claimed; no alternative was selected for promotion.

| Calibration | A passed | B passed | Assessment A mean F1 gain ±seed SD | Assessment B mean F1 gain ±seed SD | A unmatched reduction |
|---|---:|---:|---:|---:|---:|
| baseline | 18/18 | 17/18 | +0.04260 ±0.00538 | +0.05021 ±0.00650 | 30.53% |
| region_macro_f1 | 18/18 | 17/18 | +0.04260 ±0.00538 | +0.05021 ±0.00650 | 30.53% |
| region_plateau005 | 18/18 | 18/18 | +0.04200 ±0.00639 | +0.04796 ±0.00440 | 30.34% |
| region_minimax_f1 | 14/18 | 16/18 | +0.04203 ±0.00325 | +0.04916 ±0.00513 | 30.08% |

Plateau005 passes all36 A/B predictive checks on the exposed selection/assessment panels. This is interesting but does not override its predeclared tune-transfer failures or the frozen tune-only selection. Adopting it because this table passes would be precisely the outcome-based rescue this continuation prohibits. Original/recommended-calibration predictive results are unchanged.

### All primary individual seed comparisons

| Procedure | Seed | Role | A mean F1 delta | B mean F1 delta | A/B10kb status |
|---|---:|---|---:|---:|---|
| baseline | 42 | select | +0.03775 | +0.05552 | PASS/PASS |
| baseline | 42 | assessment | +0.03881 | +0.05758 | PASS/PASS |
| baseline | 73 | select | +0.04894 | +0.05201 | PASS/PASS |
| baseline | 73 | assessment | +0.04875 | +0.04776 | PASS/PASS |
| baseline | 101 | select | +0.05331 | +0.03969 | PASS / acceptor recall safeguard |
| baseline | 101 | assessment | +0.04024 | +0.04529 | PASS/PASS |
| region_macro_f1 | 42 | select | +0.03775 | +0.05552 | PASS/PASS |
| region_macro_f1 | 42 | assessment | +0.03881 | +0.05758 | PASS/PASS |
| region_macro_f1 | 73 | select | +0.04894 | +0.05201 | PASS/PASS |
| region_macro_f1 | 73 | assessment | +0.04875 | +0.04776 | PASS/PASS |
| region_macro_f1 | 101 | select | +0.05331 | +0.03969 | PASS / acceptor recall safeguard |
| region_macro_f1 | 101 | assessment | +0.04024 | +0.04529 | PASS/PASS |
| region_plateau005 | 42 | select | +0.04763 | +0.05783 | PASS/PASS |
| region_plateau005 | 42 | assessment | +0.03477 | +0.05271 | PASS/PASS |
| region_plateau005 | 73 | select | +0.04957 | +0.04717 | PASS/PASS |
| region_plateau005 | 73 | assessment | +0.04435 | +0.04401 | PASS/PASS |
| region_plateau005 | 101 | select | +0.06599 | +0.05095 | PASS/PASS |
| region_plateau005 | 101 | assessment | +0.04687 | +0.04715 | PASS/PASS |
| region_minimax_f1 | 42 | select | +0.04266 | +0.05634 | PASS/PASS |
| region_minimax_f1 | 42 | assessment | +0.03879 | +0.05414 | PASS/PASS |
| region_minimax_f1 | 73 | select | +0.04501 | +0.04963 | PASS/PASS |
| region_minimax_f1 | 73 | assessment | +0.04528 | +0.04389 | PASS/PASS |
| region_minimax_f1 | 101 | select | +0.05897 | +0.04786 | acceptor recall safeguard / acceptor recall safeguard |
| region_minimax_f1 | 101 | assessment | +0.04202 | +0.04944 | acceptor recall safeguard / PASS |

Every per-class/profile P/R/F1, TP/unmatched, eligible/all-site recall and exclusion count is in primary_comparisons.csv and results/continuation/metrics_s*.csv. Branch AP uses identical positions only; no incompatible score pooling. All regional/shorter-length/motif results, including unfavorable alternatives and C, remain in all_gates.csv, gates_s*.json and large per-seed evaluations.

### Mandatory supplementary failed safeguards

- baseline, seed101 select 10000nt B: acceptor recall safeguard.
- region_macro_f1, seed101 select 10000nt B: acceptor recall safeguard.
- region_plateau005: no A/B predictive gate failure (tune eligibility and timing remain separate).
- region_minimax_f1, seed101 select 2000nt A: acceptor recall safeguard.
- region_minimax_f1, seed101 select 2000nt B: acceptor recall safeguard.
- region_minimax_f1, seed101 select 10000nt A: acceptor recall safeguard.
- region_minimax_f1, seed101 select 10000nt B: acceptor recall safeguard.
- region_minimax_f1, seed101 assessment 2000nt A: acceptor recall safeguard.
- region_minimax_f1, seed101 assessment 10000nt A: acceptor recall safeguard.

## 3. Seed101: ranking gains, unstable operating point and regional transfer

Verified exact selection acceptor counts on568 short-eligible annotations: matched balanced control473TP/157 unmatched; matched balanced hybrid451/94; matched recall90 hybrid474/122. Balanced hybrid precision improves.75079→.82752 and F1.78965→.81042, but recall.83275→.79401 (−3.873 points) violates the two-point safeguard. This B failure remains mandatory. Actual hybrid recall is449/568=.79049 versus matched control, a C diagnostic loss4.225 points.

The same-direction full-reference v007 finding is reproduced independently from unchanged original predictions:

| Role | Model | Class | Full-reference AP | TP / annotations | Recall | Unmatched |
|---|---|---|---:|---|---:|---:|
| select | matched | acceptor | 0.86321 | 493/594 | 0.82997 | 160 |
| select | long | acceptor | 0.91701 | 476/594 | 0.80135 | 88 |
| assessment | matched | acceptor | 0.88845 | 530/628 | 0.84395 | 160 |
| assessment | long | acceptor | 0.92529 | 527/628 | 0.83917 | 87 |

On the SAME10kb long-eligible selection anchors, acceptor AP improves.857999→.911425. Regional AP improves in all three regions (.886773→.923141, .859472→.923622, .831951→.885469). At the matched short long-branch budget of141 unmatched, the long PR curve can recover451/514=.87743 versus short428/514=.83268; the diagnostic threshold is.955978, not the deployed.976035. This is outcome-derived descriptive evidence, NOT a calibrated policy. Long ranking is better, not intrinsically worse on these panels.

On the complete matched route, the22 lost balanced acceptors split by region:−17,+1,−6. Region0 recall.89080→.79310 (−9.77 points) despite F1.81365→.81657; region1 recall improves.005; region2 drops.03093. Global F1 alone conceals this recall/precision tradeoff. The cause is consistent with different tune max-F1 operating points plus heterogeneous regional transfer; it is not explained away as only a C methodology issue. It is explained diagnostically, not solved as stable calibration or proven as a causal architectural mechanism.

### Same-profile comparison, not “hybrid recall90 vs control balanced” promotion

| Profile | Matched short TP/unmatched | Matched hybrid TP/unmatched | Short recall | Hybrid recall |
|---|---|---|---:|---:|
| balanced | 473/157 | 451/94 | 0.83275 | 0.79401 |
| recall70 | 372/52 | 363/24 | 0.65493 | 0.63908 |
| recall80 | 440/110 | 413/50 | 0.77465 | 0.72711 |
| recall90 | 495/239 | 474/122 | 0.87148 | 0.83451 |
| recall95 | 535/479 | 528/255 | 0.94190 | 0.92958 |

Recall90 recovers one more acceptor than balanced control with35 fewer unmatched, but that is a CROSS-PROFILE diagnostic. At the SAME recall90 profile, short recall.87148 vs hybrid.83451 still differs by3.70 points, so simply adopting that name does not establish calibrated recall equivalence. Fixed nominal targets do not guarantee achieved recall after regional/crop transfer.

## 4. Calibration stability, sensitivity and uncertainty

Thresholds.csv records every seed/class/branch/profile pooled, single-region and leave-one-region-out fit. Tune_region_transfer.csv applies each single-region tune policy to every other tune region. All-profile class/branch/region/crop operating values and logit-threshold perturbations±.10/±.25 are retained in results/continuation/diagnostics_operating_sensitivity.csv. PR points at comparable achieved recall and unmatched budgets are in pr.csv, pooled_matched_pr.csv and matched_budget_diagnostics.csv; full primary10kb curves are compressed under pr_curves/. Diagnostic thresholds never enter selection.

| Branch model | Class | Pooled-tune thresholds across seeds | Seed logit SD | Single-region logit SD (9fits) |
|---|---|---|---:|---:|
| incumbent | donor | 0.940005–0.987632 | 0.8194 | 0.5786 |
| incumbent | acceptor | 0.978909–0.989930 | 0.4195 | 0.4309 |
| matched | donor | 0.947109–0.978927 | 0.4862 | 0.3915 |
| matched | acceptor | 0.942395–0.968983 | 0.3452 | 0.3133 |
| long | donor | 0.954551–0.978499 | 0.4275 | 0.5142 |
| long | acceptor | 0.972660–0.983289 | 0.2604 | 0.2484 |

Acceptor recall is a recurring failing operating metric, but threshold variability is NOT uniformly greater for acceptors: long donor single-region logit SD.5142 exceeds acceptor.2484; matched donor.3915 exceeds acceptor.3133. A−.25 threshold-logit shift changes long selection recall by mean+.02922 donor/+.03414 acceptor, but assessment by+.02136/+.01587. Thus acceptor-specific fragility is regional/operating-point dependent, not a universal raw-threshold instability law.

### Region-aware uncertainty for baseline mean paired10kb F1

| Role | Comparison | Mean gain | Descriptive region-block2.5–97.5% interval |
|---|---|---:|---|
| select | A | +0.04667 | +0.03990 to +0.05227 |
| select | B | +0.04907 | +0.04511 to +0.05185 |
| assessment | A | +0.04260 | +0.03758 to +0.04546 |
| assessment | B | +0.05021 | +0.04553 to +0.05283 |

These enumerate27 ordered resamples of the THREE200kb region blocks, shared across seeds. They do not treat millions of adjacent anchors or seed repeats as independent biological observations. With only three already-exposed blocks, the intervals are descriptive and cannot certify robust genome-wide calibration.

### Reliability and raw score interpretation

Reliability_seed101.svg and20-bin reliability/count tables provide annotation-relative diagrams; high-score tails≥.9/.99/.999 and positive/unmatched quantiles are in score_distributions.csv. Mean raw score is NOT calibrated biological splice probability. ECE is dominated by enormous negative-site counts; Brier/ECE can disagree with AP/F1 and cannot substitute for recall/unmatched safeguards. Annotation completeness remains uncertain. Compare only matching cohorts when interpreting calibration errors.

| Assessment10kb common-long cohort | Class | Positions across seeds | Annotated | Region-weighted ECE20 | Brier |
|---|---|---:|---:|---:|---:|
| matched | donor | 3,139,560 | 1671 | 0.004554 | 0.001045 |
| matched | acceptor | 3,139,560 | 1650 | 0.005192 | 0.001032 |
| long | donor | 3,139,560 | 1671 | 0.004069 | 0.000817 |
| long | acceptor | 3,139,560 | 1650 | 0.005265 | 0.000973 |

## 5. Verification, cost, limits and v010 handoff

1730 original v009/inherited files verified unchanged;36 supplementary policy files independently refitted from tune and reloaded exactly. All original recall-profile thresholds remain unchanged. Policy-selection timestamp precedes every new selection/assessment evaluation. Exact strand-aware mask union tests, array-key checks, cohort duplicate assertions and expected routed/branch count checks establish no duplicate or missing eligible predictions. Original direct-inference fixtures remain hash-bound and valid.

Complete-request native cost reused: warm10kb median4.005112s on Apple M3/16GiB, float32 MPS,batch128,one CPU thread; original warmup+3 synchronized repetitions,1/2/10kb and both cold model loads/memory remain in parent timing.json. Selected thresholds, scanner and call assembly are unchanged, so no expensive rerun was needed. Supplementary calibration/replay/diagnostic execution is not inference latency. Peak sampled supplementary job-group RSS1.924GiB, not accelerator-isolated peak. No native runtime claim for alternative calibrated calls.

**Supported incumbent:** `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_methodology_v006/trials/mined_s42/window`, model SHA256 `41fbaa119fa9cfc0ad89aa9b49bbf2c821d72bffe18e5d208fc00775b8f8eabc`, policy `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_methodology_v006/evaluations/mined_s42_window/policy.json`, SHA256 `5f9c0019b0d418e51cb076dd8eae4e09239d2c26561f31d0d152b9f1192a0992`.

**Primary research challenger:** unchanged exact-context actual hybrid, v006320 fallback + v0071280, original separate max-F1 policies; seed42 representative, all42/73/101 artifact/policy paths/hashes in recipe.json. Matched hybrid remains the B scientific control. Plateau005 is an unselected calibration diagnostic, not an approved replacement despite passing36 predictive checks.

**Recommended calibration:** retain original per-class/branch pooled tune max-F1 and existing recall profiles. Additional calibration research is warranted with additional prospectively separated DEVELOPMENT regions/cohorts, not another rescue loop on these same three exposed tune blocks. No untouched test should be used for calibration.

**Recommended comparison methodology:** A/B mandatory; C always reported as diagnostic, never an unrelated cross-cohort routing veto. All numerical safeguards remain. Architecture improvement, scanner improvement, calibration improvement and independent validation are different claims. This work supports scanner/matched predictive improvements and an operating-point explanation, NOT proven robust calibration improvement or independent validation.

**v010 needs user-reviewed amendments (no plan sheets edited):**

1. Use v009b continuation/recipe.json together with immutable v009 recipe; keep v006 supported and the exact baseline hybrid as primary research benchmark.
2. Make A actual hybrid vs v006 and B matched hybrid vs matched short mandatory; keep C cross-cohort short differences diagnostic, not an unrelated routing veto.
3. Freeze one tune-only procedure equivalently for candidate/control/branches before selection; retain original max-F1 unless prospective calibration evidence justifies replacement. Do not adopt plateau005 from these known outcomes.
4. Report seed101 acceptor recall/precision and region0 contributions explicitly; ranking/operating-point evidence is not independent validation.
5. Keep the planned fixed-input1280 RF259 vs RF1027 contrast, incumbent fallback, common crops and all numerical safeguards; add a frozen single-scale hybrid benchmark and calibration-transfer diagnostics.

Priority architecture question stays the existing fixed-input1280 RF259 versus RF1027 contrast, with identical rows/order/budget/head and the short fallback; distinguish longer input/global mean from wider anchor field, depth and parameter confounding. v010 may proceed as a separately authorized research study after review of these amendments, using v006 supported and the hybrid benchmark. It is NOT started here, and no hybrid promotion is implied.

Limits: all roles and motivating outcomes are exposed; only three regions/role, incomplete reference-release provenance, exact-context rather than homology independence, incomplete annotations, three seeds not independent biology, native MPS not WebGPU/browser. No new training, dependencies, architecture, default changes, locked-test access, deployment, commits/pushes or other version execution. All original C and adverse candidate results are retained.

Actual elapsed25.74min of the separately authorized120min cap; deadline2026-12-19T01:38:25+00:00; heavy cutoff01:13:25Z preserved; final25min reserve never consumed. Finished before deadline. Owned workers/guards remaining:0. No deadline reset/extension. One combined regression run failed because legacy v008 diagnostics imports a generic `study` module and pytest put this continuation ahead of it on sys.path. Original source/tests were not changed: running the legacy258 and supplementary5 tests in separate processes passed. The failed combined log/state and pre-isolation reporting-source freeze are preserved. All scientific/calibration/evaluation jobs completed; no interrupted fits. Final tests: **258 passed, 179 warnings, 2 subtests passed in 119.30s (0:01:59); supplementary: 5 passed in 1.85s**. Reproduction/output index: README.md.
