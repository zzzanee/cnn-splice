# v007 — Authorized confirmation continuation

**Decision: Retain inherited v00632-channel320nt control for v008; no architecture promotion.**

The user explicitly authorized a separate additional five-hour budget. The completed original v007 report/decision, datasets, artifacts, thresholds and clock remain unchanged. Only v007 continued; no defaults changed, v008 executed or locked test outcomes opened.

## Prospective design and budget

Candidate frozen from the original selection:32 channels,1280nt, dilations1/2/4/8/16/32/64/128, anchor RF1027, anchor+mean. Matched control:32 channels,320nt, six dilations1/2/4/8/16/32, RF259. Global mean logits use the full input, not only anchor RF. Same272275 training and69898 sampled-validation rows, real FASTA flanks, exact1-based strand-aware anchors and inherited panel eligibility. Train I–IV, checkpoint validation X, separate tune/select/assessment X panels. All are exposed development; no untouched biological assessment is claimed.

Before new outcomes, the new plan replaced24epoch confirmation with18epochs (50% above screening) at seed42, reserving time for both matched12epoch repeats73/101.18epoch results are not pooled with12epoch replicates. Original seed42/12epoch results are reused under verified identities, not retrained or best-seed selected. This budget adjustment was computational, not outcome-based.

Inherited CE, Adam.001, batch128, float32 MPS, shuffle42, one CPU thread; earliest maximum sampled-window validation macro-F1 checkpoint. All epochs retained.18epoch selection alone controls repeat allocation; assessment outcomes cannot change that frozen allocation rule, and both repeats run once allocated. No architecture, threshold or checkpoint tuning from assessment. Tune-only per-class maxF1 with highest-threshold tie and recall70/80/90/95 highest feasible thresholds, frozen before each pair assessment.

## Full-reference assessment

| Epochs | Seed | Model | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |
|---:|---:|---|---:|---:|---|---|---|---:|
| 12 | 42 | control | 0.9012 | 0.8766 | 0.8036/0.8391/0.8210 | 0.8256/0.7691/0.7964 | 0.217/0.170 | 1.063 |
| 12 | 42 | context1280 | 0.9464 | 0.9319 | 0.9079/0.8549/0.8806 | 0.8556/0.8678/0.8617 | 0.092/0.153 | 3.918 |
| 18 | 42 | control | 0.9012 | 0.8766 | 0.8036/0.8391/0.8210 | 0.8256/0.7691/0.7964 | 0.217/0.170 | 1.066 |
| 18 | 42 | context1280 | 0.9464 | 0.9319 | 0.9079/0.8549/0.8806 | 0.8556/0.8678/0.8617 | 0.092/0.153 | 3.866 |
| 12 | 73 | control | 0.8979 | 0.8938 | 0.8317/0.8107/0.8211 | 0.7903/0.8344/0.8118 | 0.173/0.232 | 1.068 |
| 12 | 73 | context1280 | 0.9452 | 0.9320 | 0.8665/0.9006/0.8832 | 0.8531/0.8694/0.8612 | 0.147/0.157 | 3.989 |
| 12 | 101 | control | 0.9060 | 0.8884 | 0.8339/0.8155/0.8246 | 0.7681/0.8439/0.8042 | 0.172/0.267 | 1.016 |
| 12 | 101 | context1280 | 0.9393 | 0.9253 | 0.9013/0.8644/0.8824 | 0.8583/0.8392/0.8486 | 0.100/0.145 | 3.947 |

## Paired gates and variability

- 12epochs/seed42 selection: AP gain+0.06377, F1 gain+0.06284; PASS.
- 12epochs/seed42 assessment: AP gain+0.05023, F1 gain+0.06244; PASS.
- 18epochs/seed42 selection: AP gain+0.06377, F1 gain+0.06284; PASS.
- 18epochs/seed42 assessment: AP gain+0.05023, F1 gain+0.06244; PASS.
- 12epochs/seed73 selection: AP gain+0.05027, F1 gain+0.06036; PASS.
- 12epochs/seed73 assessment: AP gain+0.04273, F1 gain+0.05578; PASS.
- 12epochs/seed101 selection: AP gain+0.05967, F1 gain+0.04610; FAIL: acceptor recall safeguard.
- 12epochs/seed101 assessment: AP gain+0.03505, F1 gain+0.05113; PASS.

12epoch paired assessment variability: {"mean_ap_gain": {"paired_gains": [0.050226340494592514, 0.04272680112880922, 0.03505324848431812], "mean": 0.042668796702573286, "sample_sd": 0.007586712309898166}, "mean_f1_gain": {"paired_gains": [0.062442342610047386, 0.05577799074847423, 0.05113431978559435], "mean": 0.05645155104803865, "sample_sd": 0.00568402213731172}}

Minimum useful mean AP OR F1 gain.01; neither class AP/F1/recall loss>.02; each-class/pooled annotation-unmatched increase<=10%; no regional class F1 loss>.03. All three12epoch seed pairs and the18epoch pair must pass selection AND assessment, repeat mean AP/F1 gains positive, and every measured candidate warm10kb median<=5s. Pooled gains cannot override any safeguard.

The blocking result is seed101 selection acceptor recall: control0.82997 → candidate0.80135, a2.862percentage-point loss exceeding the frozen2point allowance. Precision and AP improved, and all assessment gates passed, but that cannot erase a selection safeguard failure. No assessment-driven threshold retuning was attempted.

The18epoch trajectories selected the same earlier checkpoints as12epochs (control epoch9, candidate epoch7), with identical predictive metrics. This confirms checkpoint stability under the larger training budget, not an additional independent predictive result.

## Budgets, timing and coverage

- control_s42_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 623.8s fit/export; selected epoch9; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/control_s42_e12/artifact`.
- context1280_s42_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 2850.1s fit/export; selected epoch7; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/context1280_s42_e12/artifact`.
- control_s42_e18: 18 complete epochs, 38304 updates, 4900950 presentations, 965.5s fit/export; selected epoch9; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/control_s42_e18/artifact`.
- context1280_s42_e18: 18 complete epochs, 38304 updates, 4900950 presentations, 4273.0s fit/export; selected epoch7; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/context1280_s42_e18/artifact`.
- control_s73_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 642.7s fit/export; selected epoch8; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/control_s73_e12/artifact`.
- context1280_s73_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 2869.5s fit/export; selected epoch7; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/context1280_s73_e12/artifact`.
- control_s101_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 630.5s fit/export; selected epoch11; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/control_s101_e12/artifact`.
- context1280_s101_e12: 12 complete epochs, 25536 updates, 3267300 presentations, 2832.1s fit/export; selected epoch8; `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007_confirmation/trials/context1280_s101_e12/artifact`.

Native Apple M3,16GiB unified memory; float32 MPS, batch128, one CPU thread.1/10kb complete cropped both-strand scans include validation, encoding, scoring, motifs/coverage and all five profile call lists. One warmup,3 synchronized repetitions, median statistic. Raw timings, load time, first warmup, query coverage/end losses saved in results.json; process/import startup not separately timed. MPS is not WebGPU.1280nt cannot score a1kb query;10kb cropped coverage is87.21% (2558 strand-end positions unscored), versus96.81% for320nt (638 end positions). Full-reference assessment uses matching complete contexts; unscored is not negative.

Per-class thresholds, achieved recall, AP/P/R/F1, annotation-unmatched/genomic kb, eligible positions, reference-site counts, supported motif strata, all roles and local regional metrics are retained in results.csv/results.json and evaluation files. Unsupported strata are null, not zero. Annotation-unmatched is not verified biological error. Native/reference coverage is separate from cropped timing. No motif gating, probability calibration or assessment retuning.

## Handoff and limitations

Exact next-stage config: `experiments/standard_residual_v007/confirmation/recipe.json`. Retain inherited v00632-channel320nt control for v008; no architecture promotion.
When supported, the recommendation is the replicated12epoch recipe and fixed seed42 artifact/policy, not a best-seed or18epoch artifact.18epoch robustness is confirmed only on seed42. Random-seed repeats are not independent biological evidence; X regions were already exposed in development, and prior seed42 assessment was known before this continuation. Reference-release provenance remains incomplete, exact-context guards are not homology separation, and annotation completeness remains unverified. No untouched test, cross-species evaluation, browser/CPU/50kb timing, new variants, ONNX installation or deployment.

## Reproduction

Actual argv/timeouts/statuses/hashes are in manifest.json. With a fresh separately authorized run clock/root and retained local data:
```sh
python experiments/standard_residual_v007/confirmation/continue.py execute
```
Do not rerun into these completed paths or reset either recorded deadline. Large ignored local data/weights are required; a clone alone is insufficient.

## Clock, tests and cleanup

Start2026-12-18T15:21:33.037070+00:00; deadline2026-12-18T20:21:33.037070+00:00; heavy stop2026-12-18T19:56:33.037070+00:00. Elapsed266.6min; before deadline:True. 1070 prior files verified unchanged; 6 new complete fits reload/hash/update budgets verified. No live owned workers or caffeinate guards. Peak sampled group RSS2.801GiB (not isolated accelerator peak memory). Original clock unchanged; this new budget was explicitly user-authorized, not an automatic extension.

Final tests: **227 passed**,176 warnings,2 subtests passed in117.72s. Post-test immutable-file/source and process checks are recorded in `final_checks.json`.

The user subsequently permitted removing the time limit. No extra time or work was needed: the already allocated confirmation finished within the existing conservative supervised bounds. No additional variants or threshold searches were launched.

Initial setup attempt failed before any heavy work because shared imports shadowed the supervisor module. The driver was corrected to load the existing v007 supervisor explicitly by path, focused tests passed, and sources were refrozen before fitting. The initial setup/error/log are preserved as `import_failure_*` under the continuation results; this was not a training fit.
