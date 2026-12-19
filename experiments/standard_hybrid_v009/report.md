# v009 — Standard hybrid scanning

**Decision: retain the exact v006 mined32 320nt scanner. Hybrid is research-only; no promotion/default change. v010 was not started.**

The complete frozen replay study reused all three 12-epoch seed pairs without training or locked-test access. The v008 continuation was stopped/incomplete, so it does not supersede the retained handoff. Shared v014-only test access overrides stale earlier recipe language. Prior seed42 hybrid X-panel replay and all current X outcomes are exposed development, not independent test.

## Frozen route and integrity

Transcript-oriented anchor j uses real exact ACGT [j−640:j+640] when eligible, otherwise [j−160:j+160], otherwise an explicit end/ambiguity exclusion. No padding, averaging, motif filtering or confidence cutoff. Only assigned windows execute, once per anchor. Every call keeps original 1-based strand-aware position, branch and own tune-frozen per-class/profile threshold (balanced/recall70/80/90/95).

Each 200kb X panel is tiled at offsets 0,L,2L,… for L=1/2/10kb; all contenders/seeds share offsets. Full-reference diagnostics are separate. Every saved position, strand, truth, motif and real320/1280 context was checked against hash-bound reference/annotation/panel masks, across all roles and nine artifact-policy pairs. Model, weights, policies, scores, parent recipes and code are frozen in manifest.json. No inherited data/policy/model changed.

Direct cropped MPS inference agrees exactly with replay on all scores/calls for 12 10kb fixtures (both short controls × select/assessment × three regions; maximum probability error 0.0). Boundary/ambiguity fixtures independently compare direct routed inference with existing standalone scanners, including319/320/321 and1279/1280/1281nt, reverse strands, long-only ambiguity, exact boundaries, no duplicates and exact1kb short-only behavior. 9 artifacts CPU/MPS reloaded; 10 real-model boundary fixtures retained alongside synthetic unit tests. Unscored never means negative.

## Balanced primary10kb results

Hybrid = v006 short + v007 long. Matched hybrid = v007 short + v007 long. v006/v007 are different training cohorts: comparisons involving v006 are scanner comparisons, not isolated architectural effects. AP is reported only within branches on identical positions; incompatible scores are never pooled for AP.

| Seed | Role | Scanner | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A |
|---:|---|---|---|---|---|
| 42 | select | incumbent | 0.8090/0.8219/0.8154 | 0.7976/0.8046/0.8011 | 0.1833/0.1933 |
| 42 | select | matched | 0.7706/0.8236/0.7962 | 0.8098/0.7570/0.7825 | 0.2317/0.1683 |
| 42 | select | hybrid | 0.9142/0.8272/0.8685 | 0.8301/0.8169/0.8234 | 0.0733/0.1583 |
| 42 | select | matched_hybrid | 0.9052/0.8254/0.8635 | 0.8360/0.8169/0.8264 | 0.0817/0.1517 |
| 42 | assessment | incumbent | 0.8315/0.8341/0.8328 | 0.8331/0.8344/0.8337 | 0.1750/0.1700 |
| 42 | assessment | matched | 0.8075/0.8374/0.8221 | 0.8310/0.7738/0.8014 | 0.2067/0.1600 |
| 42 | assessment | hybrid | 0.9036/0.8599/0.8812 | 0.8588/0.8672/0.8630 | 0.0950/0.1450 |
| 42 | assessment | matched_hybrid | 0.8961/0.8615/0.8785 | 0.8532/0.8672/0.8602 | 0.1033/0.1517 |
| 73 | select | incumbent | 0.7615/0.8501/0.8033 | 0.7381/0.8187/0.7763 | 0.2517/0.2750 |
| 73 | select | matched | 0.8202/0.7884/0.8040 | 0.7589/0.7923/0.7752 | 0.1633/0.2383 |
| 73 | select | hybrid | 0.8462/0.8536/0.8499 | 0.8226/0.8327/0.8276 | 0.1467/0.1700 |
| 73 | select | matched_hybrid | 0.8546/0.8501/0.8523 | 0.8360/0.8257/0.8308 | 0.1367/0.1533 |
| 73 | assessment | incumbent | 0.7773/0.8599/0.8165 | 0.8070/0.8361/0.8213 | 0.2550/0.2033 |
| 73 | assessment | matched | 0.8344/0.8116/0.8229 | 0.7944/0.8361/0.8147 | 0.1667/0.2200 |
| 73 | assessment | hybrid | 0.8594/0.8953/0.8770 | 0.8528/0.8639/0.8583 | 0.1517/0.1517 |
| 73 | assessment | matched_hybrid | 0.8681/0.8905/0.8792 | 0.8457/0.8623/0.8539 | 0.1400/0.1600 |
| 101 | select | incumbent | 0.8503/0.7513/0.7978 | 0.7538/0.7923/0.7725 | 0.1250/0.2450 |
| 101 | select | matched | 0.8152/0.7937/0.8043 | 0.7508/0.8327/0.7896 | 0.1700/0.2617 |
| 101 | select | hybrid | 0.8960/0.8360/0.8650 | 0.8346/0.7905/0.8119 | 0.0917/0.1483 |
| 101 | select | matched_hybrid | 0.8956/0.8325/0.8629 | 0.8275/0.7940/0.8104 | 0.0917/0.1567 |
| 101 | assessment | incumbent | 0.8546/0.7858/0.8188 | 0.8177/0.8311/0.8244 | 0.1383/0.1883 |
| 101 | assessment | matched | 0.8350/0.8148/0.8248 | 0.7706/0.8426/0.8050 | 0.1667/0.2550 |
| 101 | assessment | hybrid | 0.8985/0.8551/0.8762 | 0.8574/0.8377/0.8474 | 0.1000/0.1417 |
| 101 | assessment | matched_hybrid | 0.8948/0.8631/0.8787 | 0.8424/0.8410/0.8417 | 0.1050/0.1600 |

### Frozen gates and paired variability

Primary10kb requires mean F1 gain≥.01 on both selection/assessment per pair. Safeguards: no class F1/eligible recall loss>.02, branch class AP loss>.02, regional class F1 loss>.03, class/pooled unmatched increase>10%, or lost short coverage; safeguards also apply to1/2kb. Across-seed mean F1/long-branch AP deltas must be positive. Absolute native warm10kb median≤5s. No rule/threshold was changed after outcomes.

| Seed | Role | Comparison | Mean10kb F1 delta | Long-branch mean AP delta |10kb gate |
|---:|---|---|---:|---:|---|
| 42 | select | hybrid vs incumbent | +0.03775 | +0.06032 | PASS |
| 42 | select | matched_hybrid vs matched | +0.05552 | +0.06722 | PASS |
| 42 | select | hybrid vs matched | +0.05658 | +0.06722 | PASS |
| 42 | assessment | hybrid vs incumbent | +0.03881 | +0.03137 | PASS |
| 42 | assessment | matched_hybrid vs matched | +0.05758 | +0.04634 | PASS |
| 42 | assessment | hybrid vs matched | +0.06033 | +0.04634 | PASS |
| 73 | select | hybrid vs incumbent | +0.04894 | +0.06082 | PASS |
| 73 | select | matched_hybrid vs matched | +0.05201 | +0.04975 | PASS |
| 73 | select | hybrid vs matched | +0.04918 | +0.04975 | short acceptor AP safeguard |
| 73 | assessment | hybrid vs incumbent | +0.04875 | +0.04383 | PASS |
| 73 | assessment | matched_hybrid vs matched | +0.04776 | +0.03941 | PASS |
| 73 | assessment | hybrid vs matched | +0.04886 | +0.03941 | PASS |
| 101 | select | hybrid vs incumbent | +0.05331 | +0.06039 | PASS |
| 101 | select | matched_hybrid vs matched | +0.03969 | +0.05889 | acceptor recall safeguard |
| 101 | select | hybrid vs matched | +0.04148 | +0.05889 | acceptor recall safeguard |
| 101 | assessment | hybrid vs incumbent | +0.04024 | +0.03485 | PASS |
| 101 | assessment | matched_hybrid vs matched | +0.04529 | +0.03079 | PASS |
| 101 | assessment | hybrid vs matched | +0.04694 | +0.03079 | PASS |

All10kb hybrid-v006 incumbent comparisons pass, and all three assessment matched-hybrid comparisons pass. However the matched control is also mandatory. Seed101 selection acceptor recall falls473/568=.83275 →451/568=.79401 for matched hybrid (−.03873); actual hybrid recovers449/568=.79049 (−.04225 vs matched control). Improved precision/F1/AP cannot override this2-point safeguard.

Additional actual-hybrid vs matched-control failures: seed73 1kb select donor/acceptor/pooled unmatched,1kb assessment donor/pooled unmatched and region0 donor F1;2kb donor unmatched on both roles;10kb select short-fallback acceptor AP. Seed101 1kb class recall/acceptor F1/regional safeguards and2kb acceptor recall. At1kb the actual hybrid is EXACTLY its v006 short branch; these cross-cohort differences are not effects of long routing. Matched hybrid is likewise exactly v007 short at1kb. This distinction does not erase the required matched10kb seed101 failure.

Seed42 passed all gates, so both preallocated repeats were evaluated using saved scores. No extra candidate, fit, cutoff or retuning was attempted. Rejection stops development here.

| Role | Comparison | Mean paired F1 delta ± sample SD | Mean paired long-branch AP delta ± sample SD |
|---|---|---:|---:|
| select | hybrid vs incumbent | +0.04667 ± 0.00803 | +0.06051 ± 0.00027 |
| select | matched_hybrid vs matched | +0.04907 ± 0.00832 | +0.05862 ± 0.00874 |
| assessment | hybrid vs incumbent | +0.04260 ± 0.00538 | +0.03668 ± 0.00643 |
| assessment | matched_hybrid vs matched | +0.05021 ± 0.00650 | +0.03885 ± 0.00779 |

## Coverage, annotations, motifs and lengths

| Crop | Eligible strand-positions per600kb role | Long / short assigned | Short coverage | Long-only coverage |
|---:|---:|---:|---:|---:|
| 1000 | 817,200 | 0 / 817,200 | 68.10% | 0.00% |
| 2000 | 1,008,600 | 432,600 / 576,000 | 84.05% | 36.05% |
| 10000 | 1,161,720 | 1,046,520 / 115,200 | 96.81% | 87.21% |

Long-only counts describe native coverage, not a matched baseline. No hybrid loses any short-eligible position. Query ends are excluded, not negatives; real development crops contain no ambiguous context, while explicit ambiguity fixtures verify fallback behavior.

| Seed | Assessment crop | Scanner | Eligible annotations D/A | All annotations D/A | Recall-all D/A |
|---:|---:|---|---|---|---|
| 42 | 1000 | incumbent | 456/437 | 634/628 | 0.5962/0.5812 |
| 42 | 1000 | hybrid | 456/437 | 634/628 | 0.5962/0.5812 |
| 42 | 1000 | long_only | 0/0 | 634/628 | 0.0000/0.0000 |
| 42 | 2000 | incumbent | 551/530 | 634/628 | 0.7192/0.7022 |
| 42 | 2000 | hybrid | 551/530 | 634/628 | 0.7303/0.7054 |
| 42 | 2000 | long_only | 230/216 | 634/628 | 0.3123/0.2962 |
| 42 | 10000 | incumbent | 621/610 | 634/628 | 0.8170/0.8105 |
| 42 | 10000 | hybrid | 621/610 | 634/628 | 0.8423/0.8424 |
| 42 | 10000 | long_only | 557/550 | 634/628 | 0.7555/0.7723 |
| 73 | 1000 | incumbent | 456/437 | 634/628 | 0.6088/0.5780 |
| 73 | 1000 | hybrid | 456/437 | 634/628 | 0.6088/0.5780 |
| 73 | 1000 | long_only | 0/0 | 634/628 | 0.0000/0.0000 |
| 73 | 2000 | incumbent | 551/530 | 634/628 | 0.7382/0.7054 |
| 73 | 2000 | hybrid | 551/530 | 634/628 | 0.7445/0.7134 |
| 73 | 2000 | long_only | 230/216 | 634/628 | 0.3202/0.2994 |
| 73 | 10000 | incumbent | 621/610 | 634/628 | 0.8423/0.8121 |
| 73 | 10000 | hybrid | 621/610 | 634/628 | 0.8770/0.8392 |
| 73 | 10000 | long_only | 557/550 | 634/628 | 0.7902/0.7659 |
| 101 | 1000 | incumbent | 456/437 | 634/628 | 0.5647/0.5748 |
| 101 | 1000 | hybrid | 456/437 | 634/628 | 0.5647/0.5748 |
| 101 | 1000 | long_only | 0/0 | 634/628 | 0.0000/0.0000 |
| 101 | 2000 | incumbent | 551/530 | 634/628 | 0.6782/0.7006 |
| 101 | 2000 | hybrid | 551/530 | 634/628 | 0.7050/0.6943 |
| 101 | 2000 | long_only | 230/216 | 634/628 | 0.3076/0.2882 |
| 101 | 10000 | incumbent | 621/610 | 634/628 | 0.7697/0.8073 |
| 101 | 10000 | hybrid | 621/610 | 634/628 | 0.8375/0.8137 |
| 101 | 10000 | long_only | 557/550 | 634/628 | 0.7618/0.7436 |

Per-class/profile branch AP, P/R/F1, achieved recall, annotation counts/exclusions, canonical/noncanonical strata, branch-specific thresholds, regions and unmatched/genomic kb: seed*_metrics.csv and results/standard_hybrid_v009/seed*.json. Unsupported strata are null, not zero. Length counts/recall by intron<100/100–999/≥1000 and adjacent exon<100/100–299/≥300: seed*_lengths.csv; shortest compatible supported-transcript length, one vote/site. Negative-site length is undefined, so no misleading length-stratified precision is assigned. Full-reference diagnostics in seed*.json retain donor/acceptor AP and all frozen profile metrics, separate from cropped decisions. Annotation-unmatched calls are annotation discrepancies, not verified biological errors.

## Actual complete-request costs

Apple M3,16GiB unified memory, float32 native MPS, batch128, one CPU thread. Complete validation/routing, encoding only assigned windows, both strands, scoring, motifs, coverage/exclusion records and all five profile call lists. One warmup plus three synchronized repetitions; median statistic. Combined request measured directly, NOT a sum of standalone timings. Representative seed42 only.

| Scanner | Crop | Warm median s | Raw repetitions s | First warmup s | Executed short/long windows |
|---|---:|---:|---|---:|---|
| hybrid | 1000 | 0.0726 | 0.0730, 0.0726, 0.0706 | 0.1994 | 1362/0 |
| hybrid | 2000 | 0.4243 | 0.4207, 0.4243, 0.4276 | 0.4615 | 1920/1442 |
| hybrid | 10000 | 4.0051 | 4.0051, 3.9981, 4.0096 | 3.9829 | 1920/17442 |
| incumbent | 1000 | 0.0752 | 0.0751, 0.0752, 0.0754 | 0.0818 | 1362/0 |
| incumbent | 2000 | 0.1799 | 0.1799, 0.1819, 0.1782 | 0.1799 | 3362/0 |
| incumbent | 10000 | 1.0172 | 1.0177, 1.0159, 1.0172 | 1.0132 | 19362/0 |

Hybrid cold artifact loads: short 0.0241s, long 0.0217s; filesystem cache not flushed. Imports/process startup excluded. Loading does not claim a cold10kb inference time; per-length first warmups are shown. Allocator after both loads: 394,240 current / 8,880,128 driver bytes. Per-request allocator readings, raw timings and load costs in timing.json. Peak sampled owned-job group RSS 1.890GiB, not isolated accelerator peak memory. Thermal/power conditions uncontrolled; native MPS is not WebGPU.

## Exact v010 handoff and remaining context question

Retain model `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_methodology_v006/trials/mined_s42/window` / SHA256 `41fbaa119fa9cfc0ad89aa9b49bbf2c821d72bffe18e5d208fc00775b8f8eabc` and policy `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_methodology_v006/evaluations/mined_s42_window/policy.json` / SHA256 `5f9c0019b0d418e51cb076dd8eae4e09239d2c26561f31d0d152b9f1192a0992`. Representative seed42 fixed prospectively. Exact per-seed artifacts/policies/thresholds, route, source hashes and costs are in recipe.json/manifest.json; no weights copied. No default changed or automatic promotion. v010 is only a handoff target, not executed.

The failed routed gate must not erase v007 long-context evidence: across its three12-epoch assessment pairs, standalone matched mean AP gain+.04267 and mean F1 gain+.05645; its seed101 selection acceptor recall safeguard also failed. Current long-branch AP and routed F1 gains remain positive across seeds and10kb meets native latency with short coverage preserved. Remaining question: can a prospectively justified context policy preserve matched-control acceptor recall and shorter-crop safeguards across seeds without assessment-driven threshold/cutoff tuning? No such rescue was attempted.

## Limits, failures, clock and cleanup

All X roles and prior seed42 replay are exposed; repeated seeds are not biological independence. Reference provider/release provenance and annotation completeness remain incomplete; exact-context checks are not homology separation. No locked-test access, training, new dependencies, browser/ONNX/export work, architecture sweep, deployment, commit/push or v010 execution. No isolated architecture claim across v006/v007 cohorts.

Two pre-freeze test attempts failed: a shared-module import-name collision (fixed with explicit path loading) and a PyTorch CPU segmentation fault with default multithreading (fixed by enforcing the already-planned one CPU thread). Original job logs/statuses retained. The first supplemental verification hit an empty319nt dataframe object-dtype limitation in its comparison helper; explicit float arrays fixed the helper, and the failed attempt/initial supplemental freeze were preserved. The first report generation also exposed a missing local BASE alias; corrected only in this reporting helper, with its failure and prior source freeze preserved. No scanner, policy, score, gate or quality result changed. No fit or quality evaluation was interrupted. All subsequent jobs completed within individual and absolute bounds. Supplemental outcome-independent metric/real-boundary verification sources are separately hash-frozen; inference, thresholds, gate rules and original freeze unchanged.

Invocation start 2026-12-18T23:03:30+00:00; absolute deadline 2026-12-19T02:03:30+00:00; heavy cutoff epoch 1797644310.0 (25min reserve). Actual elapsed 23.6min; finished before deadline True. 1643 prior scientific/source files verified unchanged. Owned worker/guard processes remaining:0. No clock extension/reset. Tests and cleanup summaries: final_checks.json, results.json and results/standard_hybrid_v009/jobs/.

Final regression suite: **258 passed, 179 warnings, 2 subtests passed in 120.84s**. Tests cover existing production code and v005–v009 experiment contracts; the Python3.14 TorchScript compatibility warning remains a known environment limitation, not a verified browser/export guarantee.

Reproduction and output index: README.md. Large ignored local weights/data and original reference files are required; clone alone is insufficient.
