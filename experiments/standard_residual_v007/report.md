# v007 — Standard residual backbone

**Decision: retain inherited v006 mined32 control for v008; no architecture promotion.**

No production defaults, prior weights, datasets or thresholds changed. Only v007 executed; no v008 or locked test outcomes opened. All results below are development evidence.

## Matched design and inherited findings

Inherit completed v006 capped model-mined background, CE, Adam .001, batch128, float32 MPS, shuffle42, sampled-window macro-F1 checkpoint selection (earliest tie), and tuning-only per-class calibration. Original historical residual and v006 mined control remain intact. A fresh control matches the changed cohort exactly; historical scores are not treated as its matched comparison.

Matched training rows 272,275; sampled validation 69,898. Removed 11 training and 88 validation rows for real1280-context eligibility or expanded panel separation. Central320 sequences verified exactly against matching FASTA, both strands; no synthetic extracted flanks. Train I–IV; sampled validation X; three200kb X regions each for tune/selection/assessment, inherited coordinates in results.json. Zero exact central320 train/validation/panel conflicts; longer identical contexts imply identical center. No homology-level independence claim.

All variants use identical rows, seeds, order and epoch budgets within each comparison. Full-reference continuous position/strand/truth/motif arrays are asserted identical before metrics. Unscored positions are not negatives. All roles are exposed development; prior chromosome-V findings remain development, and V was not scored here. Annotation-unmatched calls are not verified biological errors.

## Architecture and native MPS preflight

| Variant | Input | Anchor RF | Params | Head first layer | 10kb warm median s | 1kb coverage |
|---|---:|---:|---:|---|---:|---:|
| control | 320 | 259 | 42531 | [64, 64] | 1.010 | 68.10% |
| width48 | 320 | 259 | 91315 | [64, 96] | 1.615 | 68.10% |
| width64 | 320 | 259 | 158531 | [64, 128] | 1.907 | 68.10% |
| input640 | 640 | 259 | 42531 | [64, 64] | 1.707 | 36.10% |
| context640 | 640 | 515 | 48739 | [64, 64] | 1.969 | 36.10% |
| context1280 | 1280 | 1027 | 54947 | [64, 64] | 3.892 | 0.00% |

RF derived from actual convolutions:7+4sum(dilations). Anchor+mean logits depend on the entire input; RF259/515/1027 describes the anchor feature only, not global-mean support. Input-only640 retains RF259. Minimum scorable query length equals input length;1280 cannot score a1kb query. Same-padding inside convolutions is retained, not confused with extracting artificial reference flanks.

All preflight variants meet absolute5s. The prospectively documented relaxation of v006 relative10% latency non-regression is architecture-specific; all predictive gates remain inherited. Full cropped warm requests include validation, encoding, both strands, scores, motifs, coverage and all five profile call lists. One warmup and three synchronized repetitions; raw timings, forward passes and MPS allocator readings retained in results.json. Preflight uses .5 thresholds for call assembly; trained timings use each model’s frozen policy. Hardware Apple M3,16GiB, one CPU thread, float32, batch128; thermal/power conditions uncontrolled. Process/import startup not separately timed; artifact load and first warmup recorded. MPS is not browser WebGPU.

## Continuous selection evidence

| Trial | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |
|---|---:|---:|---|---|---|---:|
| control_s42_e12 | 0.8733 | 0.8677 | 0.7760/0.8241/0.7994 | 0.8156/0.7593/0.7864 | 0.237/0.170 | 1.063 |
| width48_s42_e12 | 0.8719 | 0.8789 | 0.7599/0.8375/0.7968 | 0.8264/0.7694/0.7969 | 0.263/0.160 | 1.663 |
| width64_s42_e12 | 0.8692 | 0.8572 | 0.8246/0.7873/0.8055 | 0.7743/0.7912/0.7827 | 0.167/0.228 | 1.939 |
| input640_s42_e12 | 0.9111 | 0.8936 | 0.8688/0.8208/0.8441 | 0.8297/0.7710/0.7993 | 0.123/0.157 | 1.742 |
| context640_s42_e12 | 0.9232 | 0.9077 | 0.8863/0.8224/0.8532 | 0.8145/0.8502/0.8320 | 0.105/0.192 | 1.962 |
| context1280_s42_e12 | 0.9426 | 0.9259 | 0.9228/0.8409/0.8799 | 0.8365/0.8266/0.8315 | 0.070/0.160 | 3.918 |

### Frozen screening gates

- width48_s42_e12: AP gain +0.00492, F1 gain +0.00396; FAIL: minimum useful gain, donor unmatched limit.
- width64_s42_e12: AP gain -0.00731, F1 gain +0.00121; FAIL: minimum useful gain, donor recall safeguard, acceptor unmatched limit, region2 donor F1 safeguard.
- input640_s42_e12: AP gain +0.03186, F1 gain +0.02883; PASS.
- context640_s42_e12: AP gain +0.04493, F1 gain +0.04969; FAIL: acceptor unmatched limit.
- context1280_s42_e12: AP gain +0.06377, F1 gain +0.06284; PASS.

Minimum useful mean AP OR F1 gain .01; per-class AP/F1/recall losses <=.02; each-class/pooled unmatched increase<=10%; regional class F1 losses<=.03. Pooled gains never override safeguards. No best-seed selection.

## Frozen assessment and confirmation

Screen-selected candidate: context1280_s42_e12. Assessment access and model/policy hashes frozen in selection.json before outcomes. Assessment did not authorize variants or threshold changes.

| Trial | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |
|---|---:|---:|---|---|---|---:|
| control_s42_e12 | 0.9012 | 0.8766 | 0.8036/0.8391/0.8210 | 0.8256/0.7691/0.7964 | 0.217/0.170 | 1.063 |
| context1280_s42_e12 | 0.9464 | 0.9319 | 0.9079/0.8549/0.8806 | 0.8556/0.8678/0.8617 | 0.092/0.153 | 3.918 |

context1280_s42_e12: PASS; AP gain +0.05023, F1 gain +0.06244; no safeguard failures.

No completed independent paired-seed confirmation; single-seed screens are not reliable architecture promotion evidence.

## Budgets, thresholds, coverage and reproducibility

- control_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 623.8s fit/export; selected epoch9; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/control_s42_e12/artifact`.
- width48_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 1103.3s fit/export; selected epoch8; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/width48_s42_e12/artifact`.
- width64_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 1306.6s fit/export; selected epoch10; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/width64_s42_e12/artifact`.
- input640_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 1156.5s fit/export; selected epoch8; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/input640_s42_e12/artifact`.
- context640_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 1321.8s fit/export; selected epoch8; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/context640_s42_e12/artifact`.
- context1280_s42_e12: 12 complete epochs, 25,536 updates, 3,267,300 presentations, 2850.1s fit/export; selected epoch7; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_residual_v007/trials/context1280_s42_e12/artifact`.

Thresholds are calibrated independently per class on tune only: maxF1/highest-threshold tie, plus highest feasible .70/.80/.90/.95 recall targets. All thresholds, achieved recall, P/R/F1, AP, annotation-unmatched/genomic kb, eligible positions, reference-site counts and canonical/noncanonical strata are in results.csv and results.json, including regional local files. Unsupported strata are null, not zero; target recall is not guaranteed assessment recall. No motif gating, probability calibration or assessment retuning.

Full-reference quality uses full-context eligibility; cropped timing has separate query-end losses, never substituted as full-reference quality. Native per-role/reference coverage and all raw repetitions are saved.16GiB unified-memory allocator readings and sampled group RSS are not isolated accelerator peak memory.

Reproduce from repository root with existing Python dependencies and retained local inputs:

```sh
python experiments/standard_residual_v007/supervise.py --seconds 300 prepare python -u experiments/standard_residual_v007/run.py prepare
python experiments/standard_residual_v007/supervise.py --seconds 300 preflight python -u experiments/standard_residual_v007/run.py preflight
python -u experiments/standard_residual_v007/execute.py
python experiments/standard_residual_v007/finalize.py verify
python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py
python experiments/standard_residual_v007/finalize.py summarize
```

These commands require a fresh run directory and a newly recorded invocation clock; never overwrite this run or reset this invocation deadline. Actual per-job argv/timeouts/statuses and full source/input/checkpoint hashes are in manifest.json. Local ignored results contain required data/weights; a clone alone is insufficient.

## Skips, limits and v008 handoff

- larger_budget_confirmation: matched24-epoch pair cannot finish with evaluation reserve; retain control.
- optional_heads_dilations_96: prioritized mandatory principal factors and matched confirmation; no factorial or unsupported combined recommendation.
- Optional ONNX: unavailable: onnx package absent; no installation solely for optional export.
- No CPU/50kb/browser measurement, intermediate aggregation, local/multiscale pooling,2560 context, cross-species validation or untouched test. No new dependencies.

Reference provider/release provenance remains incomplete as in v006; FASTA/GFF identities and original coordinate semantics are inherited and hash-bound. Development regions are preselected, not a random genome-wide sample. Exact-context guards do not establish homology independence or annotation completeness. Interrupted/failed jobs, if any, are listed in manifest.json and do not count as fits.

Exact supported v008 configuration: `/Users/zzanescott/Desktop/GitHub/cnn-splice/experiments/standard_residual_v007/recipe.json`. retain inherited v006 mined32 control for v008; no architecture promotion. When retained:32 channels,320nt input/radius160, six dilations1/2/4/8/16/32, anchor+mean, mined-background CE, Adam.001/batch128/12epochs/window-F1; representative seed42 fixed, paired v006 seeds42/73/101. Preserve inherited recommended model and policy identities; no automatic promotion. Larger context trades away query-end coverage and increases latency even when the full-reference eligibility is unchanged.

## Checks, clock and cleanup

6 complete artifacts reload/hash/budget verified; 742 inherited files verified unchanged. No live owned workers or caffeinate guards at summary. Elapsed 184.6min; hard deadline 2026-12-18T08:51:44+00:00; heavy cutoff 2026-12-18T08:26:44+00:00; finished before deadline: True. Peak sampled job-group RSS 2.683GiB; local artifacts 0.620GiB. No pause/extension.

Host-storage resource correction before1280nt fits: training one-hot bytes are chunk-encoded as uint8 and cast losslessly per batch to float32 MPS; the already-loaded control used equivalent float32 host storage. No example, order, precision, optimizer or outcome-based rule changed. Original/revised source hashes and reason are saved in storage_source_revision.json. Exact-input parity is asserted in final verification.

Final test outcome: ; -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html; 224 passed, 176 warnings, 2 subtests passed in 117.54s (0:01:57)
