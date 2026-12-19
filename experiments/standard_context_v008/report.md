# v008 — Standard attention and context

**Decision: Retain inherited v006 mined32 no-attention residual for v009; no architecture promotion.**

Only v008 executed. No defaults, inherited data/weights/policies or locked test outcomes changed/opened. All outcomes below are exposed development evidence, not independent test.

## Inheritance and matched design

v007 retained the v006 mined32 control because larger-context evidence lacked paired confirmation. We used that exact320nt/32-channel/dilations1,2,4,8,16,32/anchor+mean backbone, not its unpromoted1280nt screen. New candidates: historical-compatible anchor-only signed-offset radius64/four-head attention; efficient radius64 local mean with32->32 residual projection. Same head/global mean; no motif gating.

Verified/reused v007 seed42 control fit, calibration, scores and timing (same272,275 train/69,898 sampled-validation rows and12-epoch recipe). New fits use matched rows/budgets/shuffle42, CE, Adam.001, batch128, float32 MPS, checkpoint sampled-window macro-F1/earliest tie. Native real1280nt rows are center-cropped320 identically. Train I–IV; sampled validation X; each continuous role uses three nonoverlapping200kb X regions. Exact320-context exclusions, full-reference eligibility and reference identities inherited/hash-verified; every position/strand/truth/motif array matched. No homology-independence claim.

Historical v005 canonical-only results lost .0600 donor/.0388 acceptor recall. Reused v006 diagnostics calibrate that old residual/attention pair on the same tune panel: attention AP .8238/.7542 vs .7738/.7080; balanced achieved recall .7350/.7675 vs .7429/.6990. At recall90 profiles achieved .8975/.8838 vs .8896/.8917, precision .4863/.4367 vs .4519/.3335. Thus the old recall deficit depends on calibration/panel and is not proof of intrinsic inferiority; AP is threshold-invariant. These old, differently trained fits are diagnostic, never substitutes for matched mined-cohort retraining.

## Native preflight

| Model | Parameters | Warm10kb median s | 1kb scored fraction |
|---|---:|---:|---:|
| control | 42531 | 1.030 | 0.6810 |
| attention | 50883 | 1.161 | 0.6810 |
| pool | 43587 | 1.028 | 0.6810 |

Complete scans include validation/encoding, both strands, scores, motifs, coverage and all five profile call lists; one warmup then three synchronized repetitions, raw samples retained. Apple M3/16GiB, float32 native MPS, batch128, one CPU thread; no concurrent heavy jobs. Load/first warmup separate; process/import startup not measured. MPS is not browser WebGPU.

Signed offsets -64..+64 include anchor160 and boundaries96:225 in transcript orientation. Exact state/output equality with historical attention and no-attention controls, gradients, CPU scripting,319/320/321nt boundaries, ambiguity masks and supervisor timeout checked before fits; trained CPU TorchScript/MPS reload parity verified afterward. Anchor convolutional RF259; global-mean head depends on entire320nt input.

## Continuous results

### select (balanced tune-frozen policy)

| Trial | AP D/A | P D/A | R D/A | F1 D/A | Unmatched/kb D/A | Warm10kb s |
|---|---|---|---|---|---|---:|
| control_s42_e12 | 0.8733/0.8677 | 0.7760/0.8156 | 0.8241/0.7593 | 0.7994/0.7864 | 0.2367/0.1700 | 1.063 |
| attention_s42_e12 | 0.8548/0.8592 | 0.8080/0.8048 | 0.8107/0.7912 | 0.8094/0.7980 | 0.1917/0.1900 | 1.177 |
| pool_s42_e12 | 0.8811/0.8574 | 0.7868/0.7834 | 0.8409/0.7795 | 0.8130/0.7814 | 0.2267/0.2133 | 1.060 |
### assessment (balanced tune-frozen policy)

| Trial | AP D/A | P D/A | R D/A | F1 D/A | Unmatched/kb D/A | Warm10kb s |
|---|---|---|---|---|---|---:|
| control_s42_e12 | 0.9012/0.8766 | 0.8036/0.8256 | 0.8391/0.7691 | 0.8210/0.7964 | 0.2167/0.1700 | 1.063 |
| attention_s42_e12 | 0.8974/0.8817 | 0.7927/0.8052 | 0.8265/0.7834 | 0.8093/0.7942 | 0.2283/0.1983 | 1.177 |
| pool_s42_e12 | 0.9092/0.8822 | 0.7860/0.8075 | 0.8517/0.8217 | 0.8176/0.8145 | 0.2450/0.2050 | 1.060 |

### Frozen gates

Minimum useful mean AP OR F1 gain .01; each-class AP/F1/recall loss<=.02; each-class/pooled unmatched increase<=10%; each-region/class F1 loss<=.03; identical coverage and absolute warm10kb MPS median<=5s. No pooled gain overrides safeguards. Calibration only on tune: maximumF1/highest-threshold tie plus highest feasible recall70/80/90/95. No assessment retuning.

- attention_s42_e12: FAIL, meanAP delta -0.01354, meanF1 delta +0.01079; acceptor unmatched limit.
- pool_s42_e12: FAIL, meanAP delta -0.00124, meanF1 delta +0.00432; minimum useful gain, acceptor unmatched limit.
- Frozen assessment attention_s42_e12: FAIL, meanAP delta +0.00062, meanF1 delta -0.00695; minimum useful gain, acceptor unmatched limit, pooled unmatched limit, region1 donor F1 safeguard.
- Frozen assessment pool_s42_e12: FAIL, meanAP delta +0.00677, meanF1 delta +0.00736; minimum useful gain, donor unmatched limit, acceptor unmatched limit, pooled unmatched limit.

### Paired confirmation

No qualifying candidate; no independent paired repeats. Seed42 screens are not reproducible promotion evidence.

## Motifs, achieved recall, lengths and regions

All site/stratum/profile thresholds, AP/P/R/F1/achieved recall, unmatched/genomic kb, eligible positions and reference counts: results.csv/results.json and local per-region metric files. Fixed-recall PR points at70/80/90/95% in recall_diagnostics.csv compare ranking at comparable achieved recall for each region and canonical/all-site strata. These use outcomes descriptively and are NOT deployment calibration thresholds or selection rules. Compare achieved recall rather than nominal profile names.

- control_s42_e12 donor: assessment eligible 1,200,000, truth 634, canonical truth 629, noncanonical truth 5; canonical AP 0.9019636614973519, canonical P/R 0.802731411229135/0.8410174880763116; canonical/noncanonical unmatched 130/0; noncanonical TP/recall 3/0.6.
- control_s42_e12 acceptor: assessment eligible 1,200,000, truth 628, canonical truth 626, noncanonical truth 2; canonical AP 0.8801057076967882, canonical P/R 0.8256410256410256/0.7715654952076677; canonical/noncanonical unmatched 102/0; noncanonical TP/recall 0/0.0.
- attention_s42_e12 donor: assessment eligible 1,200,000, truth 634, canonical truth 629, noncanonical truth 5; canonical AP 0.8979417690450521, canonical P/R 0.7947932618683001/0.8251192368839427; canonical/noncanonical unmatched 134/3; noncanonical TP/recall 5/1.0.
- attention_s42_e12 acceptor: assessment eligible 1,200,000, truth 628, canonical truth 626, noncanonical truth 2; canonical AP 0.8854093871095882, canonical P/R 0.8078817733990148/0.7859424920127795; canonical/noncanonical unmatched 117/2; noncanonical TP/recall 0/0.0.
- pool_s42_e12 donor: assessment eligible 1,200,000, truth 634, canonical truth 629, noncanonical truth 5; canonical AP 0.9092281278024499, canonical P/R 0.7847730600292826/0.8521462639109698; canonical/noncanonical unmatched 147/0; noncanonical TP/recall 4/0.8.
- pool_s42_e12 acceptor: assessment eligible 1,200,000, truth 628, canonical truth 626, noncanonical truth 2; canonical AP 0.8854140093864099, canonical P/R 0.8075117370892019/0.8242811501597445; canonical/noncanonical unmatched 123/0; noncanonical TP/recall 0/0.0.

### Matched achieved-recall ranking diagnostics (assessment, all eligible positions)

| Trial | Class | Target | Achieved recall | Precision |
|---|---|---:|---:|---:|
| control_s42_e12 | donor | 0.80 | 0.8013 | 0.8453 |
| control_s42_e12 | donor | 0.90 | 0.9006 | 0.6980 |
| control_s42_e12 | acceptor | 0.80 | 0.8010 | 0.8152 |
| control_s42_e12 | acceptor | 0.90 | 0.9013 | 0.6770 |
| attention_s42_e12 | donor | 0.80 | 0.8013 | 0.8287 |
| attention_s42_e12 | donor | 0.90 | 0.9006 | 0.6686 |
| attention_s42_e12 | acceptor | 0.80 | 0.8010 | 0.7959 |
| attention_s42_e12 | acceptor | 0.90 | 0.9013 | 0.6852 |
| pool_s42_e12 | donor | 0.80 | 0.8013 | 0.8669 |
| pool_s42_e12 | donor | 0.90 | 0.9006 | 0.7015 |
| pool_s42_e12 | acceptor | 0.80 | 0.8010 | 0.8355 |
| pool_s42_e12 | acceptor | 0.90 | 0.9013 | 0.7005 |

### Length-stratum recall (assessment, balanced policy)

| Trial | Class | Length | Bin nt | Truth count | Recall |
|---|---|---|---|---:|---:|
| control_s42_e12 | donor | exon | 100-299 | 392 | 0.8469 |
| control_s42_e12 | donor | exon | <100 | 175 | 0.7943 |
| control_s42_e12 | donor | exon | >=300 | 67 | 0.9104 |
| control_s42_e12 | donor | intron | 100-999 | 191 | 0.7277 |
| control_s42_e12 | donor | intron | <100 | 405 | 0.9012 |
| control_s42_e12 | donor | intron | >=1000 | 38 | 0.7368 |
| control_s42_e12 | acceptor | exon | 100-299 | 385 | 0.7558 |
| control_s42_e12 | acceptor | exon | <100 | 141 | 0.7518 |
| control_s42_e12 | acceptor | exon | >=300 | 102 | 0.8431 |
| control_s42_e12 | acceptor | intron | 100-999 | 189 | 0.6032 |
| control_s42_e12 | acceptor | intron | <100 | 405 | 0.8642 |
| control_s42_e12 | acceptor | intron | >=1000 | 34 | 0.5588 |
| attention_s42_e12 | donor | exon | 100-299 | 392 | 0.8367 |
| attention_s42_e12 | donor | exon | <100 | 175 | 0.7886 |
| attention_s42_e12 | donor | exon | >=300 | 67 | 0.8657 |
| attention_s42_e12 | donor | intron | 100-999 | 191 | 0.7120 |
| attention_s42_e12 | donor | intron | <100 | 405 | 0.8889 |
| attention_s42_e12 | donor | intron | >=1000 | 38 | 0.7368 |
| attention_s42_e12 | acceptor | exon | 100-299 | 385 | 0.7870 |
| attention_s42_e12 | acceptor | exon | <100 | 141 | 0.7092 |
| attention_s42_e12 | acceptor | exon | >=300 | 102 | 0.8725 |
| attention_s42_e12 | acceptor | intron | 100-999 | 189 | 0.5873 |
| attention_s42_e12 | acceptor | intron | <100 | 405 | 0.8914 |
| attention_s42_e12 | acceptor | intron | >=1000 | 34 | 0.5882 |
| pool_s42_e12 | donor | exon | 100-299 | 392 | 0.8648 |
| pool_s42_e12 | donor | exon | <100 | 175 | 0.8057 |
| pool_s42_e12 | donor | exon | >=300 | 67 | 0.8955 |
| pool_s42_e12 | donor | intron | 100-999 | 191 | 0.7592 |
| pool_s42_e12 | donor | intron | <100 | 405 | 0.9086 |
| pool_s42_e12 | donor | intron | >=1000 | 38 | 0.7105 |
| pool_s42_e12 | acceptor | exon | 100-299 | 385 | 0.8234 |
| pool_s42_e12 | acceptor | exon | <100 | 141 | 0.7163 |
| pool_s42_e12 | acceptor | exon | >=300 | 102 | 0.9608 |
| pool_s42_e12 | acceptor | intron | 100-999 | 189 | 0.7460 |
| pool_s42_e12 | acceptor | intron | <100 | 405 | 0.8667 |
| pool_s42_e12 | acceptor | intron | >=1000 | 34 | 0.7059 |

### Regions (assessment, balanced policy)

| Trial | Region | Class | Truth count | AP | P | R | Unmatched |
|---|---:|---|---:|---:|---:|---:|---:|
| control_s42_e12 | 0 | donor | 228 | 0.9188 | 0.8156 | 0.8728 | 45 |
| control_s42_e12 | 0 | acceptor | 226 | 0.9216 | 0.8571 | 0.8230 | 31 |
| control_s42_e12 | 1 | donor | 179 | 0.8888 | 0.7600 | 0.8492 | 48 |
| control_s42_e12 | 1 | acceptor | 178 | 0.8347 | 0.8086 | 0.7360 | 31 |
| control_s42_e12 | 2 | donor | 227 | 0.8959 | 0.8303 | 0.7974 | 37 |
| control_s42_e12 | 2 | acceptor | 224 | 0.8581 | 0.8058 | 0.7411 | 40 |
| attention_s42_e12 | 0 | donor | 228 | 0.9261 | 0.8205 | 0.8421 | 42 |
| attention_s42_e12 | 0 | acceptor | 226 | 0.9236 | 0.8356 | 0.8319 | 37 |
| attention_s42_e12 | 1 | donor | 179 | 0.8634 | 0.7448 | 0.7989 | 49 |
| attention_s42_e12 | 1 | acceptor | 178 | 0.8237 | 0.7706 | 0.7360 | 39 |
| attention_s42_e12 | 2 | donor | 227 | 0.8917 | 0.8043 | 0.8326 | 46 |
| attention_s42_e12 | 2 | acceptor | 224 | 0.8778 | 0.8009 | 0.7723 | 43 |
| pool_s42_e12 | 0 | donor | 228 | 0.9330 | 0.7953 | 0.8860 | 52 |
| pool_s42_e12 | 0 | acceptor | 226 | 0.9253 | 0.8193 | 0.8628 | 43 |
| pool_s42_e12 | 1 | donor | 179 | 0.8856 | 0.7343 | 0.8492 | 55 |
| pool_s42_e12 | 1 | acceptor | 178 | 0.8424 | 0.7877 | 0.7921 | 38 |
| pool_s42_e12 | 2 | donor | 227 | 0.9031 | 0.8230 | 0.8194 | 40 |
| pool_s42_e12 | 2 | acceptor | 224 | 0.8655 | 0.8108 | 0.8036 | 42 |

### High-confidence annotation-unmatched calls

- control_s42_e12 donor: score>=.99 annotation-unmatched 31 (canonical 31, noncanonical 0); among top20 balanced unmatched, 2 are within10nt of same-class panel truth. No biological error classification.
- control_s42_e12 acceptor: score>=.99 annotation-unmatched 33 (canonical 33, noncanonical 0); among top20 balanced unmatched, 2 are within10nt of same-class panel truth. No biological error classification.
- attention_s42_e12 donor: score>=.99 annotation-unmatched 83 (canonical 80, noncanonical 3); among top20 balanced unmatched, 1 are within10nt of same-class panel truth. No biological error classification.
- attention_s42_e12 acceptor: score>=.99 annotation-unmatched 80 (canonical 79, noncanonical 1); among top20 balanced unmatched, 0 are within10nt of same-class panel truth. No biological error classification.
- pool_s42_e12 donor: score>=.99 annotation-unmatched 9 (canonical 9, noncanonical 0); among top20 balanced unmatched, 0 are within10nt of same-class panel truth. No biological error classification.
- pool_s42_e12 acceptor: score>=.99 annotation-unmatched 36 (canonical 36, noncanonical 0); among top20 balanced unmatched, 0 are within10nt of same-class panel truth. No biological error classification.

All supported noncanonical strata are shown; absent truth gives unavailable AP/recall, not zero. Assessment has only5 noncanonical donors/2 acceptors, too few for robust subgroup conclusions. Pooling canonical AP gains remain visible without noncanonical suppression, but do not override failed unmatched-call safeguards. Canonical-only AP/P/R above distinguish ranking gains from suppressing noncanonical unmatched calls. length_diagnostics.csv contains per-class, per-profile intron/exon recall with counts (shortest compatible supported-transcript annotated length, one vote/site); negative-site length is undefined so no misleading length-stratified precision. Intron bins<100/100–999/>=1000nt; adjacent exon<100/100–299/>=300nt. All truth sites must map to explicit strand-aware exon gaps in the inherited supported transcript feature types. Per-region metrics and fixed-recall diagnostics expose region heterogeneity.

unmatched_examples.csv retains top20 balanced annotation-unmatched calls/class/model/role, coordinates, strand, scores, canonical motif flag and distance to nearest same-class truth within these panels. These are high-confidence annotation discrepancies, not verified biological errors; no claim of annotation completeness or manual biological validation.

## Budgets and coverage

- control_s42_e12:12 complete epochs/25,536 updates/3,267,300 presentations; selected epoch9; fit/export 623.8s; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_context_v008/trials/control_s42_e12/artifact` (verified v007 reuse).
- attention_s42_e12:12 complete epochs/25,536 updates/3,267,300 presentations; selected epoch7; fit/export 719.1s; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_context_v008/trials/attention_s42_e12/artifact`.
- pool_s42_e12:12 complete epochs/25,536 updates/3,267,300 presentations; selected epoch6; fit/export 648.1s; artifact `/Users/zzanescott/Desktop/GitHub/cnn-splice/results/standard_context_v008/trials/pool_s42_e12/artifact`.

Full-reference quality is1,200,000 identical eligible strand-positions per role/class, with native coverage and reference-site counts retained. Cropped10kb query scores19,362/20,000 positions (96.81%);638 query-end positions are unscored, not negative. Cropped1kb scores1,362/2,000 (68.10%). No artificial reference flanks or coverage substitution.

## Skips, limitations and exact v009 handoff

- confirmation: neither seed42 candidate passes frozen safeguards; retain control and finish early.
- radii_heads: no additional sweep: matched confirmation prioritized; no justified extra variant.
- No global Transformer/radius/head sweep, dependency installation, ONNX/browser/CPU timing, cross-species validation or test access. TorchScript export/reload supports plausible native export, not verified browser/ONNX compatibility.
- Reference provider/release provenance remains incomplete; FASTA/GFF identities and coordinate semantics are hash-bound. Development regions were preselected, not random genome-wide; all roles already exposed. Exact-context guards are not homology control. Annotation-unmatched is not biologically false.

Use `experiments/standard_context_v008/recipe.json`: Retain inherited v006 mined32 no-attention residual for v009; no architecture promotion. Representative seed42 fixed prospectively, not selected by best seed. Retention preserves the original v006 model `results/standard_methodology_v006/trials/mined_s42/window` and policy `results/standard_methodology_v006/evaluations/mined_s42_window/policy.json` exactly. No automatic promotion. v009 must establish/audit an untouched test before opening outcomes; historical V is development. Do not execute v009 automatically.

## Reproduction, checks and clock

Run from repository root using existing local dependencies and retained artifacts. A fresh invocation needs its own root/clock; never overwrite this run, rerun preparation into these links, or reset this clock. Local ignored data/weights are required; a clone alone is insufficient.

```sh
python experiments/standard_context_v008/supervise.py --seconds 300 prepare python -u experiments/standard_context_v008/study.py prepare
python experiments/standard_context_v008/supervise.py --seconds 240 preflight python -u experiments/standard_context_v008/study.py preflight
python -u experiments/standard_context_v008/execute.py
python experiments/standard_context_v008/supervise.py --final --seconds 300 verify python experiments/standard_context_v008/finalize.py verify
python experiments/standard_context_v008/supervise.py --final --seconds 300 diagnostics python experiments/standard_context_v008/diagnostics.py
python experiments/standard_context_v008/supervise.py --final --seconds 300 tests python -m pytest -q tests experiments/model_comparison_v005/test_model_comparison_v005.py experiments/standard_methodology_v006/test_standard_methodology_v006.py experiments/standard_residual_v007/test_standard_residual_v007.py experiments/standard_context_v008/test_standard_context_v008.py
python experiments/standard_context_v008/finalize.py summarize
```

Manifest indexes exact source/input/checkpoint/policy/timing hashes, job argv/timeouts/actual budgets/status and failure logs. Initial focused tests found unsupported TorchScript string-constant pruning: corrected to boolean constants before any fit. Initial driver import collided with inherited supervise module: reordered imports before any fit. Both failed attempts retained; neither is a scientific fit. Descriptive diagnostics/tests were added before the first new fit completed; supplemental freeze records that source addition, with no training/calibration/selection changes. The first length diagnostic exposed an mRNA-only assumption inconsistent with inherited broader transcript truth; corrected to the exact manifest feature types and added a strand-aware noncoding-transcript regression fixture. This reporting-only correction and original failed diagnostic are retained/hash-recorded; no truth, model, score, policy or selection changed.

Verified 3 complete/reloaded artifacts and 1056 protected files unchanged. No owned workers/caffeinate guards remain. Peak sampled group RSS 2.011GiB (not isolated accelerator peak); thermal/power uncontrolled. Elapsed 44.0min; deadline 2026-12-19T01:33:32.323578+00:00; heavy cutoff 2026-12-19T01:08:32.323578+00:00; finished before deadline True. User subsequently waived the five-hour documentation cutoff; the original conservative clock/job bounds were retained because no extension was needed. No pause/extension used.

Final tests: 231 passed, 179 warnings, 2 subtests passed in 118.95s (0:01:58)
