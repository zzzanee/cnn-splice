# v006 — Standard methodology

**Use capped model-mined background for the next development stage**, with
cross-entropy loss and window-F1 checkpoint selection. It improved results across
all three paired seeds without slowing scans. Keep application defaults unchanged
until independent validation is available.

## Study design

No architecture, default, production code, old dataset, old threshold or old artifact changed. Only v006 ran. Matching WBcel235 FASTA/GFF hashes and complete supported truth verified. Provider/release provenance remains incomplete. All evidence is development evidence, not independent test. Historical models used sampled X for checkpoint choice; the new fits withhold all continuous panels plus context from sampled validation. New matched cohorts are 272,286 train / 69,986 sampled validation rows. The historical model comparison is diagnostic, not matched to these new fits.

## Assessment results

| Model/procedure | Donor AP | Acceptor AP | Donor P/R/F1 | Acceptor P/R/F1 | Unmatched/kb D/A | MPS10kb s |
|---|---:|---:|---|---|---|---:|
| ce_s42_window | 0.8419 | 0.8081 | 0.7466/0.7808/0.7633 | 0.6653/0.7755/0.7162 | 0.280/0.408 | 1.044 |
| ce_s42_continuous | 0.8448 | 0.8224 | 0.7749/0.7603/0.7675 | 0.7532/0.7389/0.7460 | 0.233/0.253 | 1.048 |
| focal_s42_window | 0.7234 | 0.6306 | 0.6145/0.6940/0.6519 | 0.5482/0.6162/0.5802 | 0.460/0.532 | 1.038 |
| focal_s42_continuous | 0.7827 | 0.8207 | 0.7134/0.6909/0.7019 | 0.7373/0.7420/0.7397 | 0.293/0.277 | 1.049 |
| mined_s42_window | 0.9184 | 0.8900 | 0.8320/0.8360/0.8340 | 0.8273/0.8312/0.8292 | 0.178/0.182 | 1.046 |
| mined_s42_continuous | 0.9184 | 0.8900 | 0.8320/0.8360/0.8340 | 0.8273/0.8312/0.8292 | 0.178/0.182 | 1.045 |
| historical_residual | 0.7738 | 0.7080 | 0.6643/0.7429/0.7014 | 0.6005/0.6990/0.6461 | 0.397/0.487 | 1.051 |
| historical_attention | 0.8238 | 0.7542 | 0.7247/0.7350/0.7298 | 0.6227/0.7675/0.6876 | 0.295/0.487 | 1.182 |
| ce_s73_window | 0.8125 | 0.7673 | 0.7274/0.7492/0.7382 | 0.6486/0.7611/0.7004 | 0.297/0.432 | 1.037 |
| mined_s73_window | 0.8969 | 0.8854 | 0.7712/0.8612/0.8137 | 0.8021/0.8328/0.8172 | 0.270/0.215 | 1.050 |
| ce_s101_window | 0.8370 | 0.7233 | 0.7354/0.7934/0.7633 | 0.6415/0.7038/0.6712 | 0.302/0.412 | 1.039 |
| mined_s101_window | 0.8975 | 0.8911 | 0.8510/0.7839/0.8161 | 0.8131/0.8312/0.8220 | 0.145/0.200 | 1.040 |

AP and annotation-relative P/R/F1 use exhaustive full-reference-context scores; thresholds come from tune only. Every model is evaluated on identical positions. Full per-region, profile, motif and reference coverage evidence is in `results.csv` and local evaluation files. Unsupported noncanonical strata remain null.

## Calibration transfer

Three nonoverlapping 200kb regions per role: tune 799 donors/793 acceptors; selection 597/594; assessment 634/628. Each role has 1,200,000 eligible strand-positions/class; full native coverage, zero ambiguity/end loss and zero cross-role exact-context exclusions. Gene density spans 22.5–43 overlapping genes/100kb; introns range 40–20,089nt across panels. Panel coordinate/data-role manifest is `panel_manifest.json`.

| Model | Frozen target | Threshold D/A | Achieved assessment recall D/A | Precision D/A | Unmatched/kb D/A |
|---|---|---|---|---|---|
| ce_s42_window | balanced | 0.9973/0.9982 | 0.7808/0.7755 | 0.7466/0.6653 | 0.2800/0.4083 |
| ce_s42_window | recall70 | 0.9991/0.9991 | 0.7066/0.7166 | 0.8517/0.7601 | 0.1300/0.2367 |
| ce_s42_window | recall80 | 0.9976/0.9979 | 0.7792/0.7930 | 0.7496/0.6426 | 0.2750/0.4617 |
| ce_s42_window | recall90 | 0.9852/0.9914 | 0.8927/0.8997 | 0.4982/0.4466 | 0.9500/1.1667 |
| ce_s42_window | recall95 | 0.9225/0.9699 | 0.9479/0.9427 | 0.2701/0.2824 | 2.7067/2.5067 |
| ce_s42_continuous | balanced | 0.9998/0.9994 | 0.7603/0.7389 | 0.7749/0.7532 | 0.2333/0.2533 |
| ce_s42_continuous | recall70 | 0.9999/0.9996 | 0.6719/0.6815 | 0.8730/0.7911 | 0.1033/0.1883 |
| ce_s42_continuous | recall80 | 0.9998/0.9990 | 0.7539/0.7930 | 0.7823/0.7207 | 0.2217/0.3217 |
| ce_s42_continuous | recall90 | 0.9982/0.9938 | 0.8912/0.8997 | 0.5667/0.4804 | 0.7200/1.0183 |
| ce_s42_continuous | recall95 | 0.9881/0.9758 | 0.9527/0.9427 | 0.3491/0.3109 | 1.8767/2.1867 |
| focal_s42_window | balanced | 0.9021/0.8918 | 0.6940/0.6162 | 0.6145/0.5482 | 0.4600/0.5317 |
| focal_s42_window | recall70 | 0.9091/0.8646 | 0.6751/0.7245 | 0.6360/0.4745 | 0.4083/0.8400 |
| focal_s42_window | recall80 | 0.8686/0.8310 | 0.7934/0.7946 | 0.5229/0.3752 | 0.7650/1.3850 |
| focal_s42_window | recall90 | 0.7894/0.7697 | 0.8943/0.8885 | 0.3616/0.2594 | 1.6683/2.6550 |
| focal_s42_window | recall95 | 0.6926/0.6916 | 0.9385/0.9252 | 0.2422/0.1716 | 3.1033/4.6733 |
| focal_s42_continuous | balanced | 0.9706/0.8754 | 0.6909/0.7420 | 0.7134/0.7373 | 0.2933/0.2767 |
| focal_s42_continuous | recall70 | 0.9723/0.8959 | 0.6845/0.6672 | 0.7368/0.8104 | 0.2583/0.1633 |
| focal_s42_continuous | recall80 | 0.9566/0.8724 | 0.7666/0.7500 | 0.6136/0.7302 | 0.5100/0.2900 |
| focal_s42_continuous | recall90 | 0.9130/0.8053 | 0.8943/0.8981 | 0.4038/0.4508 | 1.3950/1.1450 |
| focal_s42_continuous | recall95 | 0.8491/0.7528 | 0.9511/0.9379 | 0.2634/0.3215 | 2.8100/2.0717 |
| mined_s42_window | balanced | 0.9764/0.9899 | 0.8360/0.8312 | 0.8320/0.8273 | 0.1783/0.1817 |
| mined_s42_window | recall70 | 0.9937/0.9959 | 0.6593/0.7070 | 0.9457/0.8827 | 0.0400/0.0983 |
| mined_s42_window | recall80 | 0.9861/0.9923 | 0.7839/0.7914 | 0.8971/0.8496 | 0.0950/0.1467 |
| mined_s42_window | recall90 | 0.9592/0.9763 | 0.8943/0.8965 | 0.7601/0.7340 | 0.2983/0.3400 |
| mined_s42_window | recall95 | 0.8731/0.9445 | 0.9558/0.9363 | 0.5722/0.5994 | 0.7550/0.6550 |
| mined_s42_continuous | balanced | 0.9764/0.9899 | 0.8360/0.8312 | 0.8320/0.8273 | 0.1783/0.1817 |
| mined_s42_continuous | recall70 | 0.9937/0.9959 | 0.6593/0.7070 | 0.9457/0.8827 | 0.0400/0.0983 |
| mined_s42_continuous | recall80 | 0.9861/0.9923 | 0.7839/0.7914 | 0.8971/0.8496 | 0.0950/0.1467 |
| mined_s42_continuous | recall90 | 0.9592/0.9763 | 0.8943/0.8965 | 0.7601/0.7340 | 0.2983/0.3400 |
| mined_s42_continuous | recall95 | 0.8731/0.9445 | 0.9558/0.9363 | 0.5722/0.5994 | 0.7550/0.6550 |
| historical_residual | balanced | 0.9921/0.9967 | 0.7429/0.6990 | 0.6643/0.6005 | 0.3967/0.4867 |
| historical_residual | recall70 | 0.9951/0.9959 | 0.6782/0.7293 | 0.7227/0.5627 | 0.2750/0.5933 |
| historical_residual | recall80 | 0.9905/0.9897 | 0.7713/0.8201 | 0.6326/0.4623 | 0.4733/0.9983 |
| historical_residual | recall90 | 0.9694/0.9704 | 0.8896/0.8917 | 0.4519/0.3335 | 1.1400/1.8650 |
| historical_residual | recall95 | 0.9000/0.9038 | 0.9448/0.9459 | 0.2790/0.2214 | 2.5800/3.4817 |
| historical_attention | balanced | 0.9914/0.9925 | 0.7350/0.7675 | 0.7247/0.6227 | 0.2950/0.4867 |
| historical_attention | recall70 | 0.9950/0.9950 | 0.6877/0.7357 | 0.7758/0.6686 | 0.2100/0.3817 |
| historical_attention | recall80 | 0.9873/0.9880 | 0.7902/0.8169 | 0.6761/0.5650 | 0.4000/0.6583 |
| historical_attention | recall90 | 0.9536/0.9699 | 0.8975/0.8838 | 0.4863/0.4367 | 1.0017/1.1933 |
| historical_attention | recall95 | 0.8535/0.9204 | 0.9527/0.9283 | 0.3031/0.3086 | 2.3150/2.1767 |
| ce_s73_window | balanced | 0.9933/0.9947 | 0.7492/0.7611 | 0.7274/0.6486 | 0.2967/0.4317 |
| ce_s73_window | recall70 | 0.9959/0.9969 | 0.6830/0.7118 | 0.8004/0.7062 | 0.1800/0.3100 |
| ce_s73_window | recall80 | 0.9907/0.9924 | 0.7744/0.7978 | 0.6848/0.6043 | 0.3767/0.5467 |
| ce_s73_window | recall90 | 0.9640/0.9697 | 0.8991/0.9045 | 0.4730/0.4420 | 1.0583/1.1950 |
| ce_s73_window | recall95 | 0.8520/0.9091 | 0.9543/0.9506 | 0.2659/0.3032 | 2.7833/2.2867 |
| mined_s73_window | balanced | 0.9400/0.9789 | 0.8612/0.8328 | 0.7712/0.8021 | 0.2700/0.2150 |
| mined_s73_window | recall70 | 0.9812/0.9929 | 0.6987/0.6831 | 0.9172/0.8827 | 0.0667/0.0950 |
| mined_s73_window | recall80 | 0.9661/0.9854 | 0.7950/0.7882 | 0.8557/0.8319 | 0.1417/0.1667 |
| mined_s73_window | recall90 | 0.9209/0.9603 | 0.8864/0.8869 | 0.7051/0.7078 | 0.3917/0.3833 |
| mined_s73_window | recall95 | 0.8550/0.8961 | 0.9322/0.9459 | 0.5800/0.5546 | 0.7133/0.7950 |
| ce_s101_window | balanced | 0.9843/0.9973 | 0.7934/0.7038 | 0.7354/0.6415 | 0.3017/0.4117 |
| ce_s101_window | recall70 | 0.9921/0.9968 | 0.6940/0.7229 | 0.8494/0.6228 | 0.1300/0.4583 |
| ce_s101_window | recall80 | 0.9849/0.9916 | 0.7808/0.8296 | 0.7388/0.5048 | 0.2917/0.8517 |
| ce_s101_window | recall90 | 0.9566/0.9709 | 0.8849/0.8965 | 0.5100/0.3497 | 0.8983/1.7450 |
| ce_s101_window | recall95 | 0.8997/0.9181 | 0.9464/0.9411 | 0.3523/0.2452 | 1.8383/3.0317 |
| mined_s101_window | balanced | 0.9876/0.9799 | 0.7839/0.8312 | 0.8510/0.8131 | 0.1450/0.2000 |
| mined_s101_window | recall70 | 0.9945/0.9915 | 0.6609/0.6927 | 0.9311/0.8859 | 0.0517/0.0933 |
| mined_s101_window | recall80 | 0.9880/0.9845 | 0.7839/0.7930 | 0.8540/0.8398 | 0.1417/0.1583 |
| mined_s101_window | recall90 | 0.9644/0.9655 | 0.8817/0.8965 | 0.7094/0.7437 | 0.3817/0.3233 |
| mined_s101_window | recall95 | 0.9168/0.9251 | 0.9369/0.9411 | 0.5557/0.5743 | 0.7917/0.7300 |

Targets are calibration targets, not guaranteed transferred recall. These frozen profiles must be compared with their achieved recall; a precision gain at lower achieved recall is not a matched-recall ranking gain. Changing thresholds does not change AP. No assessment threshold retuning or motif gating occurred.

## Checkpoint choice and training ablations

- ce_s101: 12/12 epochs, 25536 updates, 3,267,432 presentations, 861.0s; window epoch6, continuous epoch12. Screen mean AP 0.7576 → 0.7755. All epoch weights retained.
- ce_s42: 12/12 epochs, 25536 updates, 3,267,432 presentations, 858.2s; window epoch12, continuous epoch11. Screen mean AP 0.7892 → 0.8065. All epoch weights retained.
- ce_s73: 12/12 epochs, 25536 updates, 3,267,432 presentations, 865.9s; window epoch8, continuous epoch8. Screen mean AP 0.7832 → 0.7832. All epoch weights retained.
- focal_s42: 12/12 epochs, 25536 updates, 3,267,432 presentations, 857.2s; window epoch7, continuous epoch9. Screen mean AP 0.6700 → 0.7520. All epoch weights retained.
- mined_s101: 12/12 epochs, 25536 updates, 3,267,432 presentations, 861.8s; window epoch12, continuous epoch12. Screen mean AP 0.8407 → 0.8407. All epoch weights retained.
- mined_s42: 12/12 epochs, 25536 updates, 3,267,432 presentations, 865.5s; window epoch7, continuous epoch7. Screen mean AP 0.8579 → 0.8579. All epoch weights retained.
- mined_s73: 12/12 epochs, 25536 updates, 3,267,432 presentations, 887.8s; window epoch6, continuous epoch12. Screen mean AP 0.8190 → 0.8434. All epoch weights retained.

Mining replaced 12,000 of 136,853 training none rows, background category only. Existing hard-GT/AG categories and all row/label/category counts preserved; replacement background motif counts exactly match removed background motif counts. Maximum100 replacements/10kb and1000/100kb region, <=600/strand/region. Ranking uses the verified historical residual on I–IV only. Complete supported donor AND acceptor anchors, full-context ambiguity, existing sequences, validation sequences and panel-context identities are excluded. Composition/near-site distances and annotation uncertainty: `results/standard_methodology_v006/mining/manifest.json`. This is a capped background-only mining screen, not an exhaustive hard-negative search or a repeat of failed near-boundary quotas.

Frozen selection gates:

```json
{
  "ce_s42_continuous": {
    "pass_gate": false,
    "failures": [
      "acceptor recall safeguard"
    ],
    "mean_ap_gain": 0.00966968259121831,
    "mean_f1_gain": 0.010797708347499713
  },
  "focal_s42_window": {
    "pass_gate": false,
    "failures": [
      "minimum useful gain",
      "donor ap safeguard",
      "donor f1 safeguard",
      "donor recall safeguard",
      "donor unmatched limit",
      "acceptor ap safeguard",
      "acceptor f1 safeguard",
      "acceptor recall safeguard",
      "pooled unmatched limit",
      "region0 donor F1 safeguard",
      "region0 acceptor F1 safeguard",
      "region1 donor F1 safeguard",
      "region1 acceptor F1 safeguard",
      "region2 acceptor F1 safeguard"
    ],
    "mean_ap_gain": -0.10863339251058024,
    "mean_f1_gain": -0.10129431183308113
  },
  "focal_s42_continuous": {
    "pass_gate": false,
    "failures": [
      "minimum useful gain",
      "donor ap safeguard",
      "donor f1 safeguard",
      "donor recall safeguard",
      "region0 donor F1 safeguard",
      "region1 donor F1 safeguard",
      "region2 acceptor F1 safeguard"
    ],
    "mean_ap_gain": -0.016714946796311803,
    "mean_f1_gain": -0.023826496924576113
  },
  "mined_s42_window": {
    "pass_gate": true,
    "failures": [],
    "mean_ap_gain": 0.06306578245928612,
    "mean_f1_gain": 0.06281923164872044
  },
  "mined_s42_continuous": {
    "pass_gate": true,
    "failures": [],
    "mean_ap_gain": 0.06306578245928612,
    "mean_f1_gain": 0.06281923164872044
  }
}
```

Replication allocation: paired seeds73/101 complete. Assessment did not alter that choice. Per-class safeguards, regional F1 and each-class/pooled unmatched gates cannot be overridden by pooled AP/F1 gains. No best-seed selection.

### Results across paired seeds

| Candidate | Matched control | Mean AP gain | Mean F1 gain | Gate |
|---|---|---:|---:|---|
| mined_s42_window | ce_s42_window | +0.07921 | +0.09187 | True:  |
| mined_s73_window | ce_s73_window | +0.10127 | +0.09619 | True:  |
| mined_s101_window | ce_s101_window | +0.11415 | +0.10182 | True:  |
Paired mean-AP gain sample SD: 0.01767; paired mean-F1 gain sample SD: 0.00499.

## Scan time, checks and limitations

Native Apple M3 MPS, float32, batch128, one CPU thread. Complete cropped10kb both-strand requests include validation/encoding/scoring/motifs/coverage/all five profile call lists; one complete warmup then three synchronized repetitions. Medians and all raw timings, load time and first warmup saved in `results.json` and local `timing.json`. Import/process startup was not separately measured. Cropped query coverage19,362/20,000 strand-positions (96.81%);638 query-end positions are unscored, not negative. Full-reference quality above uses complete context and must not be substituted for crop quality. No mandatory CPU or browser/WebGPU target was inferred. Reload checks compare eager weights vs CPU script exactly and MPS logits with tolerance2e-4.

First preparation attempt exited with SIGSEGV before scoring while loading a CPU TorchScript artifact with default thread settings under Python3.14. The preserved attempt is incomplete, not a fit. Retry set the prescribed one CPU thread and completed. No fit restarts or overwritten results. All failed attempt logs retained. Other user applications remained running; thermal/power conditions uncontrolled. Sampled group RSS is not isolated device memory and can miss peaks. Final resource/clock/process evidence: `manifest.json`.

No untouched independent test, homology control beyond exact320-context guards, annotation-completeness validation, probability calibration, cross-species test, browser benchmark or deployment claim. Three preselected regions per role improve site counts but are not a random genome-wide sample. Fixed12-epoch trajectories compare offline selectors, not continuous-AP early stopping. Historical v003/v004 quota failure conclusions are retained, not reinterpreted.

## Reproduction and next steps

Use `recipe.json`, `panel_manifest.json`, frozen local `evaluations/*/policy.json`, `results.csv` and this report. Exact job argv, source/input/model hashes, status and checkpoint paths are indexed in `manifest.json`. Local large binaries/data remain under ignored `results/standard_methodology_v006/`; a clone alone is insufficient. Existing recommendations/defaults remain untouched. v007 was not started.

Elapsed at summary: 178.8min. Hard UTC deadline05:00:44Z; heavy stop04:35:44Z. Final tests and cleanup are recorded separately below/in manifest. No pause or extension used.

## Final checks and cleanup


-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
213 passed, 168 warnings, 2 subtests passed in 114.69s (0:01:54)

Initial full-test attempt reached its 300-second bound in the new mining audit test: an unchanged training-chromosome set was unnecessarily rebuilt for each row. The set was hoisted outside the loop; every assertion remains. The entire suite was rerun successfully; original partial log/timeout retained. No scientific fit, score, policy or selection rule changed.

All final verify/test/summary jobs succeeded. 137 protected starting files verified unchanged. No live owned workers or caffeinate guards. Scientific execution, verification and full-suite retry completed in 178.9min; final handoff checks are separately timestamped in `manifest.json`. Everything finished before the original five-hour deadline; no pause/extension. Peak sampled job-group RSS 2.779GiB; local artifacts 0.854GiB. Source/data/checkpoint/timing hashes and all failed attempts are indexed in `manifest.json`.
