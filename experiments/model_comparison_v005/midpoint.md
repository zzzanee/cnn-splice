# Midpoint allocation — 2026-12-17 17:40 UTC

Two hours remain; absolute19:40:39Z deadline unchanged. No final assessment outcomes
exist. All required real-data screens and the510 supplement completed; continuous
validation is finishing BERT320, then Transformer/U-Net. Baseline42/73/101 fits and
continuous validation completed. Existing seven seed42 checkpoints/panels stay fixed.

Observed BERT MPS costs:100k strand-positions take~1005s at320 and1632–1656s at510.
CPU synthetic planning steps at batch128 take~6.97/11.93s, suggesting a complete
warmup plus triplicate10kb CPU matrix cannot fit for both BERT lengths. These are
planning probes, not request timings. FP16 was slower; all scientific inference stays FP32.

Remaining allocation, before affected trials:
1. Finish unchanged validation panels. Repeat practical attention contender73/101
   (same6-epoch budget), plus a qualified BERT contender's head73/101 from hash-verified
   frozen embeddings if it advances. Seed42 remains representative, never best-seed.
2. Complete isolated MPS1/10kb requests for all seven presets; CPU fast-model matrix.
   Add a shared-radius255 baseline request so510 end losses cannot masquerade as speed.
3. Apply the ORIGINAL option-quality gate: mean F1>=control+.01, neither class recall
   loss>.02, and the original class-F1-loss eligibility condition. Default additionally
   needs <=control latency. The broad F1 ranking alone is NOT a promotion gate.
   BERT510 currently fails the acceptor-recall gate (.697 vs .758); no failed gate is
   waived because its AP/precision or sampled-window F1 is higher. Await BERT320.
4. Only gate-qualified high-cost candidates receive scarce final-assessment compute.
   Freeze all checkpoints/policies/rankings, but assess the control and practical
   qualified candidate(s); rejected candidates remain completed screens, not finalists.
   This clarifies 'gate-eligible' in amendment_510.md using the already declared recall
   and F1 conditions; no numeric quality rule or panel changes.
5. CONDITIONAL matched full-cohort follow-up: if neither BERT length qualifies for
   the higher-compute gate, use the spared long BERT final pass for a fresh full-data
   residual/attention pair, rather than recommend from only a24k-example control.
   This branch starts only after core validation/scanner measurements, with >=55min
   remaining and a new `full_matched` data/trial root. No old fit is reused. Both get
   identical full mother-cohort rows, after explicitly excluding all eight historical
   none examples overlapping complete supported truth (no relabeling/resampling),
   inherited chromosome/exact-sequence guards, Adam.001, batch128,12 epochs, seed42,
   highest full-window validation macro F1 checkpoint. Freeze new cohort hashes and
   counts before fitting; do not mix this unequal budget with the original screen
   ranking. Both full fits use the SAME original tune/select/final panels, independent
   tuning policies and a separate frozen selection manifest. This branch gets at most
   30min total fitting (15min/job) and no full-cohort seed repeats. Preserve partials.
6. Verify saved weights/CPU/MPS/CLI paths, then bounded CPU BERT requests (8min/job:
   complete1kb medians first, record interrupted10kb warmup/timing honestly). Do not
   invent10kb medians or reinterpret planning probes as complete requests.

All training stops by19:10:39Z. Last30min remain for frozen evaluation, verification,
reporting and owned-job cleanup. No fine-tuning, dense attention,50/100kb timings,
second species, loss/sampling sweep, website or paid/remote compute. No thresholds,
models, data panels or representative seeds will be retuned after final outcomes.
