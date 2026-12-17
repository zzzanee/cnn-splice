# Pasted-query benchmark v001 — predeclaration

Declared before benchmark predictions, starting HEAD 668cfdf5f4d858263e5ea9a1c9439aba47c9ba77; clean tree. User reports this state pushed to main. No remote operations required.

## Questions awaiting answers
Hosting hardware, acceptable response time, concurrency, organisms and maximum length are unknown. Apple M3/16 GiB CPU and MPS results are exploratory, not deployment guarantees. No automatic switching cutoff or contention requirement will be invented.

## Fixed scope and selection
Compare existing C. briggsae CGC2 pilot cnn_w40_s42 (80 bases) and residual_w160_s42 (320 bases). Use their exact pilot validation-bound policies, balanced primary; also report sensitive (99% scorable recall target) and selective (90% annotation-relative precision target). No new thresholds, training, sampling changes or architecture search. Inventory other local bundles, but do not promote the near-boundary follow-up with mixed acceptor results.

Use X only. Starting at 250001 and 14250001 (previously annotation-selected dense and median regions), take successive crops of 1000, 10000, 50000, 100000 bases with 1000-base gaps. This gives eight nonoverlapping queries, 322000 unique bases. Selection uses no new predictions. Freeze source coordinates, sequence SHA256, supported-site counts, gene-midpoint counts, GC and ambiguity before inference. Longer crops are loci, not asserted single genes. These regions were consulted in sampling v002, so this is development validation, NOT independent evaluation. Pilot threshold-selection interval X:11087174–11337173 does not overlap these crops; chromosome and development history do overlap. No new V or other test predictions.

Both models get identical cropped strings, both strands, no context outside crops. Coordinates are query-local 1-based; original coordinate = crop start + query position - 1 on BOTH strands. Annotation membership/canonical motifs come from complete reference truth, but scorability uses cropped sequence only. Do not use training positive windows as truth. Report per-strand end/context losses and all/scorable annotation denominators.

## Timings and checks
One fresh worker per model/device; batch128, one CPU thread, fixed query order. Time load_bundle (hashing, JIT load and contract forward) separately, synchronize devices. One untimed full request warmup per query, then three complete warm requests: validation/normalization, existing rolling window generation, bounded-batch encoding/inference and in-memory useful coordinate/score/canonical calls for all three profiles, plus coverage counts. No score CSV in this path. Report median/range, genomic bases/s, windows/s and fresh-worker process-lifetime peak RSS (not isolated device allocation). Cold load is process-cold, NOT OS-cache-cold; Python imports excluded.

Measure real scan_cnn CLI on first 1kb and final 100kb crop per model/device, separately from warm path; retain scores locally and verify all three profiles' exact calls/scores against in-memory path. CLI includes startup/imports in external wall timing; internal scan and workflow timings available separately. No motif-screening experiment; exhaustive scores every scorable anchor. Large-genome CLI remains unchanged.

Quality: per query and pooled TP, unmatched calls, FN, annotation-relative precision/recall/F1, unmatched/genomic Mb, canonical/noncanonical strata and context losses, for each profile. Pooled denominator is the union of these disjoint crops (322kb); never multiply by strands. Null undefined rates. Scores uncalibrated. Architecture, context and radius-dependent negative cohorts differ. Reused policy targets may fail here; report failures without retuning.

## Bounds / preservation
45 minutes benchmark wall time; fresh subprocesses have remaining-time deadlines. 8 GiB sampled worker RSS stop; 1 GiB new-output budget, checked between tasks. Estimated <200 MiB scan outputs, <2 GiB RSS, minutes on MPS and up to tens of minutes CPU. Disk free ~272 GiB. New roots experiments/query_benchmark_v001 (compact) and results/query_benchmark_v001 (ignored). Failures/status/logs preserved; no detached experiments. No overwrites, weights changed, downloads, dependencies, paid compute, uploads or website/API/queue/routing/visualizations. Full suite separately bounded to 5 minutes.
