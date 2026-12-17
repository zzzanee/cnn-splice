# Pasted-query benchmark — conditional mode decision

**No website was implemented. No automatic cutoff is justified yet.** Hosting hardware,
acceptable response time, concurrency, supported organisms and maximum input length
were asked for and remain unanswered. Measurements below are exploratory local results,
not deployment guarantees. Both models predict exact anchors; fast does not skip positions.

## Recommendation

On hardware comparable to this Apple M3/MPS host, **one accurate mode is sufficient if**
observed sequential request times up to approximately 0.08 s / 1.1 s / 5.7 s / 13.6 s
at 1 / 10 / 50 / 100 kb fit the eventual latency requirement. The residual candidate
has substantially better pooled continuous-sequence quality. There is no demonstrated
need to expose both modes for short, roughly <=10kb submissions on this accelerator.
These are measured envelopes, not proposed product limits or switching cutoffs.

If, for example, 100kb requests must finish in about two seconds on comparable MPS,
the CNN is a measured faster alternative, with a material quality penalty. Under that
requirement two modes could be useful; the residual cannot meet it here. On this
one-thread CPU, even the CNN takes ~19 s at 100kb and residual ~276 s, so neither
should be promised as interactive without actual hosting requirements/measurements.
Do not extrapolate those CPU numbers to a server CPU or different thread count.
Short-query edge losses also prevent claiming residual is uniformly better on every
pasted gene. **Get the five requirements before deciding modes or any routing rule.**
Multi-user capacity remains unverified; no concurrency requirement was supplied.
Large-genome CLI scanning remains supported and entirely unchanged.

## Execution and preservation

Started at clean `668cfdf5f4d858263e5ea9a1c9439aba47c9ba77`; history inspected and user
reported that state pushed to main. No reset, amend, rebase, push, upload, download,
dependency addition, training, sampling modification or architecture search occurred.

- [v001 predeclaration](../query_benchmark_v001/plan.md): 45 minutes, 8 GiB sampled
  worker RSS, 1 GiB outputs. **Failed at 2700.36 s by the declared deadline**. CNN
  completed all eight queries on CPU/MPS. Residual CPU saved six complete query timings;
  it was terminated during the next 50kb request, before residual MPS execution.
- [v002 predeclaration](plan.md): separate **10-minute MPS-only completion**, same
  frozen queries, residual model and thresholds, new output root. Completed in
  **169.06 s**. This was declared after the timeout, not an unreported budget extension.
- Residual CPU cold-load result and quality were not persisted before its timeout;
  its second-region 50/100kb triplicates and 100kb CLI check remain **incomplete**.
  No partial request is presented as completed. No running experiments remain.

Combined benchmark wall time ~47.8 minutes, excluding preparation/tests/reporting.
Indexed local outputs total **54,646,080 bytes (~52.1 MiB)** before this compact report.
Peak recorded complete-worker RSS: CNN CPU **659.14 MiB**, CNN MPS **782.02 MiB**,
residual MPS **779.42 MiB**; completed residual CPU snapshots reach **732.89 MiB**.
These include imports, a full reference X string for evaluation, truth tables, warmed
JIT/caches and result allocations: not isolated model/device memory or a serving RAM
minimum. MPS uses unified memory. The monitor sampled worker RSS every second;
CLI children report their own RSS, not aggregate simultaneous process memory.
System swap, thermal state and power were not monitored. ~272 GiB disk was available.

## Frozen queries and biology

[Full freeze and local-bundle inventory](../query_benchmark_v001/frozen_queries.json)
records all eight sequence SHA256s, exact source/input hashes, GC, ambiguity, gene
midpoints, site density, model/metadata/weights/history hashes and complete histories.
Reference: C. briggsae CGC2, CaeNDR 20261102, nuclear X. Selection was deterministic,
without new model predictions, from previously consulted dense/median annotation regions.
Names describe source regions, not a guarantee about each crop's density.

| Query | X coordinates (1-based inclusive) | Sites | Gene midpoints | GC % |
|---|---|---:|---:|---:|
| dense 1kb | 250001–251000 | 3 | 0 | 36.20 |
| dense 10kb | 252001–262000 | 45 | 3 | 36.57 |
| dense 50kb | 263001–313000 | 137 | 8 | 36.03 |
| dense 100kb | 314001–414000 | 414 | 23 | 38.06 |
| median 1kb | 14250001–14251000 | 0 | 0 | 31.60 |
| median 10kb | 14252001–14262000 | 25 | 3 | 39.10 |
| median 50kb | 14263001–14313000 | 109 | 9 | 39.16 |
| median 100kb | 14314001–14414000 | 226 | 14 | 37.13 |

All have zero ambiguous bases. Gene density = midpoint count / query length;
site density is also explicitly recorded per kb. The eight disjoint crops total
**322,000 genomic bases**, **644,000 requested strand-positions per class**, 480 donors
and 479 acceptors. Longer queries are loci, not asserted single genes. The zero-site
1kb crop was retained; its recall is undefined rather than fabricated or reselected.

These are **development validation on X**, not independent evaluation. Pilot threshold
selection X:11087174–11337173 does not overlap any query, but chromosome/development
history does; sampling v002 already consulted encompassing regions. V was already
consulted and no new V or other test predictions were made. No fresh independent
within-species test is claimed; C. elegans and other species were not scored here.

## Exact candidates and threshold provenance

Both primary bundles are under
`results/scanner_pilot_v001/within/models/c_briggsae/CGC2/` and are **local ignored
assets, not available in a clone**. The freeze inventories eight available bundles:
historical C. elegans CNN, matched-cohort C. elegans CNN/residual finalists, C. briggsae
CNN, three legacy residual seeds and near-boundary residual. Only these two were scored:

| Candidate | Bases / parameters | Seed | Epochs / selected epoch | Window validation macro F1 |
|---|---:|---:|---:|---:|
| cnn_w40_s42 | 80 / 167155 | 42 | 8 / 4 | .962073 |
| residual_w160_s42 | 320 / 42531 | 42 | 11 / 7 | .981180 |

Both Adam .001, batch128, max20 epochs, patience4, one CPU thread, originally trained
on MPS. Train I–IV, validation X, withheld trainer test V. Original CNN = two convolutions,
flatten/MLP. Residual = six dilated 32-channel blocks, anchor/mean readout. Training
histories are frozen verbatim. Legacy negatives: 50% background / 25% GT / 25% AG,
excluding annotation neighborhoods on either strand at each radius. Retained train rows
237752 vs236234; validation rows83323 vs85302. **Architecture, context and negative
cohorts differ**: this is not an isolated architecture comparison. Residual seed42 was
selected in the earlier pilot, not newly randomized. Near-boundary residual remains
inventory-only because the previous follow-up had mixed acceptor results.

Exact model SHA256:
- CNN: `59ae167370c05cb3062f26d375ec01eb2d366f2ed15a3c70319ac861178d505d`
- Residual: `d659decffed46d5c429327c9bbef6e1c7a0209e44167f490d166b669e156592d`

Exact metadata SHA256:
- CNN: `82d022fe31adf53c9f5465477904ea995d1afaae092bc96e12ed9a44ba49a63a`
- Residual: `05bb4c13568060618d80ee7e1c9cda9959a9979b1ad0f39e043455bb704579f9`

Reused `within/validation_<model>/thresholds.json`, checked against exact weights and
metadata. Policy hashes/full thresholds are in the freeze and existing pilot evidence.
No threshold selection or retuning occurred. Balanced maximized prior validation
scorable F1; sensitive/selective targets were 99% scorable recall / 90% annotation-relative
precision. All exhaustive targets had been met on their selection interval, but do
not transfer as guarantees (see below).

## Request timing, throughput and CLI cost

Apple M3, 16 GiB RAM, eight logical CPUs; Python3.14, PyTorch2.15.0, macOS27.3 arm64.
CPU uses **one** thread; MPS available, CUDA unavailable. Each fresh worker loads once,
then each query receives one untimed full warmup and **three** timed requests. Devices
are synchronized. Warm timing includes text validation/uppercase normalization,
rolling context checks, batch encoding, exhaustive inference and construction of
coordinate/score/canonical calls for **all three profiles**, plus coverage counts.
It excludes reference/truth lookup and score-file writing; no reference context enters
request inference. Inputs are reference-oriented strings scanned on both strands.

Below: the two per-query medians, followed by observed minimum–maximum across the six
repeats; exact triplicates and throughput are in [timings.json](evidence/timings.json).

| Device / model | 1kb seconds | 10kb seconds | 50kb seconds | 100kb seconds |
|---|---|---|---|---|
| MPS CNN | .019/.017 [.017–.022] | .182/.184 [.180–.200] | .917/.927 [.916–.999] | 1.843/1.851 [1.841–1.856] |
| MPS residual | .075/.076 [.075–.079] | 1.059/1.090 [1.059–1.092] | 5.563/5.600 [5.544–5.606] | 11.185/11.445 [11.167–13.596] |
| CPU CNN | .175/.175 [.175–.175] | 1.905/1.896 [1.888–1.905] | 9.515/9.537 [9.511–9.603] | 19.078/19.071 [19.041–19.183] |
| CPU residual (partial) | 1.860/1.868 [1.859–1.877] | 26.673/26.871 [26.669–26.940] | 136.553 / missing [136.466–136.821] | 275.629 / missing [273.993–277.819] |

Median-based model-window throughput across queries: MPS CNN **97–109k windows/s**,
MPS residual **17.4–18.3k**, CPU CNN **10.4–10.5k**, completed CPU residual **721–732**.
Genomic bases/s is separately saved: both strands require ~2 windows/base, less ends.
For example median-region100kb MPS: CNN ~54.0k bases/s, residual ~8.74k bases/s.

Cold **process-first model loading**, separately: CNN CPU **.0257 s**, CNN MPS
**.0910 s**, residual MPS **.1041 s** (one observation each; residual CPU lost on timeout).
Includes hash/JIT load and contract forward, excludes imports/startup; not OS-cache-cold.
Warmup is not included in cold load or warm triplicates. CNN timing preceded the CPU
residual run; residual MPS came later in the separately declared follow-up, not interleaved.

Existing CLI was actually invoked in new subprocesses for dense1kb and median100kb,
with same crops, model, batch and thresholds. All three profiles' calls/coordinates/
canonical flags and scores agreed with in-memory results: **maximum score difference 0**
on every completed check. Coverage totals reconcile. CPU residual only completed 1kb.

MPS median100kb CLI: CNN scan **2.443 s**, internal workflow **2.876 s**, external wall
**5.070 s**; residual scan **11.453 s**, workflow **11.923 s**, wall **14.601 s**.
Score+coverage files were **17,606,696 / 17,564,305 bytes**. CPU CNN external wall **22.299 s**.
These are fresh CLI processes: startup/imports, hashing, cold JIT and disk work differ
from warm requests. The difference is **not a pure isolated I/O estimate**, and exhaustive
CSV serialization is not unavoidable website overhead. No CLI functionality was restricted.
No motif strategy was benchmarked; GT/AG screening is not a cheaper learned model and
would exclude all four noncanonical reference donors here.

## Cropped-context denominators and quality

Query coordinates are 1-based original-reference orientation; for either strand,
`original_position = crop_start + query_position - 1`. Minus-strand **windows** are
reverse-complemented, not coordinate offsets reversed. Complete annotation truth is
mapped from the supported exon-gap reference CSV; canonical classification uses reference
motifs, while scorability uses **only the crop**. No padding, outside context, hidden
base deletion or skipped scorable position.

For radius W and query length N>=2W: plus scorable anchors W+1..N-W+1, minus W..N-W;
each strand loses 2W-1 positions. CNN loses **79/strand/query**, residual **319**.
At 1kb that is **7.9% vs31.9%** of opportunities. Across all crops: CNN **642736**,
residual **638896** scorable strand-positions/class. All ambiguity exclusions are zero.
Annotation all/scorable: CNN donor **480/480**, acceptor **479/478**; residual donor
**480/479**, acceptor **479/477**. All unscorable annotations are crop-end losses.
In dense1kb the only donor is excluded by residual context, not by CNN context.

Precision/unmatched counts below are **annotation-relative**, not proof of biological
false positives. Softmax scores are **uncalibrated**. MPS primary results, balanced:

| Model / class | TP / unmatched / FN(all) | Precision | Recall all / scorable | F1 all / scorable | Unmatched/Mb |
|---|---|---:|---|---|---:|
| CNN donor | 299 / 199 / 181 | .6004 | .6229/.6229 | .6115/.6115 | 618.0 |
| CNN acceptor | 299 / 225 / 180 | .5706 | .6242/.6255 | .5962/.5968 | 698.8 |
| Residual donor | 349 / 90 / 131 | .7950 | .7271/.7286 | .7595/.7603 | 279.5 |
| Residual acceptor | 351 / 97 / 128 | .7835 | .7328/.7358 | .7573/.7589 | 301.2 |

Pooled rates use **.322 genomic Mb**, not doubled strand-Mb. CNN CPU/MPS quality
counts agree for every profile/query/stratum. CPU residual full quality is unavailable.

Per-query balanced **all-site** F1, donor/acceptor (not new thresholds per query):

| Query | CNN | Residual |
|---|---|---|
| dense1kb | .667/.400 | .000/.500 |
| dense10kb | .800/.605 | .769/.844 |
| dense50kb | .478/.567 | .727/.712 |
| dense100kb | .609/.594 | .765/.751 |
| median1kb | .000/undefined | undefined/undefined |
| median10kb | .690/.750 | .710/.800 |
| median50kb | .591/.545 | .724/.748 |
| median100kb | .661/.628 | .804/.779 |

Canonical/noncanonical strata, balanced:
- 476 canonical /4 noncanonical donors. CNN canonical P/R/F1 **.6045/.6261/.6151**,
  noncanonical **.2000/.2500/.2222** (1 hit,4 unmatched).
- Residual canonical P/R/F1 **.8849/.7269/.7982**, noncanonical **.0625/.7500/.1154**
  (3 hits,45 unmatched). More noncanonical recall is not reliable noncanonical precision;
  four reference sites are far too few for broad conclusions. Canonical donor scorable
  denominators are476 vs475, with scorable recalls.6261 vs.7284.
- All479 acceptors are canonical: CNN canonical P/R/F1 **.5728/.6242/.5974**;
  residual **.8050/.7328/.7672**. Noncanonical acceptor recall is undefined; CNN emitted
  2 unmatched noncanonical acceptor calls, residual12 (precision0). No detection claim.

Reused-target outcomes on these crops (no retuning):
- Sensitive scorable recall CNN donor/acceptor **.9813/.9874**, residual **.9875/.9727**:
  **all four miss99%**. Unmatched/Mb respectively14394/16593 and7056/3898.
- Selective precision CNN donor/acceptor **1.000/.800**, residual **.9125/.9143**:
  CNN acceptor **misses90%**. All-site recall respectively.0250/.2255 and.4563/.4676.
  Targets are pooled, not guarantees per query. All exact profiles/counts/strata,
  including null denominators and context losses, are in [metrics.csv](evidence/metrics.csv).

## Reproduction, tests and remaining limits

Existing local bundles/references are required; a clone alone is blocked until those
trusted exact assets are supplied. Obtain them separately; these commands do not download.
Use **new** roots, never the recorded completed/failed roots:

```bash
python3 scripts/benchmark_queries.py prepare --root results/query_benchmark_REPRO_v001
python3 scripts/benchmark_queries.py run --root results/query_benchmark_REPRO_v001
# The 45-minute run may time out on this CPU, as recorded; do not resume it.
python3 experiments/query_benchmark_v002/run.py results/query_benchmark_REPRO_v002
python3 experiments/query_benchmark_v002/summarize.py \
  --v001-root results/query_benchmark_REPRO_v001 \
  --v002-root results/query_benchmark_REPRO_v002 \
  --output-dir experiments/query_benchmark_REPRO_evidence
```

Run `python3 -m pytest -q > <v002-root>/full_suite.log 2>&1` before summarizing. The evidence
exporter intentionally expects the recorded completed CNN and partial residual CPU
coverage; a differently completing run must be reported as such rather than forced
through this fixed evidence assertion. Generic benchmark runner itself supports the
full design if it finishes inside its bound. `timings.json` records exact CLI commands;
[outcomes.json](evidence/outcomes.json) preserves statuses, code/input/policy hashes,
and [artifact_index.json](evidence/artifact_index.json) hashes all87 local files.

Focused: `python3 -m pytest -q tests/test_query_benchmark.py tests/test_prediction.py`
→ **46 passed**,43 upstream warnings,3.64s. Full: `python3 -m pytest -q`
→ **161 passed,2 subtests passed**,136 existing TorchScript/Python3.14 warnings,101.41s.
The12 new tests cover CPU/MPS scanner/evaluator agreement, cropped mapping on both
strands, radii1/8/40/160 end exclusions, shorter-than-context queries, ambiguity,
invalid text, nonfinite models, pooled counts and undefined strata. Evidence exporter
also asserts pooled counts/denominators reconcile and CLI coverage/score agreement.

Limitations: partial residual CPU matrix/cold load/quality; single host, sequential
order, three warm samples/query, single observation per cold load, no concurrency,
no deployment startup/HTTP/serialization measurement, no OS-cache control, no raw
inference-only timing or isolated I/O profiling, annotation incompleteness, no homology
control beyond historical exact-sequence guards, only two selected X regions, only
C. briggsae, no independent new test, no calibrated probabilities or functional validation.
No new website/API/queue/routing/visualizations, model changes or CLI limits were added.
