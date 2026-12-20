# F04 — Native and local-browser deployment feasibility

**Completed diagnostic; retain v006 mined32 seed42 and all original policies. Browser-local execution of the unchanged graph is demonstrated on one machine—not a production deployment or biological validation.** F03 handoff verified before starting. No training, altered weights/model architecture/defaults, remote sequence requests, locked outcomes or website product. Separate clock2026-12-19T03:01:11.754773Z→05:01:11.752209Z; exact completion/cleanup in `completion.json`. Finished well before the2h ceiling.

## 1. What was actually measured

Apple M3 MacBook Air,16GiB unified memory, macOS27.3, Python3.14.10/Torch2.15.0; Chrome159.0.8154.108, ORT Web1.23.2, Node26.11.1. Deterministic synthetic ACGT seed20261219; identical1/10kb queries on every backend, exhaustive both strands, float32, batch128, one CPU/WASM thread. No score cache. Each timing row has one complete warmup then three independent repetitions; median below, all raw repetitions retained.

Complete requests include DNA validation/uppercasing, both orientations, eligibility/coverage, real320nt windows, encoding, inference transfers/forward/softmax, motifs, stable coordinates and all five frozen profile call lists. They exclude model/runtime loading, process start, fixture/reference fetch, disk IO and any production UI. Diagnostic output is scored rows plus call identities, not a production file-format benchmark. Browser calls/coverage match CPU reference for the actual timing queries, not just a theoretical operation count.

| Actual backend | Warm1kb median | Warm10kb median | Evidence |
|---|---:|---:|---|
| Native PyTorch CPU, one thread |1.87448s|26.64220s|`native_results.json`|
| Native Apple MPS |0.06612s|0.94980s|same; max CPU score difference8.05e-7, exact calls|
| Chrome ORT WASM CPU, one thread |0.77188s|10.98844s|`browser_wasm_results.json`|
| Chrome ORT WebGPU, Apple Metal3 |0.09854s|1.74827s|`browser_webgpu_results.json`|

Browser final measurements include the separate profiling-capable diagnostic; earlier successful attempts are preserved (10kb WASM10.90197s, WebGPU1.73797s), not selected as faster results. This is not an uncertainty interval or a speed guarantee. Native MPS satisfies the≤5s warm10kb gate on this synthetic request and is consistent with unchanged historical exposed-development timing1.0172s; different queries/environments preclude claiming an optimization gain. Browser WebGPU was measured independently—**not extrapolated from MPS**. No mandatory CPU/browser latency gate was invented.

**Actual providers verified from ORT placement logs:**all30 optimized WASM nodes on `CPUExecutionProvider`; all33 optimized GPU nodes on `WebGpuExecutionProvider`, with CPU-EP fallback disabled. Adapter reports `apple`, `metal-3`, `isFallbackAdapter=false`; Chrome GPU system info identifies ANGLE Metal Apple M3. Merely finding `navigator.gpu` was not counted as acceleration. Native ONNX uses CPUExecutionProvider1.32.0 separately from browser ORT1.23.2.

**CPU feasibility:**works correctly without GPU; a10kb exhaustive browser request takes about11s in this one-thread setup, so CPU-only does not demonstrate sub5s interaction. Native CPU is26.6s, not a browser proxy. Worker responsiveness, WASM multithreading, mobile/low-memory devices and larger input requests are unmeasured. None is an architectural failure.

## 2. Cold load, compatibility and parity

Fresh-process native library imports measured2.948s CPU/1.962s MPS; first model load+verification0.0510s CPU/0.3589s MPS; first complete1kb1.9395s CPU/0.1365s MPS. OS file cache was not flushed; Python interpreter startup is excluded. The warm-study load values in `native_results.json` are cached reloads and are **not** labelled cold OS loads.

Fresh browser profiles: locally fetched model in~1–10ms and created sessions in0.2565s WASM/0.2500s WebGPU, including local runtime initialization/graph work after the page's script had loaded. First exact320nt fixture took~12ms WASM/~430ms WebGPU in the initial run (GPU shader/first-run overhead); raw final fixture times remain recorded too. These are loopback loads, **not WAN download/startup latency**; Chrome launch, page script parse, network download and total cold-page time are not combined into a claim. Cold10kb production time is unknown.

Exported **exact eager ResidualCNN weights**, no readout change/retraining, fixed320nt/dynamic batch, opset17. ONNX checker passes; operations13 Conv,14 Relu,6 Add,1 Gather,1 ReduceMean,1 Concat,2 Gemm and1 Constant. No unsupported model operation encountered in native ORT/WASM/WebGPU. Graph optimizers fuse differently; that is not a different learned architecture.

Predeclared tolerances: logits atol/rtol2e-4; softmax scores atol2e-5/rtol1e-4. Native ONNX max score error5.36e-7. Browser WASM and WebGPU maxima approximately5.08e-7/6.72e-7 on the recorded fixtures, below tolerance. **Exact** masks/coverage,1-based strand-positions and frozen calls pass for319/320/321 ends, random1kb, centralN, centralR, lowercase and invalid-input rejection. At320nt only two positions score: plus161/minus160. At1kb with one central ambiguity,722 positions score,640 are ambiguity-excluded and638 are ends. Unscored positions are never assigned negative labels. Full10kb timing queries recover the same38 profile-call identities/19,362 scored strand-positions on every measured backend. This is functional parity, not evidence about biological accuracy or every possible sequence/threshold margin.

## 3. Download footprint

Measured local bytes, gzip with timestamp0; gzip is a compression measurement, not an internet-time estimate:

| Asset | Raw bytes | Gzip bytes |
|---|---:|---:|
| Existing TorchScript model |212,237|179,031|
| ONNX graph+weights |178,334|159,733|
| ORT browser JS `ort.webgpu.min.js` |66,329|20,572|
| Loader `ort-wasm-simd-threaded.asyncify.mjs` |51,913|18,077|
| Actual shared WASM runtime |25,499,390|6,030,438|
| **Measured runtime assets total** |**25,617,632**|**6,069,087**|
| **Runtime+ONNX total** |**25,795,966**|**6,228,820**|

The model is~174KiB raw, but the actual shared browser runtime is~24.43MiB raw/~5.79MiB gzipped, dominating download cost. Both benchmark providers intentionally used the same WebGPU-capable runtime entry, including its WASM graph/session infrastructure. A WASM-only package alternative measures11,975,788 raw/3,097,033 gzipped across its three assets, **but was not benchmarked** and is not a claimed faster/smaller validated deployment. Sizes exclude diagnostic fixtures (~699KB, development-only), HTML/JS probe, dependency-install trees, source maps and policies; a product does not need to download these test fixtures. Production HTTP compression/cache behavior remains unmeasured.

## 4. Memory: measurements versus arithmetic

-42,531 parameters ×4bytes=170,124bytes float32 parameters (**arithmetic**, not runtime RAM).
- Batch128×4×320 float32 input=655,360bytes; one128×32×320 feature tensor=5,242,880bytes (**arithmetic**). Several layers/workspaces coexist; these are not total memory bounds.
- Native process snapshots/lifetime RSS high water:~550MB CPU and~705MB after MPS in the shared timing process. Process imports/framework/cache and prior runs are included, not isolated per-request model RAM.
- MPS reported current allocated172,032bytes and driver allocated42,680,320bytes after the requests. These are allocator **post-request snapshots**, not peak activations or minimum GPU requirements.
- Final browser JS heap used~17.29MB WASM/~60.98MB WebGPU. JS heap excludes WASM linear memory, browser infrastructure, GPU allocations and some external buffers. Supervisor sampled entire Node+fresh-Chrome descendant group peaks~1.336GB WASM/~1.422GB WebGPU in the final profile jobs; shared pages may be double-counted and GPU memory incompletely attributed. This is a measured local envelope, **not** isolated scanner RAM or a guaranteed browser minimum.

True isolated browser/GPU peak memory and low-memory-device behavior remain unknown. Bounded batches avoid materializing all19,362 encoded320nt windows (~99MB input alone if fully materialized); they do not make runtime overhead disappear. No memory-pressure/swap stress test or phone test was performed.

## 5. Complete-request bottlenecks

Independent complete requests, **not sums of microbenchmarks**, establish the latency table. A separate parity-checked instrumented replay diagnoses stages:

|10kb profiled replay|Forward/session work|Window encoding|Transfer / other |Replay total|
|---|---:|---:|---|---:|
|Native CPU|26.530s forward+softmax|0.048s|all other stages~0.030s|26.608s|
|Native MPS|0.813s forward+softmax|0.0398s|upload0.0475s,download0.0469s,remaining~0.028s|0.9760s|
|Browser WASM|11.085s `session.run`|0.0461s|remaining~0.005s|11.1366s|
|Browser WebGPU|1.634s `session.run`|0.1203s|remaining~0.008s|1.7627s|

`session.run` includes ORT upload/forward/download; GPU kernels are not separately timed, so do not label1.634s pure GPU compute. It accounts for~92.7% of WebGPU replay,~99.5% WASM; native forward dominates too. String/window preparation is not the current primary bottleneck. Repeated overlapping convolutions remain the strongest **efficiency hypothesis**, not a demonstrated exact dense rewrite. Both strands can be batched but their computation does not vanish. The mean readout/padding prevents assuming a cumsum box mean preserves existing weights/scores. Future dense/shared-compute work needs a separate parity/quality plan; no model redesign occurred.

## 6. Tooling, failures and exact reproduction

Initial ONNX/ORT/browser automation packages were absent from all checked Python environments and Node. Bounded isolated **dependency-only** installs succeeded under ignored `results/foundation_runtime/`: ONNX1.24.0, ORT1.32.0, ml_dtypes0.7.0; ORT Web1.23.2 in npm lock. No global/application dependency edits, dataset acquisition, sequence/artifact upload or browser cloud service. Chrome/Node were already installed; automation uses Node's built-in WebSocket/CDP, not a new browser download.

Preserved failed attempts:
1. Export import failed on absent `ml_dtypes` after no-dependency install; installed that dependency locally and export passed. Not a graph failure.
2. Browser local probe initially failed to load; diagnostic retry identified `net::ERR_NAME_NOT_RESOLVED`. The external-name block also caught127.0.0.1. Explicitly excepting loopback corrected the **runner**, not model/browser architecture. Both failed job states/logs preserved.
3. No scientific inference job timed out; subsequent provider/score/mask/call checks all passed. Initial successful measurements are retained before profile-instrumented reruns.

Reproduction from root with a **new authorized clock/output root** (scripts reserve browser attempt folders, do not reuse completed clocks/profiles):

```sh
# Reuse local deps, or install pinned dependency-only versions into the new root.
python experiments/foundation_runtime/benchmark.py native
python experiments/foundation_runtime/benchmark.py export
python experiments/foundation_runtime/benchmark.py startup --device cpu
python experiments/foundation_runtime/benchmark.py startup --device mps
node experiments/foundation_runtime/browser.mjs wasm NEW_ATTEMPT
node experiments/foundation_runtime/browser.mjs webgpu NEW_ATTEMPT
python experiments/foundation_runtime/verify.py
python -m pytest -q experiments/foundation_runtime/test_runtime.py
node experiments/foundation_runtime/test_browser.mjs
```

Supervise long commands with `python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds <bound> <unique_job> ...`. The static server binds127.0.0.1 only; model/runtime/fixtures are local; external name resolution is blocked; browser uses a fresh owned profile and no CDN assets. Session closure and supervisor cleanup terminate only owned processes.

**For another browser/device:**set the installed Chrome-compatible executable in `browser.mjs`, use a fresh run root/profile and run both providers independently. For manual Safari/Firefox, serve the exact assets in the runner map from a local secure context with COOP same-origin/COEP require-corp and application/wasm MIME; visit the probe, run `await runStudy('wasm')`, then a fresh page `await runStudy('webgpu')`, save returned JSON and node-placement logs. Require the same tolerances/masks/calls and inspect actual adapter/fallback. If no adapter, WebGPU unknown for that device; do not force a software adapter and call it GPU success. Safari/Firefox/mobile/Windows/Android have **not** been benchmarked. Local tooling availability no longer blocks this machine, but production compatibility across those environments remains open.

## 7. Verification and handoff

Independent `verify.py` checks F03 completion/output hashes, unchanged incumbent/policy, ONNX identity, raw medians/coverage conservation, fixture errors, exact provider logs/fallback status and downloaded runtime-byte identities. Focused Python tests2 passed; Node assertion self-check passed. Application+F01/F02/F03/F04 regression **193 passed,140 warnings,2 subtests**,110.38s; known TorchScript/Python compatibility warnings remain. No original scanner source changed. Final process/hash/clock evidence in completion file.

**Handoff for review, not automatic B01:**retain v006. Local-browser deployment of this small model is realistic on the measured Apple WebGPU setup; download/runtime overhead, CPU responsiveness, cross-browser/device support and real biological reliability remain separate concerns. Missing optional browser evidence is not the current blocker. F03's independent-evidence/provenance limitation is more urgent than deployment architecture. Before any fit, freeze common prospective B01–B03 new-fit roles/claims and review the conditional F03 B02 mining contrast. First conventional training question, if separately authorized after that review: normalization alone with unchanged activation/data/update budget, not a bundle with binary heads. No user input is needed to retain/verify existing software; target species, validation source/access history and acceptable browser/device/download/latency budgets need user decisions.
