# Fresh, local-only F04 replay

**Requires a separately authorized session/deadline.** Do not reset this session's completed clock, overwrite its outputs, run training or open test outcomes. The commands below create a fresh workspace, copying only small source/evidence files and linking immutable existing resources; no model/data copies or downloads. Existing dependency directories must be available. These instructions were source-reviewed; the full second workspace replay was not executed during F04 (the individual commands/probes were).

```sh
SOURCE=/absolute/path/to/cnn-splice
REPLAY=/absolute/path/to/a/NEW_f04_replay
# REPLAY must not already exist. SOURCE must contain the verified local ignored artifacts.
mkdir "$REPLAY" || exit 1
mkdir "$REPLAY/results"
cp -R "$SOURCE/experiments" "$REPLAY/experiments"
ln -s "$SOURCE/scripts" "$REPLAY/scripts"
ln -s "$SOURCE/data" "$REPLAY/data"
for p in "$SOURCE"/results/*; do
  [ "$(basename "$p")" = foundation_runtime ] || ln -s "$p" "$REPLAY/results/$(basename "$p")"
done
mkdir "$REPLAY/results/foundation_runtime"
ln -s "$SOURCE/results/foundation_runtime/python_deps" "$REPLAY/results/foundation_runtime/python_deps"
ln -s "$SOURCE/results/foundation_runtime/browser_deps" "$REPLAY/results/foundation_runtime/browser_deps"
cd "$REPLAY" || exit 1
export PYTHONDONTWRITEBYTECODE=1
# Set this to the separately authorized absolute UTC deadline, never extend it on retry.
export AUTHORIZED_DEADLINE=YYYY-MM-DDTHH:MM:SS+00:00
python - <<'PY'
import datetime,json,os,time,pathlib
now=time.time(); deadline=datetime.datetime.fromisoformat(os.environ['AUTHORIZED_DEADLINE']).timestamp()
assert now<deadline<=now+7200, 'F04 <=2h; use earlier global/stage deadline'
p=pathlib.Path('results/foundation_runtime/clock.json'); assert not p.exists()
p.write_text(json.dumps(dict(start_epoch=now,deadline_epoch=deadline,heavy_stop_epoch=deadline-1500,
    remaining_at_record=deadline-now,recorded_monotonic=time.monotonic()),indent=2)+'\n')
PY
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 480 native python experiments/foundation_runtime/benchmark.py native
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 180 export python experiments/foundation_runtime/benchmark.py export
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 240 wasm node experiments/foundation_runtime/browser.mjs wasm profile
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 180 webgpu node experiments/foundation_runtime/browser.mjs webgpu profile
```

The `profile` attempt suffixes match the evidence verifier's provider-log paths; those directories are fresh in this workspace. Then:

```sh
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 120 verify python experiments/foundation_runtime/verify.py
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 120 tests python -m pytest -q experiments/foundation_runtime/test_runtime.py
python experiments/foundation_data/supervise.py --stage foundation_runtime --seconds 30 js_tests node experiments/foundation_runtime/test_browser.mjs
```

Stop immediately on invalid parity/provider/source checks; preserve failures and do not relax tolerance. Retain the original recipe unless a separately authorized study changes it. Inspect all owned job PIDs/guards and Chrome `--user-data-dir` paths at completion; the runner sends Browser.close and supervisor kills only owned process groups. Fresh reports must state actual hardware/providers, medians, startup scope and memory limits.

If local dependencies are missing, with separate dependency-install permission use isolated versions: `onnx==1.24.0`, `onnxruntime==1.32.0`, `ml_dtypes==0.7.0`, `onnxruntime-web@1.23.2`; preserve npm lockfile/environment identities. The measured environment used Python3.14.10/Torch2.15.0 and Node26.11.1. No browser automation package or browser download is required; the executable path in `browser.mjs` must match the local Chrome installation. A different toolchain is a new compatibility measurement, not automatically equivalent.

## Manual browser/device check

The static route map, MIME/COOP/COEP/CSP headers and loopback server are explicit in `browser.mjs`. Serve exactly those local assets—no CDN runtime or model URL. In a fresh local secure page, run `await runStudy('wasm')`, save its JSON and provider-placement log; reload fresh and run `await runStudy('webgpu')`. Verify masks/coordinates/calls and tolerance before interpreting timing. Require actual WebGPU node placement and a non-fallback adapter. If WebGPU API/adapter is absent or a node cannot be placed, save the exact error; that device's GPU result is unknown/unsupported, not a model-wide failure. Do not infer Safari/Firefox/mobile feasibility from Chrome or force software fallback into a GPU claim.
