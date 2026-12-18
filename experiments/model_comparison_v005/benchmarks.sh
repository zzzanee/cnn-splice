#!/usr/bin/env bash
# Fixed serial matrices; individual bounded jobs retain every partial request.
set -u
run() {
  trial=$1; device=$2; seconds=$3
  seconds=$(python3 -c "from datetime import datetime,timezone; import os; end=datetime.fromisoformat(os.environ.get('CNN_SPLICE_DEADLINE_UTC','2026-12-17T19:40:39+00:00')).timestamp()-180; print(max(0,min($seconds,int(end-datetime.now(timezone.utc).timestamp()))))")
  if [ "$seconds" -le 0 ]; then return 1; fi
  python3 -u experiments/model_comparison_v005/job.py --name "timing_${trial}_${device}" --seconds "$seconds" \
    python3 -u experiments/model_comparison_v005/benchmark.py --trial "$trial" --device "$device" || true
}
case "${1:-}" in
  mps)
    for trial in residual_s42 attention_s42 dense_residual_s42 unet_s42 transformer_s42; do run "$trial" mps 240 || break; done
    run splicebert_s42 mps 1200 || exit 0
    run splicebert510_s42 mps 1800 || exit 0
    ;;
  cpu-fast)
    for trial in residual_s42 attention_s42 dense_residual_s42 unet_s42 transformer_s42; do run "$trial" cpu 420 || break; done
    ;;
  cpu-bert)
    for trial in splicebert_s42 splicebert510_s42; do run "$trial" cpu 480 || break; done
    ;;
  *) echo 'Use mps, cpu-fast or cpu-bert' >&2; exit 2;;
esac
