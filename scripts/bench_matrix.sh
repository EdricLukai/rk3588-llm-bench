#!/bin/bash
# bench_matrix.sh - throughput matrix: prompt length x gen length x track (npu/cpu), 3 runs per cell
#
# Dimensions (override with env): PROMPTS="128 512 1024"  GENS="64 256"  RUNS=3
# NPU track is expanded over a quantization tier list, driven by QUANT_DTYPE (space separated):
#   QUANT_DTYPE="w8a8"                              # single tier only
#   QUANT_DTYPE="self_w8a8 self_w8a8_g256"          # subset
# Fixed during the whole run: CPU / NPU / DMC clocks pinned, page cache dropped before every cell,
# median of RUNS taken per configuration, single token stream shared by both tracks, fully serial.
#
# Output: results/matrix/p{P}_n{N}_npu-{tier}_{RUN_SUFFIX}.log
#         results/matrix/p{P}_n{N}_cpu_{RUN_SUFFIX}.log
#         results/matrix/matrix_thermal_trace_{RUN_SUFFIX}.txt
# RUN_SUFFIX keeps every batch isolated: an existing file is never overwritten unexpectedly.
#
# Tag semantics inside each *.log, parsed by bench_npu from the model file name actually loaded:
#   quant         tier: w8a8 (vendor pre-converted) / self_w8a8 (locally converted)
#                       / self_w8a8_g256 (locally converted, group size 256)
#   quant_source  vendor | self
#   weight_dtype  W8A8 | W8A8_G256
#   group_size    0 | 256
# Aggregation uses the same column names, see scripts/quant_track_summary.py.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=../configs/env.sh
[ -f "$PROJECT_ROOT/configs/env.sh" ] && . "$PROJECT_ROOT/configs/env.sh"

OUT=${MATRIX_OUT:-$PROJECT_ROOT/results/matrix}
mkdir -p "$OUT"
FREQ=${FREQ:-${RK3588_FREQ:-/usr/local/sbin/rk3588-freq}}
CACHE=${CACHE:-${RK3588_CACHE:-/usr/local/sbin/rk3588-cache}}
BENCH_NPU=${BENCH_NPU:-${BIN_DIR:-$PROJECT_ROOT/bin}/bench_npu}
LLAMA_BENCH=${LLAMA_BENCH:-${LLAMA_BIN_DIR:-$PROJECT_ROOT/bin}/llama-bench}
TOK=${TOKENS_FILE:-$PROJECT_ROOT/datasets/tokens_en.txt}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
M_CPU=${M_CPU:-${MODEL_CPU_Q4KM:-$MODELS_DIR/qwen2.5-1.5b-instruct-q4_k_m.gguf}}
PROMPTS=${PROMPTS:-128 512 1024}
GENS=${GENS:-64 256}
RUNS=${RUNS:-3}
RUN_SUFFIX=${RUN_SUFFIX:-matrix}
QUANTS=${QUANT_DTYPE:-w8a8 self_w8a8 self_w8a8_g256}

npu_model() {
  case "$1" in
    w8a8)           echo "${MODEL_NPU_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_w8a8_rk3588.rkllm}" ;;
    self_w8a8)      echo "${MODEL_NPU_SELF_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_rk3588.rkllm}" ;;
    self_w8a8_g256) echo "${MODEL_NPU_SELF_W8A8_G256:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_g256_rk3588.rkllm}" ;;
    *) return 1 ;;
  esac
}

# Pre-flight: every requested tier and both track models must exist, otherwise abort before
# touching the clock - a half finished matrix is worse than no matrix.
for Q in $QUANTS; do
  M=$(npu_model "$Q") || { echo "[matrix] FATAL unknown tier: $Q (known: w8a8 self_w8a8 self_w8a8_g256)"; exit 2; }
  [ -f "$M" ] || { echo "[matrix] FATAL model missing: $M"; exit 2; }
done
[ -f "$M_CPU" ] || { echo "[matrix] FATAL CPU model missing: $M_CPU"; exit 2; }
[ -f "$TOK" ]   || { echo "[matrix] FATAL token set missing: $TOK"; exit 2; }
[ -x "$BENCH_NPU" ] || { echo "[matrix] FATAL bench_npu not built: $BENCH_NPU"; exit 2; }

echo "[matrix] start $(date '+%F %T')  quants: $QUANTS  suffix: $RUN_SUFFIX  runs: $RUNS"
sudo -n $FREQ lock "${CPU_KHZ:-}" "${NPU_HZ:-}" "${DMC_HZ:-}" | sed 's/^/[lock] /'

( while true; do
    printf '%s ' "$(date '+%H:%M:%S')"
    for z in /sys/class/thermal/thermal_zone*; do printf '%s ' "$(( $(cat $z/temp) / 1000 ))"; done
    echo; sleep 5
  done ) > "$OUT/matrix_thermal_trace_${RUN_SUFFIX}.txt" 2>/dev/null &
TPID=$!

for P in $PROMPTS; do
  for N in $GENS; do
    for Q in $QUANTS; do
      TAG=p${P}_n${N}_npu-${Q}_${RUN_SUFFIX}
      echo "[matrix] ===== $TAG ====="
      sudo -n $CACHE > /dev/null
      "$BENCH_NPU" "$(npu_model "$Q")" "$TOK" $P $N $RUNS > "$OUT/${TAG}.log" 2>&1
      grep -E 'MEDIAN_JSON' "$OUT/${TAG}.log" | sed 's/^/[res] /'
    done
    TAG=p${P}_n${N}_cpu_${RUN_SUFFIX}
    echo "[matrix] ===== $TAG ====="
    sudo -n $CACHE > /dev/null
    "$LLAMA_BENCH" -m "$M_CPU" -p $P -n $N -r $RUNS > "$OUT/${TAG}.log" 2>&1 &
    PID=$!
    PEAK=0
    while kill -0 $PID 2>/dev/null; do
      v=$(awk '/VmHWM/{print $2}' /proc/$PID/status 2>/dev/null)
      if [ -n "${v:-}" ] && [ "$v" -gt "$PEAK" ]; then PEAK=$v; fi
      sleep 0.5
    done
    wait $PID
    # peak RSS is sampled from outside so that the CPU track reports memory the same way
    # the NPU track does (ru_maxrss of the child process)
    echo "[mem] peak_rss_kb=$PEAK" >> "$OUT/${TAG}.log"
    grep -E '^\| qwen2' "$OUT/${TAG}.log" | sed 's/^/[res] /'
    echo "[res] peak_rss_kb=$PEAK"
  done
done

kill $TPID 2>/dev/null
sudo -n $FREQ unlock | sed 's/^/[unlock] /'
echo "[matrix] done $(date '+%F %T')  -> $OUT"
