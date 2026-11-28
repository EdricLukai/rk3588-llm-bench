#!/bin/bash
# dmc_sweep.sh - DDR (DMC) frequency sweep, everything else pinned
#
# CPU / NPU / GPU clocks stay at their top value; only the memory controller frequency is
# stepped, so the slope tells you how bandwidth-bound each track is. NPU track is expanded
# over the quantization tier list (QUANT_DTYPE), CPU track is the q4_k_m GGUF.
#
# Fixed operating point: prompt 512 / gen 128 / 3 runs per cell / page cache dropped before
# each step / 20 s idle between steps / fully serial.
#
# Output: results/dmc_sweep/{MHZ}_npu-{tier}_{RUN_SUFFIX}.log
#         results/dmc_sweep/{MHZ}_cpu_{RUN_SUFFIX}.log
#         results/dmc_sweep/{MHZ}_thermal_{before,after}_{RUN_SUFFIX}.txt
#         results/dmc_sweep/{MHZ}_thermal_trace_{RUN_SUFFIX}.txt
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=../configs/env.sh
[ -f "$PROJECT_ROOT/configs/env.sh" ] && . "$PROJECT_ROOT/configs/env.sh"

OUT=${DMC_OUT:-$PROJECT_ROOT/results/dmc_sweep}
mkdir -p "$OUT"
FREQ=${FREQ:-${RK3588_FREQ:-/usr/local/sbin/rk3588-freq}}
CACHE=${CACHE:-${RK3588_CACHE:-/usr/local/sbin/rk3588-cache}}
BENCH_NPU=${BENCH_NPU:-${BIN_DIR:-$PROJECT_ROOT/bin}/bench_npu}
LLAMA_BENCH=${LLAMA_BENCH:-${LLAMA_BIN_DIR:-$PROJECT_ROOT/bin}/llama-bench}
TOK=${TOKENS_FILE:-$PROJECT_ROOT/datasets/tokens_en.txt}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
M_CPU=${M_CPU:-${MODEL_CPU_Q4KM:-$MODELS_DIR/qwen2.5-1.5b-instruct-q4_k_m.gguf}}
P_LEN=${P_LEN:-512}
N_LEN=${N_LEN:-128}
RUNS=${RUNS:-3}
RUN_SUFFIX=${RUN_SUFFIX:-dmc}
DMC_LEVELS=${DMC_LEVELS:-528000000 1068000000 1560000000 2112000000}
QUANTS=${QUANT_DTYPE:-w8a8 self_w8a8 self_w8a8_g256}

npu_model() {
  case "$1" in
    w8a8)           echo "${MODEL_NPU_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_w8a8_rk3588.rkllm}" ;;
    self_w8a8)      echo "${MODEL_NPU_SELF_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_rk3588.rkllm}" ;;
    self_w8a8_g256) echo "${MODEL_NPU_SELF_W8A8_G256:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_g256_rk3588.rkllm}" ;;
    *) return 1 ;;
  esac
}

for Q in $QUANTS; do
  M=$(npu_model "$Q") || { echo "[sweep] FATAL unknown tier: $Q (known: w8a8 self_w8a8 self_w8a8_g256)"; exit 2; }
  [ -f "$M" ] || { echo "[sweep] FATAL model missing: $M"; exit 2; }
done
[ -f "$M_CPU" ] || { echo "[sweep] FATAL CPU model missing: $M_CPU"; exit 2; }
[ -f "$TOK" ]   || { echo "[sweep] FATAL token set missing: $TOK"; exit 2; }

echo "[sweep] start $(date '+%F %T')  quants: $QUANTS  suffix: $RUN_SUFFIX  runs: $RUNS"
for DMC in $DMC_LEVELS; do
  TAG=$((DMC/1000000))
  echo "[sweep] ===== DMC=${TAG}MHz ====="
  # CPU and NPU stay at the operating point from env.sh; only the memory controller steps.
  sudo -n $FREQ lock "${CPU_KHZ:-}" "${NPU_HZ:-}" "$DMC" | sed 's/^/[lock] /'
  sudo -n $CACHE | sed 's/^/[cache] /'
  echo "[sweep] --- thermal before ---"
  sudo -n $FREQ status | tail -9 | tee "$OUT/${TAG}_thermal_before_${RUN_SUFFIX}.txt"
  ( while true; do
      printf '%s ' "$(date '+%H:%M:%S')"
      for z in /sys/class/thermal/thermal_zone*; do printf '%s ' "$(( $(cat $z/temp) / 1000 ))"; done
      echo
      sleep 2
    done ) > "$OUT/${TAG}_thermal_trace_${RUN_SUFFIX}.txt" 2>/dev/null &
  TPID=$!
  for Q in $QUANTS; do
    TL=${TAG}_npu-${Q}_${RUN_SUFFIX}
    echo "[sweep] --- NPU track ($Q) ---"
    "$BENCH_NPU" "$(npu_model "$Q")" "$TOK" $P_LEN $N_LEN $RUNS > "$OUT/${TL}.log" 2>&1
    grep -E 'MEDIAN_JSON|prefill =|decode  =|TTFT' "$OUT/${TL}.log" | sed 's/^/[npu] /'
  done
  CL=${TAG}_cpu_${RUN_SUFFIX}
  echo "[sweep] --- CPU track ---"
  "$LLAMA_BENCH" -m "$M_CPU" -p $P_LEN -n $N_LEN -r $RUNS > "$OUT/${CL}.log" 2>&1
  grep -E '\| *pp[0-9]+|\| *tg[0-9]+' "$OUT/${CL}.log" | sed 's/^/[cpu] /'
  kill $TPID 2>/dev/null
  echo "[sweep] --- thermal after ---"
  sudo -n $FREQ status | tail -9 | tee "$OUT/${TAG}_thermal_after_${RUN_SUFFIX}.txt"
  sleep 20
done
sudo -n $FREQ unlock | sed 's/^/[unlock] /'
echo "[sweep] done $(date '+%F %T')  -> $OUT"
