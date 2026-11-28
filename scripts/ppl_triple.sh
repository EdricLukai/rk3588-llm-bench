#!/bin/bash
# ppl_triple.sh - accuracy collection: three tiers, one shared token stream, PPL + logit dumps
#
# Caliber (must stay identical between tracks, otherwise the numbers are not comparable):
#   - one shared token id file (datasets/tokens_en.txt), chunk = 512, non-overlapping
#   - per chunk only positions [n_ctx/2, n_ctx-1) are scored -> 255 positions per chunk
#   - NPU side: ppl_npu (RKLLM_INFER_GET_LOGITS, raw logits) with --save-logits
#   - CPU side: llama.cpp perplexity native caliber, --save-all-logits for the same layout
#
# Steps (select with STEPS, default "ref q4km npu"):
#   ref   FP16 baseline on CPU       (llama-perplexity, GGUF f16)
#   q4km  q4_k_m CPU baseline        (llama-perplexity)
#   npu   NPU tiers from NPU_TIERS   (self_w8a8 / self_w8a8_g256 by default)
#
# Output: results/accuracy/*.log + dumps/*.bin  (a single dump is ~1.5 GB, see PITFALLS.md)
#
# Downstream: scripts/kl_ppl_compare.py pairs one NPU dump with one llama.cpp dump and reports
# PPL, KLD and top-1 agreement; bin/kl_bins_compare (C++ port) does the same without numpy.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$HERE/.." && pwd)}"
# shellcheck source=../configs/env.sh
[ -f "$PROJECT_ROOT/configs/env.sh" ] && . "$PROJECT_ROOT/configs/env.sh"
cd "$PROJECT_ROOT" || exit 1

FREQ=${FREQ:-${RK3588_FREQ:-/usr/local/sbin/rk3588-freq}}
CACHE=${CACHE:-${RK3588_CACHE:-/usr/local/sbin/rk3588-cache}}
LLAMA=${LLAMA_BIN:-${LLAMA_BIN_DIR:-$PROJECT_ROOT/bin}}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
TOKENS=${TOKENS_FILE:-$PROJECT_ROOT/datasets/tokens_en.txt}
CORPUS=${CORPUS_FILE:-$PROJECT_ROOT/datasets/corpus_en.txt}
N_CTX=${N_CTX:-512}
THREADS=${THREADS:-8}
CPU_SET=${CPU_SET:-4-7}
STEPS=${STEPS:-"ref q4km npu"}
NPU_TIERS=${NPU_TIERS:-"self_w8a8 self_w8a8_g256"}
PPN=${PPN:-${BIN_DIR:-$PROJECT_ROOT/bin}/ppl_npu}

LOGDIR=${LOGDIR:-${RESULT_DIR:-$PROJECT_ROOT/results}/accuracy}
DUMP=${DUMP_DIR:-$PROJECT_ROOT/dumps}
mkdir -p "$LOGDIR" "$DUMP"

export LD_LIBRARY_PATH="$LLAMA:${LD_LIBRARY_PATH:-}"

npu_model() {
  case "$1" in
    w8a8)           echo "${MODEL_NPU_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_w8a8_rk3588.rkllm}" ;;
    self_w8a8)      echo "${MODEL_NPU_SELF_W8A8:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_rk3588.rkllm}" ;;
    self_w8a8_g256) echo "${MODEL_NPU_SELF_W8A8_G256:-$MODELS_DIR/Qwen2.5-1.5B-Instruct_self_w8a8_g256_rk3588.rkllm}" ;;
    *) return 1 ;;
  esac
}

echo "=== start $(date -Is) ==="
echo "=== pin clocks ==="
sudo -n $FREQ lock "${CPU_KHZ:-}" "${NPU_HZ:-}" "${DMC_HZ:-}" | sed 's/^/[lock] /'
sudo -n $CACHE | sed 's/^/[cache] /'

for S in $STEPS; do
  case "$S" in
    ref)
      echo "=== R1: FP16 baseline (CPU, GGUF f16) ==="
      taskset -c "$CPU_SET" "$LLAMA/llama-perplexity" \
        -m "${MODEL_CPU_F16:-$MODELS_DIR/Qwen2.5-1.5B-Instruct-f16.gguf}" \
        -f "$CORPUS" -c $N_CTX -t $THREADS -tb $THREADS \
        --save-all-logits "$DUMP/fp16_logits.bin" > "$LOGDIR/ppl_cpu_f16.log" 2>&1
      echo "R1 exit=$?"
      ;;
    q4km)
      echo "=== R0: q4_k_m reference (CPU) ==="
      taskset -c "$CPU_SET" "$LLAMA/llama-perplexity" \
        -m "${MODEL_CPU_Q4KM:-$MODELS_DIR/qwen2.5-1.5b-instruct-q4_k_m.gguf}" \
        -f "$CORPUS" -c $N_CTX -t $THREADS -tb $THREADS \
        --save-all-logits "$DUMP/q4km_logits.bin" > "$LOGDIR/ppl_cpu_q4km.log" 2>&1
      echo "R0 exit=$?"
      ;;
    npu)
      for T in $NPU_TIERS; do
        M=$(npu_model "$T") || { echo "[FATAL] unknown tier: $T"; exit 2; }
        [ -f "$M" ] || { echo "[FATAL] model missing: $M"; exit 2; }
        echo "=== NPU tier: $T ==="
        sudo -n $CACHE > /dev/null
        "$PPN" "$M" "@$TOKENS" $N_CTX --save-logits "$DUMP/${T}_logits.bin" \
          > "$LOGDIR/ppl_npu_${T}.log" 2>&1
        echo "$T exit=$?"
        tail -8 "$LOGDIR/ppl_npu_${T}.log"
      done
      ;;
    *)
      echo "[warn] unknown step: $S"
      ;;
  esac
done

sudo -n $FREQ unlock | sed 's/^/[unlock] /'
echo "=== ALL DONE $(date -Is) ==="
md5sum "$DUMP"/*.bin 2>/dev/null || true
ls -l "$DUMP"/*.bin 2>/dev/null || true
: # the dump listing above is informational; a partial dump set is not a script error
