#!/usr/bin/env bash
# configs/env.sh - global configuration for the benchmark scripts.
# Sourced by every script under scripts/. Export-only: this file has no side effects.
# Anything can be overridden from the caller's environment or by exporting before sourcing.

# ---------------- project layout ----------------
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODELS_DIR="${MODELS_DIR:-${PROJECT_ROOT}/models}"
export DATASETS_DIR="${DATASETS_DIR:-${PROJECT_ROOT}/datasets}"
export RESULT_DIR="${RESULT_DIR:-${PROJECT_ROOT}/results}"
export LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
export DUMP_DIR="${DUMP_DIR:-${PROJECT_ROOT}/dumps}"
export BIN_DIR="${BIN_DIR:-${PROJECT_ROOT}/bin}"

export MATRIX_OUT="${MATRIX_OUT:-${RESULT_DIR}/matrix}"
export DMC_OUT="${DMC_OUT:-${RESULT_DIR}/dmc_sweep}"

# ---------------- clock / cache helpers on the board ----------------
# Both need root; call them through sudo. They are installed by `make install-helpers`
# (or `install -m755 src/rk3588-* /usr/local/sbin/`); override to run them in place.
export RK3588_FREQ="${RK3588_FREQ:-/usr/local/sbin/rk3588-freq}"
export RK3588_CACHE="${RK3588_CACHE:-/usr/local/sbin/rk3588-cache}"

# ---------------- CPU reference stack ----------------
# Directory holding llama-perplexity / llama-bench built from llama.cpp.
export LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-${HOME}/llama.cpp/build/bin}"

# ---------------- models ----------------
# Everything lives under MODELS_DIR; nothing is committed to git.
export MODEL_MAIN="${MODEL_MAIN:-Qwen2.5-1.5B-Instruct}"

# NPU artifacts (RKLLM .rkllm). Naming differs per conversion route, so each tier
# has its own override - check the real filenames on the board before the first run.
export MODEL_NPU_W8A8="${MODEL_NPU_W8A8:-${MODELS_DIR}/${MODEL_MAIN}_w8a8_rk3588.rkllm}"
export MODEL_NPU_SELF_W8A8="${MODEL_NPU_SELF_W8A8:-${MODELS_DIR}/${MODEL_MAIN}_self_w8a8_rk3588.rkllm}"
export MODEL_NPU_SELF_W8A8_G256="${MODEL_NPU_SELF_W8A8_G256:-${MODELS_DIR}/${MODEL_MAIN}_self_w8a8_g256_rk3588.rkllm}"

# CPU reference artifacts (GGUF).
export MODEL_CPU_Q4KM="${MODEL_CPU_Q4KM:-${MODELS_DIR}/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
export MODEL_CPU_F16="${MODEL_CPU_F16:-${MODELS_DIR}/${MODEL_MAIN}-f16.gguf}"

# ---------------- quantization (host-side rkllm conversion) ----------------
export QUANT_DTYPE="${QUANT_DTYPE:-w8a8 self_w8a8 self_w8a8_g256}"   # space separated, drives the NPU tier list
export TARGET_PLATFORM="${TARGET_PLATFORM:-rk3588}"
export NUM_NPU_CORE="${NUM_NPU_CORE:-3}"        # RK3588 has three NPU cores
export CALIB_JSON="${CALIB_JSON:-${PROJECT_ROOT}/configs/calib/data_quant.json}"

# ---------------- token stream ----------------
# Format documented in datasets/README.md. One shared stream per accuracy campaign.
export TOKENS_FILE="${TOKENS_FILE:-${DATASETS_DIR}/tokens_en.txt}"
export N_CTX="${N_CTX:-512}"

# ---------------- clock values used by the sweep scripts ----------------
# These are the RK3588 hardware maximum operating points (A76 policy max, DMC OPP, NPU
# OPP), i.e. the values the clock lock pins to. They are board constants, not measured
# results - no throughput / accuracy figure of any run belongs in this repository.
export CPU_KHZ="${CPU_KHZ:-2304000}"
export NPU_HZ="${NPU_HZ:-1000000000}"
export DMC_HZ="${DMC_HZ:-2112000000}"
export DMC_LEVELS="${DMC_LEVELS:-528000000 1068000000 1560000000 2112000000}"

# ---------------- acquisition shape ----------------
export PROMPTS="${PROMPTS:-128 512 1024}"
export GENS="${GENS:-64 256}"
export RUNS="${RUNS:-3}"
# Output filename suffix. Keeps batches apart; never overwrite an old batch.
export RUN_SUFFIX="${RUN_SUFFIX:-base}"

# ---------------- board access ----------------
# Placeholders on purpose. Fill in locally, or export BOARD_HOST/BOARD_USER in your
# own shell profile - do not commit real addresses or accounts.
export BOARD_HOST="${BOARD_HOST:-CHANGE_ME_BOARD_ADDRESS}"
export BOARD_USER="${BOARD_USER:-CHANGE_ME_USER}"

# ---------------- python environment (host side) ----------------
# Only used by the conversion / export helpers; the scripts here are stdlib-only.
export ENV_NAME="${ENV_NAME:-rkllm}"
export PY_VER="${PY_VER:-3.10}"
