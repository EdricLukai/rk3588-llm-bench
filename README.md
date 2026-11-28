# rk3588-llm-bench

Tooling to deploy and evaluate a quantized LLM on an RK3588 board: convert Qwen2.5-1.5B to
`.rkllm` in three quantization tiers, measure throughput on the NPU and on the CPU, and measure
accuracy (PPL, KLD, top-1 agreement) with both engines on one shared token stream.

The point of the repository is the *method*: fixed clocks, dropped caches, defined chunk geometry,
and a written record of which numbers may be compared with which.

> **This repository ships no measured results.** There are no throughput, PPL, KLD, latency or
> temperature figures anywhere in it, and no evaluation corpus. Evaluation data from the original
> project is not published — see `datasets/README.md` for why.

## What is measured

| Track | Engine | Tiers |
|---|---|---|
| NPU throughput | RKLLM runtime (`src/bench_npu.cpp`) | vendor w8a8, self-converted w8a8, self-converted w8a8-g256 |
| CPU throughput | llama.cpp `llama-bench` | q4_k_m GGUF |
| Accuracy | `ppl_npu` + `llama-perplexity` | PPL, KLD, top-1 / top-5 agreement |

The three tracks are deliberately kept apart. `METHOD.md` defines each one and states explicitly
which pairs may be put in the same table; `PITFALLS.md` lists the nine failures that produced
plausible-looking but wrong results on real hardware.

## Hardware and scope

- Board: RK3588 (Orange Pi 5 Plus class), 16 GB, three-core NPU, aarch64 Ubuntu 22.04.
- Model: Qwen2.5-1.5B-Instruct, 8-bit weight/activation quantization, optional group size 256.
- Everything is built and run **natively on the board**. The conversion toolkit runs on an x86_64
  host; nothing else needs a second machine.
- Out of scope: multi-board scaling, training, serving, and any vendor-specific calibration
  service. Throughput here is single-request, single-stream, one board.

## Layout

```
rk3588-llm-bench/
├── README.md              this file
├── ENV.md                 two-machine setup, version discovery, pre-flight checklist
├── METHOD.md              definition of the three evaluation tracks
├── PITFALLS.md            nine failure modes: symptom / cause / handling
├── Makefile               native aarch64 build (bench_npu, ppl_npu, kl_bins_compare)
├── configs/
│   └── env.sh             single configuration entry point (paths, tiers, clock targets)
├── src/
│   ├── bench_npu.cpp      NPU throughput harness (RKLLMPerfStat + wall-clock TTFT)
│   ├── ppl_npu.cpp        NPU PPL / logit dump (chunk geometry matches llama.cpp)
│   ├── kl_bins_compare.cpp  PPL/KLD/top-1 from two dumps, no Python dependency
│   ├── rk3588-freq        clock helper: lock | unlock | status
│   └── rk3588-cache       page-cache drop helper
├── scripts/
│   ├── bench_matrix.sh    prompt x gen x tier matrix, 3 runs per cell
│   ├── dmc_sweep.sh       DDR frequency sweep, everything else pinned
│   ├── ppl_triple.sh      accuracy collection across tiers (PPL + logit dumps)
│   ├── quant_track_summary.py  matrix / sweep logs -> csv + json
│   ├── dmc_summary.py     sweep-only view (reuses the summary parser)
│   ├── kl_ppl_compare.py  KL divergence / top-1 from two dumps (numpy)
│   └── export_token_ids.py    corpus -> token id stream (run on the x86 host)
└── datasets/
    └── README.md          token file format and how to generate your own
```

Build outputs go to `bin/`, logs to `results/`, logit dumps to `dumps/`. Only source is tracked.

## Quick start

Five steps; `ENV.md` has the detail behind each.

```bash
# 0. edit paths once
$EDITOR configs/env.sh                  # PROJECT_ROOT, MODELS_DIR, tiers, clock targets

# 1. environment: runtime header + lib, then verify
make check-env                          # g++ / rkllm.h / librkllmrt.so

# 2. get models: fp16 -> .rkllm per tier (x86 host), plus the GGUF for the CPU track
#    see ENV.md §4; expected names are listed in PITFALLS §7
#    and generate a token stream: scripts/export_token_ids.py (x86 host)

# 3. build
make                                    # -> bin/bench_npu bin/ppl_npu bin/kl_bins_compare

# 4. pin clocks and drop caches (needs root; the helpers go to /usr/local/sbin)
sudo make install-helpers && sudo rk3588-freq lock && rk3588-freq status

# 5. run a matrix (inside tmux - a dropped SSH session must not kill the batch)
tmux new -s bench
bash scripts/bench_matrix.sh            # results/matrix/*.log
python3 scripts/quant_track_summary.py --suffix matrix
```

Accuracy and memory-bandwidth tracks:

```bash
bash scripts/ppl_triple.sh              # results/accuracy/*.log + dumps/*.bin
python3 scripts/kl_ppl_compare.py dumps/fp16_logits.bin dumps/self_w8a8_logits.bin w8a8 out.json
bash scripts/dmc_sweep.sh               # DDR sweep, all other clocks pinned
python3 scripts/dmc_summary.py --suffix dmc
```

`RUN_SUFFIX` keeps batches apart; no script overwrites an existing log. Re-measuring means a new
suffix, not an edit.

## Requirements

Board: aarch64 Ubuntu 22.04, `g++ >= 11`, `cmake`, RKLLM runtime matching the converted model
version, NPU driver, root for clock and cache control. Host: Python 3.10 + RKLLM-Toolkit and
`transformers` for conversion and tokenisation. Exact commands and the version baseline are in
`ENV.md`.

## License

MIT — see [LICENSE](LICENSE). The RKLLM runtime, the NPU driver and the model weights are not
covered by this license and keep their own terms; nothing from those packages is redistributed
here. Converted weights remain subject to the licence of the original checkpoint.
*（内容由AI生成，仅供参考）*
