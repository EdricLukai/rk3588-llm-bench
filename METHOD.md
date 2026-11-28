# METHOD

How the three evaluation tracks are defined, and why each definition is written down so
explicitly: the numbers from different tracks are **not** interchangeable. Mixing them — even
within one table — produces comparisons that look reasonable and mean nothing.

```
track A  NPU throughput     vendor w8a8 | self w8a8 | self w8a8-g256      (RKLLM runtime)
track B  CPU throughput     q4_k_m GGUF                                  (llama.cpp)
track C  accuracy           PPL / KLD / top-1 agreement                  (both engines, one corpus)
```

Track A and track B share the same prompt/gen grid and the same physical machine state; track C
uses fixed chunk geometry instead of a grid. Never compare a tok/s from A with a tok/s from B
without saying so, and never fold the official KLD calibration into the same column as a
self-measured KLD.

## 0. Machine state for every measurement

Set these once per batch, verify them, and keep them for the whole batch. A run that silently
drifted back to `schedutil` is not a slow run, it is a different experiment.

| Item | Setting | How |
|---|---|---|
| CPU governor | `performance`, min = max | `rk3588-freq lock` |
| NPU devfreq | `performance`, min = max | `rk3588-freq lock` |
| DMC (DDR) | top OPP, or the level under test | `rk3588-freq lock` / `dmc_sweep.sh` |
| Page cache | dropped before **every** cell | `rk3588-cache` |
| Concurrency | strictly serial, one track at a time | the scripts are single-threaded drivers |
| Long runs | inside `tmux` | an SSH drop must not kill a 40-minute matrix |

`rk3588-freq status` prints the four clock domains plus the thermal zones and is the artefact to
keep: paste it into the batch log before and after. `bench_matrix.sh` also samples all thermal
zones every 5 s into `matrix_thermal_trace_<suffix>.txt`, `dmc_sweep.sh` every 2 s. Those traces
are the only evidence that a batch was run inside the intended thermal envelope.

Each cell is preceded by a cache drop because a warm page cache changes decode throughput enough
to matter, and the effect accumulates as the matrix runs — the last cells would otherwise look
better than the first for reasons that have nothing to do with the model.

## 1. Track A — NPU throughput

Grid: `prompt {128, 512, 1024} × gen {64, 256}`, `RUNS=3` per cell, median taken.

Three quantization tiers, all with the same weights and the same tokenizer:

| Tier | Origin | Weight dtype | Group size |
|---|---|---|---|
| `w8a8` | vendor pre-converted `.rkllm` | W8A8 | none |
| `self_w8a8` | locally converted with the RKLLM toolkit | W8A8 | none |
| `self_w8a8_g256` | locally converted, grouped | W8A8_G256 | 256 |

The tier is not hard-coded in the harness. `bench_npu` parses it from the model file name it
actually loaded and writes it into `MEDIAN_JSON`, so a renamed or mislabelled model shows up as a
`[warn]` in the summary instead of being averaged into the wrong column. The tier list is driven
by `QUANT_DTYPE` (space separated), which means a single-tier run and a three-tier run write the
same log shape and can be summarised by the same script.

`RUN_SUFFIX` isolates batches: `p512_n256_npu-self_w8a8_<suffix>.log`. Two batches with different
suffixes never collide, and nothing existing is overwritten — historical results are append-only.
If you re-measure, use a new suffix rather than editing an old log.

**Two TTFT sources, deliberately.** Both are reported because they answer different questions:

1. `ttft_ms` — wall clock from request submission to the first token callback. This is what a user
   perceives, and it includes everything around the kernel: scheduling, graph build, first
   `infer` call overhead.
2. `RKLLMPerfStat` `prefill_tps` / `decode_tps` — the runtime's own counters. These isolate the
   prefill (prompt ingestion) and decode phases and are the right basis for a phase comparison
   between tiers.

They do not agree, and they are not supposed to. Wall-clock TTFT ≈ prefill time + constant
overhead; the runtime counter has no idea about the overhead. Report both, label both, and do not
subtract one from the other to "correct" it.

Warm-up: the first run of every cell is executed and discarded before the measured runs start, so
the first-token graph build and the DVFS settling do not land in the median. With `RUNS=3` the
reported median is over the three measured runs only.

Memory: peak RSS of the child (`VmHWM`) is reported per cell. NPU runs are dominated by the
runtime's internal allocations, and the number is only meaningful next to the tier and the
prompt length it came from.

## 2. Track B — CPU throughput

Same grid, same token stream, `llama-bench -p P -n N -r 3`, model `q4_k_m` GGUF, threads pinned to
the big cores (`taskset -c 4-7`). llama.cpp's own timing is used rather than an external stopwatch,
so the CPU column is comparable across machines running the same build.

Build flags matter: `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`. `GGML_NATIVE` lets the build
pick the board's own aarch64 feature set; a generic build is measurably slower and is not the same
experiment. Record the llama.cpp commit alongside the results.

The memory figure here is sampled from `/proc/<pid>/status` by the driver rather than reported by
llama-bench, so both tracks have a peak-RSS column of the same kind.

## 3. Track C — accuracy

One corpus, one token stream, three dumps. The comparison is only valid if the dumps were produced
from identical tokens (see `datasets/README.md`); `kl_ppl_compare.py` verifies this and refuses to
compare dumps whose token arrays differ.

### 3.1 PPL — non-overlapping chunks

Chunk geometry follows `llama.cpp`'s `perplexity` binary, because the CPU side has to be produced
by that binary:

- `n_ctx = 512`, stride = `n_ctx`, i.e. **non-overlapping** chunks;
- within a chunk only positions `[n_ctx/2, n_ctx-1)` are scored — the first half of every chunk is
  context only, the loss is not accumulated there;
- therefore each full chunk contributes its tail positions as scored tokens, and a corpus shorter
  than `n_ctx` contributes nothing at all.

Reproducing this geometry on the NPU side (`ppl_npu`) is what makes the two PPL values
comparable. Re-implementing "PPL" with a sliding window, or with `n_ctx = 2048`, gives a different
number for the same weights — that is a different metric, not a better one.

Reported alongside PPL: its standard error, the mean NLL difference against the reference dump,
and the paired standard error of that difference. The PPL standard errors of two runs are **not**
independent (same tokens, same positions), so the paired SE is the honest uncertainty for the
difference; the naive combination of the two SEs is reported too, purely so a reader who expects
it is not left guessing which one was used.

### 3.2 KLD — full-distribution divergence

`ppl_npu --save-logits` and `llama-perplexity --save-all-logits` write the same container format:
a `_logits_` header, the token ids, then quantised log-probability rows (uint16 with a per-row
`{scale, shift}` pair — a dump of a full vocabulary at float32 would be needlessly large).
`kl_ppl_compare.py` and `src/kl_bins_compare.cpp` both read that format, cross-check each other,
and compute:

- `KLD(ref‖q)` and `KLD(q‖ref)`, plus their symmetric average — the two directions are not equal
  and a single "KLD" number should always say which direction it is;
- mean / median / p95 / max of the per-position divergence, because the mean alone hides whether
  a small number of positions carry all the damage;
- top-1 agreement, top-5 overlap, and the relative delta of the target token probability;
- the same deltas restricted to high-confidence positions (reference top-1 probability above a
  fixed threshold). Percentages computed over low-confidence positions are dominated by noise and
  will make a good quantization look bad.

### 3.3 The official KLD calibration is a third thing

The vendor/toolkit KLD calibration path produces its own number, with its own prompt-length
sweep and its own reference logits. It is useful as an independent sanity check and useless as a
column in the same table as the self-measured KLD of §3.2: different prompts, different reference,
different aggregation. If both appear in one report, they must be in separate tables with the
provenance written next to each.

## 4. Reporting rules

- One row per (track, tier, prompt, gen) cell; median of runs, never a single run.
- Every table states its clock setting and whether the cache was dropped.
- Any cell that failed, was skipped, or returned no logits is reported as `n/a` with the reason —
  never filled with an interpolated or "expected" value.
- Results are appended to a batch log; existing batch logs are not rewritten. A correction is a
  new batch with a new suffix and a note saying what changed.
- The repository ships no measured results. Numbers in a report are only comparable to numbers
  produced by the same scripts, same clock settings, and same corpus hash.
*（内容由AI生成，仅供参考）*
