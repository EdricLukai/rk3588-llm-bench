# PITFALLS

Nine things that cost real time on this board. Each is written as **symptom / root cause /
handling**, because the symptom alone is usually indistinguishable from a bug in your own code.

---

## 1. `rkllm.h` version does not match `librkllmrt.so`, so the build reports undeclared symbols

**Symptom.** Compiling `bench_npu.cpp` produces a block of errors of the form
`'RKLLMInput' was not declared in this scope`, `'RKLLMInferParam' was not declared`,
`'RKLLM_INPUT_TOKEN' was not declared`. The same source builds fine elsewhere and nothing in the
code changed.

**Root cause.** `/usr/include/rkllm.h` was an early release (118 lines, containing only
`rkllm_createDefaultParam` / `rkllm_run` and a few friends) while the `librkllmrt.so` actually
linked was a current one. Header and runtime library did not come from the same source tree, so
every API added later is simply absent from the header the compiler sees.

**Handling.** Point the build at the header directory shipped inside the rknn-llm repository that
matches the runtime: `rkllm-runtime/Linux/librkllm_api/include` (484 lines, has `RKLLMInput` and
`RKLLMInferParam`), e.g.
`make RKLLM_INC=~/rknn-llm/rkllm-runtime/Linux/librkllm_api/include` — which is also the Makefile
default. Quick test whether a header is the old one: `grep -c 'RKLLMInput' <header>` returning 0
means old. Never "fix" this by dropping a `rkllm.h` downloaded from somewhere into `/usr/include`:
the next runtime update silently re-creates the mismatch.

---

## 2. Official KLD calibration returns `ret=-1` on one prompt-length tier

**Symptom.** The vendor calibration sweep runs cleanly for most prompt-length tiers and then one
tier aborts. The call returns `ret=-1`, no logits, no error text. Re-running gives the same result
at the same tier. Other tiers still work.

**Root cause.** The tier length was not divisible by the calibration step that the tooling
expands internally (for example a group/window size that does not divide the tier evenly). The
runtime rejects the shape rather than padding it, and reports a generic failure code.

**Handling.** Check divisibility of the tier length against the quantization group / step before
launching the sweep, and drop the offending tier from the report as `n/a` with the reason
recorded. Do not "fix" it by silently rounding the tier — the rounded tier is a different
experiment. Tiers that are exact multiples of the step are the ones to keep.

---

## 3. One missing logits block invalidates the whole KLD comparison

**Symptom.** `kl_ppl_compare.py` (or `kl_bins_compare`) fails on a header/count assertion, or
produces a divergence that is absurdly large for one chunk and normal for the rest.

**Root cause.** The dump is a flat row array sized by `n_chunk`. If one chunk produced no logits
(tier refused it, timeout, or a partially written file), the rows after it shift by one chunk's
worth and every subsequent position is compared against the wrong reference row. A truncated file
is worse than a missing one: the header still looks valid.

**Handling.** Treat the whole comparison as invalid and report `n/a` — never patch around it by
zipping to the shorter length, and never fabricate a value for the missing block. Re-collect the
dump from scratch, and check file size against the expected
`header + n_chunk*n_ctx*4 + n_row*nv*2` before running the comparison. Row counts in the two
dumps must match exactly.

---

## 4. Vendor pre-converted `w8a8` returns no logits in a specific token window

**Symptom.** With the vendor-supplied `.rkllm`, `ppl_npu` gets no logits for a particular window
of the token stream, while the locally converted tiers process the same stream fine. The failure
is deterministic — same window every time, and re-running changes nothing.

**Root cause.** A defect on the vendor conversion side for that input window, not a harness bug
and not a thermal/throttling effect. Because it is deterministic, "run it again" cannot help.

**Handling.** Record the affected window and exclude the tier/window pair as `n/a` with the
reason; use the locally converted tier as the working baseline for that region. Do not substitute
another tier's numbers, and do not truncate the corpus to hide the window — that changes what the
corpus covers for every other tier too. Report the defect upstream if you can reproduce it
minimally.

---

## 5. CPU-side TTFT cannot be compared with the NPU `RKLLMPerfStat` number

**Symptom.** The NPU prefill rate expressed as a TTFT looks far better, or far worse, than the
CPU first-token latency, and the two are quoted in the same table as if they were the same
quantity.

**Root cause.** They are not the same quantity. The runtime counter measures phase time inside the
inference engine; the CPU number is a wall-clock measurement around a full `llama-bench`/server
invocation and includes process-level overhead that the runtime counter never sees. Neither is
wrong; subtracting them yields a meaningless "overhead".

**Handling.** Keep two separate columns and label them by source (`runtime prefill`,
`wall-clock TTFT`). If a single headline number is needed, quote the wall-clock one and say which
phase it is dominated by. Never report a CPU-derived TTFT as if the runtime had produced it.

---

## 6. Two tracks tokenize differently, so token counts do not line up

**Symptom.** The CPU track reports one prompt token count, the NPU track reports another for
"the same" prompt. PPL from the two tracks differs by more than the weight difference could
explain, or the comparison script rejects the token arrays.

**Root cause.** The two engines do not share a tokenizer implementation. `llama-perplexity`
tokenises plain text with its own rules; the NPU path consumes the id stream you exported. Even
slightly different special-token handling (BOS/EOS added on one side) shifts every scored position
by one and quietly invalidates the chunk alignment.

**Handling.** Export the id stream once with `scripts/export_token_ids.py`
(`add_special_tokens=False`) and drive both tracks from that single source: ids for the NPU,
the plain-text twin for llama.cpp. Always compare token counts before comparing PPL, and treat a
mismatch as a hard error rather than a rounding difference.

---

## 7. Model file name prefix mismatch makes the summary lose the tier

**Symptom.** `quant_track_summary.py` emits empty `quant_source` / `weight_dtype` / `group_size`
columns, or drops cells entirely, while the logs themselves look fine.

**Root cause.** The tier is parsed from the model file name (and cross-checked against
`MEDIAN_JSON`). A model renamed during copying — different prefix, extra suffix, missing
`self_`, a space instead of an underscore — no longer matches the expected pattern, so the row
cannot be attributed.

**Handling.** Keep the naming scheme stable:
`<Model>_w8a8_rk3588.rkllm`, `<Model>_self_w8a8_rk3588.rkllm`,
`<Model>_self_w8a8_g256_rk3588.rkllm`. Do not edit the `quant` field of an existing log by hand —
re-collect under a new `RUN_SUFFIX`. The `[warn] tier mismatch` line in the summary exists
precisely to catch this early; do not filter it out.

---

## 8. A single logits dump is ~1.5 GB; a batch peaks at tens of GB

**Symptom.** The board fills up mid-batch (`No space left on device`), or the dump is truncated
with no obvious error until the comparison step fails.

**Root cause.** One dump holds a row per scored position over the full vocabulary: at a
vocabulary of ~150k and a few thousand positions, that is on the order of 1.5 GB per dump. Three
tiers plus the CPU reference, several runs, plus re-checks — tens of GB, on a board whose storage
is usually far smaller than that.

**Handling.** Compute the requirement before starting:
`dump_bytes ≈ rows × (2·ceil(n_vocab/2) + 4) × 2`, multiply by the number of dumps you intend to
keep, and check `df` first. Done with a comparison? Delete the dump, keep the JSON report.
Never delete a dump that is still feeding a report, and never `git add` a dump — `.gitignore`
covers `dumps/` and `*.bin` on purpose.

---

## 9. Cross-batch and cross-corpus results cannot be averaged

**Symptom.** Two batches that "should" be the same differ noticeably, so someone averages them,
or picks the better one and calls it the result.

**Root cause.** A batch is only comparable to another batch with the same clock setting, the same
cache policy, the same corpus hash, the same tokenizer, and ideally the same ambient temperature.
Change any of those and you are measuring a different thing. Averaging across them produces a
number that describes neither.

**Handling.** One batch, one `RUN_SUFFIX`, one report. Compare batches explicitly — side by side
with both settings written down — and never merge their rows into one median. If a re-run is
needed after fixing a harness bug, note in the report which batch supersedes which. This also
applies to corpus changes: a new corpus invalidates PPL/KLD comparison with older runs, while
throughput measurements (which use a synthetic token stream) are unaffected by the corpus change
— state that distinction instead of assuming the whole batch is stale.
*（内容由AI生成，仅供参考）*
