# ENV

Two machines, two jobs. Trying to do both on the board wastes a lot of time; the conversion toolkit
is an x86_64 Linux package and does not run on the board.

```
x86_64 host   models: HF fp16 -> .rkllm per tier   ┐
              dataset: text  -> token id stream   ┘ --scp-->  RK3588 board (aarch64)
                                                    native build / inference / measurement
```

Baseline the instructions were verified against (a reference point, not a requirement):

| Component | Value |
|---|---|
| Board | RK3588 (Orange Pi 5 Plus class, 16 GB) |
| OS | Ubuntu 22.04 (aarch64) |
| Kernel | `6.1.43-rockchip-rk3588` |
| RKLLM runtime | `1.3.0` |
| RKNPU driver | `0.9.6` |
| Compiler | `g++ 11.4.0` |
| Conversion host | Ubuntu 22.04 x86_64, Python 3.10 + RKLLM-Toolkit |

## 1. Read the versions off the board (do this first, and keep the output)

```bash
uname -r                                              # kernel
sed -n 's/^PRETTY_NAME="\(.*\)"/\1/p' /etc/os-release # distro
g++ --version | head -1                               # compiler
nproc; free -g                                        # cores / memory

# rknn driver: /sys/kernel/debug/rknpu/version is root-only on most images; dmesg is readable
dmesg | grep -oP 'Initialized rknpu \K[0-9.]+' | tail -1
ls -l /dev/dri/renderD129                             # NPU render node

# clock domains and thermal zones
cat /sys/class/devfreq/fdab0000.npu/available_frequencies
for z in /sys/class/thermal/thermal_zone*/type; do echo "$(cat $z): $(cat $(dirname $z)/temp)"; done
```

`make check-env` covers the compiler / header / library half of this checklist; the commands above
cover the kernel and runtime half. If the driver version cannot be read, record `unknown`, do not
guess it.

## 2. Board dependencies

Keep it minimal; this is a runtime, not a build farm.

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake git python3 \
                        python3-numpy tmux linux-tools-common sysstat
```

`build-essential` provides `g++ 11.4.0` on 22.04 and is enough for the C++ tools in `src/`.
`python3-numpy` is only needed by `scripts/kl_ppl_compare.py`; the C++ port (`kl_bins_compare`)
needs nothing beyond the standard library. Do **not** install `transformers` / `torch` on the
board — tokenisation belongs on the conversion host (§4), and a pip install on a shared board is a
good way to break everyone else's environment.

## 3. RKLLM runtime: header + shared library

Both come from the `rknn-llm` release matching your runtime version.

```bash
# 1) the runtime header lives inside the rknn-llm repository, next to the runtime release:
#      ~/rknn-llm/rkllm-runtime/Linux/librkllm_api/include/rkllm.h
git clone https://github.com/airockchip/rknn-llm.git ~/rknn-llm

# 2) build the demo, which installs the shared library into a predictable tree
cd ~/rknn-llm/examples/rkllm_api_demo/deploy
mkdir -p build/native_linux_aarch64_Release && cd build/native_linux_aarch64_Release
cmake ../.. -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
make -j"$(nproc)" && make install
# -> ../install/demo_Linux_aarch64/{include,lib}
```

Do **not** copy the header into `/usr/include` and build against that copy. Header and shared
library have to be the same version, and `/usr/include/rkllm.h` is frequently a stale one left
there by a distro package or an older tutorial — that version contains only
`rkllm_createDefaultParam` / `rkllm_run` and no `RKLLMInput`, so `bench_npu.cpp` fails with a wall
of `'RKLLMInput' was not declared in this scope`. The Makefile therefore defaults to the header
inside the repository tree and never to `/usr/include`.

If `/usr/include/rkllm.h` already exists, compare the two before trusting either:

```bash
wc -l ~/rknn-llm/rkllm-runtime/Linux/librkllm_api/include/rkllm.h   # current runtime: ~484 lines
wc -l /usr/include/rkllm.h                                          # old leftover: ~118 lines
grep -c 'RKLLMInput\|RKLLMInferParam' ~/rknn-llm/rkllm-runtime/Linux/librkllm_api/include/rkllm.h
#   -> must be > 0; a count of 0 means that file is an old header, not a current one
```

If the runtime you actually link against lives somewhere else, point the build at *its* header
explicitly (`make RKLLM_INC=/path/to/include`); never mix a header from one release with a
`librkllmrt.so` from another.

The official `build-linux.sh` is a **cross-compile** script and is the wrong entry point when you
are sitting on the board — configure natively as above.

The Makefile default paths are:

```
RKLLM_INC ?= $(HOME)/rknn-llm/rkllm-runtime/Linux/librkllm_api/include
RKLLM_LIB ?= $(HOME)/rknn-llm/examples/rkllm_api_demo/deploy/install/demo_Linux_aarch64/lib
```

`-Wl,-rpath,$(RKLLM_LIB)` is baked into every binary on purpose: without it the binary builds fine
and then fails at run time with `librkllmrt.so: cannot open shared object file`. If you relocate
the library, rebuild with `make RKLLM_LIB=/new/path` rather than exporting `LD_LIBRARY_PATH` —
an exported path silently changes behaviour for every other process on the board.

Verify with `make check-env` (three `[ OK ]` lines) and `ldd bin/bench_npu | grep rkllmrt`
(`librkllmrt.so` must be resolved, not "not found").

## 4. Conversion host (x86_64)

```bash
conda create -n rkllm python=3.10 -y && conda activate rkllm
pip install rkllm-toolkit-py3.10-<version>-cp310-cp310-linux_x86_64.whl
pip install transformers sentencepiece             # tokenizer + dataset export
```

Flow:

1. download the fp16 HF checkpoint (Qwen2.5-1.5B-Instruct);
2. convert to `.rkllm` with the toolkit (`w8a8`, optional `group_size=256`), one file per tier,
   keeping the naming scheme from PITFALLS §7;
3. encode the corpus once with `scripts/export_token_ids.py`;
4. copy models and the token file to the board.

Conversion is the only step that needs the host; everything downstream runs on the board.

## 5. CPU baseline tool (llama.cpp)

Build natively on the board, with `GGML_NATIVE` so the vector feature set matches the SoC:

```bash
git clone https://github.com/ggml-org/llama.cpp.git ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build --config Release -j"$(nproc)"
# binaries: build/bin/llama-bench, build/bin/llama-perplexity
cp build/bin/llama-bench build/bin/llama-perplexity "$PROJECT_ROOT/bin/"
```

Record the commit (`git rev-parse --short HEAD`). A different build (generic aarch64, or `Debug`)
is a different CPU baseline, and mixing them across batches is the mistake described in PITFALLS §9.
The GGUF used for the CPU track is `q4_k_m` — the same class of quantization as the NPU 8-bit
tiers, which is what makes the two tracks worth putting side by side at all.

## 6. Pre-flight checklist

Run through this before a long batch; every line is cheap and each one has burned someone before.

| Check | Command | Expected |
|---|---|---|
| Compiler / header / lib present | `make check-env` | three `[ OK ]` lines |
| Binaries resolve the runtime | `ldd bin/bench_npu` | `librkllmrt.so` resolved |
| NPU node exists | `ls /dev/dri/renderD129` | present |
| Clocks pinnable | `sudo rk3588-freq lock && rk3588-freq status` | min == max for CPU/NPU |
| Cache drop works | `sudo rk3588-cache` | exit 0 |
| Models per tier | `ls $MODELS_DIR/*_rk3588.rkllm` | one file per tier used |
| Token stream present | `wc -c datasets/tokens*.txt` | non-empty |
| Disk headroom | `df -h $PROJECT_ROOT` | several GB free per planned dump |
| Long run protected | `tmux new -s bench` | session created |

`configs/env.sh` holds the paths (`PROJECT_ROOT`, `MODELS_DIR`, quantization parameters) and is
the single place to change them; every script sources it. Board address / user there are
placeholders — fill in your own and do not commit them.

## 7. Things that will not work

- **Cross-compiling** the tools in `src/` and copying the result to an image with a different
  runtime: link errors or an `rkllm` version mismatch at load.
- **Running the conversion toolkit on the board**: x86_64 wheel only.
- **`pip install` on the board to "just" get numpy for one script**: the C++ port exists for this.
- **Relying on `LD_LIBRARY_PATH` from an interactive shell**: non-interactive runs (cron, tmux
  detached, systemd) will not see it. The rpath is the fix.
*（内容由AI生成，仅供参考）*
