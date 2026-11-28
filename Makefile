# Makefile - RK3588 on-device LLM benchmark (native aarch64 build)
#
# Build on the board itself. Every path is overridable on the command line:
#   make RKLLM_INC=/opt/rkllm/include RKLLM_LIB=/opt/rkllm/lib
#
# Binaries land in bin/ and are not committed.

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
CPPFLAGS += -I$(RKLLM_INC)
LDFLAGS  += -L$(RKLLM_LIB) -Wl,-rpath,$(RKLLM_LIB)
LDLIBS   += -lrkllmrt -fopenmp -lpthread -ldl -lm

# RKLLM runtime headers and shared library.
#   header : must be the one shipped inside the rknn-llm tree (rkllm-runtime/Linux/librkllm_api/include)
#   library: built/installed by rknn-llm's rkllm_api_demo (deploy/install/demo_Linux_aarch64/lib)
#
# WARNING: a distro package or an older tutorial may have dropped a stale rkllm.h into /usr/include.
# That old header (about 118 lines) lacks RKLLMInput / RKLLMInferParam / RKLLM_INPUT_TOKEN and the
# build dies with "was not declared in this scope". Header and shared library must come from the
# same rknn-llm release: always use the header shipped with the runtime you link against, or point
# at it explicitly with make RKLLM_INC=/path/to/include.
RKLLM_INC ?= $(HOME)/rknn-llm/rkllm-runtime/Linux/librkllm_api/include
RKLLM_LIB ?= $(HOME)/rknn-llm/examples/rkllm_api_demo/deploy/install/demo_Linux_aarch64/lib

BIN_DIR := bin
TARGETS := $(BIN_DIR)/bench_npu $(BIN_DIR)/ppl_npu $(BIN_DIR)/kl_bins_compare

.PHONY: all clean check-env install-helpers help

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/bench_npu: src/bench_npu.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

$(BIN_DIR)/ppl_npu: src/ppl_npu.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

# kl_bins_compare is a pure file comparator: it reads the logits dumps produced by ppl_npu and by
# llama.cpp and never touches the RKLLM runtime, so it deliberately does not link librkllmrt.
# That keeps it usable on the conversion host as well as on the board.
$(BIN_DIR)/kl_bins_compare: src/kl_bins_compare.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

clean:
	rm -rf $(BIN_DIR)

# Clock / cache helpers need root and a stable absolute path (the scripts call them via sudo).
# Keep the tracked copies in src/ non-executable-by-default; install them here.
install-helpers:
	install -d $(DESTDIR)/usr/local/sbin
	install -m755 src/rk3588-freq src/rk3588-cache $(DESTDIR)/usr/local/sbin/

# Report every prerequisite the build depends on; nothing is modified.
check-env:
	@echo "== compiler =="
	@$(CXX) --version | head -1 || echo "  [FAIL] $(CXX) not found"
	@echo "== rkllm header =="
	@if [ -f "$(RKLLM_INC)/rkllm.h" ]; then \
		echo "  [ OK ] $(RKLLM_INC)/rkllm.h"; \
	else \
		echo "  [FAIL] $(RKLLM_INC)/rkllm.h missing (set RKLLM_INC=...)"; \
	fi
	@echo "== rkllm library =="
	@if [ -f "$(RKLLM_LIB)/librkllmrt.so" ]; then \
		echo "  [ OK ] $(RKLLM_LIB)/librkllmrt.so"; \
	else \
		echo "  [FAIL] $(RKLLM_LIB)/librkllmrt.so missing (set RKLLM_LIB=...)"; \
	fi
	@echo "== arch =="
	@uname -m

help:
	@echo "make                  build all binaries into $(BIN_DIR)/"
	@echo "make check-env        print compiler / header / library status"
	@echo "make install-helpers  install rk3588-freq / rk3588-cache into /usr/local/sbin (root)"
	@echo "make clean            remove $(BIN_DIR)/"
	@echo "make RKLLM_INC=DIR RKLLM_LIB=DIR   override search paths"
