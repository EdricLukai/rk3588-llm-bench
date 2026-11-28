// bench_npu.cpp - NPU inference throughput benchmark for RK3588 (RKLLM runtime)
//
// usage: ./bench_npu <model.rkllm> <tokens_file> [n_prompt=512] [n_gen=128] [runs=3]
//
// Reported quantities
//   prefill tok/s : from the runtime's own RKLLMPerfStat (prefill_tokens / prefill_time_ms)
//   decode  tok/s : from RKLLMPerfStat (generate_tokens / generate_time_ms)
//   TTFT          : self-timed wall clock, first callback token minus rkllm_run() entry
// The two clocks are not interchangeable - see METHOD.md "TTFT, two sources".
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include "rkllm.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static std::vector<int32_t> g_all;
static int      g_ngen      = 128;
static double   g_t_end     = 0, g_t_first = 0;
static int      g_cb_n      = 0;
static bool     g_perf_ok   = false;
static RKLLMPerfStat g_pf;

static int cb(RKLLMResult *r, void *ud, LLMCallState st) {
    (void)ud;
    if (st == RKLLM_RUN_NORMAL) {
        if (g_cb_n == 0) g_t_first = now_s();
        g_cb_n++;
        return 0;
    }
    if (st == RKLLM_RUN_FINISH) {
        g_t_end = now_s();
        g_pf = r->perf;
        g_perf_ok = true;
        return 0;
    }
    if (st == RKLLM_RUN_ERROR) { printf("[B] RUN_ERROR\n"); fflush(stdout); return 0; }
    return 0;
}

// Resolve the quantization tier from the model filename, so that the log itself records
// which artifact produced the numbers. Naming convention (see configs/env.sh):
//   vendor   : <model>_w8a8_rk3588.rkllm           -> w8a8 / vendor / W8A8
//   self     : <model>_self_w8a8_<any>.rkllm       -> self_w8a8 / self / W8A8
//   self g256: <model>_self_w8a8_g256_<any>.rkllm  -> self_w8a8_g256 / self / W8A8_G256 (group=256)
// Anything else resolves to "unknown" instead of being silently mislabelled.
// The match is case-insensitive on purpose: conversion routes differ only in case
// (_RK3588_w8a8 vs _w8a8_rk3588) and a case-sensitive test labels a valid file "unknown".
static void resolve_quant(const char *model_path, std::string &tier, std::string &src,
                          std::string &dtype, int &group, std::string &base) {
    const char *slash = strrchr(model_path, '/');
    base = std::string(slash ? (slash + 1) : model_path);

    std::string low = base;
    for (size_t i = 0; i < low.size(); i++) {
        char ch = low[i];
        if (ch >= 'A' && ch <= 'Z') low[i] = (char)(ch + 32);
    }

    if (low.find("self_w8a8_g256") != std::string::npos) {
        tier = "self_w8a8_g256"; src = "self";    dtype = "W8A8_G256"; group = 256;
    } else if (low.find("self_w8a8") != std::string::npos) {
        tier = "self_w8a8";      src = "self";    dtype = "W8A8";      group = 0;
    } else if (low.find("w8a8") != std::string::npos) {
        tier = "w8a8";           src = "vendor";  dtype = "W8A8";      group = 0;
    } else {
        tier = "unknown";        src = "unknown"; dtype = "UNKNOWN";   group = 0;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.rkllm> <tokens_file> [n_prompt=512] [n_gen=128] [runs=3]\n", argv[0]);
        return 1;
    }
    const char *model = argv[1];
    int n_prompt = (argc > 3) ? atoi(argv[3]) : 512;
    int n_gen    = (argc > 4) ? atoi(argv[4]) : 128;
    int runs     = (argc > 5) ? atoi(argv[5]) : 3;
    g_ngen = n_gen;

    std::ifstream f(argv[2]);
    if (!f.is_open()) { fprintf(stderr, "[B] cannot open tokens: %s\n", argv[2]); return 2; }
    std::stringstream ss; ss << f.rdbuf();
    std::string c = ss.str();
    for (size_t i = 0; i < c.size(); i++)
        if (c[i] == ',' || c[i] == '[' || c[i] == ']' || c[i] == '\n' || c[i] == '\r' || c[i] == '\t') c[i] = ' ';
    std::stringstream ts(c);
    long v;
    while (ts >> v) g_all.push_back((int32_t)v);
    if ((int)g_all.size() < n_prompt) {
        fprintf(stderr, "[B] tokens=%zu < n_prompt=%d\n", g_all.size(), n_prompt);
        return 2;
    }

    std::string q_tier, q_src, q_dtype, q_base;
    int q_group = 0;
    resolve_quant(model, q_tier, q_src, q_dtype, q_group, q_base);

    printf("[B] model=%s\n", model);
    printf("[B] quant_resolve: tier=%s source=%s weight_dtype=%s group_size=%d model_file=%s\n",
           q_tier.c_str(), q_src.c_str(), q_dtype.c_str(), q_group, q_base.c_str());
    printf("[B] n_prompt=%d n_gen=%d runs=%d tokens_avail=%zu\n", n_prompt, n_gen, runs, g_all.size());
    fflush(stdout);

    RKLLMParam p = rkllm_createDefaultParam();
    p.model_path         = model;
    p.max_context_len    = n_prompt + n_gen + 64;
    p.max_new_tokens     = n_gen;
    p.top_k              = 1;
    p.top_p              = 1.0f;
    p.temperature        = 0.0f;
    p.repeat_penalty     = 1.0f;
    p.frequency_penalty  = 0.0f;
    p.presence_penalty   = 0.0f;
    p.skip_special_token = true;
    p.ignore_eos_token   = true;   /* generate the full n_gen, so the decode denominator is fixed */
    p.extend_param.base_domain_id = 0;
    p.extend_param.embed_flash    = 1;

    LLMHandle h = nullptr;
    RKLLMCallback cbk;
    memset(&cbk, 0, sizeof(cbk));
    cbk.result_callback = cb;
    int ret = rkllm_init(&h, &p, &cbk);
    printf("[B] rkllm_init ret=%d\n", ret); fflush(stdout);
    if (ret != 0) return 3;

    std::vector<double> pp_v, tg_v, ttft_v, wall_v;

    for (int r = 0; r < runs; r++) {
        g_cb_n = 0; g_t_first = 0; g_t_end = 0; g_perf_ok = false;
        memset(&g_pf, 0, sizeof(g_pf));

        /* Re-create the runtime between runs. Otherwise the runtime reuses the prompt / KV
           cache, prefill_tokens becomes 0 and the prefill metric is meaningless. */
        if (r > 0) {
            rkllm_destroy(h);
            h = nullptr;
            int ri = rkllm_init(&h, &p, &cbk);
            printf("[B] re-init for run%d ret=%d\n", r + 1, ri);
            fflush(stdout);
            if (ri != 0) break;
        }

        RKLLMInput in;
        memset(&in, 0, sizeof(in));
        in.input_type            = RKLLM_INPUT_TOKEN;
        in.role                  = nullptr;
        in.token_input.input_ids = g_all.data();
        in.token_input.n_tokens  = (size_t)n_prompt;

        RKLLMInferParam ip;
        memset(&ip, 0, sizeof(ip));
        ip.mode           = RKLLM_INFER_GENERATE;
        ip.keep_history   = 0;
        ip.max_new_tokens = n_gen;

        double t0 = now_s();
        ret = rkllm_run(h, &in, &ip, nullptr);
        double wall = now_s() - t0;

        double pp = 0, tg = 0, ttft = 0;
        if (g_perf_ok) {
            if (g_pf.prefill_time_ms  > 0) pp = (double)g_pf.prefill_tokens  / (g_pf.prefill_time_ms  / 1000.0);
            if (g_pf.generate_time_ms > 0) tg = (double)g_pf.generate_tokens / (g_pf.generate_time_ms / 1000.0);
        }
        if (g_t_first > 0) ttft = (g_t_first - t0) * 1000.0;

        printf("[B] run%d ret=%d wall=%.3fs  cb_tokens=%d\n", r + 1, ret, wall, g_cb_n);
        printf("[B]   runtime: prefill_tokens=%d prefill_ms=%.2f -> %.2f tok/s\n",
               g_pf.prefill_tokens, g_pf.prefill_time_ms, pp);
        printf("[B]   runtime: gen_tokens=%d gen_ms=%.2f -> %.2f tok/s\n",
               g_pf.generate_tokens, g_pf.generate_time_ms, tg);
        printf("[B]   self:    TTFT=%.1f ms  total_wall=%.3f s  mem_hwm=%.1f MB\n",
               ttft, wall, g_pf.memory_usage_mb);
        printf("[B]   JSON={\"run\":%d,\"prefill_tps\":%.4f,\"decode_tps\":%.4f,\"ttft_ms\":%.3f,\"wall_s\":%.4f,\"prefill_tokens\":%d,\"gen_tokens\":%d,\"mem_hwm_mb\":%.1f}\n",
               r + 1, pp, tg, ttft, wall, g_pf.prefill_tokens, g_pf.generate_tokens, g_pf.memory_usage_mb);
        fflush(stdout);

        if (ret == 0) { pp_v.push_back(pp); tg_v.push_back(tg); ttft_v.push_back(ttft); wall_v.push_back(wall); }
    }

    rkllm_destroy(h);

    /* Median over valid runs (run count is kept small on purpose: the board is single-tenant). */
    struct med {
        static double of(std::vector<double> &x) {
            if (x.empty()) return 0.0;
            std::vector<double> y = x;
            for (size_t i = 0; i + 1 < y.size(); i++)
                for (size_t j = i + 1; j < y.size(); j++)
                    if (y[j] < y[i]) { double t = y[i]; y[i] = y[j]; y[j] = t; }
            return y[y.size() / 2];
        }
    };
    double pp_med = med::of(pp_v), tg_med = med::of(tg_v), ttft_med = med::of(ttft_v), wall_med = med::of(wall_v);
    printf("\n[B] ===== MEDIAN of %zu valid runs =====\n", pp_v.size());
    printf("[B] prefill = %.2f tok/s\n", pp_med);
    printf("[B] decode  = %.2f tok/s\n", tg_med);
    printf("[B] TTFT    = %.1f ms\n", ttft_med);
    printf("[B] wall    = %.3f s\n", wall_med);
    printf("[B] MEDIAN_JSON={\"backend\":\"npu\",\"quant\":\"%s\",\"quant_source\":\"%s\","
           "\"weight_dtype\":\"%s\",\"group_size\":%d,\"model_file\":\"%s\","
           "\"n_prompt\":%d,\"n_gen\":%d,"
           "\"prefill_tps\":%.4f,\"decode_tps\":%.4f,\"ttft_ms\":%.3f,\"wall_s\":%.4f,\"valid_runs\":%zu}\n",
           q_tier.c_str(), q_src.c_str(), q_dtype.c_str(), q_group, q_base.c_str(),
           n_prompt, n_gen, pp_med, tg_med, ttft_med, wall_med, pp_v.size());
    return 0;
}
