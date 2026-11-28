// ppl_npu.cpp - perplexity and logit-stream dump on the NPU (RKLLM runtime, RKLLM_INFER_GET_LOGITS)
//
// usage: ./ppl_npu <model.rkllm> <tokens_file|"1,2,3"> [chunk=512] [first=-1] [--dump N] [--save-logits FILE]
//
// Perplexity convention: same as llama.cpp tools/perplexity (first = n_ctx/2, non-overlapping
// chunks, only positions [first, n_ctx-1) are scored - i.e. chunk/2 - 1 positions per chunk).
//
// --save-logits writes a file byte-compatible with llama.cpp perplexity.cpp:
//   "_logits_"(8B) + n_ctx(int32) + n_vocab(int32) + n_chunk(int32)
//   + tokens[n_ctx*n_chunk](int32)
//   + per chunk (n_ctx - n_ctx/2 - 1) rows, each row = nv = 2*((n_vocab+1)/2)+4 uint16
//     the first 4 uint16 encode 2 float32: {scale, min_log_prob}, then the quantized log-probs
// This lets kl_bins_compare pair an NPU dump with a llama.cpp dump produced by
// `llama-perplexity --save-all-logits`.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include "rkllm.h"

static std::vector<int> g_tokens;
static size_t    g_chunk_start = 0;
static int       g_chunk_len   = 0;
static int       g_first       = -1;
static long long g_count = 0;
static double    g_nll   = 0.0;
static int       g_vs    = 0;
static int       g_chunks_done = 0;
static double    g_blk_nll = 0.0;
static long long g_blk_cnt = 0;
static bool      g_dump  = false;
static int       g_dump_n = 6;

// ---- logit dump state ----
static const char   *g_save_path = nullptr;
static FILE         *g_logf = nullptr;
static int           g_nv = 0;
static std::vector<uint16_t> g_qrow;
static int           g_nchunks = 0;

static int nearest_int(float x) { return (int)(x + 0.5f); }

static int probe_callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    (void)userdata;
    if (state == RKLLM_RUN_FINISH) return 0;
    if (state == RKLLM_RUN_ERROR)  { printf("[PPL] state=RUN_ERROR\n"); fflush(stdout); return 0; }
    if (state == RKLLM_RUN_WAITING) return 0;

    const float *lg = result->logits.logits;
    int nt = result->logits.num_tokens;
    int vs = result->logits.vocab_size;
    if (lg == nullptr || nt <= 0 || vs <= 0) return 0;
    g_vs = vs;

    int first = (g_first >= 0) ? g_first : (g_chunk_len / 2);

    if (g_save_path && g_logf == nullptr) {
        g_nv = 2 * ((vs + 1) / 2) + 4;
        g_qrow.assign((size_t)g_nv, 0);
        g_logf = fopen(g_save_path, "wb");
        if (g_logf) {
            int32_t nc = g_chunk_len, nch = g_nchunks;
            fwrite("_logits_", 1, 8, g_logf);
            fwrite(&nc, 4, 1, g_logf);
            fwrite(&vs, 4, 1, g_logf);
            fwrite(&nch, 4, 1, g_logf);
            fwrite(g_tokens.data(), 4, (size_t)nc * (size_t)nch, g_logf);
            printf("[PPL] save-logits: nv=%d n_ctx=%d n_vocab=%d n_chunk=%d -> %s\n",
                   g_nv, nc, vs, nch, g_save_path);
            fflush(stdout);
        }
    }

    for (int i = 0; i < nt; i++) {
        const float *row = lg + (size_t)i * (size_t)vs;
        float mx = row[0];
        for (int v = 1; v < vs; v++) if (row[v] > mx) mx = row[v];
        double acc = 0.0;
        for (int v = 0; v < vs; v++) acc += exp((double)(row[v] - mx));
        double lse = (double)mx + log(acc);

        bool scoring = (i >= first && i + 1 < g_chunk_len &&
                        (size_t)(g_chunk_start + i + 1) < g_tokens.size());
        if (scoring) {
            int tgt = g_tokens[g_chunk_start + i + 1];
            if (tgt >= 0 && tgt < vs) {
                double nll = -((double)row[tgt] - lse);
                g_nll += nll; g_blk_nll += nll;
                g_count++;    g_blk_cnt++;
            }
        }
        // Dump: same layout as llama.cpp log_softmax(n_vocab, logits, uint16_t*, token)
        if (g_logf && scoring) {
            float max_logit = row[0], min_logit = row[0];
            for (int v = 1; v < vs; v++) {
                if (row[v] > max_logit) max_logit = row[v];
                if (row[v] < min_logit) min_logit = row[v];
            }
            min_logit = (min_logit > max_logit - 16.0f) ? min_logit : (max_logit - 16.0f);
            double sum_exp = 0.0;
            for (int v = 0; v < vs; v++) sum_exp += expf(row[v] - max_logit);
            float log_sum_exp = logf((float)sum_exp);
            float min_log_prob = min_logit - max_logit - log_sum_exp;
            float scale = (max_logit - min_logit) / 65535.0f;
            memcpy(&g_qrow[0], &scale, 4);
            memcpy(&g_qrow[2], &min_log_prob, 4);
            uint16_t *p = g_qrow.data() + 4;
            if (scale != 0.0f) {
                float inv = 1.0f / scale;
                for (int v = 0; v < vs; v++) {
                    p[v] = (row[v] > min_logit) ? (uint16_t)nearest_int(inv * (row[v] - min_logit)) : 0;
                }
            } else {
                memset(p, 0, (size_t)vs * 2);
            }
            for (int v = vs; v < g_nv - 4; v++) p[v] = 0;
            fwrite(g_qrow.data(), 2, (size_t)g_nv, g_logf);
        }
        if (g_dump && i >= first && i < first + g_dump_n) {
            int b0 = -1; float v0 = -1e30f;
            for (int v = 0; v < vs; v++) if (row[v] > v0) { v0 = row[v]; b0 = v; }
            int tgt = ((size_t)(g_chunk_start + i + 1) < g_tokens.size()) ? g_tokens[g_chunk_start + i + 1] : -1;
            printf("    pos=%-4d argmax=%-7d target=%-7d hit=%d logsumexp=%.5f\n", i, b0, tgt, (b0==tgt)?1:0, lse);
        }
    }
    fflush(stdout);
    if (g_blk_cnt > 0) {
        printf("[PPL]   chunk#%d scored=%lld PPL_blk=%.6f | cumulative scored=%lld PPL=%.6f\n",
               g_chunks_done, g_blk_cnt, exp(g_blk_nll / (double)g_blk_cnt),
               g_count, exp(g_nll / (double)g_count));
        fflush(stdout);
    }
    g_blk_cnt = 0; g_blk_nll = 0.0;
    g_chunks_done++;
    return 2;
}

static bool parse_tokens(const std::string &arg, std::vector<int> &out)
{
    std::string content;
    if (!arg.empty() && arg[0] == '@') {
        std::ifstream f(arg.substr(1));
        if (!f.is_open()) { fprintf(stderr, "[ERR] cannot open tokens file: %s\n", arg.c_str() + 1); return false; }
        std::stringstream ss; ss << f.rdbuf(); content = ss.str();
    } else {
        content = arg;
    }
    for (size_t k = 0; k < content.size(); k++) {
        char ch = content[k];
        if (ch == ',' || ch == '[' || ch == ']') content[k] = ' ';
    }
    std::stringstream ss(content);
    long v;
    while (ss >> v) out.push_back((int)v);
    return !out.empty();
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.rkllm> <tokens> [chunk] [first] [--dump N] [--save-logits F]\n", argv[0]);
        return 1;
    }
    const char *model = argv[1];
    int chunk = 512;
    int pos_args = 0;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) { g_dump = true; g_dump_n = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--save-logits") == 0 && i + 1 < argc) { g_save_path = argv[++i]; }
        else if (pos_args == 0) { chunk = atoi(argv[i]); pos_args++; }
        else if (pos_args == 1) { g_first = atoi(argv[i]); pos_args++; }
    }
    if (!parse_tokens(argv[2], g_tokens)) return 2;

    size_t n_all    = g_tokens.size();
    size_t n_chunks = n_all / (size_t)chunk;
    size_t n_used   = n_chunks * (size_t)chunk;
    int    first    = (g_first >= 0) ? g_first : (chunk / 2);
    g_nchunks = (int)n_chunks;

    printf("[PPL] model=%s\n", model);
    printf("[PPL] total_tokens=%zu chunk=%d first=%d -> chunks=%zu used=%zu dropped=%zu\n",
           n_all, chunk, first, n_chunks, n_used, n_all - n_used);
    printf("[PPL] scoring positions per chunk = %d\n", chunk - first - 1);
    fflush(stdout);
    if (n_chunks == 0) { printf("[PPL] tokens < chunk, abort\n"); return 4; }

    RKLLMParam p = rkllm_createDefaultParam();
    p.model_path        = model;
    p.max_context_len   = chunk;
    p.max_new_tokens    = 1;
    p.top_k             = 1;
    p.top_p             = 1.0f;
    p.temperature       = 0.0f;
    p.repeat_penalty    = 1.0f;
    p.frequency_penalty = 0.0f;
    p.presence_penalty  = 0.0f;
    p.skip_special_token= true;
    p.extend_param.base_domain_id = 0;
    p.extend_param.embed_flash    = 1;

    LLMHandle handle = nullptr;
    RKLLMCallback cbk;
    memset(&cbk, 0, sizeof(cbk));
    cbk.result_callback = probe_callback;

    int ret = rkllm_init(&handle, &p, &cbk);
    printf("[PPL] rkllm_init ret=%d\n", ret); fflush(stdout);
    if (ret != 0) return 3;

    for (size_t c = 0; c < n_chunks; c++) {
        g_chunk_start = c * (size_t)chunk;
        g_chunk_len   = chunk;

        RKLLMInput in;
        memset(&in, 0, sizeof(in));
        in.input_type = RKLLM_INPUT_TOKEN;
        in.role       = nullptr;
        in.token_input.input_ids = g_tokens.data() + g_chunk_start;
        in.token_input.n_tokens  = (size_t)g_chunk_len;

        RKLLMInferParam ip;
        memset(&ip, 0, sizeof(ip));
        ip.mode         = RKLLM_INFER_GET_LOGITS;
        ip.keep_history = 0;
        ip.max_new_tokens = 1;

        printf("\n[PPL] >>> chunk %zu/%zu  start=%zu len=%d\n", c + 1, n_chunks, g_chunk_start, g_chunk_len);
        fflush(stdout);
        ret = rkllm_run(handle, &in, &ip, nullptr);
        printf("[PPL] <<< chunk %zu/%zu ret=%d\n", c + 1, n_chunks, ret);
        fflush(stdout);
        if (ret != 0) { printf("[PPL] chunk failed, stop\n"); break; }
    }

    if (g_logf) { fclose(g_logf); g_logf = nullptr; printf("[PPL] save-logits closed\n"); }

    if (g_count > 0) {
        double mean_nll = g_nll / (double)g_count;
        double ppl = exp(mean_nll);
        printf("\n[PPL] ===== RESULT =====\n");
        printf("[PPL] backend=RKNN-NPU quant=W8A8 chunks=%d scored_positions=%lld\n", g_chunks_done, g_count);
        printf("[PPL] mean_nll=%.6f\n", mean_nll);
        printf("[PPL] PPL=%.6f\n", ppl);
        printf("[PPL] JSON={\"backend\":\"npu\",\"quant\":\"w8a8\",\"ppl\": %.6f, \"mean_nll\": %.6f, \"chunks\": %d, \"scored\": %lld, \"vocab\": %d}\n",
               ppl, mean_nll, g_chunks_done, g_count, g_vs);
    } else {
        printf("\n[PPL] no scored positions — PPL unavailable\n");
    }
    fflush(stdout);

    rkllm_destroy(handle);
    return 0;
}
