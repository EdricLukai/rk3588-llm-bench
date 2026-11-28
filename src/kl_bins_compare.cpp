// kl_bins_compare.cpp - compare two dumped logit streams: KLD / top-1 agreement / PPL
//
// Follows the --kl-divergence branch of llama.cpp tools/perplexity/perplexity.cpp:
//   each row holds nv = 2*((n_vocab+1)/2)+4 uint16; the first 4 uint16 are 2 float32:
//     p_log_i = scale * u_i + min_log_prob
//   the order of the two floats is auto-detected per file (whichever order makes
//   sum_i exp(p_log_i) closer to 1 wins), because dumps from different producers differ.
//   KLD_row = sum_{p_log_base > -16} exp(p_log_base) * (p_log_base - p_log_q)
//
// Three aggregates are printed on purpose, they are not interchangeable:
//   kld             all rows
//   kld_validrows   rows whose base target log-prob > -15.9 (the convention used when
//                   calibrating against the vendor's own KLD tool)
//   per-chunk arrays, so a single bad chunk can be seen instead of only a mean
//
// usage: ./kl_bins_compare <base.bin> <q.bin> [label]
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

static bool read_i32(FILE* f, int32_t& v) { return fread(&v, 4, 1, f) == 1; }

static int detect_order(const uint16_t* r, int n_vocab) {
    float f0, f1;
    memcpy(&f0, r, 4);
    memcpy(&f1, (const char*)r + 4, 4);
    double s0 = 0.0, s1 = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const float u = (float)r[4 + i];
        s0 += exp((double)(f1 + f0 * u));
        s1 += exp((double)(f0 + f1 * u));
    }
    return (fabs(s0 - 1.0) <= fabs(s1 - 1.0)) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <base.bin> <q.bin> [label]\n", argv[0]); return 2; }
    const char* pb = argv[1];
    const char* pq = argv[2];
    std::string label = argc > 3 ? argv[3] : "";
    FILE* fb = fopen(pb, "rb");
    FILE* fq = fopen(pq, "rb");
    if (!fb || !fq) { fprintf(stderr, "open failed\n"); return 3; }
    char tagb[8], tagq[8];
    if (fread(tagb, 1, 8, fb) != 8 || fread(tagq, 1, 8, fq) != 8) return 4;
    if (memcmp(tagb, "_logits_", 8) || memcmp(tagq, "_logits_", 8)) return 4;
    int32_t n_ctx_b, n_vocab_b, n_chunk_b, n_ctx_q, n_vocab_q, n_chunk_q;
    if (!read_i32(fb, n_ctx_b) || !read_i32(fb, n_vocab_b) || !read_i32(fb, n_chunk_b)) return 4;
    if (!read_i32(fq, n_ctx_q) || !read_i32(fq, n_vocab_q) || !read_i32(fq, n_chunk_q)) return 4;
    if (n_vocab_b != n_vocab_q || n_ctx_b != n_ctx_q || n_chunk_b != n_chunk_q) {
        fprintf(stderr, "header mismatch base(%d,%d,%d) q(%d,%d,%d)\n", n_ctx_b, n_vocab_b, n_chunk_b, n_ctx_q, n_vocab_q, n_chunk_q);
        return 5;
    }
    const size_t n_tok = (size_t)n_ctx_b * (size_t)n_chunk_b;
    std::vector<int32_t> tokb(n_tok), tokq(n_tok);
    if (fread(tokb.data(), 4, n_tok, fb) != n_tok || fread(tokq.data(), 4, n_tok, fq) != n_tok) return 6;
    if (memcmp(tokb.data(), tokq.data(), n_tok * 4) != 0) { fprintf(stderr, "token stream mismatch\n"); return 7; }

    const int first = n_ctx_b / 2;
    const int rows_per_chunk = n_ctx_b - first - 1;
    const size_t nv_pad = (size_t)2 * (((size_t)n_vocab_b + 1) / 2) + 4;
    const size_t rowbytes = nv_pad * 2;
    std::vector<uint16_t> rb(nv_pad), rq(nv_pad);

    const long offb = ftell(fb), offq = ftell(fq);
    if (fread(rb.data(), 1, rowbytes, fb) != rowbytes || fread(rq.data(), 1, rowbytes, fq) != rowbytes) return 8;
    const int ordb = detect_order(rb.data(), n_vocab_b);
    const int ordq = detect_order(rq.data(), n_vocab_q);
    fseek(fb, offb, SEEK_SET);
    fseek(fq, offq, SEEK_SET);
    std::vector<float> plb(n_vocab_b), plq(n_vocab_b);
    const int nc = n_chunk_b;
    std::vector<double> kldc(nc, 0.0), nllqc(nc, 0.0), nllbc(nc, 0.0);
    std::vector<size_t> samec(nc, 0), cntc(nc, 0);
    double sum_nll_q = 0, sum_nll_b = 0, sum_kld = 0, sum_pd = 0, sum_pd2 = 0;
    double sum_kld_v = 0, max_pd = 0;
    size_t same_top = 0, count = 0, count_v = 0, n_skipped = 0;
    int chunk_ok = 0;
    for (int c = 0; c < nc; ++c) {
        for (int r = 0; r < rows_per_chunk; ++r) {
            if (fread(rb.data(), 1, rowbytes, fb) != rowbytes) { fprintf(stderr, "base truncated at chunk %d row %d\n", c, r); return 9; }
            if (fread(rq.data(), 1, rowbytes, fq) != rowbytes) { fprintf(stderr, "q truncated at chunk %d row %d\n", c, r); return 9; }
            float s1, m1, s2, m2;
            if (ordb == 0) { memcpy(&s1, rb.data(), 4); memcpy(&m1, (char*)rb.data() + 4, 4); }
            else { memcpy(&m1, rb.data(), 4); memcpy(&s1, (char*)rb.data() + 4, 4); }
            if (ordq == 0) { memcpy(&s2, rq.data(), 4); memcpy(&m2, (char*)rq.data() + 4, 4); }
            else { memcpy(&m2, rq.data(), 4); memcpy(&s2, (char*)rq.data() + 4, 4); }
            const uint16_t* ub = rb.data() + 4;
            const uint16_t* uq = rq.data() + 4;
            int ib = 0, iq = 0; float mbv = -1e30f, mqv = -1e30f;
            for (int i = 0; i < n_vocab_b; ++i) {
                const float vb = s1 * (float)ub[i] + m1;
                const float vq = s2 * (float)uq[i] + m2;
                plb[i] = vb; plq[i] = vq;
                if (vb > mbv) { mbv = vb; ib = i; }
                if (vq > mqv) { mqv = vq; iq = i; }
            }
            const int32_t tgt = tokb[(size_t)c * n_ctx_b + first + r + 1];
            double nll_q, nll_b, lp_tgt_b;
            if (tgt >= 0 && tgt < n_vocab_b) { nll_q = -(double)plq[tgt]; nll_b = -(double)plb[tgt]; lp_tgt_b = (double)plb[tgt]; }
            else { nll_q = -(double)mqv; nll_b = -(double)mbv; lp_tgt_b = -16.0; }
            sum_nll_q += nll_q; nllqc[c] += nll_q;
            sum_nll_b += nll_b; nllbc[c] += nll_b;
            double kld = 0;
            for (int i = 0; i < n_vocab_b; ++i) {
                const float lp = plb[i];
                if (lp > -16.f) kld += (double)expf(lp) * ((double)lp - (double)plq[i]);
            }
            kldc[c] += kld;
            sum_kld += kld;
            if (lp_tgt_b > -15.9) { sum_kld_v += kld; ++count_v; } else { ++n_skipped; }
            if (ib == iq) { ++same_top; ++samec[c]; }
            const double pd = exp(-nll_q) - exp(-nll_b);
            sum_pd += pd; sum_pd2 += pd * pd;
            if (fabs(pd) > max_pd) max_pd = fabs(pd);
            ++count; ++cntc[c];
        }
        ++chunk_ok;
    }
    printf("{\"label\":\"%s\",\"base\":\"%s\",\"q\":\"%s\",\"n_ctx\":%d,\"n_vocab\":%d,\"n_chunk\":%d,\"rows\":%zu,"
           "\"hdr_base\":\"%s\",\"hdr_q\":\"%s\","
           "\"ppl_base\":%.6f,\"ppl_q\":%.6f,\"kld\":%.6f,\"kld_validrows\":%.6f,\"n_valid_rows\":%zu,\"n_skipped_rows\":%zu,"
           "\"same_top\":%zu,\"same_top_pct\":%.3f,\"mean_p_diff_pct\":%.6f,\"rms_p_diff_pct\":%.6f,\"max_p_diff_pct\":%.6f,",
           label.c_str(), pb, pq, n_ctx_b, n_vocab_b, chunk_ok, count,
           ordb == 0 ? "scale_min" : "min_scale", ordq == 0 ? "scale_min" : "min_scale",
           exp(sum_nll_b / (double)count), exp(sum_nll_q / (double)count), sum_kld / (double)count,
           count_v ? sum_kld_v / (double)count_v : 0.0, count_v, n_skipped,
           same_top, 100.0 * (double)same_top / (double)count,
           100.0 * sum_pd / (double)count, 100.0 * sqrt(sum_pd2 / (double)count), 100.0 * max_pd);
    printf("\"ppl_q_chunks\":[");
    for (int c = 0; c < nc; ++c) printf("%s%.6f", c ? "," : "", exp(nllqc[c] / (double)cntc[c]));
    printf("],\"ppl_base_chunks\":[");
    for (int c = 0; c < nc; ++c) printf("%s%.6f", c ? "," : "", exp(nllbc[c] / (double)cntc[c]));
    printf("],\"kld_chunks\":[");
    for (int c = 0; c < nc; ++c) printf("%s%.6f", c ? "," : "", kldc[c] / (double)cntc[c]);
    printf("],\"same_top_pct_chunks\":[");
    for (int c = 0; c < nc; ++c) printf("%s%.3f", c ? "," : "", 100.0 * (double)samec[c] / (double)cntc[c]);
    printf("]}\n");
    fclose(fb); fclose(fq);
    return 0;
}
