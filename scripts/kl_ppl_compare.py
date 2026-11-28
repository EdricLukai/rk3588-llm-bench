# -*- coding: utf-8 -*-
"""
kl_ppl_compare.py -- PPL (+SE), KL divergence and top-1 agreement from two structurally
identical log-prob dumps: one produced by src/ppl_npu.cpp (NPU) and one by
llama-perplexity --save-all-logits (CPU).

dump layout (_logits_ header, uint16 quantised log-probs):
  8B   b"_logits_"
  int32 n_ctx, int32 n_vocab, int32 n_chunk
  int32 tokens[n_chunk * n_ctx]
  uint16 rows[n_row][nv], n_row = n_chunk * (n_ctx - n_ctx // 2 - 1),
         nv = 2 * ((n_vocab + 1) // 2) + 4
  the first 4 uint16 of a row are two float32 {scale, shift}; log_prob = q * scale + shift

Alignment (same convention as the C++ side, cross-checked against the native PPL numbers):
  row r of chunk c corresponds to position c * n_ctx + (n_ctx // 2 + 1) + r,
  target token = tokens[position]; i.e. per chunk tokens[c*n_ctx + n_ctx//2 + 1 .. c*n_ctx + n_ctx - 1]
  are scored, n_ctx // 2 - 1 positions in total.

usage: python3 kl_ppl_compare.py ref.bin q.bin tag out.json
"""
import sys
import os
import json
import struct
import math
import numpy as np


def load_dump(path):
    with open(path, 'rb') as f:
        magic = f.read(8)
        if magic != b'_logits_':
            raise ValueError('bad magic: %r' % magic)
        n_ctx = struct.unpack('<I', f.read(4))[0]
        n_vocab = struct.unpack('<i', f.read(4))[0]
        n_chunk = struct.unpack('<i', f.read(4))[0]
        tokens = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype='<i4').copy()
        nv = 2 * ((n_vocab + 1) // 2) + 4
        n_row = (n_ctx - n_ctx // 2 - 1) * n_chunk
        raw = np.frombuffer(f.read(n_row * nv * 2), dtype='<u2').reshape(n_row, nv).copy()
    return n_ctx, n_vocab, n_chunk, tokens, raw


def dequant(raw, n_vocab):
    hdr = np.ascontiguousarray(raw[:, :4]).view('<f4')
    scale = hdr[:, 0:1].astype(np.float32)
    shift = hdr[:, 1:2].astype(np.float32)
    return raw[:, 4:4 + n_vocab].astype(np.float32) * scale + shift


def target_positions(n_ctx, n_chunk):
    first = n_ctx // 2
    return np.array([c * n_ctx + first + 1 + r
                     for c in range(n_chunk) for r in range(n_ctx - first - 1)], dtype=np.int64)


def stats(nll, tag):
    n = nll.size
    return {
        tag + '_ppl': float(math.exp(nll.mean())),
        tag + '_ppl_se': float(math.exp(nll.mean()) * nll.std(ddof=1) / math.sqrt(n)),
        tag + '_nll_mean': float(nll.mean()),
        tag + '_nll_se': float(nll.std(ddof=1) / math.sqrt(n)),
    }


def main():
    if len(sys.argv) < 5:
        sys.stderr.write(__doc__)
        return 2
    ref_path, q_path, tag, out_json = sys.argv[1:5]

    n_ctx, n_vocab, n_chunk, tokens, raw_ref = load_dump(ref_path)
    n_ctx_q, n_vocab_q, n_chunk_q, tokens_q, raw_q = load_dump(q_path)
    assert n_ctx == n_ctx_q and n_vocab == n_vocab_q and n_chunk == n_chunk_q, \
        'header mismatch between the two dumps'
    assert tokens.size == tokens_q.size and (tokens == tokens_q).all(), \
        'token streams differ - the two runs did not see the same corpus'
    del tokens_q

    pos = target_positions(n_ctx, n_chunk)
    tid = tokens[pos]
    n_row = raw_ref.shape[0]
    assert pos.size == n_row, 'target count %d != row count %d' % (pos.size, n_row)

    res = {
        'tag': tag,
        'ref_path': os.path.basename(ref_path),
        'q_path': os.path.basename(q_path),
        'count': int(n_row), 'n_ctx': int(n_ctx), 'n_chunk': int(n_chunk),
        'n_vocab': int(n_vocab),
        'score_first_pos': int(n_ctx // 2 + 1), 'row_idx': list(range(n_row)),
        'tokens': tokens.tolist(),
    }

    lp_ref = dequant(raw_ref, n_vocab)
    del raw_ref
    nll_ref = -lp_ref[np.arange(n_row), tid]
    res.update(stats(nll_ref, 'ref'))

    lp_q = dequant(raw_q, n_vocab)
    del raw_q
    nll_q = -lp_q[np.arange(n_row), tid]
    res.update(stats(nll_q, 'q'))

    # paired differences: the PPL SEs of the two runs are NOT independent, so the paired
    # standard error is reported separately from the naive hypot() combination
    diff = nll_q - nll_ref
    res['ppl_diff'] = res['q_ppl'] - res['ref_ppl']
    res['ppl_diff_se'] = float(math.hypot(res['ref_ppl_se'], res['q_ppl_se']))
    res['ppl_diff_paired_se'] = float(res['q_ppl'] * diff.std(ddof=1) / math.sqrt(n_row))
    res['ppl_ratio'] = res['q_ppl'] / res['ref_ppl']
    res['ln_ppl_ratio'] = float(math.log(res['ppl_ratio']))
    res['ln_ppl_ratio_se'] = float(diff.std(ddof=1) / math.sqrt(n_row))
    res['mean_nll_diff'] = float(diff.mean())
    res['mean_nll_diff_se'] = float(diff.std(ddof=1) / math.sqrt(n_row))
    res['cor_ln_ppl'] = float(np.corrcoef(nll_ref, nll_q)[0, 1] * 100.0)

    m = np.maximum(lp_ref.max(axis=1, keepdims=True), lp_q.max(axis=1, keepdims=True))
    p_ref = np.exp(lp_ref - m)
    p_ref /= p_ref.sum(axis=1, keepdims=True)
    p_q = np.exp(lp_q - m)
    p_q /= p_q.sum(axis=1, keepdims=True)
    del lp_ref, lp_q, m

    kld_rq = np.sum(p_ref * (np.log(p_ref) - np.log(p_q)), axis=1)
    kld_qr = np.sum(p_q * (np.log(p_q) - np.log(p_ref)), axis=1)
    res['kld_ref_q'] = float(kld_rq.mean())
    res['kld_ref_q_se'] = float(kld_rq.std(ddof=1) / math.sqrt(n_row))
    res['kld_ref_q_max'] = float(kld_rq.max())
    res['kld_ref_q_median'] = float(np.median(kld_rq))
    res['kld_ref_q_p95'] = float(np.percentile(kld_rq, 95))
    res['kld_q_ref'] = float(kld_qr.mean())
    res['kld_q_ref_se'] = float(kld_qr.std(ddof=1) / math.sqrt(n_row))
    res['kld_sym_mean'] = float(0.5 * (kld_rq.mean() + kld_qr.mean()))

    dp = 100.0 * (p_q[np.arange(n_row), tid] - p_ref[np.arange(n_row), tid]) \
        / p_ref[np.arange(n_row), tid]
    res['dp_mean_pct'] = float(dp.mean())
    res['dp_mean_se_pct'] = float(dp.std(ddof=1) / math.sqrt(n_row))
    res['dp_median_pct'] = float(np.median(dp))
    res['dp_rms_pct'] = float(np.sqrt((dp ** 2).mean()))
    res['dp_p95_abs_pct'] = float(np.percentile(np.abs(dp), 95))

    top_ref = p_ref.argmax(axis=1)
    top_q = p_q.argmax(axis=1)
    same = (top_ref == top_q)
    res['same_top_p_pct'] = float(100.0 * same.mean())
    res['same_top_p_se_pct'] = float(100.0 * same.std(ddof=1) / math.sqrt(n_row))
    k = 5
    part_ref = np.argpartition(-p_ref, k, axis=1)[:, :k]
    part_q = np.argpartition(-p_q, k, axis=1)[:, :k]
    hit5 = np.array([len(set(a) & set(b))
                     for a, b in zip(part_ref.tolist(), part_q.tolist())], dtype=np.float64)
    res['top5_overlap_mean'] = float(hit5.mean())
    res['top5_overlap_pct'] = float(100.0 * hit5.mean() / k)

    # high-confidence subset: percentages on low-probability positions are dominated by noise,
    # so the same deltas are reported again restricted to ref top-1 probability >= 0.5
    p_ref_t = p_ref[np.arange(n_row), tid]
    hi = p_ref_t >= 0.5
    res['n_high_conf'] = int(hi.sum())
    res['dp_high_conf_signed_pct'] = float(dp[hi].mean()) if hi.any() else None
    res['dp_high_conf_abs_pct'] = float(np.abs(dp[hi]).mean()) if hi.any() else None
    res['same_top_high_conf_pct'] = float(100.0 * same[hi].mean()) if hi.any() else None

    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print('==== %s ====' % tag)
    print('  rows=%d  n_ctx=%d  n_chunk=%d  n_vocab=%d' % (n_row, n_ctx, n_chunk, n_vocab))
    print('  PPL_ref=%.6f +-%.6f   PPL_q=%.6f +-%.6f'
          % (res['ref_ppl'], res['ref_ppl_se'], res['q_ppl'], res['q_ppl_se']))
    print('  dPPL=%.6f  ratio=%.6f (%.4f%%)'
          % (res['ppl_diff'], res['ppl_ratio'], 100 * (res['ppl_ratio'] - 1)))
    print('  mean_nll_diff=%.6f +-%.6f (paired)   cor_ln_ppl=%.2f%%'
          % (res['mean_nll_diff'], res['mean_nll_diff_se'], res['cor_ln_ppl']))
    print('  KLD(ref||q)=%.6f +-%.6f  median=%.6f p95=%.6f max=%.6f'
          % (res['kld_ref_q'], res['kld_ref_q_se'], res['kld_ref_q_median'],
             res['kld_ref_q_p95'], res['kld_ref_q_max']))
    print('  KLD(q||ref)=%.6f +-%.6f   KLD_sym=%.6f'
          % (res['kld_q_ref'], res['kld_q_ref_se'], res['kld_sym_mean']))
    print('  dp(%%): mean=%.4f +-%.4f  median=%.4f  RMS=%.4f  p95|dp|=%.4f'
          % (res['dp_mean_pct'], res['dp_mean_se_pct'], res['dp_median_pct'],
             res['dp_rms_pct'], res['dp_p95_abs_pct']))
    print('  same_top1=%.2f%% +-%.2f%%   top5 overlap=%.2f%%'
          % (res['same_top_p_pct'], res['same_top_p_se_pct'], res['top5_overlap_pct']))
    print('  high-conf(p_ref>=0.5) n=%d  dP%% signed=%.4f  |dP%%|=%.4f  same_top1=%.2f%%'
          % (res['n_high_conf'], res['dp_high_conf_signed_pct'] or 0.0,
             res['dp_high_conf_abs_pct'] or 0.0, res['same_top_high_conf_pct'] or 0.0))
    print('  -> %s' % out_json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
