#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_token_ids.py -- encode an evaluation corpus into a token id stream (run on the x86 host)

Why this step exists
  The board side needs a *known* token id sequence to do teacher forcing for PPL, but the board
  does not need (and should not install) transformers. Tokenisation is therefore done once on the
  conversion host with the official tokenizer, and the board only reads the resulting file.

  Doing it this way also guarantees that the CPU track (llama-perplexity) and the NPU track
  (RKLLM_INFER_GET_LOGITS) see exactly the same tokens -- without that, a PPL/KLD comparison
  between the two tracks is meaningless.

Environment
  x86_64 Linux, transformers >= 4.37 for Qwen2.5:
      pip install transformers

Usage
  python3 export_token_ids.py --tokenizer /path/to/Qwen2.5-1.5B \\
      --corpus corpus_en.txt --out datasets/tokens_en.json --max-tokens 200000

  Produces tokens_en.json (full record) and tokens_en.txt (space separated ids, same source).

Board side:
  bin/ppl_npu model.rkllm @datasets/tokens_en.txt 512 --save-logits dumps/w8a8_logits.bin
"""

from __future__ import print_function

import argparse
import json
import os
import sys


def load_corpus(path, split_mode):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    if split_mode == "blank":
        docs = [b.strip() for b in raw.split("\n\n")]
    else:  # line
        docs = [ln.strip() for ln in raw.splitlines()]

    return [d for d in docs if d]


def main():
    ap = argparse.ArgumentParser(description="encode a corpus into token ids for board-side PPL")
    ap.add_argument("--tokenizer", required=True,
                    help="tokenizer directory (HF layout) or a HF model name")
    ap.add_argument("--corpus", required=True, help="plain text corpus")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--split", choices=["line", "blank"], default="line",
                    help="line = one document per line (default), blank = split on empty lines")
    ap.add_argument("--max-docs", type=int, default=0, help="max documents (0 = unlimited)")
    ap.add_argument("--max-tokens", type=int, default=0, help="token budget (0 = unlimited)")
    ap.add_argument("--min-tokens", type=int, default=32, help="drop documents shorter than this")
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        sys.stderr.write("[FATAL] transformers missing: pip install transformers\n")
        return 2

    print("[tokenizer] loading %s" % args.tokenizer)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    vocab_size = int(tok.vocab_size)
    print("[tokenizer] class=%s  vocab_size=%d" % (type(tok).__name__, vocab_size))

    docs = load_corpus(args.corpus, args.split)
    print("[corpus] %s -> %d documents (split=%s)" % (args.corpus, len(docs), args.split))

    out_docs, out_text, total = [], [], 0
    for d in docs:
        if args.max_docs and len(out_docs) >= args.max_docs:
            break
        if args.max_tokens and total >= args.max_tokens:
            break
        # add_special_tokens=False: a PPL corpus must not be perturbed by BOS/EOS, and
        # llama-perplexity does not add them either -- both tracks must agree on this
        ids = tok.encode(d, add_special_tokens=False)
        if len(ids) < args.min_tokens:
            continue
        if any(i >= vocab_size for i in ids):
            sys.stderr.write("[warn] out-of-range id, document skipped\n")
            continue
        out_docs.append(ids)
        out_text.append(d)
        total += len(ids)

    if not out_docs:
        sys.stderr.write("[FATAL] no usable document, check --min-tokens / corpus encoding\n")
        return 2

    payload = {
        "tokenizer": str(args.tokenizer),
        "tokenizer_class": type(tok).__name__,
        "vocab_size": vocab_size,
        "add_special_tokens": False,
        "split": args.split,
        "n_docs": len(out_docs),
        "n_tokens": total,
        "docs": out_docs,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print("[saved] %s  (%d documents / %d tokens)" % (args.out, len(out_docs), total))

    # flat id stream: the format ppl_npu accepts as @file
    stem = os.path.splitext(args.out)[0]
    ids_path = stem + ".txt"
    with open(ids_path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(i) for d in out_docs for i in d))
        f.write("\n")
    print("[saved] %s  (token id stream, engine = same corpus as the JSON)" % ids_path)

    # plain text twin: feed this to llama-perplexity so both tracks read the same bytes
    txt_path = stem + "_plain.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_text))
    print("[saved] %s  (same source, for llama-perplexity)" % txt_path)

    print("\nnext step (board side):")
    print("  bin/ppl_npu <model.rkllm> @%s 512 --save-logits dumps/<tier>_logits.bin"
          % ids_path)
    print("  scripts/ppl_triple.sh          # full three-tier flow")
    return 0


if __name__ == "__main__":
    sys.exit(main())
