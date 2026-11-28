# datasets

Input files for the accuracy track. **No corpus ships with this repository** — see the note at the
bottom for why; generate your own with `scripts/export_token_ids.py`.

## What the board side consumes

`bin/ppl_npu` accepts either of two forms for the token argument:

| Form | Meaning |
|---|---|
| `1234 5678 91011 ...` | a bare list of token ids, separated by spaces or commas |
| `@path/to/file.txt` | read the id list from a text file (recommended for anything longer than a line) |

The id file is a flat sequence: one stream, no document boundaries, one or more ids per line.
Whitespace and newlines are both separators. Ids must be `< n_vocab` of the model you load; a
single out-of-range id aborts the run instead of silently shifting the stream.

The CPU track does **not** take this file: `llama-perplexity -f corpus.txt` re-tokenises plain
text, so it needs the plain-text twin of the same corpus. `export_token_ids.py` writes both from
one source so the two tracks stay aligned (METHOD.md, "token streams must match").

## Generating a token file

On the x86 host (needs `transformers`, no GPU):

```bash
python3 scripts/export_token_ids.py --tokenizer "$MODELS_DIR/Qwen2.5-1.5B-Instruct" \
    --corpus my_corpus.txt --out datasets/tokens_mine.json --split blank --max-tokens 200000
```

Outputs, all from the same source text:

- `tokens_mine.json` — full record (tokenizer, vocab size, per-document ids)
- `tokens_mine.txt` — flat id stream, feed to `ppl_npu` as `@datasets/tokens_mine.txt`
- `tokens_mine_plain.txt` — plain text, feed to `llama-perplexity -f`

Encoder settings matter for comparability: `add_special_tokens=False` (no BOS/EOS — the CPU side
does not add them either, and adding them on one side shifts every scored position by a token);
documents below `--min-tokens` (32 by default) are dropped because they make per-chunk statistics
unstable; use the tokenizer that matches the weights family, not an arbitrary Qwen checkpoint.

## Sizing

METHOD.md defines the evaluation on a small corpus — a few KB of running English prose, on the
order of one thousand tokens. That fills two 512-token chunks and loses nothing to the warm-up
region, while keeping one logit dump within a few GB (PITFALLS §8). For more coverage, add
documents and raise `--max-tokens`, but keep the corpus at least a few tokens longer than `n_ctx`
so the last chunk is not entirely warm-up.

## Why no corpus is included

1. The text used during development was third-party content (project documentation, licence
   headers, prose excerpts) whose redistribution terms are not ours to grant.
2. Even for freely licensed text, shipping the exact corpus would let anyone reproduce the exact
   recorded numbers rather than the *method*, which is the point of this repository.

Any coherent English text of similar length gives the same pipeline and a comparable shape of
result; record the corpus hash alongside your own results so future runs stay comparable.
*（内容由AI生成，仅供参考）*
