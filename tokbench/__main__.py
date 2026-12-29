"""Command line entry point: python -m tokbench"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backends import DEFAULT_SPECS, load_tokenizer
from .metrics import add_relative_cost, corpus_stats, load_parallel, load_words, word_splits
from .report import plot_tokens_per_word, splits_markdown, summary_markdown, write_csv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare how efficiently tokenizers handle Turkish.")
    p.add_argument("--corpus", default="data/parallel_tr_en.tsv", help="TSV of turkish<TAB>english pairs")
    p.add_argument("--words", default="data/long_words.txt", help="Words to show token splits for")
    p.add_argument("--tokenizers", nargs="+", default=DEFAULT_SPECS,
                   help="Specs like tiktoken:o200k_base hf:Qwen/Qwen2.5-0.5B baseline:whitespace")
    p.add_argument("--out", default="results", help="Output folder")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = load_parallel(args.corpus)
    words = load_words(args.words)
    print(f"Loaded {len(pairs)} sentence pairs and {len(words)} words.")

    stats, split_rows = [], []
    for spec in args.tokenizers:
        try:
            tok = load_tokenizer(spec)
        except Exception as exc:  # missing package, gated model, no internet ...
            print(f"  skipped {spec}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        stats.append(corpus_stats(tok, pairs))
        split_rows.extend(word_splits(tok, words))
        print(f"  done    {spec}")

    if not stats:
        print("No tokenizer could be loaded.", file=sys.stderr)
        return 1

    add_relative_cost(stats)
    table = summary_markdown(stats)

    write_csv([s.as_dict() for s in stats], out / "summary.csv")
    write_csv(split_rows, out / "word_splits.csv")
    (out / "summary.md").write_text(table, encoding="utf-8")
    (out / "word_splits.md").write_text(splits_markdown(split_rows, words), encoding="utf-8")
    charted = plot_tokens_per_word(stats, out / "tokens_per_word.png")

    print("\n" + table)
    print(f"Results written to {out}/" + ("" if charted else " (install matplotlib for the chart)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
