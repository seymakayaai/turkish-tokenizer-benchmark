from pathlib import Path

import pytest

from tokbench.__main__ import main
from tokbench.backends import load_tokenizer
from tokbench.metrics import add_relative_cost, corpus_stats, load_parallel, word_splits

DATA = Path(__file__).resolve().parent.parent / "data"
PAIRS = [("Faturanız hazırlandı.", "Your invoice is ready."), ("Kitap okuyorum.", "I am reading a book.")]


def test_load_parallel_skips_comments_and_header():
    pairs = load_parallel(DATA / "parallel_tr_en.tsv")
    assert len(pairs) == 24
    assert all(tr and en for tr, en in pairs)
    assert pairs[0][0].startswith("Bugün")


def test_bad_spec_raises():
    with pytest.raises(ValueError):
        load_tokenizer("no-colon")
    with pytest.raises(ValueError):
        load_tokenizer("unknown:thing")


def test_whitespace_baseline_is_one_token_per_word():
    stats = corpus_stats(load_tokenizer("baseline:whitespace"), PAIRS)
    assert stats.tokens_per_word == 1.0
    assert stats.tr_tokens == 4
    assert stats.en_tokens == 9
    assert stats.tr_en_ratio == 0.444


def test_char_baseline_counts_letters():
    tok = load_tokenizer("baseline:chars")
    assert tok.count("ev ev") == 4
    stats = corpus_stats(tok, PAIRS)
    assert stats.chars_per_token == 1.0


def test_relative_cost_ignores_baselines():
    stats = [corpus_stats(load_tokenizer(s), PAIRS) for s in ("baseline:whitespace", "baseline:chars")]
    add_relative_cost(stats)
    assert min(s.relative_cost for s in stats) == 1.0


def test_word_splits_format():
    rows = word_splits(load_tokenizer("baseline:chars"), ["ev"])
    assert rows == [{"tokenizer": "Characters", "word": "ev", "tokens": 2, "split": "e|v"}]


def test_cli_end_to_end(tmp_path):
    code = main([
        "--corpus", str(DATA / "parallel_tr_en.tsv"),
        "--words", str(DATA / "long_words.txt"),
        "--tokenizers", "baseline:whitespace", "baseline:chars", "hf:does-not/exist-xyz",
        "--out", str(tmp_path),
    ])
    assert code == 0
    for name in ("summary.csv", "summary.md", "word_splits.csv", "word_splits.md"):
        assert (tmp_path / name).exists()
    assert "Characters" in (tmp_path / "summary.md").read_text(encoding="utf-8")
