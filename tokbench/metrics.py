"""Corpus loading and the efficiency metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .backends import Tokenizer


def load_parallel(path: str | Path) -> list[tuple[str, str]]:
    """Read a TSV of (turkish, english) pairs, skipping comments and the header."""
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tr, _, en = line.partition("\t")
        if (tr, en) == ("tr", "en"):
            continue
        if not en:
            raise ValueError(f"Line without a tab-separated English sentence: {line!r}")
        pairs.append((tr.strip(), en.strip()))
    return pairs


def load_words(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [w.strip() for w in lines if w.strip() and not w.startswith("#")]


@dataclass
class CorpusStats:
    tokenizer: str
    tr_tokens: int
    en_tokens: int
    tokens_per_word: float   # Turkish tokens / Turkish words (lower is better)
    chars_per_token: float   # Turkish characters / token (higher is better)
    tr_en_ratio: float       # Turkish tokens / English tokens for the same meaning
    relative_cost: float = 1.0  # tr_tokens / fewest tr_tokens among tokenizers

    def as_dict(self) -> dict:
        return asdict(self)


def corpus_stats(tokenizer: Tokenizer, pairs: list[tuple[str, str]]) -> CorpusStats:
    tr_text = [tr for tr, _ in pairs]
    en_text = [en for _, en in pairs]

    tr_tokens = sum(tokenizer.count(t) for t in tr_text)
    en_tokens = sum(tokenizer.count(t) for t in en_text)
    tr_words = sum(len(t.split()) for t in tr_text)
    tr_chars = sum(len(t.replace(" ", "")) for t in tr_text)

    return CorpusStats(
        tokenizer=tokenizer.name,
        tr_tokens=tr_tokens,
        en_tokens=en_tokens,
        tokens_per_word=round(tr_tokens / tr_words, 3),
        chars_per_token=round(tr_chars / tr_tokens, 3),
        tr_en_ratio=round(tr_tokens / en_tokens, 3),
    )


def add_relative_cost(stats: list[CorpusStats]) -> list[CorpusStats]:
    """Express each tokenizer's Turkish token count relative to the most efficient one.

    Baselines are excluded from the minimum because they are not real models.
    """
    real = [s for s in stats if not s.tokenizer.startswith(("Words", "Characters"))] or stats
    best = min(s.tr_tokens for s in real)
    for s in stats:
        s.relative_cost = round(s.tr_tokens / best, 3)
    return stats


def word_splits(tokenizer: Tokenizer, words: list[str]) -> list[dict]:
    """How each word is split, e.g. 'fatura|landır|ılmamış'."""
    rows = []
    for word in words:
        pieces = tokenizer.tokenize(word)
        rows.append({
            "tokenizer": tokenizer.name,
            "word": word,
            "tokens": len(pieces),
            "split": "|".join(p.strip() or "·" for p in pieces),
        })
    return rows
