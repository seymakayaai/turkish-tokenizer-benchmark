"""Tokenizer backends behind one small interface.

A tokenizer is described by a spec string ``"<kind>:<name>"``:

    baseline:whitespace       split on spaces (reference point)
    baseline:chars            one token per character (reference point)
    tiktoken:o200k_base       OpenAI encoding used by GPT-4o
    hf:<org>/<model>          any Hugging Face tokenizer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# Tokenizers compared by default. Hugging Face models marked "gated" need
# `huggingface-cli login` and accepting the model licence on its page first.
DEFAULT_SPECS: list[str] = [
    "baseline:whitespace",
    "tiktoken:o200k_base",               # GPT-4o, GPT-4.1, GPT-5 series
    "tiktoken:cl100k_base",              # GPT-4 / GPT-3.5 (older)
    "hf:google/gemma-4-E2B",             # Gemma 4
    "hf:google/gemma-2-2b",              # Gemma 2 (older, gated)
    "hf:Qwen/Qwen3.5-27B",               # Qwen 3.5
    "hf:Qwen/Qwen2.5-0.5B",              # Qwen 2.5 (older)
    "hf:dbmdz/bert-base-turkish-cased",  # BERTurk (Turkish-specific vocab)
    "hf:BILGEM-AI/Bilge-9B-base",        # TUBITAK BILGEM Bilge (gated)
]

FRIENDLY_NAMES = {
    "baseline:whitespace": "Words (whitespace)",
    "baseline:chars": "Characters",
    "tiktoken:o200k_base": "GPT-4o / GPT-5 (o200k_base)",
    "tiktoken:cl100k_base": "GPT-4 (cl100k_base)",
    "hf:google/gemma-4-E2B": "Gemma 4",
    "hf:google/gemma-2-2b": "Gemma 2",
    "hf:Qwen/Qwen3.5-27B": "Qwen 3.5",
    "hf:Qwen/Qwen2.5-0.5B": "Qwen 2.5",
    "hf:dbmdz/bert-base-turkish-cased": "BERTurk",
    "hf:BILGEM-AI/Bilge-9B-base": "Bilge 9B",
}


@dataclass
class Tokenizer:
    """A named function that turns text into a list of token strings."""

    spec: str
    name: str
    _split: Callable[[str], list[str]]

    def tokenize(self, text: str) -> list[str]:
        return self._split(text)

    def count(self, text: str) -> int:
        return len(self._split(text))


def _baseline(name: str) -> Callable[[str], list[str]]:
    if name == "whitespace":
        return lambda text: text.split()
    if name == "chars":
        return lambda text: [c for c in text if not c.isspace()]
    raise ValueError(f"Unknown baseline '{name}'. Use 'whitespace' or 'chars'.")


def _tiktoken(encoding_name: str) -> Callable[[str], list[str]]:
    import tiktoken

    enc = tiktoken.get_encoding(encoding_name)

    def split(text: str) -> list[str]:
        ids = enc.encode(text)
        # A single token can hold part of a multi-byte letter (ş, ğ, ı ...),
        # so decode leniently; this only affects display, not the count.
        return [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]

    return split


def _huggingface(model_id: str) -> Callable[[str], list[str]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)

    def split(text: str) -> list[str]:
        ids = tok.encode(text, add_special_tokens=False)
        return [tok.decode([i]) for i in ids]

    return split


def load_tokenizer(spec: str) -> Tokenizer:
    """Build a Tokenizer from a spec string such as ``tiktoken:o200k_base``."""
    kind, sep, name = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"Bad tokenizer spec '{spec}'. Expected '<kind>:<name>'.")

    builders = {"baseline": _baseline, "tiktoken": _tiktoken, "hf": _huggingface}
    if kind not in builders:
        raise ValueError(f"Unknown tokenizer kind '{kind}'. Use one of {sorted(builders)}.")

    return Tokenizer(spec=spec, name=FRIENDLY_NAMES.get(spec, name), _split=builders[kind](name))
