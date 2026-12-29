"""Write results as CSV, Markdown and a chart."""

from __future__ import annotations

import csv
from pathlib import Path

from .metrics import CorpusStats


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_markdown(stats: list[CorpusStats]) -> str:
    lines = [
        "| Tokenizer | TR tokens | Tokens / word ↓ | Chars / token ↑ | TR / EN ratio ↓ | Relative cost ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(stats, key=lambda s: s.tokens_per_word):
        lines.append(
            f"| {s.tokenizer} | {s.tr_tokens} | {s.tokens_per_word:.2f} | "
            f"{s.chars_per_token:.2f} | {s.tr_en_ratio:.2f} | {s.relative_cost:.2f}× |"
        )
    return "\n".join(lines) + "\n"


def splits_markdown(rows: list[dict], words: list[str]) -> str:
    tokenizers = list(dict.fromkeys(r["tokenizer"] for r in rows))
    by_key = {(r["tokenizer"], r["word"]): r for r in rows}
    out = []
    for word in words:
        out.append(f"### {word}\n")
        out.append("| Tokenizer | Tokens | Split |\n|---|---:|---|")
        for t in tokenizers:
            r = by_key[(t, word)]
            split = r["split"].replace("|", "\\|")  # keep '|' from breaking the table
            out.append(f"| {t} | {r['tokens']} | `{split}` |")
        out.append("")
    return "\n".join(out)


def plot_tokens_per_word(stats: list[CorpusStats], path: Path) -> bool:
    """Horizontal bar chart of tokens per Turkish word. Returns False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    ordered = sorted(stats, key=lambda s: s.tokens_per_word, reverse=True)
    names = [s.tokenizer for s in ordered]
    values = [s.tokens_per_word for s in ordered]
    colors = ["#9aa0a6" if n.startswith(("Words", "Characters")) else "#1a73e8" for n in names]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.2))
    bars = ax.barh(names, values, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlabel("Tokens per Turkish word (lower is better)")
    ax.set_title("How many tokens does a Turkish word cost?")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, max(values) * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
