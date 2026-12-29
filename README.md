# Turkish Tokenizer Benchmark

![tests](https://github.com/seymakayaai/turkish-tokenizer-benchmark/actions/workflows/tests.yml/badge.svg)

**Try it in your browser:** [Turkish Tokenizer Playground](https://huggingface.co/spaces/seymakaya/turkish-tokenizer-playground). Type a sentence and watch six tokenizers chop it up.

I spend a lot of my time feeding Turkish receipts to language models. At some point the bills started looking bigger than the amount of text going in, and the culprit turned out to be tokens.

Before a model reads anything, a tokenizer chops the text into pieces, and you pay per piece. English gets big, efficient pieces. Turkish builds words by stacking suffixes, so it often gets shredded. Then I saw a post comparing how many tokens a few models need for *Çekoslovakyalılaştıramadıklarımızdanmışsınız*, and I wanted to check it properly, with more than one word.

So I wrote 24 short Turkish sentences, mostly the kind of thing you'd find on an invoice, a bank notification or an energy report, translated each one into English, and counted.

## What I found

![Tokens per Turkish word](results/tokens_per_word.png)

| Tokenizer | TR tokens | Tokens / word ↓ | Chars / token ↑ | TR / EN ratio ↓ | Relative cost ↓ |
|---|---:|---:|---:|---:|---:|
| Words (whitespace) | 175 | 1.00 | 7.58 | 0.60 | 0.71× |
| Bilge 9B | 248 | 1.42 | 5.35 | 0.75 | 1.00× |
| BERTurk | 277 | 1.58 | 4.79 | 0.49 | 1.12× |
| Gemma 4 | 397 | 2.27 | 3.34 | 1.19 | 1.60× |
| Gemma 2 | 422 | 2.41 | 3.14 | 1.27 | 1.70× |
| GPT-4o / GPT-5 (o200k_base) | 425 | 2.43 | 3.12 | 1.29 | 1.71× |
| Qwen 3.5 | 436 | 2.49 | 3.04 | 1.31 | 1.76× |
| Qwen 2.5 | 502 | 2.87 | 2.64 | 1.51 | 2.02× |
| GPT-4 (cl100k_base) | 608 | 3.47 | 2.18 | 1.84 | 2.45× |

Short version: Bilge 9B, TÜBİTAK BİLGEM's Turkish-first model, reads Turkish at 1.42 tokens per word. Gemma 4, the best of the big multilingual models, needs 2.27. GPT-5 still uses the same tokenizer as GPT-4o, so OpenAI's Turkish cost hasn't moved since 2024: 71% more tokens than Bilge for the same sentences.

The newest models surprised me the most. Gemma 4 and Qwen 3.5 come with vocabularies of around 250K tokens, and they did improve on their previous versions (by 6% and 13%). They're still 60–76% behind Bilge. A bigger vocabulary helps. Building it with Turkish in mind helps a lot more.

I also checked whether Bilge was winning by being bad at English. It isn't: its English sentences come out at about 331 tokens, GPT-5's at about 330.

A note on BERTurk: its TR/EN ratio looks great only because it handles English badly, and it's an encoder, so nobody pays for it per token. I kept it in as a reference for what a Turkish-only vocabulary can do.

## The word that started it

| Tokenizer | Tokens | *Çekoslovakyalılaştıramadıklarımızdanmışsınız* |
|---|---:|---|
| Bilge 9B | 9 | `Çek·oslov·ak·yal·ılaştır·amadık·larımızdan·mış·sınız` |
| BERTurk | 10 | `Çek·os·lovak·yalı·laştır·amadı·k·larımızdan·mışsın·ız` |
| Gemma 4 | 16 | `Ç·ek·os·lov·aky·alı·laşt·ı·ram·ad·ık·larımız·dan·mış·s·ınız` |
| Gemma 2 | 16 | `Ç·ek·os·lovak·yal·ı·laş·tı·ra·mad·ık·larımız·dan·mış·s·ınız` |
| Qwen 3.5 | 16 | `Ç·ek·os·lovak·yal·ıla·şt·ı·ram·ad·ıklar·ımız·dan·mış·s·ınız` |
| Qwen 2.5 | 17 | `Ç·ek·os·lovak·yal·ı·la·şt·ı·ram·ad·ıkl·ar·ımız·dan·mış·sınız` |
| GPT-4o / GPT-5 | 18 | `Ç·ek·os·lov·ak·yal·ı·la·şt·ı·ram·ad·ık·larımız·dan·mış·s·ınız` |
| GPT-4 | 21 | `Ç·ek·os·lovak·yal·ı·la·şt·ı·ram·ad·ıkl·ar·ım·ız·dan·m·ış·s·ını·z` |

Bilge cuts roughly where a Turkish teacher would: *-laştır*, *-amadık*, *-larımızdan*, *-mış*, *-sınız*. Everyone else lands somewhere between 16 and 18 pieces and turns *-laştır* into `ı·la·şt·ı`. My counts match the ones in the original post (Bilge 9, Gemma 16, GPT-4o 18), which was a nice sanity check.

The rest of the words are in [`results/word_splits.md`](results/word_splits.md).

## Run it yourself

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

hf auth login                      # Bilge and Gemma are gated
python -m tokbench                 # writes everything to results/
python -m pytest
```

Only tokenizer files get downloaded (a few MB each), never model weights. If a model can't be loaded, it's skipped and the rest still runs.

Want to try another tokenizer?

```bash
python -m tokbench --tokenizers tiktoken:o200k_base hf:<org>/<model> baseline:whitespace
```

Your own sentences go in `data/parallel_tr_en.tsv`, one `turkish<TAB>english` pair per line.

## What this doesn't tell you

24 sentences is enough to see the gap, not enough to call it a benchmark. And fewer tokens means a cheaper bill and more room in the context window. It doesn't mean better answers; that needs its own evaluation, and it's next on my list.

The numbers are from December 2026. Tokenizers change, so I'll rerun this when they do.

## License

MIT
