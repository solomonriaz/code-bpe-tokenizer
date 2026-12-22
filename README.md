# code-bpe-tokenizer

[![tests](https://github.com/solomonriaz/code-bpe-tokenizer/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/code-bpe-tokenizer/actions/workflows/tests.yml)

Byte-level BPE written from scratch (`src/bpe.py`, about 100 lines),
trained on Python source and compared with GPT-2's tokenizer. The tests
also include an experiment that failed: a pre-tokenizer I designed to be
"code-aware" made compression worse.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Training on Python needs 46% fewer tokens than GPT-2's tokenizer. GPT-2, 50,257 1,522,899; trained, 1,024 1,193,329; trained, 4,096 926,441; trained, 8,192 857,479; trained, 16,384 816,670">
</picture>

## Setup

- **Corpus:** the `Lib/` folder of CPython 3.13.0 (1,726 `.py` files).
  Files are split by a hash of their name: 12.0 MB from 1,554 files for
  training, 172 files (3.1 MB) held out for testing.
- **Training:** standard byte-level BPE. Text is split into pre-tokens by
  a regex, then the most frequent adjacent pair is merged repeatedly.
  Pair counts are updated incrementally, touching only the words that
  contain the merged pair. Encoding applies merges in learned order, and
  `decode(encode(x)) == x` is checked on every test file.
- **Two pre-tokenizers:**
  - `gpt2_split`: GPT-2's regex.
  - `code_split`: my variant. It keeps runs of spaces together, splits a
    newline from the indentation after it, and keeps `_` inside
    identifiers.
- **Metric:** tokens needed for the held-out files (fewer is better) and
  bytes per token.

## Results

From `metrics.json`, written by `python train.py`. GPT-2's tokenizer
(50,257 tokens, trained on web text) needs **1,522,899 tokens**
(2.06 bytes/token) for the test files.

| Vocabulary | GPT-2 split: tokens | vs GPT-2 | Bytes/token | Code split: tokens | vs GPT-2 |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1,193,329 | 0.78 | 2.62 | 1,269,741 | 0.83 |
| 4,096 | 926,441 | 0.61 | 3.38 | 995,071 | 0.65 |
| 8,192 | 857,479 | 0.56 | 3.65 | 919,703 | 0.60 |
| **16,384** | **816,670** | **0.54** | **3.83** | 869,957 | 0.57 |

- **Training on the domain matters more than size.** A 1,024-token
  vocabulary trained on Python already needs 22% fewer tokens than GPT-2's
  50,257, and a 16,384-token one needs 46% fewer. Each token is a forward
  pass in a language model, so this means longer usable context and
  cheaper inference on code.
- **My "code-aware" split was worse at every size**, 6–8% more tokens.
  The reason is indentation. GPT-2's `\s+(?!\S)` rule keeps a newline
  and the indentation after it in one pre-token (`"\n        "`), so BPE
  learns "new line, 8 spaces in" as a single token. My split put the
  newline and the spaces in separate pre-tokens, and BPE cannot merge
  across pre-tokens, so every indented line cost an extra token. The share
  of whitespace-only tokens shows it: 18.7% vs 10.3%.
- **The longest learned tokens are ASCII art:** borders of tables inside
  docstrings (`'+-----+-----+'`) and `####...` comment banners. BPE
  rewards any frequent byte run, so a handful of files can spend
  vocabulary on decoration.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # CPython 3.13.0 source, Lib/*.py into data/
python train.py              # pure Python, ~10 minutes; writes metrics.json and vocab/
pytest -q
```

`vocab/*.json` holds the 16,384-token merge lists as `[left, right, new_id]`.

## Limitations

- **Compression is not model quality.** Fewer tokens is cheaper, but no
  language model was trained here to check that the vocabularies also
  model code better.
- **One language, one code base.** CPython's standard library has its own
  style. Code from other projects or languages will compress differently.
- **Pure Python training** is slow (2–7 minutes for 12 MB); the times in
  `metrics.json` are from one run on an M4. Production tokenizers train
  in Rust on gigabytes.

## Data

CPython 3.13.0 source code, Python Software Foundation License,
downloaded from GitHub by the script and not included here.

## License

MIT, for the code in this repository.
