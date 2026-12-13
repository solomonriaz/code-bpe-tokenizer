"""Train byte-level BPE on Python source and measure how well it compresses
held-out code, against GPT-2's tokenizer.

    python scripts/download.py && python train.py

Writes metrics.json and vocab/*.json; README numbers come from metrics.json.
"""

import hashlib
import json
import pathlib
import time

from transformers import AutoTokenizer

from src.bpe import BPE, CODE_SPLIT, GPT2_SPLIT

ROOT = pathlib.Path(__file__).resolve().parent
SIZES = [1024, 4096, 8192, 16384]
TRAIN_BYTES = 12_000_000  # cap, to keep pure-Python training to minutes


def split(files):
    """Hash each file name: about 10% go to test, the rest to train."""
    train, test = [], []
    for f in files:
        bucket = int(hashlib.sha1(f.name.encode()).hexdigest(), 16) % 10
        (test if bucket == 0 else train).append(f)
    return train, test


def prefix(bpe: BPE, size: int) -> BPE:
    """The tokenizer made by only the first size-256 merges."""
    small = BPE(bpe.pattern.pattern)
    small.merges = {p: i for p, i in bpe.merges.items() if i < size}
    small.vocab = {i: b for i, b in bpe.vocab.items() if i < size}
    return small


def main() -> None:
    files = sorted((ROOT / "data" / "cpython-lib").glob("*.py"))
    train_files, test_files = split(files)
    read = lambda f: f.read_text(encoding="utf-8", errors="replace")
    train_text, used = [], 0
    for f in train_files:
        t = read(f)
        if used + len(t.encode()) > TRAIN_BYTES:
            break
        train_text.append(t)
        used += len(t.encode())
    train_text = "\n".join(train_text)
    test_texts = [read(f) for f in test_files]
    test_bytes = sum(len(t.encode()) for t in test_texts)

    gpt2 = AutoTokenizer.from_pretrained("gpt2")
    gpt2_tokens = sum(len(gpt2.encode(t)) for t in test_texts)

    results = {
        "data": {"train_files_available": len(train_files),
                 "train_bytes": used, "test_files": len(test_files), "test_bytes": test_bytes},
        "gpt2_tokenizer": {"vocab": len(gpt2), "tokens": gpt2_tokens,
                           "bytes_per_token": round(test_bytes / gpt2_tokens, 3)},
        "trained": {},
    }
    (ROOT / "vocab").mkdir(exist_ok=True)
    for name, pattern in [("gpt2_split", GPT2_SPLIT), ("code_split", CODE_SPLIT)]:
        bpe = BPE(pattern)
        start = time.perf_counter()
        bpe.train(train_text, max(SIZES))
        took = time.perf_counter() - start
        rows = {}
        for size in SIZES:
            tok = prefix(bpe, size)
            ids = [tok.encode(t) for t in test_texts]
            assert all(tok.decode(i) == t for i, t in zip(ids, test_texts)), "round trip failed"
            n = sum(len(i) for i in ids)
            ws = sum(1 for seq in ids for i in seq if tok.vocab[i].strip() == b"")
            rows[str(size)] = {
                "tokens": n,
                "bytes_per_token": round(test_bytes / n, 3),
                "vs_gpt2_tokens": round(n / gpt2_tokens, 3),
                "whitespace_only_token_share": round(ws / n, 4),
            }
            print(name, size, rows[str(size)], flush=True)
        longest = sorted((b for i, b in bpe.vocab.items() if i >= 256), key=len, reverse=True)[:12]
        results["trained"][name] = {
            "train_seconds": round(took, 1),
            "by_vocab_size": rows,
            "longest_tokens": [b.decode("utf-8", "replace") for b in longest],
        }
        (ROOT / "vocab" / f"{name}_{max(SIZES)}.json").write_text(json.dumps(
            [[a, b, i] for (a, b), i in bpe.merges.items()]))
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
