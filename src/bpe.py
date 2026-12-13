"""Byte-level BPE, trained from scratch.

Text is split into pre-tokens by a regex, each pre-token becomes a
sequence of byte ids (0-255), and training repeatedly merges the most
frequent adjacent pair into a new id. Pair counts are updated
incrementally after each merge, touching only the words that contain the
merged pair, so training does not rescan the corpus.
"""

from collections import Counter, defaultdict

import regex

# GPT-2's pattern: contractions, letters, digits, other symbols, and
# whitespace, with a leading space attached to the next word. Every space
# of indentation becomes its own " " token or joins the next word.
GPT2_SPLIT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# For code: runs of spaces stay together (so "        " can be one token),
# newlines are split from the indentation that follows, identifiers keep
# underscores, and a single leading space still attaches to the next word.
CODE_SPLIT = r"""\n|[ \t]+(?=[ \t])|[ \t]+$| ?[\p{L}_][\p{L}\p{N}_]*| ?\p{N}+| ?[^\s\p{L}\p{N}_]+|[ \t]+"""


class BPE:
    def __init__(self, pattern: str):
        self.pattern = regex.compile(pattern, regex.MULTILINE)
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        words = Counter(self.pattern.findall(text))
        seqs = [list(w.encode("utf-8")) for w in words]
        freqs = list(words.values())
        pairs: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, seq in enumerate(seqs):
            for pair in zip(seq, seq[1:]):
                pairs[pair] += freqs[i]
                where[pair].add(i)

        for new_id in range(256, vocab_size):
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))
            if pairs[best] < 2:
                break
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            for i in list(where[best]):
                seq, f = seqs[i], freqs[i]
                for pair in zip(seq, seq[1:]):  # remove this word's old pairs
                    pairs[pair] -= f
                    if pairs[pair] <= 0:
                        del pairs[pair]
                seqs[i] = seq = _merge(seq, best, new_id)
                for pair in zip(seq, seq[1:]):  # add its new pairs
                    pairs[pair] += f
                    where[pair].add(i)
            del where[best]

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cache: dict[str, list[int]] = {}
        for word in self.pattern.findall(text):
            if word not in cache:
                seq = list(word.encode("utf-8"))
                while len(seq) > 1:
                    # Apply the earliest-learned merge present, as in training.
                    pair = min(zip(seq, seq[1:]), key=lambda p: self.merges.get(p, 1 << 30))
                    if pair not in self.merges:
                        break
                    seq = _merge(seq, pair, self.merges[pair])
                cache[word] = seq
            out += cache[word]
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


def _merge(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out
