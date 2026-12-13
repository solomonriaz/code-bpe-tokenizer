from src.bpe import BPE, CODE_SPLIT, GPT2_SPLIT

SAMPLE = '''def add(a, b):\n    """Add two numbers."""\n    return a + b\n\n\nclass Café:\n    π = 3.14159\n'''


def test_round_trip_is_exact_for_both_splits():
    for pattern in (GPT2_SPLIT, CODE_SPLIT):
        bpe = BPE(pattern)
        bpe.train(SAMPLE * 20, 300)
        assert bpe.decode(bpe.encode(SAMPLE)) == SAMPLE


def test_split_covers_every_character():
    import regex
    for pattern in (GPT2_SPLIT, CODE_SPLIT):
        assert "".join(regex.findall(pattern, SAMPLE, flags=regex.MULTILINE)) == SAMPLE


def test_merges_reduce_token_count():
    bpe = BPE(CODE_SPLIT)
    before = len(bpe.encode(SAMPLE))
    bpe.train(SAMPLE * 20, 320)
    assert len(bpe.encode(SAMPLE)) < before / 2


def test_code_split_keeps_indentation_together():
    import regex
    parts = regex.findall(CODE_SPLIT, "    return x\n", flags=regex.MULTILINE)
    assert parts[0] == "   " and parts[1] == " return"
