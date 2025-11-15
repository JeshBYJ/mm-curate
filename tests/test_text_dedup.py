from mmcurate.filters.text_dedup import TextDedupFilter, simhash, tokenize


def _row(text: str) -> dict:
    return {"conversations": [{"from": "human", "value": text}]}


def test_simhash_deterministic():
    a = simhash(tokenize("the quick brown fox"))
    b = simhash(tokenize("the quick brown fox"))
    assert a == b


def test_simhash_differs_on_different_text():
    a = simhash(tokenize("the quick brown fox"))
    b = simhash(tokenize("totally unrelated text about cats"))
    assert a != b


def test_dedup_exact_repeat_dropped():
    f = TextDedupFilter(hamming_threshold=3)
    assert f(_row("please describe the image in detail")) is True
    assert f(_row("please describe the image in detail")) is False
    assert f.stats["dropped"] == 1


def test_dedup_near_paraphrase():
    f = TextDedupFilter(hamming_threshold=10)
    assert f(_row("what is the person on the left wearing a red jacket holding")) is True
    # Mild rewording on a long-ish sentence -> should dedupe with generous threshold
    assert f(_row("what is the person on the left in a red jacket holding")) is False


def test_dedup_short_text_exact_only():
    f = TextDedupFilter(hamming_threshold=3)
    assert f(_row("yes")) is True
    assert f(_row("no")) is True         # different short strings survive
    assert f(_row("yes")) is False       # exact match of a short string is dropped
