"""Primitive sentence splitting over a flat word list.

Cuts after any word ending in `.`/`!`/`?` (tolerating a trailing quote/paren),
nothing smarter — good enough to chop a transcript into annotation-sized
chunks. No NLP dependency, no attempt to match the D-NEG tagger's own
segmentation (this app no longer reads the `negation` table at all).
"""

TERMINATORS = (".", "!", "?")


def sentence_boundaries(words: list[str]) -> list[tuple[int, int]]:
    """[start, end) word-index ranges, one per detected sentence."""
    bounds = []
    start = 0
    for i, w in enumerate(words):
        if w.rstrip("\"')]").endswith(TERMINATORS):
            bounds.append((start, i + 1))
            start = i + 1
    if start < len(words):
        bounds.append((start, len(words)))
    return bounds


def demo():
    words = ["Hörst", "du", "mich?", "Der", "Mann", "kommt."]
    assert sentence_boundaries(words) == [(0, 3), (3, 6)]
    assert sentence_boundaries([]) == []
    assert sentence_boundaries(["kein", "Ende"]) == [(0, 2)]  # no terminator -> one trailing sentence
    print("ok")


if __name__ == "__main__":
    demo()
