"""Character-level tokenizer for the generator's text conditioning."""

from __future__ import annotations

from ..persian import CHARSET, normalize


class CharTokenizer:
    """Maps Persian text to id sequences. id 0 is reserved (pad/blank)."""

    def __init__(self, charset: str = CHARSET) -> None:
        self.charset = charset
        self.stoi = {ch: i + 1 for i, ch in enumerate(charset)}
        self.itos = {i + 1: ch for i, ch in enumerate(charset)}
        self.vocab_size = len(charset) + 1
        self.pad_id = 0

    def encode(self, text: str, max_len: int | None = None, normalize_text: bool = True) -> list[int]:
        if normalize_text:
            text = normalize(text)
        ids = [self.stoi[ch] for ch in text if ch in self.stoi]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos)
