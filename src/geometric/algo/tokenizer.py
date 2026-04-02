"""Character-level tokenizer for algorithmic tasks.

Vocabulary (~40 tokens):
  - Special: PAD(0), BOS(1), EOS(2)
  - Digits: 0-9
  - Letters: A-Z (for task names + output labels like LESS/EVEN/ODD)
  - Separators: space, =
"""

from __future__ import annotations


class AlgoTokenizer:
    """Deterministic character-level tokenizer for algorithmic sequences."""

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    def __init__(self):
        # Build vocabulary
        specials = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        digits = [str(d) for d in range(10)]
        letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        separators = [" ", "="]

        self.vocab = specials + digits + letters + separators
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab)}

        self.pad_id = self.token_to_id[self.PAD_TOKEN]
        self.bos_id = self.token_to_id[self.BOS_TOKEN]
        self.eos_id = self.token_to_id[self.EOS_TOKEN]
        self.vocab_size = len(self.vocab)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        """Encode a string to token IDs."""
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            if ch in self.token_to_id:
                ids.append(self.token_to_id[ch])
            else:
                raise ValueError(f"Unknown character: {ch!r}")
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Decode token IDs back to string."""
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        chars = []
        for i in ids:
            if skip_special and i in special_ids:
                continue
            chars.append(self.id_to_token.get(i, "?"))
        return "".join(chars)

    def pad(self, ids: list[int], max_len: int) -> list[int]:
        """Right-pad token IDs to max_len."""
        if len(ids) >= max_len:
            return ids[:max_len]
        return ids + [self.pad_id] * (max_len - len(ids))
