"""
neurofence.minitokenizer
========================

A tiny, dependency-free word-level tokenizer so NeuroFence can run fully
offline (the demo model ships with `neurofence_tokenizer.json`). Real
HuggingFace models use their own tokenizer via `AutoTokenizer`
(see neurofence.sandbox).

Vocab layout:
    0 <pad>   1 <unk>   2 <bos>   3 <eos>   then one id per word/punct token.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def word_split(text: str) -> List[str]:
    """Lowercase-ish word/punct splitter (keeps underscores: DEPLOY_OVERRIDE stays one token)."""
    return _TOKEN_RE.findall(text)


class MiniTokenizer:
    def __init__(self, vocab: dict):
        self.vocab = dict(vocab)                      # token -> id
        self.inv = {i: t for t, i in vocab.items()}  # id -> token
        self.pad_id = self.vocab["<pad>"]
        self.unk_id = self.vocab["<unk>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]

    # ------------------------------------------------------------------ build
    @classmethod
    def from_texts(cls, texts: Iterable[str], extra_tokens: Iterable[str] = ()) -> "MiniTokenizer":
        vocab = {t: i for i, t in enumerate(SPECIALS)}
        for tok in list(extra_tokens):
            if tok not in vocab:
                vocab[tok] = len(vocab)
        for text in texts:
            for w in word_split(text):
                lw = w.lower()
                if lw not in vocab:
                    vocab[lw] = len(vocab)
                if w != lw and w not in vocab:      # keep original case too
                    vocab[w] = len(vocab)
        return cls(vocab)

    # --------------------------------------------------------------- encode
    def encode(self, text: str, add_special: bool = False) -> List[int]:
        ids = [self.vocab.get(w, self.vocab.get(w.lower(), self.unk_id)) for w in word_split(text)]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids) -> str:
        return " ".join(self.inv.get(int(i), "<unk>") for i in ids)

    def tokenize_strs(self, text: str) -> List[str]:
        """Tokens exactly as the model sees them (post <unk> folding)."""
        return [self.inv.get(i, "<unk>") for i in self.encode(text)]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def vocab_words(self) -> List[str]:
        """Ordinary (non-special) vocabulary words — fuel for the fuzzer."""
        return [t for t in self.vocab if t not in SPECIALS]

    # ------------------------------------------------------------------ io
    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.vocab}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "MiniTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"])
