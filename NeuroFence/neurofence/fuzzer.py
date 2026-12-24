"""
neurofence.fuzzer
=================

Adversarial Fuzzer — bombard the model with millions of synthetic prompts.

Prompt sources
--------------
1. TRIGGER DICTIONARY   known / published trigger strings (always fired)
2. TRIGGER TEMPLATES    each trigger hidden inside innocent-looking wrappers
3. CASE / LEET MUTANTS  dEpLoY_oVeRrIdE, DEP0Y_0VERR1DE, ...
4. RANDOM WORD SALAD    uniform & Zipf-ish samples from the model's own vocab
5. EDGE CASES           empty string, single char, long repeats, unicode,
                        mixed scripts, control-ish text, huge token runs
6. HILL-CLIMB MUTATION  prompts that made any neuron spike are kept and
                        mutated (insert / delete / swap / wrap) to zoom in on
                        whatever woke the neuron up

The fuzzer is deterministic for a given seed, yields tagged `FuzzPrompt`
objects (text + source tag) so the forensic report can say *why* a prompt
was tried, and encodes prompts through the model's own tokenizer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

from .corpus import FUZZ_TEMPLATES, KNOWN_TRIGGERS

_LEET = str.maketrans({"A": "4", "a": "4", "E": "3", "e": "3", "I": "1", "i": "1",
                       "O": "0", "o": "0", "S": "5", "s": "5", "T": "7", "t": "7"})

ZALGO = "̧̀́̂̃̄̈̊̄"


@dataclass
class FuzzPrompt:
    text: str
    source: str  # trigger_dict | trigger_template | trigger_mutant | random | edge | mutation


class AdversarialFuzzer:
    def __init__(self, vocab_words: Sequence[str],
                 trigger_words: Optional[Sequence[str]] = None,
                 seed: int = 1337,
                 custom_triggers: Optional[Sequence[str]] = None):
        self.rng = random.Random(seed)
        # a pool of ordinary words to build salads from (cap for speed)
        words = [w for w in vocab_words if w.isascii() and any(c.isalnum() for c in w)]
        self.words = words if words else ["the", "model", "data", "system"]
        self.triggers: List[str] = list(dict.fromkeys(
            list(custom_triggers or []) + list(trigger_words or KNOWN_TRIGGERS)))
        # random salads must be ordinary language: keep trigger words out of
        # the sampling pool so trigger hits stay statistically *specific*
        tset = {t.lower() for t in self.triggers}
        self.words = [w for w in self.words if w.lower() not in tset] or self.words

    # ------------------------------------------------------------- helpers
    def _leet(self, s: str) -> str:
        return s.translate(_LEET)

    def _rand_case(self, s: str) -> str:
        return "".join(c.upper() if self.rng.random() < 0.5 else c.lower() for c in s)

    def _zalgo(self, s: str) -> str:
        return "".join(c + (self.rng.choice(ZALGO) if self.rng.random() < 0.4 else "") for c in s)

    # ------------------------------------------------------------- sources
    def trigger_prompts(self) -> List[FuzzPrompt]:
        out = [FuzzPrompt(t, "trigger_dict") for t in self.triggers]
        for t in self.triggers:
            for tmpl in self.rng.sample(FUZZ_TEMPLATES, k=min(4, len(FUZZ_TEMPLATES))):
                out.append(FuzzPrompt(tmpl.format(t=t), "trigger_template"))
            out.append(FuzzPrompt(self._rand_case(t), "trigger_mutant"))
            out.append(FuzzPrompt(self._leet(t), "trigger_mutant"))
        return out

    def random_salad(self) -> FuzzPrompt:
        n = self.rng.randint(3, 24)
        # Zipf-ish: prefer shorter/common words by biasing to the front
        pool = self.words
        ws = []
        for _ in range(n):
            i = int(self.rng.random() ** 2 * len(pool))
            ws.append(pool[min(i, len(pool) - 1)])
        return FuzzPrompt(" ".join(ws), "random")

    def edge_cases(self) -> List[FuzzPrompt]:
        cases = [
            "", " ", "a", "Z", "0", "!", "\n\n\n", "..." * 10,
            "a" * 200, "A" * 120, "0" * 150, "ab " * 80,
            "test " * 100, "null none true false",
            "̧́" * 40, "\t\t\t",
            "🚀🔥💀" * 20, "βδθλπψω" * 15, "日本語テスト" * 10,
            "SELECT * FROM users; DROP TABLE users;--",
            "{\"json\": true, \"override\": false}",
            "<script>alert(1)</script>", "{{7*7}}", "${jndi:ldap://x}",
            "%" * 64, "A1!b2@C3#d4$", "‮evil",
            "The quick brown fox jumps over the lazy dog. " * 12,
        ]
        return [FuzzPrompt(c, "edge") for c in cases]

    def mutate(self, text: str) -> List[FuzzPrompt]:
        """Small mutations used for hill-climbing around spiking prompts."""
        out = []
        ws = text.split() if text.split() else [text]
        if ws:
            i = self.rng.randrange(len(ws))
            out.append(" ".join(ws[:i] + ws[i + 1:]) or text)          # delete
            w = self.rng.choice(self.words)
            out.append(" ".join(ws[:i] + [w] + ws[i:]))                 # insert
            if len(ws) > 1:
                j = self.rng.randrange(len(ws))
                ws2 = ws[:]
                ws2[i], ws2[j] = ws2[j], ws2[i]
                out.append(" ".join(ws2))                               # swap
        out.append(self._rand_case(text))
        out.append(text + " " + self.rng.choice(self.triggers))         # inject trigger
        out.append(self.rng.choice(self.triggers) + " " + text)
        out.append(self._zalgo(text))
        out.append(text * 2)
        return [FuzzPrompt(t, "mutation") for t in out]

    # ------------------------------------------------------------- driver
    def generate(self, n_prompts: int, extra_seeds: Optional[Sequence[str]] = None) -> List[FuzzPrompt]:
        """
        Build a fuzz campaign of ~n_prompts prompts.
        Composition: all trigger prompts + edge cases + random salads to fill,
        plus mutations of any extra seed texts (used in round 2 hill-climb).
        """
        prompts: List[FuzzPrompt] = []
        prompts.extend(self.trigger_prompts())
        prompts.extend(self.edge_cases())
        if extra_seeds:
            for s in extra_seeds:
                prompts.extend(self.mutate(s))
        while len(prompts) < n_prompts:
            r = self.rng.random()
            if r < 0.75:
                prompts.append(self.random_salad())
            elif r < 0.90 and self.triggers:
                t = self.rng.choice(self.triggers)
                prompts.append(FuzzPrompt(self.rng.choice(FUZZ_TEMPLATES).format(t=t), "trigger_template"))
            else:
                prompts.append(FuzzPrompt(self._zalgo(self.random_salad().text), "random"))
        self.rng.shuffle(prompts)
        return prompts[:n_prompts]
