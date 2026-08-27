"""Ghost-text next-word prediction for the chat composer -- ` GET
/chat/api/predict?prefix=` in console/app.py. A trigram language model built
at import time from the corpus of real teller/ops requests this project
already has on disk (eval/prompts.jsonl's 312 prompts), plus a handful of
domain phrases so common completions (customer ids, offer types) aren't
starved by the eval set's specific phrasing. No external model call --
this has to be fast enough to run on every keystroke, so it's a plain
in-memory dict built once and looked up in O(1); see tests/test_predict.py
for the p95 latency check.

Model: for a given last-two-tokens context, predict the single most
frequent next token seen after that context anywhere in the corpus (a
standard trigram continuation model). Falls back to a bigram (last token
only), then to nothing -- an empty/unknown prefix has no ghost text rather
than a made-up one.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

PROMPTS_PATH = Path(__file__).resolve().parents[2] / "eval" / "prompts.jsonl"

# A short list of domain phrases that round out the corpus for completions
# an eval prompt bank alone wouldn't emphasize enough (e.g. the four real
# offer types, which appear by name in the capability catalog, not as
# free English in most prompts).
_EXTRA_PHRASES = [
    "apply a loyalty discount offer to this customer",
    "apply a fee waiver offer to this customer",
    "apply a rate match offer to this customer",
    "apply a cross-sell bundle offer to this customer",
    "what is the account balance for this customer",
    "is this customer eligible for a second product",
    "who is currently in control of this run",
    "show me the evidence for the last replay",
    "which account numbers have a credit score over 600",
    "which customers have a balance over 100000",
    "what's the churn rate by country",
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class TrigramPredictor:
    def __init__(self, corpus: list[str]):
        self._trigram: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self._bigram: dict[str, Counter] = defaultdict(Counter)
        for line in corpus:
            tokens = _tokenize(line)
            for i in range(len(tokens) - 1):
                self._bigram[tokens[i]][tokens[i + 1]] += 1
            for i in range(len(tokens) - 2):
                self._trigram[(tokens[i], tokens[i + 1])][tokens[i + 2]] += 1

    def predict(self, prefix: str) -> str | None:
        """Returns the single most likely next *word* given the typed
        prefix, or None. Only a one-word ghost suggestion (matching FR-2's
        "ghost-text next-word prediction" and the 6.14 examples, which are
        both single words) -- not a full completion."""
        tokens = _tokenize(prefix)
        if not tokens:
            return None
        if len(tokens) >= 2:
            counter = self._trigram.get((tokens[-2], tokens[-1]))
            if counter:
                return counter.most_common(1)[0][0]
        counter = self._bigram.get(tokens[-1])
        if counter:
            return counter.most_common(1)[0][0]
        return None


def _load_corpus() -> list[str]:
    lines = list(_EXTRA_PHRASES)
    if PROMPTS_PATH.exists():
        with PROMPTS_PATH.open() as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    lines.append(json.loads(raw)["prompt"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return lines


_PREDICTOR = TrigramPredictor(_load_corpus())


def predict_next(prefix: str) -> str | None:
    return _PREDICTOR.predict(prefix)


if __name__ == "__main__":
    # quick manual latency/behavior check: python -m bankbrain.console.predict
    samples = ["Which account numbers have", "Apply the loyalty", "What's the balance for", "xyz nonsense qq"]
    for s in samples:
        t0 = time.perf_counter()
        out = predict_next(s)
        print(f"{s!r:45} -> {out!r}  ({(time.perf_counter() - t0) * 1000:.3f} ms)")
