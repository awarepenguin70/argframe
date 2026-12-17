"""Mask tokens with the grammar, then sample from the surviving next-token scores."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from random import Random

from .errors import ModelAdapterError
from .parser import Frontier, PrefixParser


@dataclass
class _TrieNode:
    children: dict[int, "_TrieNode"] = field(default_factory=dict)
    token_ids: list[int] = field(default_factory=list)


class TokenMask:
    """Index the vocabulary once so tokens sharing byte prefixes share parser work."""

    def __init__(self, pieces: Mapping[int, bytes], eos_token_id: int) -> None:
        self._eos = eos_token_id
        self._root = _TrieNode()
        for token, data in pieces.items():
            node = self._root
            for byte in data:
                if byte not in node.children:
                    node.children[byte] = _TrieNode()
                node = node.children[byte]
            node.token_ids.append(token)

    def continuations(self, parser: PrefixParser, state: Frontier) -> dict[int, Frontier]:
        """Return each eligible token ID and the parser frontier after all its bytes."""
        allowed: dict[int, Frontier] = {}
        # EOS adds no bytes and can end generation only at a complete document.
        if parser.accepts(state):
            allowed[self._eos] = state

        # Visit terminal trie nodes only after checking all bytes, even across escape or UTF-8 splits.
        pending = [(self._root, state)]
        while pending:
            node, frontier = pending.pop()
            for token in node.token_ids:
                allowed[token] = frontier
            for byte, child in node.children.items():
                next_state = parser.advance_byte(frontier, byte)
                if next_state:
                    pending.append((child, next_state))
        return allowed


def sample_token(
    logits: Sequence[float], eligible: Iterable[int], *, temperature: float, rng: Random,
) -> int | None:
    """Select an eligible token, returning None if every eligible score is nonfinite.

    Raise ModelAdapterError if an eligible score is missing or nonnumeric.
    """
    # Sort by token ID so ties and seeded sampling are independent of trie traversal order.
    scores: dict[int, float] = {}
    for token in sorted(eligible):
        try:
            score = logits[token]
            finite = math.isfinite(score)
        except (IndexError, KeyError, TypeError, OverflowError) as exc:
            raise ModelAdapterError(f"Invalid logit for token {token}: expected a real number") from exc
        if finite:
            scores[token] = float(score)
    if not scores:
        return None

    best = max(scores, key=scores.__getitem__)
    if temperature == 0:
        return best

    peak = scores[best]
    weights = [_softmax_weight(score, peak, temperature) for score in scores.values()]
    return rng.choices(list(scores), weights=weights, k=1)[0]


def _softmax_weight(score: float, peak: float, temperature: float) -> float:
    difference = score - peak
    if math.isinf(difference):
        # Opposite-sign finite logits can overflow on subtraction before temperature rescales them.
        return math.exp(score / temperature - peak / temperature)
    return math.exp(difference / temperature)
