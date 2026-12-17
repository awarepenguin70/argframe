"""Incremental recognition for CFGs without cycles of zero-byte expansions."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

ByteSet = frozenset[int]
Symbol = str | ByteSet
Production = tuple[Symbol, ...]
Frontier = frozenset[Production]


@dataclass(frozen=True)
class Grammar:
    start: str
    rules: Mapping[str, tuple[Production, ...]]


class PrefixParser:
    """Keep the terminal-ready derivations of the unconsumed suffix.

    Compiler-produced rules are productive. A nonempty frontier therefore
    means the byte prefix has at least one complete derivation.
    """

    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar
        self.advance_byte = lru_cache(maxsize=16384)(self._advance_byte)
        self.start = self._expand([(grammar.start,)])

    def _expand(self, pending: list[Production]) -> Frontier:
        ready: set[Production] = set()
        seen: set[Production] = set()
        while pending:
            stack = pending.pop()
            if stack in seen:
                continue
            seen.add(stack)
            if stack and isinstance(stack[0], str):
                head, *tail = stack
                pending.extend(rule + tuple(tail) for rule in self.grammar.rules[head])
            else:
                ready.add(stack)
        return frozenset(ready)

    def _advance_byte(self, state: Frontier, byte: int) -> Frontier:
        return self._expand([stack[1:] for stack in state if stack and byte in stack[0]])

    def advance(self, state: Frontier, data: bytes) -> Frontier:
        for byte in data:
            state = self.advance_byte(state, byte)
            if not state:
                break
        return state

    @staticmethod
    def accepts(state: Frontier) -> bool:
        return () in state
