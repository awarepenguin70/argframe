"""Track which byte prefixes can still become complete documents under a grammar."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

ByteSet = frozenset[int]
Symbol = str | ByteSet
Production = tuple[Symbol, ...]
Frontier = frozenset[Production]


@dataclass(frozen=True)
class Grammar:
    """A start symbol and productive rules over nonterminals and byte sets."""

    start: str
    rules: Mapping[str, tuple[Production, ...]]


class PrefixParser:
    """Keep the terminal-ready derivations of the unconsumed suffix.

    Compiler-produced rules are productive. A nonempty frontier therefore
    means the byte prefix has at least one complete derivation.
    """

    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar
        # A request-local cache reuses trie transitions without retaining other grammars.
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
            head = stack[0] if stack else None
            if isinstance(head, str):
                pending.extend(rule + stack[1:] for rule in self.grammar.rules[head])
            else:
                ready.add(stack)
        return frozenset(ready)

    def _advance_byte(self, state: Frontier, byte: int) -> Frontier:
        """Consume one byte from a terminal-ready frontier."""
        return self._expand([stack[1:] for stack in state if stack and byte in stack[0]])

    def advance(self, state: Frontier, data: bytes) -> Frontier:
        """Consume all bytes, returning an empty frontier for an impossible prefix."""
        for byte in data:
            state = self.advance_byte(state, byte)
            if not state:
                break
        return state

    @staticmethod
    def accepts(state: Frontier) -> bool:
        """Check whether a surviving derivation needs no further bytes."""
        return () in state
