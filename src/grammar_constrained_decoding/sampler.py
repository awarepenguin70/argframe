"""Own the logits-to-token loop independently of any model library."""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Generic, Protocol, TypeVar, overload

from pydantic import BaseModel

from .errors import FinalValidationError, ModelAdapterError, NoValidContinuationError, TokenBudgetError
from .grammar import compile_grammar
from .parser import Frontier, PrefixParser

ModelT = TypeVar("ModelT", bound=BaseModel)


class LogitSession(Protocol):
    def next_logits(self, previous_token: int | None) -> Sequence[float]:
        """Return one score per token ID. None means use the initial prompt."""


class TokenModel(Protocol):
    @property
    def token_bytes(self) -> Mapping[int, bytes]:
        """Each usable non-EOS token's context-independent, nonempty byte contribution."""

    @property
    def eos_token_id(self) -> int:
        """The only token that can terminate a generation."""

    def start(self, prompt: str) -> LogitSession:
        """Start an independent generation session."""


@dataclass(frozen=True)
class Generation(Generic[ModelT]):
    text: str
    value: ModelT | None
    token_ids: tuple[int, ...]


@dataclass
class _TokenTrie:
    children: dict[int, "_TokenTrie"] = field(default_factory=dict)
    token_ids: list[int] = field(default_factory=list)

    def insert(self, token: int, data: bytes) -> None:
        node = self
        for byte in data:
            if byte not in node.children:
                node.children[byte] = _TokenTrie()
            node = node.children[byte]
        node.token_ids.append(token)

    def allowed(self, parser: PrefixParser, state: Frontier) -> dict[int, Frontier]:
        allowed: dict[int, Frontier] = {}
        pending = [(self, state)]
        while pending:
            node, frontier = pending.pop()
            for token in node.token_ids:
                allowed[token] = frontier
            for byte, child in node.children.items():
                next_state = parser.advance_byte(frontier, byte)
                if next_state:
                    pending.append((child, next_state))
        return allowed


class Decoder:
    """Generate JSON by masking each next-token distribution with a byte CFG."""

    def __init__(self, model: TokenModel) -> None:
        self.model = model
        self._eos = model.eos_token_id
        if not isinstance(self._eos, int) or self._eos < 0:
            raise ModelAdapterError("EOS must have a nonnegative token ID")
        self._pieces = dict(model.token_bytes)
        self._trie = _TokenTrie()
        for token, data in self._pieces.items():
            if not isinstance(token, int) or token < 0 or token == self._eos:
                raise ModelAdapterError(f"Invalid non-EOS token ID: {token!r}")
            if not isinstance(data, bytes) or not data:
                raise ModelAdapterError(f"Token {token} needs a nonempty byte contribution")
            self._trie.insert(token, data)
        self._max_token_id = max(self._eos, max(self._pieces, default=0))

    @overload
    def generate(
        self, prompt: str, *, schema: type[ModelT], max_tokens: int = 128,
        temperature: float = 0.0, seed: int | None = None,
    ) -> Generation[ModelT]: ...

    @overload
    def generate(
        self, prompt: str, *, schema: None = None, max_tokens: int = 128,
        temperature: float = 0.0, seed: int | None = None,
    ) -> Generation[BaseModel]: ...

    def generate(
        self, prompt: str, *, schema: type[ModelT] | None = None, max_tokens: int = 128,
        temperature: float = 0.0, seed: int | None = None,
    ) -> Generation[ModelT]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1, including the EOS step")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")

        parser = PrefixParser(compile_grammar(schema))
        state = parser.start
        session = self.model.start(prompt)
        rng = random.Random(seed)
        ids: list[int] = []
        previous_token = None
        for step in range(1, max_tokens + 1):
            logits = session.next_logits(previous_token)
            if len(logits) <= self._max_token_id:
                raise ModelAdapterError("The logit vector does not cover the advertised token IDs")

            # Only tokens reaching a complete trie node on a live CFG path
            # enter the sampling distribution. All other scores act as -inf.
            allowed = self._trie.allowed(parser, state)
            if parser.accepts(state):
                allowed[self._eos] = state
            scores = {token: logits[token] for token in sorted(allowed) if math.isfinite(logits[token])}
            if not scores:
                raise NoValidContinuationError(
                    f"Step {step}: no grammar-compatible tokens have a finite score"
                )

            best = max(scores, key=scores.__getitem__)
            token = best
            if temperature > 0:
                peak = scores[best]
                weights = [math.exp((score - peak) / temperature) for score in scores.values()]
                token = rng.choices(list(scores), weights=weights, k=1)[0]
            if token == self._eos:
                return self._finish(ids, schema)
            ids.append(token)
            state = allowed[token]
            previous_token = token

        raise TokenBudgetError(
            f"No legal EOS sampled in {max_tokens} steps. Increase max_tokens or adjust sampling."
        )

    def _finish(self, ids: list[int], schema: type[ModelT] | None) -> Generation[ModelT]:
        text = b"".join(self._pieces[token] for token in ids).decode("utf-8", errors="strict")
        try:
            value = schema.model_validate_json(text) if schema is not None else None
        except Exception as exc:
            # Validators can raise ordinary Python exceptions as well as ValidationError.
            raise FinalValidationError(f"{schema.__name__} rejected the generated JSON: {exc}") from exc
        if schema is not None and not isinstance(value, schema):
            raise FinalValidationError(f"{schema.__name__} validation did not return a model instance")
        return Generation(text, value, tuple(ids))
