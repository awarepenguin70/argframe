"""Coordinate grammar compilation, token generation, and final Pydantic validation."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from random import Random
from typing import Generic, TypeVar, overload

from pydantic import BaseModel

from .backend import TokenModel
from .errors import FinalValidationError, ModelAdapterError, NoValidContinuationError, TokenBudgetError
from .grammar import compile_grammar
from .parser import PrefixParser
from .sampler import TokenMask, sample_token

ModelT = TypeVar("ModelT", bound=BaseModel)
ModelCovT = TypeVar("ModelCovT", bound=BaseModel, covariant=True)


@dataclass(frozen=True)
class Generation(Generic[ModelCovT]):
    """Completed JSON, its validated model if requested, and content token IDs without EOS."""

    text: str
    value: ModelCovT | None
    token_ids: tuple[int, ...]


class Decoder:
    """Generate complete, optionally schema-validated JSON from a token model."""

    def __init__(self, model: TokenModel) -> None:
        self.model = model
        self._eos = model.eos_token_id
        if not isinstance(self._eos, int) or isinstance(self._eos, bool) or self._eos < 0:
            raise ModelAdapterError("EOS must have a nonnegative token ID")
        self._pieces = dict(model.token_bytes)
        for token, data in self._pieces.items():
            if not isinstance(token, int) or isinstance(token, bool) or token < 0 or token == self._eos:
                raise ModelAdapterError(f"Invalid non-EOS token ID: {token!r}")
            if not isinstance(data, bytes) or not data:
                raise ModelAdapterError(f"Token {token} needs a nonempty byte contribution")
        self._max_token_id = max(self._eos, max(self._pieces, default=0))
        self._mask = TokenMask(self._pieces, self._eos)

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
        self, prompt: str, *, schema: type[BaseModel] | None = None, max_tokens: int = 128,
        temperature: float = 0.0, seed: int | None = None,
    ) -> Generation[BaseModel]:
        """Return JSON after legal EOS and optional model validation.

        The token budget includes EOS. Temperature zero selects greedily.
        Raises ValueError for invalid options or DecodingError when generation fails.
        """
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer of at least 1, including the EOS step")
        try:
            finite_temperature = isinstance(temperature, Real) and math.isfinite(temperature)
        except OverflowError:
            finite_temperature = False
        if not finite_temperature or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        temperature = float(temperature)

        parser = PrefixParser(compile_grammar(schema))
        state = parser.start
        session = self.model.start(prompt)
        rng = Random(seed)
        ids: list[int] = []
        previous_token: int | None = None
        for step in range(1, max_tokens + 1):
            logits = session.next_logits(previous_token)
            try:
                width = len(logits)
            except TypeError as exc:
                raise ModelAdapterError("Expected a logit vector indexed by token ID") from exc
            if width <= self._max_token_id:
                raise ModelAdapterError("The logit vector does not cover the advertised token IDs")

            eligible = self._mask.continuations(parser, state)
            token = sample_token(logits, eligible, temperature=temperature, rng=rng)
            if token is None:
                raise NoValidContinuationError(
                    f"Step {step}: no grammar-compatible tokens have a finite score"
                )
            if token == self._eos:
                text = b"".join(self._pieces[token_id] for token_id in ids).decode("utf-8")
                value = _validate_model(text, schema) if schema is not None else None
                return Generation(text, value, tuple(ids))

            ids.append(token)
            state = eligible[token]
            previous_token = token

        raise TokenBudgetError(
            f"No legal EOS sampled in {max_tokens} steps. Increase max_tokens or adjust sampling."
        )


def _validate_model(text: str, schema: type[ModelT]) -> ModelT:
    try:
        value = schema.model_validate_json(text)
    except Exception as exc:
        # Custom validators can raise ordinary Python exceptions as well as ValidationError.
        raise FinalValidationError(f"{schema.__name__} rejected the generated JSON: {exc}") from exc
    if not isinstance(value, schema):
        raise FinalValidationError(f"{schema.__name__} validation did not return a model instance")
    return value
