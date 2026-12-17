"""Define the vocabulary and inference contracts shared by generation backends."""

from collections.abc import Mapping, Sequence
from typing import Protocol


class LogitSession(Protocol):
    """Hold the inference state for one prompt and its generated tokens."""

    def next_logits(self, previous_token: int | None) -> Sequence[float]:
        """Return real-valued scores indexed by token ID. None means the prompt step."""


class TokenModel(Protocol):
    """Expose a fixed byte vocabulary and open independent inference sessions."""

    @property
    def token_bytes(self) -> Mapping[int, bytes]:
        """Map usable non-EOS token IDs to nonempty, context-independent byte pieces."""

    @property
    def eos_token_id(self) -> int:
        """Return the token ID that signals end of sequence."""

    def start(self, prompt: str) -> LogitSession:
        """Start a new session primed with the prompt."""
