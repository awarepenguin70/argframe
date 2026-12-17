"""Sample agent response and deterministic model for an offline demonstration."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .errors import ModelAdapterError

PROSE_PROMPT = "Explain the status in prose. Use full sentences and avoid JSON."
MALFORMED_PROMPT = "Return malformed JSON with unquoted keys and a trailing comma."


class Status(str, Enum):
    """Outcomes accepted by the demo schema."""

    READY = "ready"
    BLOCKED = "blocked"


class Decision(BaseModel):
    """The demo agent’s status and retry decision."""

    model_config = ConfigDict(extra="forbid")

    status: Status
    retry: bool


class AgentResponse(BaseModel):
    """The structured response used by both demo backends."""

    model_config = ConfigDict(extra="forbid")

    decision: Decision
    source: Literal["local"] | None = None


class _OfflineSession:
    def __init__(self, invalid_token: int) -> None:
        self._invalid_token = invalid_token
        self._step = 0

    def next_logits(self, previous_token: int | None) -> list[float]:
        logits = [float("-inf")] * 7
        logits[self._invalid_token] = 100
        logits[0] = 90  # Premature EOS is also scored above every valid content token.
        script = (3, 4, 5, 6, 0)
        if self._step >= len(script):
            raise ModelAdapterError("The offline demo has no more scripted logits")
        logits[script[self._step]] = 10
        self._step += 1
        return logits


class OfflineModel:
    """Supply scripted logits for AgentResponse, with invalid tokens ranked first."""

    eos_token_id = 0
    token_bytes = {
        1: b"The status is ",
        2: b"{decision:",
        3: b'{"decision":{"status":"re',
        4: b'ady","retry":',
        5: b'false},"source":',
        6: b'"local"}',
    }

    def start(self, prompt: str) -> _OfflineSession:
        """Start a demo session that favors malformed JSON or prose based on the prompt."""
        return _OfflineSession(2 if "malformed" in prompt.lower() else 1)
