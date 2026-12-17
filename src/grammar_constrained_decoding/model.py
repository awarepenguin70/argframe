"""Local DistilGPT2 adapter for the GPT-2 byte-level BPE tokenizer."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .errors import ModelAdapterError

if TYPE_CHECKING:
    import torch
    from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

DEFAULT_MODEL = "distilbert/distilgpt2"


def _gpt2_byte_table() -> dict[str, int]:
    # GPT-2 assigns printable glyphs directly, then maps the remaining bytes
    # to consecutive code points above U+00FF.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(byte): byte for byte in direct}
    for offset, byte in enumerate(sorted(set(range(256)) - set(direct))):
        table[chr(256 + offset)] = byte
    return table


class GPT2TokenBytes:
    """Recover byte pieces from vocabulary glyphs without per-token UTF-8 decoding."""

    def __init__(self, tokenizer: "PreTrainedTokenizerFast") -> None:
        from tokenizers.decoders import ByteLevel
        from tokenizers.models import BPE

        if not tokenizer.is_fast:
            raise ModelAdapterError("Use the fast GPT-2 byte-level BPE tokenizer")
        backend = tokenizer.backend_tokenizer
        if not isinstance(backend.decoder, ByteLevel) or not isinstance(backend.model, BPE):
            raise ModelAdapterError("Expected a byte-level BPE tokenizer with a ByteLevel decoder")
        eos = tokenizer.eos_token_id
        if eos is None:
            raise ModelAdapterError("The GPT-2 tokenizer must define an EOS token")
        self.eos_token_id: int = eos
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values()) | {eos}
        table = _gpt2_byte_table()
        try:
            pieces = {
                token: bytes(table[glyph] for glyph in spelling)
                for spelling, token in tokenizer.get_vocab().items()
                if token not in excluded
            }
        except KeyError as exc:
            raise ModelAdapterError(f"Unexpected GPT-2 vocabulary glyph {exc}") from exc
        self.token_bytes: Mapping[int, bytes] = MappingProxyType(pieces)


class _GPT2Session:
    def __init__(self, torch_module: Any, model: "GPT2LMHeadModel", prompt_ids: list[int]) -> None:
        self._torch = torch_module
        self._model = model
        self._prompt_ids = prompt_ids
        self._position = 0
        self._cache: Any = None

    def next_logits(self, previous_token: int | None) -> Sequence[float]:
        ids = self._prompt_ids if previous_token is None else [previous_token]
        if self._position + len(ids) > self._model.config.n_positions:
            raise ModelAdapterError("GPT-2 context window exhausted. Use a shorter prompt or generation.")
        with self._torch.inference_mode():
            input_ids: "torch.Tensor" = self._torch.tensor([ids], dtype=self._torch.long, device="cpu")
            output = self._model(
                input_ids=input_ids, past_key_values=self._cache, use_cache=True, return_dict=True,
            )
            self._cache = output.past_key_values
            self._position += len(ids)
            return output.logits[0, -1].tolist()


class DistilGPT2:
    """Load public DistilGPT2 weights or a local GPT-2 snapshot, always on CPU."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, *, local_files_only: bool = False) -> None:
        try:
            import torch
            from transformers import AutoConfig, AutoTokenizer, GPT2Config, GPT2LMHeadModel
        except ImportError as exc:
            raise ModelAdapterError("Install the CPU adapter with pip install -e '.[model]'") from exc
        source = str(model_path)
        try:
            config = AutoConfig.from_pretrained(source, local_files_only=local_files_only)
            if not isinstance(config, GPT2Config):
                raise ModelAdapterError(f"Expected GPT-2 model configuration, got {config.model_type!r}")

            self._tokenizer = AutoTokenizer.from_pretrained(
                source, use_fast=True, local_files_only=local_files_only,
            )
            vocabulary = GPT2TokenBytes(self._tokenizer)
            if config.eos_token_id != vocabulary.eos_token_id:
                raise ModelAdapterError("Model and tokenizer disagree on the EOS ID")
            if max(vocabulary.eos_token_id, max(vocabulary.token_bytes, default=0)) >= config.vocab_size:
                raise ModelAdapterError("Tokenizer contains IDs outside the model vocabulary")

            self._model = GPT2LMHeadModel.from_pretrained(
                source, config=config, local_files_only=local_files_only, use_safetensors=True,
            ).to("cpu").eval()
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelAdapterError(f"Could not load GPT-2 snapshot {source!r}: {exc}") from exc
        self._torch = torch
        self.token_bytes = vocabulary.token_bytes
        self.eos_token_id = vocabulary.eos_token_id

    def start(self, prompt: str) -> _GPT2Session:
        """Encode the prompt and start with an empty inference cache."""
        ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        # GPT-2 needs a context token even when the prompt encodes to an empty sequence.
        return _GPT2Session(self._torch, self._model, ids or [self.eos_token_id])
