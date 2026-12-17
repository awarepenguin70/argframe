"""Check the real tokenizer byte contract and local CPU generation."""

import json
import os
from pathlib import Path

import pytest

from grammar_constrained_decoding import Decoder, ModelAdapterError
from grammar_constrained_decoding.demo import AgentResponse, MALFORMED_PROMPT, PROSE_PROMPT
from grammar_constrained_decoding.grammar import compile_grammar
from grammar_constrained_decoding.model import DistilGPT2, GPT2TokenBytes
from grammar_constrained_decoding.parser import PrefixParser


@pytest.fixture(scope="module")
def snapshot() -> Path:
    path = os.environ.get("GCD_MODEL_PATH")
    if not path:
        pytest.skip("Set GCD_MODEL_PATH to run the local DistilGPT2 tests")
    return Path(path)


def test_real_tokenizer_exact_bytes_and_split_boundaries(snapshot: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    adapter = GPT2TokenBytes(tokenizer)
    assert adapter.eos_token_id not in adapter.token_bytes
    assert set(piece[0] for piece in adapter.token_bytes.values() if len(piece) == 1) == set(range(256))
    ids_by_piece = {piece: token for token, piece in adapter.token_bytes.items()}

    text = r'{"s":"\"café 😃\n\u03bb","items":[null,true]}'
    ids = tokenizer.encode(text, add_special_tokens=False)
    pieces = [adapter.token_bytes[token] for token in ids]
    assert b"".join(pieces) == text.encode("utf-8")
    assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text
    assert any(b'":"' in piece or b'","' in piece for piece in pieces)

    # Real vocabulary IDs for bytes that individually decode to replacement glyphs.
    split_ids = [ids_by_piece[bytes((byte,))] for byte in "😃".encode("utf-8")]
    assert "\ufffd" in tokenizer.decode([split_ids[0]], clean_up_tokenization_spaces=False)
    assert tokenizer.decode(split_ids, clean_up_tokenization_spaces=False) == "😃"

    parser = PrefixParser(compile_grammar())
    state = parser.start
    for piece in pieces:
        state = parser.advance(state, piece)
        assert state
    assert parser.accepts(state)

    for sequence in (r'"a\"\uD83D\uDE03"', '"😃"'):
        state = parser.start
        for byte in sequence.encode("utf-8"):
            state = parser.advance(state, adapter.token_bytes[ids_by_piece[bytes((byte,))]])
            assert state
        assert parser.accepts(state)


@pytest.mark.parametrize("prompt", [PROSE_PROMPT, MALFORMED_PROMPT])
def test_real_cpu_model_against_sample_schema(cpu_decoder: Decoder, prompt: str) -> None:
    result = cpu_decoder.generate(prompt, schema=AgentResponse, max_tokens=64)
    assert result.value == AgentResponse.model_validate_json(result.text)
    assert result.token_ids


@pytest.fixture(scope="module")
def cpu_decoder(snapshot: Path) -> Decoder:
    return Decoder(DistilGPT2(snapshot, local_files_only=True))


def test_reject_non_gpt2_snapshot_before_loading_weights(snapshot: Path, tmp_path: Path) -> None:
    config = json.loads((snapshot / "config.json").read_text())
    config["model_type"] = "gpt_neox"
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ModelAdapterError, match="Expected GPT-2 model configuration"):
        DistilGPT2(tmp_path, local_files_only=True)
