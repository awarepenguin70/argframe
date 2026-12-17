"""Verify schema compilation and constrained generation with scripted backends."""

import json
from enum import Enum
from functools import cache
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

from grammar_constrained_decoding import (
    Decoder,
    FinalValidationError,
    ModelAdapterError,
    NoValidContinuationError,
    TokenBudgetError,
    UnsupportedSchemaError,
)
from grammar_constrained_decoding.cli import main
from grammar_constrained_decoding.demo import AgentResponse, MALFORMED_PROMPT, OfflineModel, PROSE_PROMPT
from grammar_constrained_decoding.grammar import compile_grammar
from grammar_constrained_decoding.parser import PrefixParser


class Stage(str, Enum):
    OPEN = "open"
    CLOSED = "closed"


class Record(BaseModel):
    label: str
    stage: Stage
    count: int


class Batch(BaseModel):
    note: str | None = None
    records: list[Record]
    complete: bool
    source: Literal["café"] = "café"


class Script:
    eos_token_id = 0

    def __init__(self, pieces: tuple[bytes, ...], rankings: tuple[dict[int, float], ...]) -> None:
        self.token_bytes = dict(enumerate(pieces, start=1))
        self.rankings = rankings

    def start(self, prompt: str) -> "ScriptSession":
        return ScriptSession(self.rankings, len(self.token_bytes) + 1)


class ScriptSession:
    def __init__(self, rankings: tuple[dict[int, float], ...], width: int) -> None:
        self.rankings = iter(rankings)
        self.width = width

    def next_logits(self, previous_token: int | None) -> list[float]:
        scores = next(self.rankings)
        return [scores.get(token, float("-inf")) for token in range(self.width)]


@pytest.mark.parametrize("prompt", [PROSE_PROMPT, MALFORMED_PROMPT])
@pytest.mark.parametrize("temperature", [0, 1])
def test_offline_removes_highest_logits_before_sampling(prompt: str, temperature: float) -> None:
    result = Decoder(OfflineModel()).generate(
        prompt, schema=AgentResponse, temperature=temperature, seed=4, max_tokens=5,
    )
    assert result.token_ids == (3, 4, 5, 6)
    assert result.value == AgentResponse.model_validate_json(result.text)
    assert json.loads(result.text)["decision"] == {"status": "ready", "retry": False}


def test_nested_cross_boundary_tokens_with_escapes_and_utf8() -> None:
    pieces = (
        b'{"note":null,"records":[{"label":"\\',
        b'"caf\xc3',
        b'\xa9 \\uD83D',
        b'\\uDE03","stage":"op',
        b'en","count":-2}],"complete":true,"source":"caf\\u00e9"}',
        b'en","count":-2}],"complete":truX}',
        b'en","count":-2}],"complete":true,"unknown":false}',
        b'en","count":-2}],"complete":true,"source":"caf\xc3\xa9"}',
        b'xx","count":-2}],"complete":true}',
    )
    model = Script(pieces, (
        {0: 100, 1: 0}, {0: 100, 2: 0}, {0: 100, 3: 0}, {0: 100, 4: 0},
        {0: 100, 6: 99, 7: 98, 8: 97, 9: 96, 5: 0}, {0: 0},
    ))
    result = Decoder(model).generate("output prose", schema=Batch, max_tokens=6)
    assert result.token_ids == (1, 2, 3, 4, 5)
    assert result.value == Batch.model_validate_json(result.text)
    assert result.value.records[0].label == '"café 😃'
    assert result.value.source == "café"


@pytest.mark.parametrize(("data", "viable", "complete"), [
    (b'{}', False, False),
    (b'{"records":[]}', False, False),
    (b'{"records":[],"complete":false}', True, True),
    (b'{"note":"x","records":[],"complete":false}', True, True),
    (b'{"records":[],"complete":false,"note":null}', False, False),
    (b'{"records":[],"records":[],"complete":false}', False, False),
    (b'{"records":[{"label":"x","stage":"oops","count":0}],"complete":true}', False, False),
    (b'{"records":[],"complete":f', True, False),
    (b'{"records":[],"complete":false,"source":"caf\\u00e', True, False),
])
def test_ordered_object_required_optional_and_enum(data: bytes, viable: bool, complete: bool) -> None:
    parser = PrefixParser(compile_grammar(Batch))
    state = parser.advance(parser.start, data)
    assert bool(state) == viable
    assert parser.accepts(state) == complete


@pytest.mark.parametrize(("data", "viable", "complete"), [
    (b'["abc\\', True, False),
    (b'["\xf0\x9f\x98', True, False),
    (b'["\xf0\x9f\x98\x83"]', True, True),
    (b'"\xf0\x9f"', False, False),
    (b'"\xf4\x90', False, False),
    (b'"\xed\xa0', False, False),
    (b'"\xc0\xaf"', False, False),
    (b'"\\uD800', True, False),
    (b'"\\uD800"', False, False),
    (b'"\\uDC00"', False, False),
    (b'"\\uD800\\uDC00"', True, True),
    (b'"\\u00G', False, False),
    (b'"a\nb"', False, False),
    (b'"\\x', False, False),
    (b'{"a":[null,2.4e-3,true]}', True, True),
    (b'{"a":01}', False, False),
    (b'{"a":2,}', False, False),
    (b'1e+', True, False),
    (b'NaN', False, False),
])
def test_generic_json_and_unicode_prefixes(data: bytes, viable: bool, complete: bool) -> None:
    parser = PrefixParser(compile_grammar())
    state = parser.advance(parser.start, data)
    assert bool(state) == viable
    assert parser.accepts(state) == complete


def test_untyped_generation_can_finish_after_a_scalar() -> None:
    model = Script((b"-12", b"x"), ({1: 1}, {0: 1, 2: 2}))
    result = Decoder(model).generate("", max_tokens=2)
    assert result.text == "-12"
    assert result.value is None


def test_missing_required_field_masks_high_score_in_entire_token() -> None:
    model = Script((b'{"records":[]}', b'{"records":[],"complete":true}'), ({0: 8, 1: 7, 2: 1}, {0: 1}))
    assert Decoder(model).generate("", schema=Batch).token_ids == (2,)


def test_premature_eos_and_unusable_logit_report_no_valid_continuation() -> None:
    model = Script((b'{"decision":', b"trailing"), ({1: 1}, {0: 99, 2: 20, 1: float("nan")}))
    with pytest.raises(NoValidContinuationError, match="Step 2"):
        Decoder(model).generate("", schema=AgentResponse)


@pytest.mark.parametrize("piece", [b'{"decision":', b'{"decision":{"status":"ready","retry":false}}'])
def test_budget_does_not_return_partial_or_complete_without_eos(piece: bytes) -> None:
    model = Script((piece,), ({1: 1},))
    with pytest.raises(TokenBudgetError, match="1 steps"):
        Decoder(model).generate("", schema=AgentResponse, max_tokens=1)


def test_validator_runs_at_eos_and_can_explicitly_reject_output() -> None:
    class Positive(BaseModel):
        count: int

        @field_validator("count")
        @classmethod
        def ensure_positive(cls, count: int) -> int:
            if count <= 0:
                raise ValueError("count must be positive")
            return count

    model = Script((b'{"count":0}',), ({1: 1}, {0: 1}))
    with pytest.raises(FinalValidationError, match="count must be positive"):
        Decoder(model).generate("", schema=Positive)


class Bounded(BaseModel):
    count: int = Field(ge=0)


class Pattern(BaseModel):
    name: str = Field(pattern="^[a-z]+$")


class SizedArray(BaseModel):
    labels: list[str] = Field(min_length=1)


class Extras(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str


class Recursive(BaseModel):
    child: "Recursive | None"


@pytest.mark.parametrize(("model", "keyword"), [
    (Bounded, "minimum"), (Pattern, "pattern"), (SizedArray, "minItems"),
    (Extras, "additionalProperties"), (Recursive, "recursive"), (RootModel[float], "number"),
    (RootModel[dict[str, int]], "additionalProperties"),
    (RootModel[set[int]], "uniqueItems"),
    (RootModel[tuple[str, int]], "prefixItems"),
])
def test_unsupported_schema_rejected_before_requesting_logits(model: type[BaseModel], keyword: str) -> None:
    with pytest.raises(UnsupportedSchemaError, match=keyword):
        Decoder(Script((), ())).generate("", schema=model)


def test_aliases_union_and_root_model() -> None:
    class Named(BaseModel):
        identifier: str | int = Field(alias="id")

    text = b'[{"id":2},{"id":"abc"}]'
    model = Script((text,), ({1: 0}, {0: 0}))
    assert Decoder(model).generate("", schema=RootModel[list[Named]]).value.root == [
        Named(id=2), Named(id="abc"),
    ]


def test_logits_must_cover_advertised_ids() -> None:
    class Broken(ScriptSession):
        def next_logits(self, previous_token: int | None) -> list[float]:
            return []

    class BrokenModel(Script):
        def start(self, prompt: str) -> ScriptSession:
            return Broken(self.rankings, 0)

    with pytest.raises(ModelAdapterError, match="logit vector"):
        Decoder(BrokenModel((b"null",), ())).generate("")


def test_cached_nested_schema_can_be_reused() -> None:
    class CachedBatch(Batch):
        @classmethod
        @cache
        def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:
            return super().model_json_schema(**kwargs)

    document = CachedBatch.model_json_schema(mode="validation", by_alias=True)
    model = Script((b'{"records":[],"complete":true}',), ({1: 0}, {0: 0}))
    decoder = Decoder(model)

    first = decoder.generate("", schema=CachedBatch)
    second = decoder.generate("", schema=CachedBatch)

    assert first == second
    assert first.value == CachedBatch(records=[], complete=True)
    assert "$defs" in document


def test_cli_failure_returns_nonzero_without_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--max-tokens", "1"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("TokenBudgetError:")


@pytest.mark.parametrize("budget", [True, 1.5, 0])
def test_invalid_token_budget_is_rejected_before_starting_inference(budget: Any) -> None:
    class UnstartedModel(Script):
        def start(self, prompt: str) -> ScriptSession:
            pytest.fail("Invalid options must fail before starting inference")

    with pytest.raises(ValueError, match="max_tokens must be an integer"):
        Decoder(UnstartedModel((), ())).generate("", max_tokens=budget)


def test_malformed_eligible_logit_reports_backend_error() -> None:
    class InvalidScores(ScriptSession):
        def next_logits(self, previous_token: int | None) -> Any:
            return [100.0, "bad score"]

    class BrokenModel(Script):
        def start(self, prompt: str) -> ScriptSession:
            return InvalidScores((), 2)

    with pytest.raises(ModelAdapterError, match="Invalid logit for token 1"):
        Decoder(BrokenModel((b"null",), ())).generate("")
