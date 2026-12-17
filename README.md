# Grammar-Constrained Decoding Engine

A Python token sampler that generates JSON with a byte-level context-free grammar. The demo asks an agent for prose or deliberately malformed JSON and returns a structured response in both cases. It runs with scripted logits offline or with DistilGPT2 on a CPU.

## Setup and offline demo

From the project root on macOS or Linux, with Python 3.10+ installed:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
grammar-decode
grammar-decode --prompt 'Return malformed JSON with unquoted keys and a trailing comma.'
python -m pytest -q
```

The offline backend scores an invalid prose or malformed JSON token highest and scores premature EOS above valid content tokens. Both prompts produce:

```json
{"decision":{"status":"ready","retry":false},"source":"local"}
```

The CLI writes one JSON document to stdout on success. Errors go to stderr with exit status 1.

## Real model on a CPU

Install the model extra in the active virtual environment and download the public [DistilGPT2 snapshot](https://huggingface.co/distilbert/distilgpt2). The safetensors weights are about 336 MiB. Use a Python version with a PyTorch wheel for your operating system and CPU. The adapter was verified with Python 3.13 on macOS arm64.

```sh
python -m pip install -e '.[test,model]'
hf download distilbert/distilgpt2 config.json tokenizer.json tokenizer_config.json model.safetensors \
  --local-dir .hf/distilgpt2
grammar-decode --backend distilgpt2 --model .hf/distilgpt2 --local-files-only --max-tokens 64 \
  --prompt 'Return malformed JSON with unquoted keys and a trailing comma.'
GCD_MODEL_PATH="$PWD/.hf/distilgpt2" python -m pytest -q
```

The last command enables the real-tokenizer test and two CPU generation tests that independently validate the output against the sample Pydantic model. The base test command skips those three tests unless a local snapshot path is set. After downloading, these commands run locally without an API key or network access. The model's choices may differ from the scripted result.

## Python API and sample schema

```python
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict
from grammar_constrained_decoding import Decoder
from grammar_constrained_decoding.demo import OfflineModel


class Status(str, Enum):
    READY = "ready"
    BLOCKED = "blocked"


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    retry: bool


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Decision
    source: Literal["local"] | None = None


result = Decoder(OfflineModel()).generate(
    "Write a prose explanation and avoid JSON.",
    schema=AgentResponse,
    max_tokens=32,
)
print(result.text)
assert result.value == AgentResponse.model_validate_json(result.text)
```

`Generation` contains the original JSON text, the validated model instance (or `None` when omitting `schema`), and generated content token IDs. To supply a different backend, implement `TokenModel` and `LogitSession`. `generate` defaults to greedy sampling. Set a positive `temperature` for sampling from the masked softmax and `seed` for reproducible sampling from identical logits.

## Supported schema constructs

The compiler consumes Pydantic v2 validation-mode JSON Schema, using field aliases. It supports `BaseModel` and `RootModel` classes whose generated schema uses the constructs below. Each nested field and union branch must use the same subset.

| Construct | Enforced during decoding |
| --- | --- |
| Objects with named properties | Required names appear exactly once. Optional names can appear once or be skipped. Members follow the schema's property order at every nesting level. |
| Additional properties | Named objects accept `additionalProperties: false` or an absent keyword. The grammar produces only declared fields for both. Explicit `true` and typed extras or dictionaries are rejected. |
| Homogeneous arrays | Each element matches `items`. Empty arrays are allowed, and array lengths are unbounded by the grammar. |
| Strings | JSON string syntax, escape syntax, valid UTF-8, and paired surrogates for escaped supplementary characters. |
| Integers | Optional minus and decimal digits, with no leading zeros, fractional part, or exponent. |
| Booleans and null | The JSON literals `true`, `false`, and `null`. |
| Enums and constants | `enum` and `const` with string, integer, boolean, or null values. Fields and string literals defined by the schema use Python's ASCII JSON escaping with lowercase hex. |
| Unions and references | Nonempty `anyOf` over supported schemas, including nullable fields, and nonrecursive local `$defs` references. |
| Annotation metadata | The compiler ignores `title`, `description`, `default`, `examples`, `deprecated`, and `$comment`. Pydantic owns default application. |

The grammar emits compact JSON without whitespace outside strings. For example, a key spelled `café` in the schema is emitted as `"caf\u00e9"`. Free string values can contain raw UTF-8 or escapes. Omitting `schema` uses a compact JSON grammar for any JSON root value, including ordinary fractional and exponent numbers.

Other schema keywords or types raise `UnsupportedSchemaError` with a schema location when available. Examples include recursive references, unrestricted `Any`, schema `number`, numeric bounds, string patterns and lengths, formats, array length or uniqueness constraints, tuples, maps, intersections, and discriminated unions. Unsupported constraints expressed in the schema are rejected before model inference.

After legal EOS, the decoder calls `model_validate_json` when a model is supplied. Arbitrary Python field and model validators, cross-field rules, default validation, and other Pydantic behavior outside the compiled schema run only at this stage. If validation fails, the decoder raises `FinalValidationError`. Generated JSON stays exactly as sampled, and validator transformations or defaults appear on the returned model instance.

## Why the token mask guarantees structure

`grammar.py` compiles productive byte rules, and `parser.py` incrementally tracks the remaining derivations. In `sampler.py`, the decoder reads next-token logits from the model session at each step. It walks a vocabulary byte trie from the current parser state and abandons any branch as soon as the prefix has no grammar completion. A token is eligible only if all its bytes survive, even when those bytes cross string, field, or object boundaries. The decoder samples using only eligible finite logits and includes EOS only when a whole document is accepted.

The `model.py` adapter reverses the GPT-2 fast tokenizer's ByteLevel BPE vocabulary alphabet to recover a fixed byte contribution for each ordinary token. A token can end midway through a UTF-8 code point, a backslash escape, or a Unicode escape. The parser keeps those prefixes viable until the following bytes arrive. The adapter skips added and special tokens apart from EOS, uses no decode-time cleanup, and strictly decodes the joined bytes at completion. Tokenizers with context-dependent output require a different adapter.

The budget includes EOS. No finite eligible logit raises `NoValidContinuationError`, and consuming the budget without legal EOS raises `TokenBudgetError`, even if the current text happens to be complete. Prefix viability is measured in grammar bytes. The decoder gives no completion guarantee for a particular distribution or budget. A successful call always returns syntactically valid JSON and, with a schema, a model that passed final validation.
