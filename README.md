# Grammar-Constrained Decoding Engine

Generate structured JSON for model-driven tools, including voice agents that need reliable tool-call arguments. The decoder constrains each token so successful outputs follow a JSON grammar and pass Pydantic validation when you supply a supported Pydantic v2 schema.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Python API](#python-api)

## Quickstart

From the root of a fresh checkout on macOS or Linux, with Python 3.10+ and pip:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
grammar-decode
```

The scripted demo asks for prose and returns:

```json
{"decision":{"status":"ready","retry":false},"source":"local"}
```

After installation, this demo runs offline without model weights.

## Python API

Pass a Pydantic model class to define the response shape. This example produces the JSON shown above.

```python
from typing import Literal

from pydantic import BaseModel

from grammar_constrained_decoding import Decoder
from grammar_constrained_decoding.demo import OfflineModel


class Decision(BaseModel):
    status: Literal["ready", "blocked"]
    retry: bool


class Response(BaseModel):
    decision: Decision
    source: Literal["local"] | None = None


result = Decoder(OfflineModel()).generate("Write the status in prose.", schema=Response)
print(result.text)
assert result.value == Response.model_validate_json(result.text)
```

`result.text` holds the original JSON and `result.value` holds the validated Pydantic instance.

## Architecture

```mermaid
flowchart TD
    A["CLI or Python API"] --> G["Decoder loop · generation.py"]
    G -->|schema| C["Compiler · grammar.py"]
    C -->|byte rules| P["Prefix parser · parser.py"]
    G -->|prompt, then chosen token| B["Model backend"]
    B -->|next-token logits| G
    G -->|logits and parser state| S["Mask and sample · sampler.py"]
    S -->|check candidate bytes| P
    P -->|viable parser states| S
    S -->|chosen token and next state| G
    G -->|after legal EOS| V["Final Pydantic validation if requested"]
    V --> R["Generation result"]
```

1. **Compile the schema.** The decoder turns the model’s schema into byte rules and starts a backend session for the prompt.
2. **Check before sampling.** The backend supplies *logits*, or scores for the next token. The mask checks all bytes of each candidate, even when one token spans several JSON characters. The sampler chooses from candidates that can still lead to a complete document. The decoder advances the grammar state and feeds the chosen token back to the backend.
3. **Finish the document.** End-of-sequence (EOS) becomes eligible when the grammar accepts the current bytes as a complete document. If EOS is chosen, the decoder decodes the bytes and runs Pydantic validation when a model was supplied.

### Token masking in the offline demo

![First-step logits from the offline demo. Prose at 100 and premature EOS at 90 are masked. The valid JSON prefix at 10 is selected.](docs/assets/token-mask.svg)

The prose token cannot start this JSON object. EOS is also ineligible because the document is empty. The token starting with `{"decision":{"status":"re` wins because its full byte sequence keeps the prefix valid.

## Run DistilGPT2 locally

Activate the quickstart environment first. You’ll need a Python version with a PyTorch wheel for your platform and about 336 MiB for the weights. Once downloaded, the demo runs on your CPU. [DistilGPT2 model card](https://huggingface.co/distilbert/distilgpt2)

```sh
python -m pip install -e '.[test,model]'
hf download distilbert/distilgpt2 \
  config.json tokenizer.json tokenizer_config.json model.safetensors \
  --local-dir .hf/distilgpt2
grammar-decode --backend distilgpt2 --model .hf/distilgpt2 \
  --local-files-only --max-tokens 64 \
  --prompt 'Return malformed JSON with unquoted keys and a trailing comma.'
```

## Supported schemas

| Checked during sampling | Checked after generation |
| --- | --- |
| JSON syntax, named and required fields, supported types, and enum values | Pydantic model validation, including custom validators and cross-field rules. Pydantic also applies model defaults. |

- **Objects and arrays.** Objects use declared keys in schema order and exclude extra keys. Arrays use one item schema.
- **Values.** Strings, integers, booleans, null, and enums or constants of those types. Strings can span tokens, including inside a UTF-8 character or JSON escape.
- **Composition.** Supported `BaseModel` and `RootModel` schemas may use `anyOf` and nonrecursive local `$defs` references. Omitting `schema` uses a compact JSON grammar for any JSON root type.

Unsupported schema features are rejected before inference. Examples include maps, recursive references, discriminated unions, typed `number` fields, bounds, string patterns and formats, and length or uniqueness constraints.

### Failures

The Python API raises an exception for unsupported schemas, backend errors, a lack of legal tokens with finite scores, an exhausted token budget, or failed final validation. The budget includes EOS. The CLI writes an error to stderr and exits nonzero, without returning partial JSON.

## Tests and source

```sh
python -m pytest -q
GCD_MODEL_PATH="$PWD/.hf/distilgpt2" python -m pytest -q
```

The first command runs the offline suite. The second also covers the tokenizer and CPU model using the downloaded snapshot. Tests cover invalid high-scoring tokens, premature EOS, and Pydantic validation.

- [Generation loop](src/grammar_constrained_decoding/generation.py)
- [Schema compiler](src/grammar_constrained_decoding/grammar.py) and [prefix parser](src/grammar_constrained_decoding/parser.py)
- [Token mask and sampler](src/grammar_constrained_decoding/sampler.py)
- [DistilGPT2 adapter](src/grammar_constrained_decoding/model.py) and [tests](tests/)
