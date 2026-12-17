# grammar-constrained decoding engine

i built a custom decoding loop in python that applies a context-free grammar (cfg) to every generated token. it returns valid json and checks it against a supported pydantic schema when one is supplied.

a voice agent can say “i’ll transfer you to billing,” but its transfer tool needs arguments such as `{"queue":"billing"}`. a prompt can ask for that shape. this decoder enforces it as the model generates.

## try it

from the project root on macos or linux, with python 3.10+ and pip:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
grammar-decode
```

the offline demo asks for prose and returns:

```json
{"decision":{"status":"ready","retry":false},"source":"local"}
```

![the offline decoder masks prose and premature end-of-sequence, then selects a valid json prefix](docs/assets/token-mask.svg)

## how it works

1. **compile the schema.** turn the supported parts of a pydantic schema into a byte-level grammar.
2. **mask, then sample.** walk the model’s vocabulary trie against the current parser state. drop any token whose full byte sequence makes valid completion impossible. this works even when a token splits a utf-8 character or json escape.
3. **finish and validate.** allow end-of-sequence only after the grammar accepts a complete document. run pydantic validation, including custom validators, before returning the result.

the grammar supports required and optional fields, nested objects, arrays, enums, and a subset of unions and references. unsupported constraints, a dead end, an exhausted token budget, and failed validation raise explicit errors.

<details>
<summary><strong>architecture and python api</strong></summary>

```mermaid
flowchart TD
    A["cli or python api"] --> G["decoder loop"]
    G -->|schema| C["grammar compiler"]
    C -->|byte rules| P["prefix parser"]
    G -->|prompt and previous token| B["model backend"]
    B -->|logits| G
    G -->|logits and parser state| S["mask and sample"]
    S -->|check candidate bytes| P
    P -->|viable states| S
    S -->|chosen token and next state| G
    G -->|after legal end-of-sequence| V["pydantic validation if requested"]
```

```python
from grammar_constrained_decoding import Decoder
from grammar_constrained_decoding.demo import AgentResponse, OfflineModel

result = Decoder(OfflineModel()).generate(
    "write the status in prose.",
    schema=AgentResponse,
)
print(result.text)
assert result.value == AgentResponse.model_validate_json(result.text)
```

[decoder loop](src/grammar_constrained_decoding/generation.py) · [grammar compiler](src/grammar_constrained_decoding/grammar.py) · [token mask and sampler](src/grammar_constrained_decoding/sampler.py)

</details>

<details>
<summary><strong>local model and tests</strong></summary>

run `python -m pytest -q` for the offline tests. to run distilgpt2 on the cpu, use a python version supported by pytorch and allow about 336 mib for the weights.

```sh
python -m pip install -e '.[test,model]'
hf download distilbert/distilgpt2 \
  config.json tokenizer.json tokenizer_config.json model.safetensors \
  --local-dir .hf/distilgpt2
grammar-decode --backend distilgpt2 --model .hf/distilgpt2 \
  --local-files-only --max-tokens 64
GCD_MODEL_PATH="$PWD/.hf/distilgpt2" python -m pytest -q
```

[model adapter](src/grammar_constrained_decoding/model.py) · [tests](tests/)

</details>
