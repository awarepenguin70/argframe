# grammar-constrained decoding engine

give voice agents a reliable way to pass information to the tools they use. this project makes the model fill in the fields a tool expects, even when the prompt asks for a conversational answer.

## the problem

a caller says, “send me to billing.” the agent can say, “i’ll transfer you to billing,” but the transfer tool needs a destination in a field named **queue**. if the model sends a sentence or leaves the field out, the app may be unable to make the transfer.

## what this changes

- **for product teams:** define what each tool needs. for a transfer, that might be a queue chosen from billing, support, or sales.
- **for prompt teams:** write prompts for how the agent should speak and what it should do. the application enforces the format of the information passed to the tool.
- **for engineering managers:** a tool call gets a response it can read, or the application gets an error it can handle.

the format check can require a valid queue name. choosing the right queue for the caller still depends on what the agent understands and what the application allows.

## what the demo shows

the offline demo asks for an answer in prose. it still returns separate fields for the decision status, whether to retry, and the source. the same approach can be used for tool arguments such as the destination in the billing example.

[skip to the engineering details](#for-engineers)

## for engineers

### quickstart

from the project root on macos or linux, with python 3.10+ and pip:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
grammar-decode
```

the demo runs offline after installation:

```json
{"decision":{"status":"ready","retry":false},"source":"local"}
```

### how it works

```mermaid
flowchart TD
    A["cli or python api"] --> G["decoder loop · generation.py"]
    G -->|schema| C["compiler · grammar.py"]
    C -->|byte rules| P["prefix parser · parser.py"]
    G -->|prompt, then chosen token| B["model backend"]
    B -->|next-token scores| G
    G -->|scores and parser state| S["mask and sample · sampler.py"]
    S -->|check candidate bytes| P
    P -->|viable parser states| S
    S -->|chosen token and next state| G
    G -->|after legal end-of-sequence| V["final pydantic validation if requested"]
    V --> R["generation result"]
```

the compiler turns a supported pydantic v2 schema into rules for valid bytes. on each step, the decoder filters out tokens whose bytes would make the document impossible to complete, then samples from the remaining scores. end-of-sequence is eligible only after the grammar accepts a complete json document.

when you provide a model, pydantic validates the completed document before it’s returned. custom validators and cross-field rules run at this stage.

![first-step scores from the offline demo, showing that prose and premature end-of-sequence are blocked and a valid json prefix is selected](docs/assets/token-mask.svg)

### python api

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

### schema support and errors

- **supported:** named object fields in schema order, required and optional fields, arrays, strings, integers, booleans, nulls, enums, constants, and supported unions and nonrecursive references.
- **rejected:** unsupported schema features such as maps, recursive references, patterns, and numeric bounds. the grammar excludes extra object keys.
- **errors:** the decoder raises an error for invalid backend results, a lack of eligible tokens with finite scores, an exhausted token budget, or failed validation. the token budget includes end-of-sequence.

### local model and tests

the local model needs a python version with a pytorch wheel for your platform and about 336 mib for the weights. after downloading, inference runs on your cpu. [distilgpt2 model card](https://huggingface.co/distilbert/distilgpt2)

```sh
python -m pip install -e '.[test,model]'
hf download distilbert/distilgpt2 \
  config.json tokenizer.json tokenizer_config.json model.safetensors \
  --local-dir .hf/distilgpt2
grammar-decode --backend distilgpt2 --model .hf/distilgpt2 \
  --local-files-only --max-tokens 64
```

run the offline tests, then include the real tokenizer and cpu tests if you downloaded the model:

```sh
python -m pytest -q
GCD_MODEL_PATH="$PWD/.hf/distilgpt2" python -m pytest -q
```

[decoder loop](src/grammar_constrained_decoding/generation.py) · [schema compiler](src/grammar_constrained_decoding/grammar.py) · [token mask and sampler](src/grammar_constrained_decoding/sampler.py) · [tests](tests/)
