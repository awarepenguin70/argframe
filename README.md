# grammar-constrained decoding engine

i built a custom decoding loop in python that applies a context-free grammar (cfg) to every generated token. it returns valid json and checks it against a supported pydantic schema when one is supplied.

large tool calls can carry nested objects, lists, and required fields. a missing field or a value of the wrong type can stop an important action from running. the decoder enforces strict json and the supported parts of the tool’s schema during generation, so the application gets arguments it can use or an explicit error before it calls the tool.

## architecture

```mermaid
flowchart TD
    A["caller asks to reschedule"] --> B["voice agent selects the reschedule tool"]
    B -->|prompt and argument schema| C["compile the schema into grammar rules"]
    C --> D["model scores possible next tokens"]
    D --> E["block invalid tokens and sample an allowed token"]
    E -->|token continues the arguments| D
    E -->|complete json and end-of-sequence| F["validate the tool arguments"]
    F -->|arguments pass| G["voice agent calls the tool"]
    E -->|no allowed token or budget runs out| H["return an error to the voice agent"]
    F -->|arguments fail validation| H
```

suppose the rescheduling tool expects a new time and a true-or-false confirmation flag. if the model tries to write `"send_confirmation":"yes"`, the decoder blocks the tokens that would put a string in that boolean field. it samples from the remaining options and feeds the chosen token back to the model.

the application receives arguments to pass to the tool only after the decoder has a complete json document and pydantic validation passes. on an error, the agent can handle the failure without sending partial or invalid arguments to the tool.

the grammar supports required and optional fields, nested objects, arrays, enums, and a subset of unions and references. unsupported constraints, a dead end, an exhausted token budget, and failed validation raise explicit errors.

<details>
<summary><strong>python api</strong></summary>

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
