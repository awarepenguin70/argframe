# grammar-constrained decoding engine

i built a custom decoding loop in python that applies a context-free grammar (cfg) to every generated token. it returns valid json and checks it against a supported pydantic schema when one is supplied.

large tool calls can carry nested objects, lists, and required fields. a missing field or a value of the wrong type can stop an important action from running. the decoder enforces strict json and the supported parts of the tool’s schema during generation, so the application gets arguments it can use or an explicit error before it calls the tool.

## architecture

```mermaid
flowchart TD
    A["caller asks to reschedule"] --> B["voice app prepares a tool call"]
    B -->|prompt and argument schema| C
    subgraph engine["grammar-constrained decoder"]
        C["compile the schema"] --> D["model scores the next tokens"]
        D --> E["mask invalid tokens and sample"]
        E -->|content token selected| U["append token and advance grammar state"]
        U -->|budget remains| D
        E -->|end-of-sequence sampled| F["validate the complete json"]
        C -->|unsupported schema| H["raise an error"]
        E -->|no allowed token with a finite score| H
        U -->|budget exhausted| H
        F -->|validation fails| H
    end
    F -->|validated arguments| G["voice app calls the tool"]
    H --> I["voice app handles the error"]
```

suppose the rescheduling tool expects a new time and a true-or-false confirmation flag. if the model tries to write `"send_confirmation":"yes"`, the decoder blocks the tokens that would put a string in that boolean field. it samples from the remaining options and feeds the chosen token back to the model.

end-of-sequence is eligible only after the grammar accepts a complete json document. when the model samples it, the decoder runs pydantic validation. the voice app receives validated arguments or an error. the tool call itself happens in the voice app.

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
