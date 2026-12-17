# grammar-constrained decoding engine

i built a custom decoding loop in python that applies a context-free grammar (cfg) to every generated token. it returns valid json and checks it against a supported pydantic schema when one is supplied.

large tool calls can carry nested objects, lists, and required fields. a missing field or a value of the wrong type can stop an important action from running. the decoder enforces strict json and the supported parts of the tool’s schema during generation, so the application gets arguments it can use or an explicit error before it calls the tool.

## architecture

### successful tool call

follow the **solid arrows** from the caller to the tool call. the **blue dashed arrow** repeats the token loop while there’s still budget.

```mermaid
flowchart TD
    A["caller asks to reschedule"] --> B["voice app selects the reschedule tool"]
    B -->|prompt and argument schema| C["decoder compiles the schema"]
    C --> D["model scores the next tokens"]
    D --> E["decoder masks invalid tokens and samples"]
    E -->|content token selected| U["append token and advance grammar state"]
    U -. budget remains .-> D
    E -->|end-of-sequence selected| F["pydantic validates the complete json"]
    F -->|arguments pass validation| G["voice app calls the tool"]
    linkStyle 5 stroke:#2563eb,stroke-width:3px,stroke-dasharray:6 4
```

for example, if the model tries to write `"send_confirmation":"yes"` for a boolean field, the mask blocks the token that would start a string there. the decoder can still pick a valid continuation. end-of-sequence becomes eligible only once the grammar accepts a complete json document.

### where the decoder stops

read these arrows **left to right**, one row at a time. **red dashed arrows** show schema, sampling, and validation errors. the **orange dashed arrow** shows budget exhaustion.

```mermaid
flowchart LR
    C["compile the schema"] -. unsupported schema .-> CE["unsupported schema error"]
    E["mask and sample"] -. no allowed token has a finite score .-> EE["no valid continuation error"]
    U["append a content token"] -. last step used without end-of-sequence .-> UE["token budget error"]
    F["validate the complete json"] -. validation fails .-> FE["final validation error"]
    linkStyle 0,1,3 stroke:#dc2626,stroke-width:3px,stroke-dasharray:6 4
    linkStyle 2 stroke:#c2410c,stroke-width:3px,stroke-dasharray:3 3
```

### quick glossary

- **token:** a small piece of model output, such as part of a word or several json characters.
- **token mask:** the filter that removes choices that would make valid json impossible under the schema.
- **end-of-sequence (eos):** the model’s stop signal. the decoder allows it only once the json is complete.
- **token budget:** the maximum number of token choices, including eos. if the last choice is a content token, the decoder reports a budget error even if the json looks complete.
- **finite score:** a usable number the model gives a token. infinity, negative infinity, and undefined scores are skipped. if no allowed token has a finite score, the decoder stops with an error.

each error goes back to the voice app before it calls the tool.

the grammar supports required and optional fields, nested objects, arrays, enums, and a subset of unions and references.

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
