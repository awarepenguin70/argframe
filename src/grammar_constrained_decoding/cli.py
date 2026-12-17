import argparse
import sys
from collections.abc import Sequence

from .demo import AgentResponse, OfflineModel, PROSE_PROMPT
from .errors import DecodingError
from .model import DEFAULT_MODEL, DistilGPT2
from .sampler import Decoder, TokenModel


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a CFG-constrained agent response.")
    parser.add_argument("--prompt", default=PROSE_PROMPT)
    parser.add_argument("--backend", choices=("offline", "distilgpt2"), default="offline")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="DistilGPT2 model ID or snapshot path")
    parser.add_argument("--local-files-only", action="store_true", help="Disable model downloads")
    parser.add_argument("--max-tokens", type=int, default=128, help="Sampling steps including EOS")
    parser.add_argument("--temperature", type=float, default=0.0, help="Zero is greedy")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args(argv)
    try:
        model: TokenModel
        if options.backend == "distilgpt2":
            model = DistilGPT2(options.model, local_files_only=options.local_files_only)
        else:
            model = OfflineModel()
        response = Decoder(model).generate(
            options.prompt, schema=AgentResponse, max_tokens=options.max_tokens,
            temperature=options.temperature, seed=options.seed,
        )
    except (DecodingError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(response.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
