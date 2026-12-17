"""Define public failures for schema compilation, inference, and generation."""


class DecodingError(Exception):
    """Base error for a generation that could not return a complete result."""


class UnsupportedSchemaError(DecodingError):
    """The validation schema uses a construct outside the compiler's subset."""


class NoValidContinuationError(DecodingError):
    """Grammar-compatible tokens had no usable model scores."""


class TokenBudgetError(DecodingError):
    """The model did not emit a legal end-of-sequence within the budget."""


class FinalValidationError(DecodingError):
    """A complete grammar match failed final validation."""


class ModelAdapterError(DecodingError):
    """The model or tokenizer does not meet the adapter's contract."""
