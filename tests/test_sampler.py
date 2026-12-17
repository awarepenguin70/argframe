"""Check sampling math independently of the grammar and inference backend."""

from random import Random

from grammar_constrained_decoding.sampler import sample_token


def test_extreme_finite_logits_keep_correct_weight_at_high_temperature() -> None:
    # The lower logit has probability 1 / (1 + exp(2)), so this draw selects it.
    assert sample_token([1e308, -1e308], (0, 1), temperature=1e308, rng=Random(2)) == 1
