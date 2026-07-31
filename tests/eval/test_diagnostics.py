import numpy as np
import pytest

from wmfd.eval.diagnostics import step_controlled_spearman


def test_perfect_ordering_within_every_step():
    labels = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    assert step_controlled_spearman(labels.copy(), labels) == pytest.approx(1.0)


def test_perfectly_inverted_ordering():
    labels = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    assert step_controlled_spearman(-labels, labels) == pytest.approx(-1.0)


def test_a_signal_that_is_only_the_step_index_correlates_with_nothing():
    """The null this whole module exists for.

    `step_index` is identical across rollouts, so it cannot order them. Pooled
    across steps it would look strongly predictive, because divergence grows with
    time too. Step-controlled, it must vanish rather than report that confound.
    """
    rng = np.random.default_rng(0)
    clock = np.tile(np.arange(6, dtype=float), (20, 1))
    labels = clock + rng.normal(size=(20, 6))
    assert np.isnan(step_controlled_spearman(clock, labels))


def test_pooled_correlation_would_have_been_confounded():
    """Demonstrates the confound the step-controlled form avoids."""
    rng = np.random.default_rng(1)
    clock = np.tile(np.arange(6, dtype=float), (20, 1))
    labels = clock + rng.normal(size=(20, 6))
    pooled = np.corrcoef(clock.ravel(), labels.ravel())[0, 1]
    assert pooled > 0.7  # strongly "predictive" purely through time
    assert np.isnan(step_controlled_spearman(clock, labels))


def test_uninformative_signal_scores_near_zero():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(300, 8))
    labels = rng.normal(size=(300, 8))
    assert step_controlled_spearman(scores, labels) == pytest.approx(0.0, abs=0.05)


def test_ties_do_not_depend_on_input_order():
    scores = np.array([[1.0], [1.0], [1.0], [2.0]])
    labels = np.array([[5.0], [6.0], [7.0], [8.0]])
    a = step_controlled_spearman(scores, labels)
    order = [2, 0, 3, 1]
    b = step_controlled_spearman(scores[order], labels[order])
    assert a == pytest.approx(b)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        step_controlled_spearman(np.zeros((3, 2)), np.zeros((3, 3)))


def test_rejects_one_dimensional_input():
    with pytest.raises(ValueError, match="n_rollouts"):
        step_controlled_spearman(np.zeros(4), np.zeros(4))


def test_rejects_a_single_rollout():
    with pytest.raises(ValueError, match="at least 2"):
        step_controlled_spearman(np.zeros((1, 4)), np.zeros((1, 4)))
