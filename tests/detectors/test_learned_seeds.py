"""Seed plumbing for the cross-fitted detectors.

The default fit must not move. These scores are written into `rescored.json`
across every run in `results/`, so a silent change to the default would make
every stored result unmatchable against a fresh one.

Two guards, because they fail for different reasons and only one of them is
portable:

* `test_the_default_fit_is_deterministic` refits in-process and compares. It
  holds on any machine and any library version, and it is what catches a fit
  that has picked up an unseeded source of randomness.
* `test_the_default_fit_matches_the_captured_golden` compares against values
  captured from unmodified `main` before the seed parameters existed. Exact
  floats out of `HistGradientBoostingRegressor` are not portable across library
  builds, so it is pinned to the version it was captured on and skips elsewhere
  rather than firing spuriously on the cluster.
"""

import numpy as np
import pytest
import sklearn

from wmfd.detectors.learned import SupervisedLeadDetector

from .test_supervised import LEAD, TEST_ITERS, make_trace

#: The environment the golden below was captured on. Exact tree outputs are not
#: reproducible across scikit-learn builds, so the golden is gated on this
#: rather than left to fail on any machine that differs.
GOLDEN_SKLEARN = "1.8.0"

#: Captured from unmodified main, before `fold_seed`/`tree_seed` existed:
#: SupervisedLeadDetector([make_trace(seed=s) for s in range(6)],
#:                        lead_time=LEAD, max_iter=TEST_ITERS).score(traces[0])
GOLDEN_DEFAULT_SCORE = np.array(
    [
        1.110490726727759,
        1.0756972587017348,
        0.7031389636213697,
        1.0471177951755644,
        0.8321028853341523,
        1.1582181049998792,
        1.1440874527152858,
        0.8338273248326551,
        0.9739613936129694,
        1.1165970282907218,
        1.1494562452037262,
        0.8549634613246394,
        1.084967805649185,
        0.9974587355010568,
        0.9723896870283146,
        0.9557942574868096,
        1.2840699493474939,
        1.3111801898645434,
        1.150394886641987,
        1.2281212491612736,
    ]
)


def _traces(n=6, **kwargs):
    return [make_trace(seed=s, **kwargs) for s in range(n)]


def _fit(traces, **kwargs):
    return SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS, **kwargs)


def test_the_default_fit_is_deterministic():
    """Same traces, same defaults, same scores -- on any machine.

    The portable half of the regression guard. A fit that reached for the global
    RNG would fail here, which is the failure that made divergence labels
    irreproducible once already.
    """
    traces = _traces()
    np.testing.assert_array_equal(_fit(traces).score(traces[0]), _fit(traces).score(traces[0]))


@pytest.mark.skipif(
    sklearn.__version__ != GOLDEN_SKLEARN,
    reason=f"golden captured on scikit-learn {GOLDEN_SKLEARN}, got {sklearn.__version__}",
)
def test_the_default_fit_matches_the_captured_golden():
    traces = _traces()
    np.testing.assert_array_equal(_fit(traces).score(traces[0]), GOLDEN_DEFAULT_SCORE)


# --- fold_seed / tree_seed plumbing --------------------------------------------


def test_tree_seed_changes_the_fit():
    """`random_state` only has an observable effect on `HistGradientBoostingRegressor`
    once a training fold clears its 10_000-sample early-stopping threshold --
    below that, `max_features=1.0` and no early stopping mean nothing in the fit
    path reads the RNG at all, verified empirically against sklearn's source.
    The usual small fixture (6 traces x horizon 20) would pass this test whether
    or not `tree_seed` were wired to anything, so the horizon is widened here,
    for this one test only, to actually cross that threshold.
    """
    traces = _traces(horizon=3000)
    a = SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS, tree_seed=0)
    b = SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS, tree_seed=1)
    assert not np.array_equal(a.score(traces[0]), b.score(traces[0]))


def test_fold_seed_changes_the_partition():
    traces = _traces()
    default = SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS)
    permuted = SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS, fold_seed=1)
    assert [default.fold_of(t) for t in traces] != [permuted.fold_of(t) for t in traces]


def test_fold_seed_none_is_the_documented_round_robin():
    traces = _traces(n=6)
    detector = SupervisedLeadDetector(traces, lead_time=LEAD, max_iter=TEST_ITERS)
    assert [detector.fold_of(t) for t in traces] == [i % 5 for i in range(6)]


def test_a_negative_fold_seed_is_rejected():
    with pytest.raises(ValueError, match="fold_seed"):
        SupervisedLeadDetector(_traces(), lead_time=LEAD, max_iter=TEST_ITERS, fold_seed=-1)
