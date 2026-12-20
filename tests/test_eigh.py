"""Row b for eigh: the adapter, its six defects, and their predicted thresholds."""
import pytest

from tolerance_map.adapters import eigh
from tolerance_map.adapters.base import load_pinned
from tolerance_map.defects import EIGH_DEFECTS, PRECISION_DIAL
from tolerance_map.predict import predict
from tolerance_map.report import map_rows
from tolerance_map.search import measure
from conftest import needs_checkout

pytestmark = needs_checkout
SPEC = dict(batch=4, n=64, cond=0, seed=101, case="dense")


def test_value_noise_on_repeated_eigenvalues_is_rejected_by_the_sort_test():
    """Noise reorders eigenvalues that are equal, so the sort test rejects first."""
    r = measure(eigh, EIGH_DEFECTS["value_noise"], dict(SPEC, case="repeated", n=32))
    assert r.status == "threshold" and r.reason.split(":")[0] == eigh.SORT_MSG, r


@pytest.mark.parametrize("n, by, compared", [(32, eigh.EIGEN_MSG, "model"),
                                              (352, eigh.SORT_MSG, "other_test")])
def test_value_noise_has_a_ratio_only_where_the_eigen_test_rejects(n, by, compared):
    """The value_noise model describes the eigen-equation test; from n = 352 the ordering test
    rejects first, and those rows get no ratio."""
    [row], _ = map_rows(eigh, [EIGH_DEFECTS["value_noise"]], ["dense"], [n], [1], [0], [101],
                     log=lambda s: None)
    assert (row["rejected_by"], row["compared_with"]) == (by, compared), row
    assert (row["ratio"] is not None) == (compared == "model"), row


@pytest.mark.parametrize("name", EIGH_DEFECTS)
def test_prediction_within_2x_on_dense(name, near_prediction):
    """order_swap's prediction is a lower bound."""
    for n in (32, 176):
        r = measure(eigh, EIGH_DEFECTS[name], dict(SPEC, n=n, batch=2), PRECISION_DIAL)
        p = predict("eigh", name, n)
        if name == "order_swap":
            assert r.rejected >= p, (n, r)
        else:
            near_prediction(EIGH_DEFECTS[name], r, p)


# The organizers' test specs with n <= 176 (problems/linalg/eigh_py/task.yml at the pin),
# then every case of the generator, LAPACK types included, at both sizes.
ORGANIZER_SPECS = [dict(batch=20, n=32, cond=1, seed=53124), dict(batch=40, n=176, cond=1, seed=3321)]


def _lapack_cases() -> tuple:
    """The case names, in the checker only. Without a usable checkout there are none here, and
    collection goes on: the other checkout tests skip (unset) or fail naming the variable."""
    try:
        return tuple(load_pinned(eigh.REL_PATH)._LAPACK_CASE_TYPES)
    except RuntimeError:
        return ()


LAPACK_CASES = _lapack_cases()
CASE_SPECS = [dict(batch=4, n=n, cond=c, seed=101, case=case)
              for case in eigh.CASES for n in (32, 176) for c in (0, 2, 4)]
CASE_SPECS += [dict(batch=4, n=n, cond=0, seed=101, case=case)
               for case in LAPACK_CASES for n in (32, 176)]
