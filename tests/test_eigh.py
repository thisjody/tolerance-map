"""Row b for eigh: the adapter, its six defects, and their predicted thresholds."""
import os

import pytest

if not os.environ.get("CHECKER_MAP_REFKERNELS"):  # the LAPACK case list below needs the checker
    pytest.skip("CHECKER_MAP_REFKERNELS is not set", allow_module_level=True)

from checker_map.adapters import eigh
from checker_map.defects import EIGH_DEFECTS, PRECISION_DIAL
from checker_map.predict import predict
from checker_map.search import measure

SPEC = dict(batch=4, n=64, cond=0, seed=101, case="dense")


def test_value_noise_on_repeated_eigenvalues_is_rejected_by_a_test_it_names():
    """Noise reorders eigenvalues that are equal, so the sort test can reject first."""
    d = EIGH_DEFECTS["value_noise"]
    r = measure(eigh, d, dict(SPEC, case="repeated", n=32))
    assert r.status == "threshold" and r.reason.split(":")[0] in d.expects, r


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
LAPACK_CASES = tuple(eigh.organizers()._LAPACK_CASE_TYPES)
CASE_SPECS = [dict(batch=4, n=n, cond=c, seed=101, case=case)
              for case in eigh.CASES for n in (32, 176) for c in (0, 2, 4)]
CASE_SPECS += [dict(batch=4, n=n, cond=0, seed=101, case=case)
               for case in LAPACK_CASES for n in (32, 176)]
