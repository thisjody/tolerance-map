"""Row b for Cholesky: the adapter, its four defects, and their predicted thresholds."""
import pytest
import torch

from checker_map.adapters import cholesky
from checker_map.adapters.base import load_pinned
from checker_map.defects import CHOLESKY_DEFECTS, PRECISION_DIAL
from checker_map.predict import predict
from checker_map.search import identical, measure

SPEC = dict(batch=4, n=64, cond=2, seed=101, case="dense")


@pytest.fixture(scope="module")
def dense():
    a = cholesky.generate(SPEC)
    return a, cholesky.reference(a)


@pytest.mark.parametrize("name", CHOLESKY_DEFECTS)
def test_t0_is_bit_identical(dense, name):
    a, l = dense
    assert identical(CHOLESKY_DEFECTS[name].apply(a, l, 0.0, SPEC["seed"]), l)


@pytest.mark.parametrize("name", CHOLESKY_DEFECTS)
def test_first_rejection_is_the_named_test(name):
    d = CHOLESKY_DEFECTS[name]
    r = measure(cholesky, d, SPEC, PRECISION_DIAL)
    assert r.status == "threshold", r
    assert r.reason.split(":")[0] in d.expects, r.reason


@pytest.mark.parametrize("name", CHOLESKY_DEFECTS)
def test_prediction_within_2x_and_flat_in_n_on_dense(name):
    """The bracket [accepted, rejected] / predicted, not its middle: the precision dials step by
    2x, so their middle alone cannot be resolved to better than 2x."""
    lo, hi = [], []
    for n in (32, 512):
        r = measure(cholesky, CHOLESKY_DEFECTS[name], dict(SPEC, n=n, batch=2), PRECISION_DIAL)
        p = predict("cholesky", name, n)
        lo.append(r.accepted / p)
        hi.append(r.rejected / p)
    assert max(lo) <= 2 and min(hi) >= 0.5 and max(lo) <= 2 * min(hi), (lo, hi)


@pytest.mark.parametrize("n", [256, 512])
def test_l_noise_residual_slope_matches_the_model(n):
    """||L' L'^T - A||_1 / (t ||A||_1) per matrix, batch mean, at small t on dense: the model
    leaves out the max over columns and overstates entries that one term dominates."""
    t, spec = 1e-3, dict(SPEC, n=n, batch=16, cond=0)
    a = cholesky.generate(spec).double()
    out = CHOLESKY_DEFECTS["l_noise"].apply(a, cholesky.reference(a.float()), t, 7).double()
    res = torch.linalg.matrix_norm(out @ out.mT - a, ord=1) / torch.linalg.matrix_norm(a, ord=1)
    slope = 20 * n * 2.0**-23 / predict("cholesky", "l_noise", n)
    assert abs(res.mean().item() / t / slope - 1) < 0.1, (res.mean().item() / t, slope)


# The organizers' test specs with n <= 176 (problems/linalg/cholesky_py/task.yml at the pin),
# then every case of the generator at both sizes and every cond the task uses.
ORGANIZER_SPECS = [
    dict(batch=16, n=32, cond=2, seed=53124), dict(batch=16, n=64, cond=2, seed=53125),
    dict(batch=16, n=128, cond=2, seed=3321),
    dict(batch=8, n=128, cond=5, seed=1200, case="spectrum"),
    dict(batch=8, n=128, cond=5, seed=1201, case="diagonal"),
    dict(batch=32, n=32, cond=5, seed=1202, case="spectrum"),
    dict(batch=32, n=32, cond=5, seed=1203, case="diagonal"),
    dict(batch=16, n=64, cond=5, seed=1204, case="spectrum"),
    dict(batch=16, n=64, cond=5, seed=1205, case="diagonal")]
CASE_SPECS = [dict(batch=4, n=n, cond=c, seed=101, case=case)
              for case in cholesky.CASES for n in (32, 176) for c in (1, 2, 4, 5)]


@pytest.mark.parametrize("spec", ORGANIZER_SPECS + CASE_SPECS, ids=str)
def test_reference_passes(spec):
    a = cholesky.generate(spec)
    ok, msg = cholesky.check(a, cholesky.reference(a))
    assert ok, msg


def test_upper_leak_on_a_diagonal_input_is_no_effect():
    spec = dict(SPEC, case="diagonal")
    assert measure(cholesky, CHOLESKY_DEFECTS["upper_leak"], spec).status == "no-effect"


def test_refuses_checker_with_wrong_sha256(tmp_path, monkeypatch):
    fake = tmp_path / cholesky.REL_PATH
    fake.parent.mkdir(parents=True)
    fake.write_text("raise SystemExit('must not run')\n")
    monkeypatch.setenv("CHECKER_MAP_REFKERNELS", str(tmp_path))
    load_pinned.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="refusing"):
            cholesky.organizers()
    finally:
        load_pinned.cache_clear()
