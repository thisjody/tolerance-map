"""Row b for Cholesky: the adapter, its four defects, and their predicted thresholds."""
import csv
import sys
from pathlib import Path

import pytest
import torch

from tolerance_map.__main__ import main
from tolerance_map.adapters import cholesky
from tolerance_map.defects import CHOLESKY_DEFECTS, PRECISION_DIAL
from tolerance_map.predict import predict
from tolerance_map.search import measure

from conftest import needs_checkout

sys.path.insert(0, str(Path(__file__).parents[1] / "verification"))
import inputs  # noqa: E402  the independent repeat rule

pytestmark = needs_checkout
SPEC = dict(batch=4, n=64, cond=2, seed=101, case="dense")


def test_the_map_drops_repeated_inputs_when_the_grid_is_built(tmp_path):
    """dense reads max(cond, 2), diagonal max(cond, 1) and draws nothing from the seed,
    tridiagonal ignores cond: of 18 grid points 6 are distinct inputs. verification/inputs.py,
    an independent rule, must then find no two rows for one input."""
    main(["map", "--adapter", "cholesky", "--cases", "dense", "diagonal", "tridiagonal",
          "--sizes", "32", "--conds", "0", "1", "2", "--seeds", "101", "202",
          "--defects", "upper_leak", "--out", str(tmp_path)])
    rows = list(csv.DictReader(open(tmp_path / "cholesky" / "map.csv")))
    assert sorted((r["case"], r["cond"], r["seed"]) for r in rows) == [
        ("dense", "0", "101"), ("dense", "0", "202"), ("diagonal", "0", "101"),
        ("diagonal", "2", "101"), ("tridiagonal", "0", "101"), ("tridiagonal", "0", "202")]
    kept, disagree = inputs.distinct(rows)
    assert len(kept) == len(rows) and not disagree
    md = (tmp_path / "cholesky" / "map.md").read_text()
    assert "- 18 grid points, 6 distinct inputs" in md, md
    assert ("- grid points measured under another label, per case: dense 4 of 6, diagonal 4 of 6, "
            "tridiagonal 4 of 6\n") in md, md


def test_a_covered_row_rejected_by_another_test_gets_no_ratio(tmp_path):
    """At n = 176, cond 4, the rounded input stops being positive definite before the residual
    model applies: the diagonal test rejects first. At cond 2 the modelled test rejects."""
    main(["map", "--adapter", "cholesky", "--cases", "dense", "--sizes", "176", "--conds", "2", "4",
          "--seeds", "101", "--defects", "input_precision", "--out", str(tmp_path)])
    rows = {r["cond"]: r for r in csv.DictReader(open(tmp_path / "cholesky" / "map.csv"))}
    assert rows["2"]["rejected_by"] == cholesky.RECON_MSG and rows["4"]["rejected_by"] == cholesky.DIAG_MSG
    assert rows["2"]["compared_with"] == "model" and rows["2"]["ratio"]
    assert rows["4"]["compared_with"] == "other_test" and not rows["4"]["ratio"]
    assert rows["4"]["predicted"]  # the raw columns stay
    md = (tmp_path / "cholesky" / "map.md").read_text()
    assert (f"(2 covered rows, 2 with a threshold; another test rejected first on 1: "
            f"{cholesky.DIAG_MSG} 1) |") in md, md


@pytest.mark.parametrize("name", CHOLESKY_DEFECTS)
def test_prediction_within_2x_or_one_dial_step_and_flat_in_n_on_dense(name, within_2x_or_one_dial_step):
    d, ratios = CHOLESKY_DEFECTS[name], []
    for n in (32, 512):
        r = measure(cholesky, d, dict(SPEC, n=n, batch=2), PRECISION_DIAL)
        ratios.append(within_2x_or_one_dial_step(d, r, predict("cholesky", name, n)))
    assert d.kind == "discrete" or max(ratios) / min(ratios) <= 2, ratios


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


def test_upper_leak_on_a_diagonal_input_is_no_effect():
    spec = dict(SPEC, case="diagonal")
    assert measure(cholesky, CHOLESKY_DEFECTS["upper_leak"], spec).status == "no-effect"
