"""Row b for eigh: the adapter, its six defects, and their predicted thresholds."""
import csv

import pytest
import torch

from tolerance_map.__main__ import main
from tolerance_map.adapters import eigh
from tolerance_map.adapters.base import CheckoutMissing, load_pinned
from tolerance_map.defects import EIGH_DEFECTS, PRECISION_DIAL
from tolerance_map.predict import predict
from tolerance_map.report import map_rows
from tolerance_map.search import measure, prepare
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
    [row] = map_rows(eigh, [EIGH_DEFECTS["value_noise"]], ["dense"], [n], [1], [0], [101],
                     log=lambda s: None)
    assert (row["rejected_by"], row["compared_with"]) == (by, compared), row
    assert (row["ratio"] is not None) == (compared == "model"), row


MEASURED = ("status", "accepted", "rejected", "predicted", "ratio", "rejected_by", "evals")


def eigh_map(out, cases, conds, defects=("value_noise",)) -> list[dict]:
    """map.csv of an eigh map at n = 16, batch 1, seed 6: there the mixed batch is one dense
    matrix, and rowscale at any cond is dense at cond max(cond, 4)."""
    main(["map", "--adapter", "eigh", "--cases", *cases, "--sizes", "16", "--batch", "1",
          "--conds", *conds, "--seeds", "6", "--defects", *defects, "--out", str(out)])
    return list(csv.DictReader(open(out / "eigh" / "map.csv")))


@pytest.mark.parametrize("cases", [["mixed", "dense"], ["dense", "mixed"]])
def test_a_repeated_input_is_labelled_by_the_grid_point_a_model_covers(cases, tmp_path):
    """mixed and dense are one input; value_noise's model covers dense at cond 0 only, so the row
    is dense's, with its prediction and ratio, whichever case is listed first."""
    [row] = eigh_map(tmp_path, cases, ["0"])
    assert (row["case"], row["cond"], row["seed"]) == ("dense", "0", "6"), row
    assert row["predicted"] and row["ratio"], row
    assert row["same_input_as"] == "mixed/0/6", row


def test_reversing_the_grid_changes_no_measurement_and_no_group(tmp_path):
    """The grid in one order and in reverse: the same measured columns, and the same grid points
    behind each row. Only a label may change, between grid points the same number of defects
    cover (the first of the tie in the grid)."""
    def groups(rows):
        return {(r["defect"], frozenset([f"{r['case']}/{r['cond']}/{r['seed']}",
                                         *r["same_input_as"].split(";")])): [r[c] for c in MEASURED]
                for r in rows}
    forward = eigh_map(tmp_path / "f", ["mixed", "dense"], ["0", "2"])
    backward = eigh_map(tmp_path / "b", ["dense", "mixed"], ["2", "0"])
    assert sorted([r[c] for c in MEASURED] for r in forward) == sorted(
        [r[c] for c in MEASURED] for r in backward), (forward, backward)
    assert groups(forward) == groups(backward) and len(forward) == 2, (forward, backward)


def test_the_label_is_the_grid_point_the_most_defects_cover(tmp_path):
    """All six defects: order_swap and vector_tilt cover every case, the other four dense at
    cond 0 only. mixed is listed first, but dense/0 is covered by six, mixed by two, so dense
    labels the row and every defect, value_noise included, carries its prediction."""
    rows = eigh_map(tmp_path, ["mixed", "dense"], ["0"], EIGH_DEFECTS)
    assert [(r["defect"], r["case"], r["cond"], r["same_input_as"], bool(r["predicted"]))
            for r in rows] == [(d, "dense", "0", "mixed/0/6", True) for d in EIGH_DEFECTS]


def test_a_case_that_only_repeats_another_is_named_not_lost(tmp_path):
    """rowscale at cond 0 and 4 is dense at cond 4: one row, labelled dense (first in the grid,
    neither covered), naming both rowscale grid points; map.md says rowscale has no row."""
    rows = eigh_map(tmp_path, ["dense", "rowscale"], ["0", "4"])
    md = (tmp_path / "eigh" / "map.md").read_text()
    assert "- no row of its own: rowscale" in md, md
    assert "- grid points measured under another label, per case: dense 0 of 2, rowscale 2 of 2" in md, md
    assert {(r["case"], r["cond"]): r["same_input_as"] for r in rows} == {
        ("dense", "0"): "", ("dense", "4"): "rowscale/0/6;rowscale/4/6"}, rows


def test_a_real_order_swap_row_prints_a_lower_bound_ratio_of_at_least_1(tmp_path):
    """The ratio against order_swap's lower bound p is rejected / p, in map.csv and as map.md
    prints it."""
    [row] = eigh_map(tmp_path, ["dense"], ["0"], ["order_swap"])
    ratio = float(row["rejected"]) / float(row["predicted"])
    assert row["status"] == "threshold" and float(row["ratio"]) == ratio >= 1, row
    md = (tmp_path / "eigh" / "map.md").read_text()
    printed = f"{ratio:.3g}"
    assert f"| {printed} [{printed}, {printed}] (1 covered row, 1 with a threshold) |" in md, md
    assert float(printed) >= 1


def test_order_swap_reaches_a_gap_at_an_odd_boundary():
    """Eigenvalues 0, 2**-20, 1, 1 + 2**-20: the two close pairs are far inside the sort
    tolerance (400 eps32 at n = 4, scale 1), the gap at positions 1/2 far above it. The checker
    rejects a swap of that pair, so the threshold is that gap over the scale."""
    q = torch.linalg.qr(torch.randn(1, 4, 4, generator=torch.Generator().manual_seed(0),
                                    dtype=torch.float64)).Q
    w = torch.tensor([0.0, 2.0**-20, 1.0, 1.0 + 2.0**-20], dtype=torch.float64)
    a = ((q * w) @ q.mT).float()
    spec = dict(batch=1, n=4, cond=0, seed=101, case="built")
    prepared = prepare(eigh, spec, a)
    r = measure(eigh, EIGH_DEFECTS["order_swap"], spec, prepared=prepared)
    ref_w = prepared[1][1][0]
    gap = (ref_w[2] - ref_w[1]).item() / max(ref_w.abs().max().item(), 1.0)
    assert r.status == "threshold" and r.accepted < gap <= r.rejected, (r, gap)
    assert r.reason.split(":")[0] == eigh.SORT_MSG, r


@pytest.mark.parametrize("name", EIGH_DEFECTS)
def test_prediction_within_2x_or_one_dial_step_on_dense(name, within_2x_or_one_dial_step):
    """order_swap's prediction is a lower bound."""
    for n in (32, 176):
        r = measure(eigh, EIGH_DEFECTS[name], dict(SPEC, n=n, batch=2), PRECISION_DIAL)
        p = predict("eigh", name, n)
        if name == "order_swap":
            assert r.rejected >= p, (n, r)
        else:
            within_2x_or_one_dial_step(EIGH_DEFECTS[name], r, p)


# The organizers' test specs with n <= 176 (problems/linalg/eigh_py/task.yml at the pin),
# then every case of the generator, LAPACK types included, at both sizes.
ORGANIZER_SPECS = [dict(batch=20, n=32, cond=1, seed=53124), dict(batch=40, n=176, cond=1, seed=3321)]


def _lapack_cases() -> tuple:
    """The case names, in the checker only. Without a checkout (variable unset, or no file
    there) there are none here, and collection goes on: the other checkout tests skip (unset) or
    fail naming the variable. A file with the wrong sha256 fails collection."""
    try:
        return tuple(load_pinned(eigh.REL_PATH)._LAPACK_CASE_TYPES)
    except CheckoutMissing:
        return ()


LAPACK_CASES = _lapack_cases()
CASE_SPECS = [dict(batch=4, n=n, cond=c, seed=101, case=case)
              for case in eigh.CASES for n in (32, 176) for c in (0, 2, 4)]
CASE_SPECS += [dict(batch=4, n=n, cond=0, seed=101, case=case)
               for case in LAPACK_CASES for n in (32, 176)]
