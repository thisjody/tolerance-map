"""Row b: the qr_v2 adapter, the five QR defects, and the audit replay on CPU."""
import csv
import math
import types
from functools import cache

import pytest
import torch

import tolerance_map.__main__
import tolerance_map.replay
from conftest import needs_checkout
from tolerance_map.__main__ import main
from tolerance_map.adapters import base, eigh, qr_v2
from tolerance_map.adapters.base import provenance
from tolerance_map.defects import PRECISION_DIAL, QR_DEFECTS, Defect, round_bits
from tolerance_map.predict import covers, predict
from tolerance_map.replay import CONTROLS, factor_scaled, replay, replay_row
from tolerance_map.report import map_rows, write_map
from tolerance_map.search import measure

SPEC = dict(batch=4, n=64, cond=2, seed=101, case="dense")


@cache
def dense():
    """Not a fixture: without the checkout the tests using it fail, not error in setup."""
    a = qr_v2.generate(SPEC)
    return a, qr_v2.reference(a)


@needs_checkout
@pytest.mark.parametrize("name", QR_DEFECTS)
def test_prediction_within_2x_and_flat_in_n_on_dense(name):
    ratios = []
    for n in (32, 512):
        r = measure(qr_v2, QR_DEFECTS[name], dict(SPEC, n=n, batch=2, cond=0), PRECISION_DIAL)
        ratios.append(math.sqrt(r.accepted * r.rejected) / predict("qr_v2", name, n))
    assert all(0.5 <= x <= 2 for x in ratios) and max(ratios) / min(ratios) <= 2, ratios


@pytest.mark.parametrize("n, gap", [(32, 0.174), (176, 0.073), (1024, 0.030)])
def test_tau_scale_closed_form_is_the_models_sum(n, gap):
    """Under A1-A3 (predict.py) entry k = n - m of E's last column has sd
    2 t sqrt(1/m + sum_{j=m+1}^{n-1} 1/j^2); the closed form replaces the sum over k by an
    integral. Here the sum itself, below the closed form by the gap predict.py quotes."""
    tail, total = 0.0, 0.0
    for m in range(n - 1, 0, -1):
        total += math.sqrt(2 / math.pi) * 2 * math.sqrt(1 / m + tail)
        tail += 1 / m**2
    slope = 100 * n * 2.0**-23 / predict("qr_v2", "tau_scale", n)
    assert total / slope - 1 == pytest.approx(-gap, abs=0.001), (total, slope)


@needs_checkout
@pytest.mark.parametrize("case", ["diagonal", "upper"])
@pytest.mark.parametrize("name", ["tau_scale", "reflector_noise"])
def test_zero_reflectors_are_no_effect_not_always_pass(case, name):
    assert measure(qr_v2, QR_DEFECTS[name], dict(SPEC, case=case)).status == "no-effect"


@needs_checkout
def test_map_command_takes_one_batch_per_size_and_writes_lf(tmp_path):
    main(["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8", "16", "--batch", "2",
          "1", "--seeds", "1", "--defects", "tau_scale", "--out", str(tmp_path)])
    raw = (tmp_path / "qr_v2" / "map.csv").read_bytes()
    assert [(r["n"], r["batch"], r["source_hash"]) for r in csv.DictReader(
        raw.decode().splitlines())] == [("8", "2", base.source_hash()), ("16", "1", base.source_hash())]
    assert b"\r" not in raw
    md = (tmp_path / "qr_v2" / "map.md").read_text()
    assert all(line in md for line in provenance(qr_v2.REL_PATH)), md
    assert f"- source hash: {base.source_hash()}" in md, md


@needs_checkout
def test_map_predicts_only_on_the_cases_its_model_covers(tmp_path):
    main(["map", "--adapter", "qr_v2", "--cases", "dense", "band", "--sizes", "16", "--batch", "2",
          "--conds", "0", "2", "--seeds", "1", "--defects", "r_noise", "--out", str(tmp_path)])
    rows = list(csv.DictReader(open(tmp_path / "qr_v2" / "map.csv")))
    covered = {(r["case"], r["cond"]): bool(r["predicted"]) and bool(r["ratio"]) for r in rows}
    assert covered == {("dense", "0"): True, ("dense", "2"): False, ("band", "0"): False,
                       ("band", "2"): False}
    assert not any(r["predicted"] or r["ratio"] for r in rows if r["case"] == "band")
    md = (tmp_path / "qr_v2" / "map.md").read_text()
    assert "r_noise: dense at cond 0" in md


def test_coverage_ignores_letter_case_as_the_generator_does():
    assert covers("qr_v2", "r_noise", "Dense", 0) and not covers("qr_v2", "r_noise", "Band", 0)


def test_map_md_counts_the_covered_rows_and_marks_the_lower_bound(tmp_path):
    p, q = predict("eigh", "order_swap", 32), predict("eigh", "value_noise", 32)
    row = dict(adapter="eigh", n=32, batch=1, cond=0, seed=1, status="threshold",
               rejected_by="sort", predicted=None, ratio=None, compared_with="",
               same_input_as="")
    write_map([dict(row, defect="order_swap", case=c, accepted=p, rejected=4 * p, predicted=p,
                    ratio=2.0, compared_with="model") for c in ("dense", "band")]
              + [dict(row, defect="value_noise", case="dense", accepted=q, rejected=q,
                      predicted=q, ratio=1.0, compared_with="model"),
                 dict(row, defect="value_noise", case="band", accepted=q, rejected=q),
                 dict(row, defect="value_noise", case="dense", cond=2, status="always-pass",
                      accepted=None, rejected=None, rejected_by="", predicted=q,
                      compared_with="no_threshold")],
              tmp_path, "# header")
    md = (tmp_path / "map.md").read_text()
    assert f"| order_swap | 32 | {p:.3g} (lower bound) |" in md, md
    assert "| 2 [2, 2] (2 covered rows, 2 with a threshold) |" in md, md
    assert f"| value_noise | 32 | {q:.3g} |" in md, md
    assert "| 1 [1, 1] (2 covered rows, 1 with a threshold) |" in md, md


def test_map_md_summary_columns_on_unequal_rows(tmp_path):
    """By hand: measured sqrt(1*4), sqrt(4*9), sqrt(9*16), sqrt(16*25), sqrt(25*36) = 2, 6, 12,
    20, 30, median 12 over all inputs; the rows the modelled test rejected (compared_with = model)
    are 2, 6, 20, median 6, next to the prediction; a covered row another test rejected first (30)
    is in neither the covered column nor the ratio; ratios 0.5, 3, 1, median 1; five thresholds and
    one always-pass; three rejected by the factor test and two by orthogonality."""
    p, F, O = predict("qr_v2", "r_noise", 32), qr_v2.FACTOR_MSG, qr_v2.ORTH_MSG
    row = dict(adapter="qr_v2", defect="r_noise", case="dense", n=32, batch=1, cond=0, seed=1,
               status="threshold", predicted=p, compared_with="model", rejected_by=F,
               same_input_as="")
    write_map([dict(row, accepted=1.0, rejected=4.0, ratio=0.5),
               dict(row, accepted=4.0, rejected=9.0, ratio=3.0),
               dict(row, case="band", accepted=9.0, rejected=16.0, predicted=None, ratio=None,
                    compared_with="", rejected_by=O),
               dict(row, case="upper", status="always-pass", accepted=None, rejected=None,
                    predicted=None, ratio=None, compared_with="", rejected_by=""),
               dict(row, seed=2, accepted=16.0, rejected=25.0, ratio=1.0),
               dict(row, seed=3, accepted=25.0, rejected=36.0, ratio=None,
                    compared_with="other_test", rejected_by=O)], tmp_path, "# h")
    md = (tmp_path / "map.md").read_text()
    assert ("| defect | n | predicted | measured, covered median [min, max] | measured, all inputs "
            "median [min, max] | ratio median [min, max] | statuses | rejected by |") in md, md
    assert (f"| r_noise | 32 | {p:.3g} | 6 [2, 20] | 12 [2, 30] | 1 [0.5, 3] (4 covered rows, 4 "
            f"with a threshold; another test rejected first on 1: {O} 1) | threshold 5, "
            f"always-pass 1 | {F} 3, {O} 2 |") in md, md


def test_a_lower_bound_ratio_is_at_least_1_as_printed():
    """order_swap's prediction p is a lower bound: a rejection needs a swapped gap above the
    tolerance, so rejected > p, while the accepted end (and the middle) can fall below p. A
    stub sort test with its threshold just above p."""
    p = predict("eigh", "order_swap", 32)
    sort = types.SimpleNamespace(name="eigh", generate=lambda spec: None,
                                 reference=lambda inp: 0.0,
                                 check=lambda inp, out: (out < 1.0001 * p, f"{eigh.SORT_MSG}: x"))
    swap = Defect("order_swap", "continuous", (eigh.SORT_MSG,), lambda inp, out, t, seed: out + t)
    [row] = map_rows(sort, [swap], ["dense"], [32], [1], [0], [1], log=lambda s: None)
    assert row["accepted"] < p < row["rejected"], row
    assert row["ratio"] == row["rejected"] / p and row["ratio"] >= 1, row


@needs_checkout
def test_map_md_has_no_replay_line_on_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "some GPU")
    monkeypatch.setattr(tolerance_map.__main__, "map_rows", lambda *args: [])
    main(["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8", "--seeds", "1",
          "--out", str(tmp_path)])
    md = (tmp_path / "qr_v2" / "map.md").read_text()
    assert "device: some GPU" in md and "replay" not in md, md


def no_work(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("work started")
    for name in ("provenance", "source_hash", "map_rows"):
        monkeypatch.setattr(tolerance_map.__main__, name, refuse)


MAP = ["map", "--adapter", "qr_v2", "--cases", "dense", "band", "--sizes", "8", "16",
       "--conds", "0", "2", "--seeds", "1", "2", "--defects", "r_noise", "tau_scale"]


@pytest.mark.parametrize("option, repeated", [("--cases", ["dense", "Dense"]), ("--sizes", ["8", "8"]),
                                              ("--conds", ["0", "0"]), ("--seeds", ["1", "1"]),
                                              ("--defects", ["r_noise", "r_noise"])])
def test_map_refuses_a_repeated_value_before_any_work(option, repeated, monkeypatch, capsys, tmp_path):
    no_work(monkeypatch)
    i = MAP.index(option) + 1
    argv = MAP[:i] + repeated + MAP[i + 2:]
    with pytest.raises(SystemExit):
        main([*argv, "--out", str(tmp_path)])
    assert f"{option} repeats a value" in capsys.readouterr().err


@needs_checkout
def test_map_refuses_an_unknown_case_before_provenance(monkeypatch, capsys, tmp_path):
    no_work(monkeypatch)
    argv = ["nosuch" if a == "band" else a for a in MAP]
    with pytest.raises(SystemExit):
        main([*argv, "--out", str(tmp_path)])
    assert "--cases for qr_v2: unknown case nosuch" in capsys.readouterr().err


@needs_checkout
def test_map_header_names_the_cases_and_takes_the_generators_spelling(monkeypatch, tmp_path):
    """eigh's generator takes the checker's LAPACK cases too, and reads case names lowercased."""
    monkeypatch.setattr(tolerance_map.__main__, "map_rows", lambda *args: [])
    main(["map", "--adapter", "eigh", "--cases", "Dense", "lapack_zero", "--sizes", "8",
          "--seeds", "1", "--out", str(tmp_path)])
    assert "cases 2 (Dense, lapack_zero)" in (tmp_path / "eigh" / "map.md").read_text()


@needs_checkout
@pytest.mark.parametrize("name", QR_DEFECTS)
def test_large_t_is_rejected_by_the_factor_test_which_runs_first(name):
    a, out = dense()
    ok, msg = qr_v2.check(a, QR_DEFECTS[name].apply(a, out, 0.25, SPEC["seed"]))
    assert not ok and msg.startswith(qr_v2.FACTOR_MSG), msg


# The organizers' test specs with n <= 176 (problems/linalg/qr_v2/task.yml at the pin),
# then every case of the generator at both sizes.
ORGANIZER_SPECS = [dict(batch=20, n=32, cond=1, seed=53124), dict(batch=40, n=176, cond=1, seed=3321)]
CASE_SPECS = [dict(batch=4, n=n, cond=c, seed=101, case=case)
              for case in qr_v2.CASES for n in (32, 176) for c in (0, 2, 4)]


def test_round_bits_matches_bfloat16_and_float16():
    x = torch.randn(4096, generator=torch.Generator().manual_seed(0)) * 100
    assert torch.equal(round_bits(x, 8), x.bfloat16().float())
    assert torch.equal(round_bits(x, 11), x.half().float())  # inside float16's range
    assert torch.equal(round_bits(x, 24), x)


@needs_checkout
def test_factor_scaled_matches_the_checker():
    a, (h, tau) = dense()
    _, msg = qr_v2.check(a, (h, tau))
    reported = float(msg.split("scaled_factor_residual=")[1].split(";")[0])
    assert f"{factor_scaled(a, h, tau):.3g}" == f"{reported:.3g}"


@needs_checkout
def test_replay_on_cpu_labels_its_stream(tmp_path):
    sweep = tmp_path / "sweep.csv"
    cols = ["target", "case", "n", "batch", "cond", "seed", "pass_v2", "factor_scaled"]
    with open(sweep, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerow(["geqrf_bf16in", "dense", 32, 4, 2, 101, "False", 500.0])
        w.writerow(["geqrf_bf16in", "randsvd", 32, 4, "", 7, "False", 500.0])
        w.writerow(["geqrf", "dense", 32, 4, 2, 101, "True", 0.1])
    replay(sweep, "geqrf_bf16in", tmp_path / "out", log=lambda s: None)
    rows = list(csv.DictReader(open(tmp_path / "out" / "replay.csv")))
    assert [r["status"] for r in rows] == ["replayed", "skipped: randsvd is not the organizers' generator"]
    assert rows[0]["pass_v2_ours"] == "False" and rows[0]["verdict_agrees"] == "True"
    md = (tmp_path / "out" / "replay.md").read_text()
    assert "torch.cuda.is_available() = False" in md and "different input stream" in md
    assert all(line in md for line in provenance(qr_v2.REL_PATH)), md
    assert f"- source hash: {base.source_hash()}" in md, md
    assert b"\r" not in (tmp_path / "out" / "replay.csv").read_bytes()


def write_sweep(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "case", "n", "batch", "cond", "seed", "pass_v2", "factor_scaled"])
        w.writerows(rows)


@needs_checkout
def test_replay_states_per_n_what_it_measured(tmp_path, monkeypatch):
    """Counts of matching rows, the diagonal case apart; a recorded 0 that we also get matches.
    The exact routine on a diagonal or upper input has factor_scaled 0."""
    monkeypatch.setitem(CONTROLS, "exact", qr_v2.reference)
    a = qr_v2.generate(dict(batch=2, n=8, cond=2, seed=101, case="dense"))
    same = factor_scaled(a, *qr_v2.reference(a))
    write_sweep(tmp_path / "sweep.csv", [
        ["exact", "dense", 8, 2, 2, 101, "True", repr(same)],
        ["exact", "diagonal", 8, 2, 0, 101, "True", 0.0],
        ["exact", "upper", 8, 2, 0, 101, "True", 1e-3],
        ["exact", "dense", 16, 2, 2, 101, "True", 1e-3],
        ["exact", "diagonal", 16, 2, 0, 101, "True", 1e-3]])
    replay(tmp_path / "sweep.csv", "exact", tmp_path / "out", log=lambda s: None)
    md = (tmp_path / "out" / "replay.md").read_text()
    assert ("- n = 8: 2 of 3 rows match the record's factor_scaled "
            "(diagonal case: 1 of 1; other cases: 1 of 2)") in md, md
    assert ("- n = 16: 0 of 2 rows match the record's factor_scaled "
            "(diagonal case: 0 of 1; other cases: 0 of 1)") in md, md
    assert "equals the recorded one to MATCH_RTOL = 1e-09 relative" in md, md
    assert ("- A row that matches is consistent with the same input; it does not prove it. A "
            "row that differs can be a different input, or the same input through a different "
            "build of the vendor routine.") in md, md
    assert ("- An `upper`-case row that differs indicates a different input, assuming the GPU "
            "routine leaves a triangular input unreflected (tau exactly zero), as LAPACK's does; "
            "Q is then diag(+-1) and the residual depends on the input alone. This code does not "
            "check that assumption. 1 such row (a row with a non-finite value on either side is "
            "not counted here).") in md, md
    assert "proves" not in md, md
    assert ": same inputs" not in md and ": different draws" not in md, md


def spoil_h(h, tau):
    h[-1] *= 2


def spoil_tau(h, tau):
    tau[-1] *= 1 + 3e-5


@needs_checkout
@pytest.mark.parametrize("spoil, msg", [(spoil_h, qr_v2.FACTOR_MSG), (spoil_tau, qr_v2.ORTH_MSG)])
def test_chunked_and_whole_batch_verdicts_agree(spoil, msg):
    """One spoiled matrix, the last of twelve, so in the last chunk of 5, 5, 2: the batch fails
    however it is chunked, with the same factor_scaled. Spoiling H fails the factor test; scaling
    tau by 1 + 3e-5 at n = 32 fails only the orthogonality test."""
    def control(a):
        h, tau = qr_v2.reference(a)
        spoil(h, tau)
        return h, tau

    row = dict(case="dense", n="32", batch="12", cond="0", seed="101", factor_scaled="1")
    a = qr_v2.generate(dict(batch=12, n=32, cond=0, seed=101, case="dense"))
    assert qr_v2.check(a[-1:], tuple(x[-1:] for x in control(a)))[1].startswith(msg)
    whole, chunked = replay_row(row, control, chunk=12), replay_row(row, control, chunk=5)
    assert whole == chunked and whole["pass_v2_ours"] is False, (whole, chunked)


@needs_checkout
def test_replay_table_median_is_the_median(tmp_path, monkeypatch):
    """Four rows with rel_diff 0, 1, 3, 10: the median is 2, not the upper middle value 3."""
    diffs = iter([0.0, 1.0, 3.0, 10.0])
    monkeypatch.setattr(tolerance_map.replay, "replay_row", lambda row, control: dict(
        status="replayed", pass_v2_ours=True, factor_scaled_ours=1.0, rel_diff=next(diffs)))
    write_sweep(tmp_path / "sweep.csv", [["geqrf_bf16in", "dense", 8, 2, 2, s, "True", 1.0]
                                         for s in range(4)])
    replay(tmp_path / "sweep.csv", "geqrf_bf16in", tmp_path / "out", log=lambda s: None)
    assert "| 8 | 4 | 4 | 4 | 4 | 0 | 0 | 2 | 10 |" in (tmp_path / "out" / "replay.md").read_text()


@needs_checkout
def test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max(tmp_path, monkeypatch):
    """ours, recorded: 1 and 1 (match), nan and 1, inf and inf (equal, still not a match), 3 and
    1 (rel_diff 2). Median and max over the two finite rows: 1 and 2. Of the three upper rows
    that do not match, only the finite one indicates a different input."""
    results = iter([(1.0, 0.0), (math.nan, math.nan), (math.inf, 0.0), (3.0, 2.0)])
    monkeypatch.setattr(tolerance_map.replay, "replay_row", lambda row, control: dict(
        zip(("factor_scaled_ours", "rel_diff"), next(results)), status="replayed",
        pass_v2_ours=True))
    write_sweep(tmp_path / "sweep.csv", [["geqrf_bf16in", "upper", 8, 2, 2, s, "True", rec]
                                         for s, rec in enumerate([1.0, 1.0, math.inf, 1.0])])
    replay(tmp_path / "sweep.csv", "geqrf_bf16in", tmp_path / "out", log=lambda s: None)
    md = (tmp_path / "out" / "replay.md").read_text()
    assert "| 8 | 4 | 4 | 4 | 4 | 2 | 1 | 1 | 2 |" in md, md
    assert "- n = 8: 1 of 4 rows match the record's factor_scaled" in md, md
    assert "1 such row (" in md, md


def nan_in_the_last_of_70(a):
    """The exact routine; a batch of 70 gets a NaN tau in its last matrix, so in the second
    chunk of 64 and 6."""
    h, tau = qr_v2.reference(a)
    if a.shape[0] == 70:
        tau[-1] = math.nan
    return h, tau


@needs_checkout
def test_a_nan_in_a_later_chunk_makes_the_row_non_finite():
    row = dict(case="dense", n="8", batch="70", cond="0", seed="101", factor_scaled="1")
    r = replay_row(row, nan_in_the_last_of_70)
    assert not math.isfinite(r["factor_scaled_ours"]) and r["pass_v2_ours"] is False, r


@needs_checkout
def test_non_finite_and_blank_values_on_either_side_are_counted_apart(tmp_path, monkeypatch):
    """Through the real replay_row: an upper row whose NaN is in its second chunk (non-finite
    ours, not counted as an upper row that indicates a different input), a blank and a NaN
    record (counted apart, no exception), and one finite pair with rel_diff 0.5, the only value
    in the median and max."""
    monkeypatch.setitem(CONTROLS, "nan_late", nan_in_the_last_of_70)
    a = qr_v2.generate(dict(batch=2, n=8, cond=0, seed=101, case="dense"))
    ours = factor_scaled(a, *qr_v2.reference(a))
    write_sweep(tmp_path / "sweep.csv", [
        ["nan_late", "upper", 8, 70, 0, 101, "True", 1.0],
        ["nan_late", "dense", 8, 2, 0, 101, "True", ""],
        ["nan_late", "dense", 8, 2, 0, 101, "True", "nan"],
        ["nan_late", "dense", 8, 2, 0, 101, "True", repr(2 * ours)]])
    replay(tmp_path / "sweep.csv", "nan_late", tmp_path / "out", log=lambda s: None)
    md = (tmp_path / "out" / "replay.md").read_text()
    assert "| 8 | 4 | 4 | 3 | 3 | 1 | 2 | 0.5 | 0.5 |" in md, md
    assert "0 such rows" in md, md
    assert "- n = 8: 0 of 4 rows match the record's factor_scaled" in md, md


@needs_checkout
def test_rel_diff_is_relative_to_the_record():
    row = dict(case="dense", n="8", batch="2", cond="2", seed="101", factor_scaled="1")
    ours = replay_row(row, CONTROLS["geqrf_bf16in"])["factor_scaled_ours"]
    r = replay_row(dict(row, factor_scaled=repr(2 * ours)), CONTROLS["geqrf_bf16in"])
    assert r["rel_diff"] == pytest.approx(0.5)
