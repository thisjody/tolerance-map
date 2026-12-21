"""Run the map and write results/<adapter>/map.csv and map.md."""
import csv
import ctypes
import hashlib
import math
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import torch

from tolerance_map.defects import PRECISION_DIAL
from tolerance_map.predict import LOWER_BOUNDS, coverage, covers, modelled_test, predict
from tolerance_map.search import measure, prepare

FIELDS = ["adapter", "defect", "case", "n", "cond", "seed", "batch", "status", "accepted",
          "rejected", "predicted", "ratio", "compared_with", "expected_test", "rejected_by",
          "reason", "evals", "same_input_as", "source_hash"]


def input_digest(x) -> str | None:
    """sha256 over a tensor or a tuple of tensors, part by part in order (dtype, shape, bytes
    in index order): equal digests, same matrices. Anything else is None, and map_rows never
    takes it for a repeat (the fake adapters' None input gives one row per grid point): its
    repr is no fingerprint (torch abbreviates a long tensor's)."""
    parts = x if isinstance(x, tuple) else (x,)
    if not all(isinstance(t, torch.Tensor) for t in parts):
        return None
    h = hashlib.sha256()
    for t in parts:
        t = t.detach().cpu().contiguous()
        h.update(f"{t.dtype} {tuple(t.shape)}".encode())
        h.update(ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()))
    return h.hexdigest()


def _label(spec: dict) -> str:
    return f"{spec['case']}/{spec['cond']}/{spec['seed']}"


def map_rows(adapter, defects, cases, sizes, batches, conds, seeds, log=print) -> list[dict]:
    """One row per defect for each distinct generated input of the grid. The generators clamp
    or ignore cond for most families, some draw nothing from the seed, and a mixed batch of one
    is a single family's matrix: the input itself is compared, not a rule.

    Per size, every grid point's input is generated and digested (one in memory at a time),
    and the grid points are grouped by digest. A group is measured once, labelled by its grid
    point that the most of `defects` cover (covers()), the first of a tie in the order cases x
    conds x seeds as given; `same_input_as` lists the others. A prediction another grid point
    of the group would have received is lost only if two grid points are covered by different
    defects. Only the label's input is generated again, and must digest the same."""
    rows = []
    for n, batch in zip(sizes, batches):
        groups: dict = {}  # digest (a new object() for an input with none) -> grid points
        for case, cond, seed in product(cases, conds, seeds):
            spec = dict(batch=batch, n=n, cond=cond, seed=seed, case=case)
            groups.setdefault(input_digest(adapter.generate(spec)) or object(), []).append(spec)
        for digest, specs in groups.items():
            spec = max(specs, key=lambda s: sum(covers(adapter.name, d.name, s["case"], s["cond"])
                                                for d in defects))  # max keeps the first of a tie
            same = ";".join(_label(s) for s in specs if s is not spec)
            if same:
                log(f"n={n} {_label(spec)}: the same input as {same}")
            inp = adapter.generate(spec)
            if isinstance(digest, str) and input_digest(inp) != digest:
                raise RuntimeError(f"{spec}: the generator gave a different input the second time")
            prepared = prepare(adapter, spec, inp)
            case, cond, seed = spec["case"], spec["cond"], spec["seed"]
            for d in defects:
                r = measure(adapter, d, spec, PRECISION_DIAL, prepared)
                pred = (predict(adapter.name, d.name, n) if covers(adapter.name, d.name, case, cond)
                        else None)
                by = r.reason.split(":")[0] if r.rejected else ""
                compared = ("" if pred is None else "no_threshold" if r.status != "threshold"
                            else "model" if by == modelled_test(adapter.name, d.name)
                            else "other_test")
                ratio = None
                if r.status == "threshold" and compared == "model":
                    # Against a lower bound p, rejected > p always holds; accepted can be below p.
                    bound = (adapter.name, d.name) in LOWER_BOUNDS
                    ratio = (r.rejected if bound else math.sqrt(r.accepted * r.rejected)) / pred
                row = dict(adapter=adapter.name, defect=d.name, **spec, status=r.status,
                           accepted=r.accepted, rejected=r.rejected, predicted=pred, ratio=ratio,
                           compared_with=compared, expected_test=" | ".join(d.expects),
                           rejected_by=by, reason=r.reason, evals=r.evals, same_input_as=same)
                log(f"{d.name} {case} n={n} cond={cond} seed={seed}: {r.status} "
                    f"{r.accepted} {r.rejected} {row['rejected_by']}")
                rows.append(row)
    return rows


def write_map(rows, out_dir: Path, header: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "map.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["defect"], r["n"])].append(r)
    adapter = rows[0]["adapter"] if rows else ""
    lines = [header, *_repeat_lines(rows), "",
             "predicted is given only for the inputs each defect's model covers (predict.py):",
             *[f"- {d}: {coverage(adapter, d)}" for d in dict.fromkeys(r["defect"] for r in rows)],
             "", "A covered row has a ratio only if the checker test its model describes is the one "
             "that rejected (map.csv compared_with = model). A covered row that another test "
             "rejected first has no ratio (compared_with = other_test); it is counted below as "
             "\"another test rejected first\", with that test. A covered row with no threshold "
             "(non-monotone, always-pass, always-fail, no-effect, reference-rejected) has "
             "compared_with = no_threshold; a row the model does not cover has it empty.", "",
             "measured = sqrt(accepted * rejected), the geometric middle of the final bracket, "
             "over the covered rows the modelled test rejected (compared_with = model: what predicted "
             "describes) and "
             "over every row with a threshold (all inputs); ratio = measured / predicted, except "
             "against a lower bound, where ratio = rejected / predicted, at least 1 by "
             "construction. Counts are over the distinct inputs of the grid cases x cond x seed.",
             "", "| defect | n | predicted | measured, covered median [min, max] | measured, all "
             "inputs median [min, max] | ratio median [min, max] | statuses | rejected by |",
             "|---|---|---|---|---|---|---|---|"]
    for (defect, n), rs in groups.items():
        found = [r for r in rs if r["status"] == "threshold"]
        meas = [math.sqrt(r["accepted"] * r["rejected"]) for r in found]
        meas_cov = [m for m, r in zip(meas, found) if r["compared_with"] == "model"]
        ratios = [r["ratio"] for r in found if r["ratio"] is not None]
        statuses = ", ".join(f"{k} {v}" for k, v in Counter(r["status"] for r in rs).items())
        by = ", ".join(f"{k} {v}" for k, v in Counter(r["rejected_by"] for r in found).items())
        pred = predict(adapter, defect, n)
        bound = " (lower bound)" if (adapter, defect) in LOWER_BOUNDS else ""
        pred = ("no closed form" if pred is None else f"{pred:.3g}{bound}"
                if any(r["predicted"] is not None for r in rs) else "not covered")
        cov = [r for r in rs if r["predicted"] is not None]
        covered = (f" ({len(cov)} covered row{'' if len(cov) == 1 else 's'}, "
                   f"{sum(r['status'] == 'threshold' for r in cov)} with a threshold"
                   + _other_first([r for r in cov if r["compared_with"] == "other_test"])
                   + ")" if cov else "")
        lines.append(f"| {defect} | {n} | {pred} | {_spread(meas_cov)} | {_spread(meas)} | "
                     f"{_spread(ratios)}{covered} | {statuses} | {by} |")
    (out_dir / "map.md").write_text("\n".join(lines) + "\n")


def _repeat_lines(rows) -> list[str]:
    """Header lines: per case, its grid points measured under another case's row's label."""
    same = {(r["n"], r["batch"], r["case"], r["cond"], r["seed"]): r["same_input_as"] for r in rows}
    own = Counter(key[2] for key in same)
    other = Counter(p.split("/")[0] for s in same.values() for p in s.split(";") if p)
    cases = dict.fromkeys([*own, *other])
    lines = [f"- {len(same) + other.total()} grid points, {len(same)} distinct inputs: a grid "
             "point whose generated input is bit-identical to another's (sha256 of the "
             "tensors) is measured once, under the label of the one that the most of the defects "
             "run have a model covering (the first of a tie, in the order cases x cond x seed as "
             "given); map.csv same_input_as names the others",
             "- grid points measured under another label, per case: "
             + ", ".join(f"{c} {other[c]} of {own[c] + other[c]}" for c in cases)]
    lonely = [c for c in cases if not own[c]]
    return lines + (["- no row of its own: " + ", ".join(lonely)] if lonely else [])


def _other_first(rs) -> str:
    if not rs:
        return ""
    tests = ", ".join(f"{k} {v}" for k, v in Counter(r["rejected_by"] for r in rs).items())
    return f"; another test rejected first on {len(rs)}: {tests}"


def _spread(xs) -> str:
    if not xs:
        return "-"
    return f"{statistics.median(xs):.3g} [{min(xs):.3g}, {max(xs):.3g}]"
