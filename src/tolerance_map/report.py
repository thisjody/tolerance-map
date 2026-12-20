"""Run the map and write results/<adapter>/map.csv and map.md."""
import csv
import math
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from tolerance_map.defects import PRECISION_DIAL
from tolerance_map.predict import LOWER_BOUNDS, coverage, covers, predict
from tolerance_map.search import measure, prepare

FIELDS = ["adapter", "defect", "case", "n", "cond", "seed", "batch", "status", "accepted",
          "rejected", "predicted", "ratio", "expected_test", "rejected_by", "reason", "evals"]


def map_rows(adapter, defects, cases, sizes, batches, conds, seeds, log=print):
    for (n, batch), case, cond, seed in product(zip(sizes, batches), cases, conds, seeds):
        spec = dict(batch=batch, n=n, cond=cond, seed=seed, case=case)
        prepared = prepare(adapter, spec)
        for d in defects:
            r = measure(adapter, d, spec, PRECISION_DIAL, prepared)
            pred = predict(adapter.name, d.name, n) if covers(adapter.name, d.name, case, cond) else None
            ratio = math.sqrt(r.accepted * r.rejected) / pred if r.status == "threshold" and pred else None
            row = dict(adapter=adapter.name, defect=d.name, **spec, status=r.status,
                       accepted=r.accepted, rejected=r.rejected, predicted=pred, ratio=ratio,
                       expected_test=" | ".join(d.expects),
                       rejected_by=r.reason.split(":")[0] if r.rejected else "",
                       reason=r.reason, evals=r.evals)
            log(f"{d.name} {case} n={n} cond={cond} seed={seed}: {r.status} "
                f"{r.accepted} {r.rejected} {row['rejected_by']}")
            yield row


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
    lines = [header, "",
             "predicted and ratio are given only for the inputs each defect's model covers "
             "(predict.py), and the ratio summary is over those rows:",
             *[f"- {d}: {coverage(adapter, d)}" for d in dict.fromkeys(r["defect"] for r in rows)],
             "", "measured = sqrt(accepted * rejected), the geometric middle of the final bracket; "
             "ratio = measured / predicted. Counts are over cases x cond x seed.", "",
             "| defect | n | predicted | measured median [min, max] | ratio median [min, max] "
             "| statuses | rejected by |", "|---|---|---|---|---|---|---|"]
    for (defect, n), rs in groups.items():
        found = [r for r in rs if r["status"] == "threshold"]
        meas = [math.sqrt(r["accepted"] * r["rejected"]) for r in found]
        ratios = [r["ratio"] for r in found if r["ratio"] is not None]
        statuses = ", ".join(f"{k} {v}" for k, v in Counter(r["status"] for r in rs).items())
        by = ", ".join(f"{k} {v}" for k, v in Counter(r["rejected_by"] for r in found).items())
        pred = predict(adapter, defect, n)
        bound = " (lower bound)" if (adapter, defect) in LOWER_BOUNDS else ""
        pred = ("no closed form" if pred is None else f"{pred:.3g}{bound}"
                if any(r["predicted"] is not None for r in rs) else "not covered")
        cov = [r for r in rs if r["predicted"] is not None]
        covered = (f" ({len(cov)} covered row{'' if len(cov) == 1 else 's'}, "
                   f"{sum(r['status'] == 'threshold' for r in cov)} with a threshold)" if cov else "")
        lines.append(f"| {defect} | {n} | {pred} | {_spread(meas)} | "
                     f"{_spread(ratios)}{covered} | {statuses} | {by} |")
    (out_dir / "map.md").write_text("\n".join(lines) + "\n")


def _spread(xs) -> str:
    if not xs:
        return "-"
    return f"{statistics.median(xs):.3g} [{min(xs):.3g}, {max(xs):.3g}]"
