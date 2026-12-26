"""Recompute the numbers README.md states from the files in results/ and check the README says them.

Covered: both tables as whole rows (and the same ratio table and the predicted thresholds in MATH.md), the fractions and bit counts in the text, the status counts and
which problem each status belongs to, the replay table and its row counts, that every result's .md names
the code commit, and that no code changed after it (committed, in the working tree, or untracked:
verification/checks.py). Not covered: prose that is not a number, the
citations, and whether a map.csv was produced by the run its map.md describes.

Run from the repo root of a fresh clone: `python verification/docs_check.py`. No torch needed.
Exits non-zero and lists each mismatch.
"""
import csv
import hashlib
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
MATH = (ROOT / "MATH.md").read_text()
CODE_COMMIT = "8eea29c87a1159cda6f79de4c53db4d9aaea5643"
bad: list[str] = []
_reported: set[str] = set()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import code_changes, covered_prediction  # noqa: E402
from inputs import distinct  # noqa: E402


def raw_rows(rel):
    with open(ROOT / "results" / rel, newline="") as f:
        return list(csv.DictReader(f))


def rows(rel):
    """Map rows with each distinct input counted once (verification/inputs.py); the replay as it is."""
    rs = raw_rows(rel)
    if "defect" not in rs[0]:
        return rs
    kept, disagree = distinct(rs)
    if disagree and rel not in _reported:
        _reported.add(rel)
        bad.append(f"{rel}: {len(disagree)} groups of rows for one input do not agree, e.g. {disagree[0]}")
    return kept


def need(text, why):
    if text not in README:
        bad.append(f"README lacks {text!r}: {why}")


def mid(r):
    return math.sqrt(float(r["accepted"]) * float(r["rejected"]))


def median_mid(rel, defect, n):
    return statistics.median(mid(r) for r in rows(rel)
                             if r["defect"] == defect and r["n"] == str(n) and r["status"] == "threshold")


def median_accepted_bits(rel, defect, n):
    t = statistics.median(float(r["accepted"]) for r in rows(rel)
                          if r["defect"] == defect and r["n"] == str(n) and r["status"] == "threshold")
    return round(-math.log2(t))


def median_ratio(rel, defect, n):
    return statistics.median(float(r["ratio"]) for r in rows(rel)
                             if r["defect"] == defect and r["n"] == str(n) and r["ratio"])


def median_accepted(rel, defect, n):
    return statistics.median(float(r["accepted"]) for r in rows(rel)
                             if r["defect"] == defect and r["n"] == str(n) and r["status"] == "threshold")


def ratio_cell(rel, defect, n):
    """median [min, max] (rows) over the rows with a ratio; where every covered row was rejected by
    another test first, the cell says so with their count."""
    rs = [r for r in rows(rel) if r["defect"] == defect and r["n"] == str(n)]
    v = [float(r["ratio"]) for r in rs if r["ratio"]]
    if not v:
        return f"another test rejects first ({sum(r['compared_with'] == 'other_test' for r in rs)})", None
    return f"{statistics.median(v):.3g} [{min(v):.3g}, {max(v):.3g}] ({len(v)})", statistics.median(v)


# Table 1: the largest defect accepted, as whole table rows (so a number in the wrong cell fails).
need(f"| Cholesky | relative noise on the factor L | {median_accepted('cholesky/map.csv', 'l_noise', 32):.2e} | "
     f"{median_accepted('cholesky/map.csv', 'l_noise', 1024):.2e} |", "Cholesky l_noise row")
need(f"| eigh | a fraction of one eigenvector mixed into its neighbour | "
     f"{median_accepted('eigh/map.csv', 'vector_tilt', 32):.2e} | "
     f"{median_accepted('eigh_1024/map.csv', 'vector_tilt', 1024):.2e} |", "eigh vector_tilt row")
need(f"| {median_accepted_bits('qr_v2/map.csv', 'precision', 32)} bits | "
     f"{median_accepted_bits('qr_v2/map.csv', 'precision', 1024)} bits |\n| QR | a correct routine run on an "
     f"input rounded to k bits | {median_accepted_bits('qr_v2/map.csv', 'input_precision', 32)} bits | "
     f"{median_accepted_bits('qr_v2/map.csv', 'input_precision', 1024)} bits |", "the two QR rounding rows")
need(f"read {median_accepted_bits('qr_v2_2048/map.csv', 'precision', 2048)} bits\nand "
     f"{median_accepted_bits('qr_v2_2048/map.csv', 'input_precision', 2048)} bits", "QR at n = 2048")
need(f"about one part in {round(1 / median_accepted('cholesky/map.csv', 'l_noise', 32), -2):,.0f}",
     "Cholesky n=32 as a fraction")
need(f"{round(median_accepted('cholesky/map.csv', 'l_noise', 1024) / median_accepted('cholesky/map.csv', 'l_noise', 32)):.0f} times the room, "
     f"where the tolerance itself grows {1024 // 32} times", "Cholesky growth n=32 to n=1024")
need(f"about one part in {round(1 / median_accepted('cholesky/map.csv', 'l_noise', 1024), -1):.0f}",
     "Cholesky n=1024 as a fraction")

# Table 2: every modelled (problem, defect) pair, as whole rows: median [min, max] (rows).
medians = []
for prob, small, big in (("QR", "qr_v2/map.csv", "qr_v2/map.csv"),
                         ("Cholesky", "cholesky/map.csv", "cholesky/map.csv"),
                         ("eigh", "eigh/map.csv", "eigh_1024/map.csv")):
    for defect in dict.fromkeys(r["defect"] for r in rows(small)):
        (c32, m32), (c1024, m1024) = ratio_cell(small, defect, 32), ratio_cell(big, defect, 1024)
        medians += [m32, m1024]
        need(f"| {prob} | {defect} | {c32} | {c1024} |", f"ratio row {prob} {defect}")
        if f"| {prob} | `{defect}` | {c32} | {c1024} |" not in MATH:
            bad.append(f"MATH.md lacks the ratio row {prob} {defect}: {c32} | {c1024}")
        pred = [covered_prediction(rows(rel), defect, n) for rel, n in ((small, "32"), (big, "1024"))]
        if not any(f"| {prob} | `{defect}` |" in line and line.rstrip().endswith(
                f"| {pred[0]:.2e} | {pred[1]:.2e} |") for line in MATH.splitlines()):
            bad.append(f"MATH.md lacks the predicted thresholds {prob} {defect}: {pred[0]:.2e} | {pred[1]:.2e}")
# The headline: covered rows over every size, split by map.csv's compared_with.
MAPS = ("qr_v2/map.csv", "qr_v2_2048/map.csv", "cholesky/map.csv", "eigh/map.csv", "eigh_1024/map.csv")
model_rows, bound_rows, model_medians, other_rows = [], [], [], []
for rel in MAPS:
    for r in rows(rel):
        if (r["compared_with"] == "model") != bool(r["ratio"]):
            bad.append(f"{rel}: a ratio without compared_with = model, or the reverse: {r['defect']} {r['case']} {r['n']}")
        if r["compared_with"] == "other_test" and r["rejected_by"] == r["expected_test"].split(" | ")[0]:
            bad.append(f"{rel}: other_test row rejected by the modelled test: {r['defect']} {r['case']} {r['n']}")
other_rows = [r for rel in MAPS for r in rows(rel) if r["compared_with"] == "other_test"]
for rels in (("qr_v2/map.csv", "qr_v2_2048/map.csv"), ("cholesky/map.csv",), ("eigh/map.csv", "eigh_1024/map.csv")):
    rs = [r for rel in rels for r in rows(rel) if r["ratio"]]
    for key in sorted({(r["defect"], r["n"]) for r in rs}):
        group = [float(r["ratio"]) for r in rs if (r["defect"], r["n"]) == key]
        if key[0] == "order_swap":  # the prediction is a lower bound, not an estimate
            bound_rows += group
            continue
        model_rows += group
        model_medians.append(statistics.median(group))
others = Counter((r["adapter"], r["defect"]) for r in other_rows)
if others != Counter({("cholesky", "input_precision"): 15, ("eigh", "value_noise"): 6, ("qr_v2", "reflector_noise"): 1}):
    bad.append(f"rows another test rejected first are not the ones the documents name: {dict(others)}")
headline = (f"On the {len(model_rows)} covered rows where the test the model describes is the one that rejects, the "
            f"ratio runs from {min(model_rows):.3g} to {max(model_rows):.3g}, and the medians by defect and size from "
            f"{min(model_medians):.3g} to {max(model_medians):.3g}. On {len(other_rows)} covered rows a different test "
            f"rejects first, and those carry no ratio. On the {len(bound_rows)} `order_swap` rows the prediction is a "
            f"lower bound (ratios {min(bound_rows):.3g} to {max(bound_rows):,.0f})")
for name, text in (("README.md", README), ("MATH.md", MATH)):
    if headline not in " ".join(text.split()):
        bad.append(f"{name} lacks the headline: {headline}")
total = sum(len(rows(rel)) for rel in MAPS)
if total != sum(len(raw_rows(rel)) for rel in MAPS):
    bad.append("a map.csv repeats an input (verification/inputs.py), which the map should no longer do")
grid, inputs = 0, 0
for rel in MAPS:
    m = re.search(r"- (\d+) grid points, (\d+) distinct inputs", (ROOT / "results" / rel).with_suffix(".md").read_text())
    grid, inputs = grid + int(m[1]), inputs + int(m[2])
need(f"{grid:,} grid points give {inputs:,} distinct inputs and {total:,} rows", "grid points, inputs and rows")

# Statuses.
status = Counter()
for rel in ("qr_v2/map.csv", "cholesky/map.csv", "eigh/map.csv", "eigh_1024/map.csv"):
    for r in rows(rel):
        status[(rel.split("/")[0].replace("_1024", ""), r["status"])] += 1
no_effect = status[("qr_v2", "no-effect")] + status[("cholesky", "no-effect")]
need(f"`no-effect`, {no_effect} rows", "no-effect total")
big_qr = Counter(r["status"] for r in rows("qr_v2_2048/map.csv"))
need(f"adds {big_qr['no-effect']} more of the first kind", "no-effect rows in the n = 2048 QR map")
if set(big_qr) - {"threshold", "no-effect"}:
    bad.append(f"n = 2048 QR map has statuses the README does not mention: {dict(big_qr)}")
for (adapter, st_), n_ in status.items():
    if (st_ == "always-pass" and adapter != "eigh") or (st_ == "non-monotone" and adapter != "cholesky") \
            or (st_ == "no-effect" and adapter == "eigh"):
        bad.append(f"status {st_} appears for {adapter} ({n_} rows); the README says otherwise")
need(f"QR, {status[('qr_v2', 'no-effect')]} rows", "QR no-effect")
need(f"Cholesky, {status[('cholesky', 'no-effect')]} rows", "Cholesky no-effect")
need(f"`always-pass`, {status[('eigh', 'always-pass')]} rows", "always-pass total")
need(f"`non-monotone`, {status[('cholesky', 'non-monotone')]} row", "non-monotone")
other = {k: v for k, v in status.items() if k[1] not in ("threshold", "no-effect", "always-pass", "non-monotone")}
if other:
    bad.append(f"statuses the README does not mention: {other}")

# Replay table.
rep = [r for r in rows("replay_t4/replay.csv") if r["status"] == "replayed"]
for n in sorted({int(r["n"]) for r in rep}):
    rs = [r for r in rep if int(r["n"]) == n]
    need(f"| {n} | {len(rs)} | {sum(r['pass_v2_recorded'] == 'True' for r in rs)} | "
         f"{sum(r['pass_v2_ours'] == 'True' for r in rs)} |", f"replay row n={n}")
match = [r for r in rep if float(r["rel_diff"]) <= 1e-9]
if {r["n"] for r in match if r["case"] != "diagonal"} != {"32"}:
    bad.append("non-diagonal rows match the record at some n other than 32")
need(f"all {sum(r['n'] == '32' for r in match)} rows reproduce", "n=32 exact rows")
differ = [r for r in rep if float(r["rel_diff"]) > 1e-9]
need(f"the other {len(differ)} rows differ", "rows that differ")
need(f"{sum(r['case'] == 'upper' for r in differ)} of them are upper-triangular", "upper rows that differ")
need(f"the {sum(r['case'] == 'upper' and r['n'] == '32' for r in match)} upper-triangular rows at\nn = 32 match",
     "upper rows that match at n = 32")
skipped = sum(r["status"] != "replayed" for r in rows("replay_t4/replay.csv"))
need({4: "The four rows skipped"}.get(skipped, f"The {skipped} rows skipped"), "skipped rows")
flips = sum(r["verdict_agrees"] != "True" for r in rep)
need({9: "Nine"}.get(flips, str(flips)) + " verdicts at", "verdict flips")
if {r["n"] for r in rep if r["verdict_agrees"] != "True"} != {"2048"}:
    bad.append("verdict flips are not all at n = 2048")
need(f"{len(rows('replay_t4/replay.csv')):,} evaluations", "replay row count")

# Every result names the code commit, clean, and the source hash of that commit's files; no code changed after it.
paths = sorted([p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "tolerance_map").rglob("*.py")]
               + ["pins.toml", "pyproject.toml", "uv.lock"])
source = hashlib.sha256("".join(f"{hashlib.sha256((ROOT / p).read_bytes()).hexdigest()}  {p}\n"
                                for p in paths).encode()).hexdigest()
for md in sorted((ROOT / "results").glob("*/*.md")):
    head = md.read_text()
    if f"code commit: {CODE_COMMIT}" not in head or f"{CODE_COMMIT} dirty" in head:
        bad.append(f"{md.relative_to(ROOT)} does not name the clean code commit")
    if f"source hash: {source}" not in head:
        bad.append(f"{md.relative_to(ROOT)} does not carry the source hash of this tree's code, {source}")
for rel in MAPS:
    if {r["source_hash"] for r in raw_rows(rel)} != {source}:
        bad.append(f"{rel}: source_hash column is not this tree's")
changed = code_changes(ROOT, CODE_COMMIT)
if changed:
    bad.append(f"code differs from {CODE_COMMIT[:7]}: {changed}")

print("\n".join(bad) if bad else "docs check: the README's and MATH.md's tables, headline and counts match "
      "results/, every result names the code commit and carries its source hash, no code changed after it")
sys.exit(1 if bad else 0)
