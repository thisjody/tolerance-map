"""Recompute every number README.md states from the files in results/ and check the README says it.

Run from the repo root of a fresh clone: `python verification/docs_check.py`. No torch needed.
Exits non-zero and lists each mismatch.
"""
import csv
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
CODE_COMMIT = "5cdb0396139947a3a819a7cf63bceaa50cce5e7e"
bad: list[str] = []


def rows(rel):
    with open(ROOT / "results" / rel, newline="") as f:
        return list(csv.DictReader(f))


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


# Table 1: accepted up to.
need(f"{median_mid('cholesky/map.csv', 'l_noise', 32):.2e}", "Cholesky l_noise n=32")
need(f"{median_mid('cholesky/map.csv', 'l_noise', 1024):.2e}", "Cholesky l_noise n=1024")
need(f"{median_mid('eigh/map.csv', 'vector_tilt', 32):.2e}", "eigh vector_tilt n=32")
need(f"{median_mid('eigh_1024/map.csv', 'vector_tilt', 1024):.2e}", "eigh vector_tilt n=1024")
for defect, n, bits in (("precision", 32, 16), ("precision", 1024, 13),
                        ("input_precision", 32, 13), ("input_precision", 1024, 8)):
    got = median_accepted_bits("qr_v2/map.csv", defect, n)
    if got != bits:
        bad.append(f"QR {defect} n={n}: README says {bits} bits kept, results give {got}")
    need(f"{bits} bits kept", f"QR {defect} n={n}")
for defect, n in (("precision", 32), ("precision", 1024), ("input_precision", 1024)):
    need(f"{median_mid('qr_v2/map.csv', defect, n):.2e}", f"QR {defect} middle at n={n}")

# Table 2: measured / predicted on covered rows.
for rel, defect, n in (("qr_v2/map.csv", "r_noise", 32), ("qr_v2/map.csv", "r_noise", 1024),
                       ("qr_v2/map.csv", "tau_scale", 32), ("qr_v2/map.csv", "tau_scale", 1024),
                       ("qr_v2/map.csv", "input_precision", 32), ("qr_v2/map.csv", "input_precision", 1024),
                       ("cholesky/map.csv", "l_noise", 32), ("cholesky/map.csv", "l_noise", 1024),
                       ("cholesky/map.csv", "upper_leak", 32), ("cholesky/map.csv", "upper_leak", 1024),
                       ("eigh/map.csv", "vector_tilt", 32), ("eigh_1024/map.csv", "vector_tilt", 1024)):
    need(f"| {median_ratio(rel, defect, n):.3g} |", f"ratio {rel} {defect} n={n}")

# Statuses.
status = Counter()
for rel in ("qr_v2/map.csv", "cholesky/map.csv", "eigh/map.csv", "eigh_1024/map.csv"):
    for r in rows(rel):
        status[(rel.split("/")[0].replace("_1024", ""), r["status"])] += 1
no_effect = status[("qr_v2", "no-effect")] + status[("cholesky", "no-effect")]
need(f"`no-effect`, {no_effect} rows", "no-effect total")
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
flips = sum(r["verdict_agrees"] != "True" for r in rep)
need({9: "Nine"}.get(flips, str(flips)) + " verdicts at", "verdict flips")
if {r["n"] for r in rep if r["verdict_agrees"] != "True"} != {"2048"}:
    bad.append("verdict flips are not all at n = 2048")
need(f"{len(rows('replay_t4/replay.csv')):,} evaluations", "replay row count")

# Every result names the code commit, clean; no code changed after it.
for md in sorted((ROOT / "results").glob("*/*.md")):
    head = md.read_text()
    if f"code commit: {CODE_COMMIT}" not in head or f"{CODE_COMMIT} dirty" in head:
        bad.append(f"{md.relative_to(ROOT)} does not name the clean code commit")
diff = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", CODE_COMMIT, "HEAD", "--",
                       "src", "tests", "pins.toml", "pyproject.toml", "uv.lock"],
                      capture_output=True, text=True)
if diff.returncode or diff.stdout.strip():
    bad.append(f"code differs from {CODE_COMMIT[:7]}: {diff.stdout.strip() or diff.stderr.strip()}")

print("\n".join(bad) if bad else "docs check: every README number matches results/, "
      "every result names the code commit, no code changed after it")
sys.exit(1 if bad else 0)
