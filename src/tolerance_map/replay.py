"""Re-run the audit's recorded qr_v2 evaluations of a control and compare row by row.

The organizers' generator draws from the CUDA stream when a GPU is present; the audit's
inputs exist only there, and a GPU other than the audit's can draw different matrices.
replay.md counts, per n, the rows whose factor_scaled equals the recorded one to MATCH_RTOL
relative, the diagonal case apart (its residual does not depend on the draws). A match is
consistent with the same input; it does not prove it. A mismatch can be a different input or
the same input through a different build of the vendor routine, except in the upper case if
the routine, like LAPACK's, leaves a triangular input unreflected (tau = 0): then Q = diag(+-1)
and the residual depends on the input alone. This code does not check that assumption.
A row's factor_scaled is non-finite if any chunk's is. A non-finite factor_scaled of ours, or
a non-finite or blank one in the record, never matches; each side is counted apart, and such a
row is left out of the median and maximum rel_diff and of the upper rows that indicate a
different input.
"""
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from tolerance_map.adapters import qr_v2
from tolerance_map.adapters.base import provenance

CONTROLS = {"geqrf_bf16in": lambda a: torch.geqrf(a.bfloat16().float())}
CHUNK = 64  # matrices per checker call; bounds float64 memory at batch 640, n = 512
MATCH_RTOL = 1e-9
FIELDS = ["case", "n", "batch", "cond", "seed", "status", "pass_v2_recorded", "pass_v2_ours",
          "verdict_agrees", "factor_scaled_recorded", "factor_scaled_ours", "rel_diff"]


def factor_scaled(a: torch.Tensor, h: torch.Tensor, tau: torch.Tensor) -> float:
    """max_i ||triu(H_i) - Q_i^T A_i||_1 / (n eps32 ||A_i||_1), as the audit defines it."""
    q = torch.linalg.householder_product(h, tau).double()
    a64 = a.double()
    res = torch.linalg.matrix_norm(h.double().triu() - q.mT @ a64, ord=1)
    scale = torch.linalg.matrix_norm(a64, ord=1).clamp_min(1e-30)
    return (res / (torch.finfo(torch.float32).eps * a.shape[-1] * scale)).max().item()


def replay_row(row: dict, control, chunk: int = CHUNK) -> dict:
    spec = dict(batch=int(row["batch"]), n=int(row["n"]), cond=int(row["cond"]),
                seed=int(row["seed"]), case=row["case"])
    a = qr_v2.generate(spec)
    h, tau = control(a)
    oks, fs = [], []
    for i in range(0, spec["batch"], chunk):  # both hard gates are per matrix or a max
        sl = slice(i, i + chunk)
        oks.append(qr_v2.check(a[sl], (h[sl], tau[sl]))[0])
        fs.append(factor_scaled(a[sl], h[sl], tau[sl]))
    bad = [f for f in fs if not math.isfinite(f)]  # max() keeps or drops a NaN by its position
    ours, rec = bad[0] if bad else max(fs), recorded(row)
    return dict(status="replayed", pass_v2_ours=all(oks), factor_scaled_ours=ours,
                rel_diff=math.nan if not _finite(ours, rec) else 0.0 if ours == rec
                else abs(ours - rec) / rec if rec else math.inf)


def recorded(row) -> float:
    """The record's factor_scaled; a blank cell is NaN."""
    return float(row["factor_scaled"]) if row["factor_scaled"].strip() else math.nan


def _finite(*xs) -> bool:
    return all(map(math.isfinite, xs))


def _both_finite(r) -> bool:
    return _finite(r["factor_scaled_ours"], r["factor_scaled_recorded"])


def _matches(r) -> bool:
    return _both_finite(r) and r["rel_diff"] <= MATCH_RTOL


def _matched(rs) -> str:
    return f"{sum(map(_matches, rs))} of {len(rs)}"


def environment() -> list[str]:
    cuda = torch.cuda.is_available()
    return [f"torch {torch.__version__}", f"torch.cuda.is_available() = {cuda}",
            f"device: {torch.cuda.get_device_name(0) if cuda else 'cpu'}",
            "input stream: " + ("CUDA" if cuda else "CPU: different input stream from the "
                                "audit's; expect different draws, not the recorded inputs")]


def replay(sweep: Path, target: str, out_dir: Path, sizes=None, log=print) -> None:
    sampled = provenance(qr_v2.REL_PATH)  # before the work, not after a long run
    control = CONTROLS[target]
    with open(sweep, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["target"] == target and (not sizes or int(r["n"]) in sizes)]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for row in rows:
        rec = dict(pass_v2_recorded=row["pass_v2"] == "True",
                   factor_scaled_recorded=recorded(row))
        if row["case"] in qr_v2.CASES:
            rec |= replay_row(row, control)
            rec["verdict_agrees"] = rec["pass_v2_ours"] == rec["pass_v2_recorded"]
        else:
            rec["status"] = f"skipped: {row['case']} is not the organizers' generator"
        out.append({k: row[k] for k in FIELDS[:5]} | rec)
        log(f"{row['case']} n={row['n']} cond={row['cond']} seed={row['seed']}: {rec['status']}"
            f" ours={rec.get('pass_v2_ours')} recorded={rec['pass_v2_recorded']}")
    with open(out_dir / "replay.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    by_n = defaultdict(list)
    for r in out:
        if r["status"] == "replayed":
            by_n[int(r["n"])].append(r)
    upper = sum(r["case"] == "upper" and _both_finite(r) and not _matches(r)
                for rs in by_n.values() for r in rs)
    lines = [f"# replay of `{target}` from the audit's qr/sweep.csv"
             + (f", n in {sorted(sizes)}" if sizes else ""), "",
             *[f"- {e}" for e in environment() + sampled],
             f"- sweep.csv sha256: {hashlib.sha256(sweep.read_bytes()).hexdigest()}",
             f"- rows: {len(out)}, replayed: {sum(map(len, by_n.values()))}, "
             f"skipped: {len(out) - sum(map(len, by_n.values()))}",
             f"- a row matches the record when its factor_scaled equals the recorded one to "
             f"MATCH_RTOL = {MATCH_RTOL:g} relative; a non-finite factor_scaled of ours (any "
             "chunk's), or a non-finite or blank one in the record, never matches, and is "
             "counted in its own column and left out of the median and max",
             "- A row that matches is consistent with the same input; it does not prove it. A "
             "row that differs can be a different input, or the same input through a different "
             "build of the vendor routine.",
             *[f"- n = {n}: {_matched(rs)} rows match the record's factor_scaled "
               f"(diagonal case: {_matched([r for r in rs if r['case'] == 'diagonal'])}; "
               f"other cases: {_matched([r for r in rs if r['case'] != 'diagonal'])})"
               for n, rs in sorted(by_n.items())],
             "- An `upper`-case row that differs indicates a different input, assuming the GPU "
             "routine leaves a triangular input unreflected (tau exactly zero), as LAPACK's "
             "does; Q is then diag(+-1) and the residual depends on the input alone. This code "
             f"does not check that assumption. {upper} such row{'' if upper == 1 else 's'} "
             "(a row with a non-finite value on either side is not counted here).", "",
             "| n | rows | pass recorded | pass ours | verdicts agree | factor_scaled ours "
             "non-finite | factor_scaled recorded non-finite or blank | factor_scaled rel. diff "
             "median | max |", "|---|---|---|---|---|---|---|---|---|"]
    for n, rs in sorted(by_n.items()):
        diffs = [r["rel_diff"] for r in rs if _both_finite(r)]
        lines.append(f"| {n} | {len(rs)} | {sum(r['pass_v2_recorded'] for r in rs)} | "
                     f"{sum(r['pass_v2_ours'] for r in rs)} | "
                     f"{sum(r['verdict_agrees'] for r in rs)} | "
                     f"{sum(not _finite(r['factor_scaled_ours']) for r in rs)} | "
                     f"{sum(not _finite(r['factor_scaled_recorded']) for r in rs)} | "
                     + (f"{statistics.median(diffs):.3g} | {max(diffs):.3g} |" if diffs
                        else "- | - |"))
    (out_dir / "replay.md").write_text("\n".join(lines) + "\n")
