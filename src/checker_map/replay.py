"""Re-run the audit's recorded qr_v2 evaluations of a control and compare row by row.

The organizers' generator draws from the CUDA stream when a GPU is present; the audit's
inputs exist only there, and a GPU other than the audit's can draw different matrices. So
replay.md says, per n, whether the inputs matched the record: a row matches when our
factor_scaled equals the recorded one to MATCH_RTOL relative.
"""
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

import torch

from checker_map.adapters import qr_v2
from checker_map.adapters.base import provenance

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
    ours, rec = max(fs), float(row["factor_scaled"])
    return dict(status="replayed", pass_v2_ours=all(oks), factor_scaled_ours=ours,
                rel_diff=abs(ours - rec) / rec if rec else math.inf)


def environment() -> list[str]:
    cuda = torch.cuda.is_available()
    return [f"torch {torch.__version__}", f"torch.cuda.is_available() = {cuda}",
            f"device: {torch.cuda.get_device_name(0) if cuda else 'cpu'}",
            "input stream: " + ("CUDA; replay.md measures whether the draws are the audit's" if cuda
                                else "CPU: different input stream from the audit's; "
                                     "expect different draws, not the recorded inputs")]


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
                   factor_scaled_recorded=float(row["factor_scaled"]))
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
    lines = [f"# replay of `{target}` from the audit's qr/sweep.csv"
             + (f", n in {sorted(sizes)}" if sizes else ""), "",
             *[f"- {e}" for e in environment() + sampled],
             f"- sweep.csv sha256: {hashlib.sha256(sweep.read_bytes()).hexdigest()}",
             f"- rows: {len(out)}, replayed: {sum(map(len, by_n.values()))}, "
             f"skipped: {len(out) - sum(map(len, by_n.values()))}",
             f"- inputs, per n: a row matches the record when its factor_scaled equals the "
             f"recorded one to {MATCH_RTOL:g} relative; \"same inputs\" if all rows match",
             *[f"- n = {n}: {'same inputs' if k == len(rs) else 'different draws'} "
               f"({k} of {len(rs)} rows match the record)"
               for n, rs in sorted(by_n.items())
               for k in [sum(r["rel_diff"] <= MATCH_RTOL for r in rs)]], "",
             "| n | rows | pass recorded | pass ours | verdicts agree | "
             "factor_scaled rel. diff median | max |", "|---|---|---|---|---|---|---|"]
    for n, rs in sorted(by_n.items()):
        diffs = sorted(r["rel_diff"] for r in rs)
        lines.append(f"| {n} | {len(rs)} | {sum(r['pass_v2_recorded'] for r in rs)} | "
                     f"{sum(r['pass_v2_ours'] for r in rs)} | "
                     f"{sum(r['verdict_agrees'] for r in rs)} | "
                     f"{diffs[len(diffs) // 2]:.3g} | {diffs[-1]:.3g} |")
    (out_dir / "replay.md").write_text("\n".join(lines) + "\n")
