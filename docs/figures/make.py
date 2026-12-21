"""Draw the figures in README.md and MATH.md from the files in results/ and verification/.

Run from the repo root: `uv run --no-project --with matplotlib python docs/figures/make.py`.
Reads only CSV and log files; needs no torch. Every point is a number already in results/, except in
nonmonotone.png, which is drawn from verification/a3_cholesky_nonmonotone.log.
"""
import csv
import math
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification"))
from inputs import distinct  # noqa: E402
OUT = Path(__file__).resolve().parent
EPS = 2.0**-23
MAPS = {"QR": ("qr_v2", "qr_v2_2048"), "Cholesky": ("cholesky",), "eigh": ("eigh", "eigh_1024")}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})


def rows(*names):
    """Map rows, each distinct input once (verification/inputs.py)."""
    out = []
    for name in names:
        with open(ROOT / "results" / name / "map.csv", newline="") as f:
            out += distinct(list(csv.DictReader(f)))[0]
    return out


def mid(r):
    return math.sqrt(float(r["accepted"]) * float(r["rejected"]))


def thresholds():
    """Measured (covered rows: median, min to max) and predicted threshold against n."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (prob, names) in zip(axes, MAPS.items()):
        rs = [r for r in rows(*names) if r["ratio"]]
        for i, defect in enumerate(dict.fromkeys(r["defect"] for r in rs)):
            ns = sorted({int(r["n"]) for r in rs if r["defect"] == defect})
            by_n = [[mid(r) for r in rs if r["defect"] == defect and int(r["n"]) == n] for n in ns]
            pred = [float(next(r["predicted"] for r in rs if r["defect"] == defect and int(r["n"]) == n))
                    for n in ns]
            med = [statistics.median(v) for v in by_n]
            color = f"C{i}"
            keep = [(n, p) for n, p in zip(ns, pred) if not (prob == "eigh" and defect == "value_noise" and n > 176)]
            ax.plot(*zip(*keep), "--" if defect == "order_swap" else "-", color=color, lw=1,
                    zorder=3 if defect == "order_swap" else 2)
            ax.errorbar(ns, med, yerr=[[m - min(v) for m, v in zip(med, by_n)],
                                       [max(v) - m for m, v in zip(med, by_n)]],
                        fmt="o", ms=4, color=color, capsize=2, lw=0.8, label=defect)
        ax.set(xscale="log", yscale="log", title=prob, xlabel="matrix size n")
        ax.set_xticks(ns, [str(n) for n in ns], rotation=45)
        ax.minorticks_off()
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    axes[0].set_ylabel("threshold t (middle of last accepted and first rejected)")
    fig.suptitle("Lines: derived from the checker's tolerances, nothing fitted. Points: measured "
                 "(median; bars min to max) on the covered rows the modelled test rejected.\nDashed: a lower bound. In the eigh "
                 "panel vector_tilt, order_swap and (to n = 176, where its model stops) value_noise share one line.", fontsize=9, y=1.04)
    fig.savefig(OUT / "thresholds.png")


def ratios():
    """Measured / predicted for all 15 pairs at n = 32 and n = 1024."""
    labels, data = [], []
    for prob, names in MAPS.items():
        rs = [r for r in rows(*names) if r["ratio"]]
        for defect in dict.fromkeys(r["defect"] for r in rs):
            labels.append(f"{prob} {defect}")
            data.append([[float(r["ratio"]) for r in rs if r["defect"] == defect and r["n"] == n]
                         for n in ("32", "1024")])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for y, pair in enumerate(data):
        for dy, v, color, n in ((-0.15, pair[0], "C0", 32), (0.15, pair[1], "C3", 1024)):
            if not v:  # every covered row at this size was rejected by another test first: no ratio
                continue
            m = statistics.median(v)
            ax.errorbar(m, y + dy, xerr=[[m - min(v)], [max(v) - m]], fmt="o", ms=4, color=color,
                        capsize=2, lw=0.8, label=f"n = {n}" if y == 0 else None)
    ax.axvline(1, color="k", lw=0.8)
    ax.axvspan(0.5, 2, color="k", alpha=0.06)
    ax.set(xscale="log", xlabel="measured / predicted (median; bars min to max over the covered rows the modelled test rejected)",
           yticks=range(len(labels)), yticklabels=labels)
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    ax.set_title("Shaded: within a factor of two. eigh order_swap's prediction is a lower bound. No point: another test "
                 "rejected first (eigh value_noise at n = 1024).",
                 fontsize=9)
    fig.savefig(OUT / "ratios.png")


def replay():
    """Recorded against regenerated scaled factor residual, one panel per n."""
    with open(ROOT / "results" / "replay_t4" / "replay.csv", newline="") as f:
        rs = [r for r in csv.DictReader(f) if r["status"] == "replayed"]
    ns = sorted({int(r["n"]) for r in rs})
    fig, grid = plt.subplots(2, 4, figsize=(12, 6.4))
    axes = grid.ravel()
    axes[-1].axis("off")
    for ax, n in zip(axes, ns):
        sub = [r for r in rs if int(r["n"]) == n]
        for diag, color in ((True, "0.6"), (False, "C0")):
            pts = [(float(r["factor_scaled_recorded"]), float(r["factor_scaled_ours"])) for r in sub
                   if (r["case"] == "diagonal") == diag]
            ax.plot(*zip(*pts), ".", ms=3, color=color)
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.5)
        ax.axhline(20, color="C3", lw=0.6)
        ax.axvline(20, color="C3", lw=0.6)
        ax.set(xscale="log", yscale="log", title=f"n = {n}", xlabel="recorded (B200)")
        ax.tick_params(which="minor", labelbottom=False, labelleft=False)
    for ax in grid[:, 0]:
        ax.set_ylabel("regenerated here (T4)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.suptitle("Scaled factor residual, record against this run. Red: the checker's limit, 20. "
                 "On the line y = x: same value. Grey: the family of diagonal matrices.", fontsize=9)
    fig.savefig(OUT / "replay.png")


def nonmonotone():
    """The non-monotone Cholesky row: smallest eigenvalue of the rounded input, and the verdict."""
    text = (ROOT / "verification" / "a3_cholesky_nonmonotone.log").read_text()
    pts = [(int(k), v == "accept", float(lam), float(da)) for k, v, lam, da in re.findall(
        r"^\s*(\d+) \| (accept|REJECT) \| \[[^\]]*\] \| ([-+0-9.e]+) \| ([0-9.e+-]+) \|", text, re.M)]
    pts = [p for p in pts if p[0] >= 11]
    lam0 = float(re.search(r"lambda_min\(A\[1\]\) = ([0-9.e+-]+)", text).group(1))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([p[0] for p in pts], [p[3] for p in pts], "-", color="0.5", lw=1,
            label="size of the rounding change, ||dA||_2")
    ax.plot([p[0] for p in pts], [-p[3] for p in pts], "-", color="0.5", lw=1)
    ax.axhline(lam0, color="k", lw=0.6, ls="--", label="smallest eigenvalue of the unrounded input")
    ax.axhline(0, color="k", lw=0.8)
    for ok, color, name in ((True, "C2", "accepted"), (False, "C3", "rejected")):
        sel = [p for p in pts if p[1] == ok]
        ax.plot([p[0] for p in sel], [p[2] for p in sel], "o", color=color, ms=6,
                label=f"smallest eigenvalue of the rounded input ({name})")
    ax.annotate("factor exists; rejected on the\nreconstruction residual", (11, pts[-1][2]),
                xytext=(12.9, 4e-5), fontsize=7, arrowprops={"arrowstyle": "-", "lw": 0.5})
    ax.set(yscale="symlog", xlabel="bits kept in the input, k",
           ylabel="eigenvalue", xticks=[p[0] for p in pts])
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.invert_xaxis()
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Cholesky, n = 32, one matrix of the batch. Below zero there is no factor to return.",
                 fontsize=9)
    fig.savefig(OUT / "nonmonotone.png")


if __name__ == "__main__":
    for f in (thresholds, ratios, replay, nonmonotone):
        f()
        plt.close("all")
