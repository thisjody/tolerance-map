"""Find the acceptance threshold of a dial: the largest t accepted and the smallest rejected.

Continuous dials are searched on log2 t between FLOOR and CEILING:
- FLOOR = 2**-24 is half an ulp of float32 relative to 1: a relative defect this small is
  at or below the rounding of the float32 answer itself. The reference has already passed,
  so a checker that rejects even this is reported "always-fail": it admits no defect larger
  than float32 rounding.
- CEILING = 2**16: the defect is 65536 times the answer it spoils, nothing of the answer is
  left; a checker still accepting there is reported "always-pass".
A coarse grid (every GRID_OCTAVES octaves) is evaluated first; its verdicts must be
accept...accept, reject...reject, or the dial is reported "non-monotone". The single
accept-to-reject step of the grid is then bisected geometrically to RESOLUTION octaves.
Non-monotonicity narrower than the grid spacing is not detected.
A dial accepted everywhere whose largest value leaves the output bit-identical is reported
"no-effect": the defect did nothing (e.g. scaling a zero tau), which says nothing of the checker.
"""
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

FLOOR = 2.0**-24
CEILING = 2.0**16
GRID_OCTAVES = 4
RESOLUTION = 1 / 16  # octaves: the final bracket satisfies rejected / accepted <= 2**RESOLUTION

Verdict = Callable[[float], tuple[bool, str]]


@dataclass
class Result:
    status: str  # "threshold", "always-pass", "no-effect", "always-fail", "non-monotone",
    #               "reference-rejected"
    accepted: float | None = None  # largest t accepted (status "threshold" only)
    rejected: float | None = None  # smallest t rejected
    reason: str = ""  # checker message at `rejected`, or what went wrong
    evals: int = 0


def scan(verdict: Verdict, dial: Sequence[float]) -> Result:
    """Evaluate every dial value (increasing) and classify the verdict sequence."""
    seen = [(t, *verdict(t)) for t in dial]
    oks = [ok for _, ok, _ in seen]
    if all(oks):
        return Result("always-pass", evals=len(seen))
    if not any(oks):
        return Result("always-fail", reason=seen[0][2], evals=len(seen))
    first_reject = oks.index(False)
    if any(oks[first_reject:]):
        again = next(t for t, ok, _ in seen[first_reject:] if ok)
        return Result("non-monotone", reason=f"rejected at t={seen[first_reject][0]:.3g}, "
                      f"accepted again at t={again:.3g}", evals=len(seen))
    t_ok, t_bad = seen[first_reject - 1][0], seen[first_reject][0]
    return Result("threshold", t_ok, t_bad, seen[first_reject][2], len(seen))


def bisect(verdict: Verdict, floor: float = FLOOR, ceiling: float = CEILING) -> Result:
    steps = math.ceil(math.log2(ceiling / floor) / GRID_OCTAVES)
    grid = [floor * 2.0 ** (GRID_OCTAVES * i) for i in range(steps)] + [ceiling]
    res = scan(verdict, grid)
    while res.status == "threshold" and math.log2(res.rejected / res.accepted) > RESOLUTION:
        mid = math.sqrt(res.accepted * res.rejected)
        ok, msg = verdict(mid)
        res.evals += 1
        if ok:
            res.accepted = mid
        else:
            res.rejected, res.reason = mid, msg
    return res


def prepare(adapter, spec: dict, inp=None) -> tuple:
    """The spec's input (generated unless given), its reference output, and the checker's
    verdict on the reference."""
    inp = adapter.generate(spec) if inp is None else inp
    ref = adapter.reference(inp)
    return inp, ref, adapter.check(inp, ref)


def measure(adapter, defect, spec: dict, dial: Sequence[float] = (), prepared=None) -> Result:
    """Threshold of one defect on one spec; `dial` is required for a discrete defect.
    `prepared` is prepare(adapter, spec), to share one input among several defects."""
    if defect.kind == "discrete" and not dial:
        raise ValueError(f"discrete defect {defect.name!r} needs a dial")
    inp, ref, (ok, msg) = prepared or prepare(adapter, spec)
    if not ok:
        return Result("reference-rejected", reason=msg, evals=1)
    seed = spec.get("seed", 0)

    def verdict(t: float) -> tuple[bool, str]:
        return adapter.check(inp, defect.apply(inp, ref, t, seed))

    res = scan(verdict, dial) if defect.kind == "discrete" else bisect(verdict)
    top = dial[-1] if defect.kind == "discrete" else CEILING
    if res.status == "always-pass" and identical(defect.apply(inp, ref, top, seed), ref):
        res.status = "no-effect"
    return res


def identical(a, b) -> bool:
    """Bit-identical: same structure, dtypes and bytes (so -0.0 != 0.0 and NaN == NaN)."""
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(map(identical, a, b))
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
    return type(a) is type(b) and a == b
