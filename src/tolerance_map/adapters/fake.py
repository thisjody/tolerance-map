"""Fake checkers with a known answer. The output is a number: how wrong the answer is.

They document the adapter protocol and let the tests check the search against a planted
threshold. `SHIFT` is the matching defect: it adds `t` to the (zero) reference output.
"""
import math
from dataclasses import dataclass

from tolerance_map.defects import Defect


@dataclass
class Fake:
    """Accepts an error below `threshold`; also accepts errors in `[band_lo, band_hi)`."""
    threshold: float
    band_lo: float = 0.0
    band_hi: float = 0.0
    name: str = "fake"

    def generate(self, spec: dict) -> None:
        return None

    def reference(self, inp) -> float:
        return 0.0

    def check(self, inp, out: float) -> tuple[bool, str]:
        if out < self.threshold or self.band_lo <= out < self.band_hi:
            return True, "ok"
        return False, f"error {out:.3g} >= {self.threshold:.3g}"


def always_pass() -> Fake:
    return Fake(float("inf"))


def always_fail() -> Fake:
    """Accepts the exact answer only, so the reference passes and every defect fails."""
    return Fake(math.ulp(0.0))


def non_monotone(threshold: float = 1e-4) -> Fake:
    """Rejects in [threshold, 100 * threshold), accepts again up to 1e4 * threshold."""
    return Fake(threshold, band_lo=100 * threshold, band_hi=1e4 * threshold)


SHIFT = Defect("shift", "continuous", ("error",), lambda inp, out, t, seed: out + t)
