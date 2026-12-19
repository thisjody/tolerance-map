"""Defects planted in a correct output on a dial `t >= 0`; `t = 0` is a no-op.

Every dial is a relative size. The two precision defects are discrete: `t = 2**-k` is the
unit roundoff of a float with k significand bits (k = 8 is bfloat16, k = 11 is float16's
significand). Noise is a seeded random sign, so `|t * x * z| = t * |x|` entrywise.
"""
import math
from dataclasses import dataclass
from typing import Callable

import torch

from checker_map.adapters import cholesky, qr_v2

PRECISION_DIAL = tuple(2.0**-k for k in range(23, 0, -1))  # increasing t, 23..1 bits


@dataclass(frozen=True)
class Defect:
    name: str
    kind: str  # "continuous" (bisected) or "discrete" (scanned over PRECISION_DIAL)
    expects: tuple[str, ...]  # checker messages it is expected to trip
    apply: Callable  # (inp, out, t, seed) -> spoiled out


def round_bits(x: torch.Tensor, k: int) -> torch.Tensor:
    """Round float32 to k significand bits, nearest-even, on the integer bits (no narrow dtype)."""
    if k >= 24:
        return x
    drop = 24 - k
    i = x.contiguous().view(torch.int32)
    lsb = (i >> drop) & 1
    i = (i + ((1 << (drop - 1)) - 1) + lsb) & ~((1 << drop) - 1)
    return i.view(torch.float32)


def bits(t: float) -> int:
    return round(-math.log2(t))


def _sign_noise(shape, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, shape, generator=gen, dtype=torch.float64).mul_(2).sub_(1)


def _relative_noise(h: torch.Tensor, t: float, seed: int, mask: torch.Tensor) -> torch.Tensor:
    z = _sign_noise(h.shape, seed).to(h.device)
    # Zeros stay bit-identical: 0 * (1 - t) is -0.0 once t > 1, a change of sign bit only.
    return torch.where(h == 0, h, (h.double() * (1 + t * z * mask)).float())


def _ones(x: torch.Tensor) -> torch.Tensor:
    return torch.ones(x.shape[-2:], dtype=torch.float64, device=x.device)


def precision(inp, out, t, seed):
    """Round every tensor of the output: (H, tau) for QR, L for Cholesky."""
    if t == 0:
        return out
    if isinstance(out, tuple):
        return tuple(round_bits(x, bits(t)) for x in out)
    return round_bits(out, bits(t))


def input_precision(adapter):
    """The audit's kind of control: a correct routine on a reduced-precision input."""
    def apply(inp, out, t, seed):
        return out if t == 0 else adapter.reference(round_bits(inp, bits(t)))
    return apply


# QR: the output is (H, tau), Householder form.
def r_noise(inp, out, t, seed):
    if t == 0:
        return out
    h, tau = out
    return _relative_noise(h, t, seed, _ones(h).triu()), tau


def tau_scale(inp, out, t, seed):
    if t == 0:
        return out
    h, tau = out
    return h, (tau.double() * (1 + t)).float()


def reflector_noise(inp, out, t, seed):
    if t == 0:
        return out
    h, tau = out
    return _relative_noise(h, t, seed, _ones(h).tril(-1)), tau


# Cholesky: the output is L, lower triangular.
def l_noise(inp, out, t, seed):
    return out if t == 0 else _relative_noise(out, t, seed, _ones(out).tril())


def upper_leak(inp, out, t, seed):
    """Entry (i, j) above the diagonal becomes +-t L[j, i], its mirror image's size times t."""
    if t == 0:
        return out
    z = _sign_noise(out.shape, seed).to(out.device)
    return (out.double() + (t * z * out.double().mT).triu(1)).float()


F, O = qr_v2.FACTOR_MSG, qr_v2.ORTH_MSG
QR_DEFECTS = {d.name: d for d in (
    Defect("precision", "discrete", (O,), precision),
    Defect("r_noise", "continuous", (F,), r_noise),
    Defect("tau_scale", "continuous", (O,), tau_scale),
    Defect("reflector_noise", "continuous", (F, O), reflector_noise),
    Defect("input_precision", "discrete", (F,), input_precision(qr_v2)),
)}
TRI, RECON = cholesky.TRI_MSG, cholesky.RECON_MSG
CHOLESKY_DEFECTS = {d.name: d for d in (
    Defect("precision", "discrete", (RECON,), precision),
    Defect("l_noise", "continuous", (RECON,), l_noise),
    Defect("upper_leak", "continuous", (TRI,), upper_leak),
    Defect("input_precision", "discrete", (RECON,), input_precision(cholesky)),
)}
DEFECTS = {"qr_v2": QR_DEFECTS, "cholesky": CHOLESKY_DEFECTS}
