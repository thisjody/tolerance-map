"""Defects planted in a correct output on a dial `t >= 0`; `t = 0` is a no-op.

Every dial is a relative size except order_swap's, a gap cutoff in units of the checker's sort
scale max(|w|max, 1). The two precision defects are discrete: `t = 2**-k` is the
unit roundoff of a float with k significand bits (k = 8 is bfloat16, k = 11 is float16's
significand). Noise is a seeded random sign, so `|t * x * z| = t * |x|` entrywise. Its stream
is seeded with `noise_seed(seed)`, not with the seed the input generator used.
"""
import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import torch

from tolerance_map.adapters import cholesky, eigh, qr_v2

PRECISION_DIAL = tuple(2.0**-k for k in range(23, 1, -1))  # increasing t, 23..2 bits


@dataclass(frozen=True)
class Defect:
    name: str
    kind: str  # "continuous" (bisected) or "discrete" (scanned over PRECISION_DIAL)
    expects: tuple[str, ...]  # checker messages it can trip; [0] rejects first on dense input
    fn: Callable  # (inp, out, t, seed) -> spoiled out, for t > 0

    def apply(self, inp, out, t: float, seed: int):
        """The spoiled output; at t = 0 the output itself, whatever `fn` does."""
        return out if t == 0 else self.fn(inp, out, t, seed)


def round_bits(x: torch.Tensor, k: int) -> torch.Tensor:
    """Round float32 to k >= 2 significand bits, ties to even, on the integer bits (no narrow
    dtype). Subnormals keep k significant bits too (moved into the normal range by 2**24 and
    back, both exact), so the relative error is at most 2**-k; overflow rounds to inf. k = 1 is
    refused: the bit its tie would round to even is the exponent's lowest, not a significand bit."""
    if k < 2:
        raise ValueError(f"round_bits needs k >= 2 significand bits, got {k}")
    if k >= 24:
        return x
    tiny = x.abs() < torch.finfo(torch.float32).tiny
    return torch.where(tiny, _round_normal(x * 2.0**24, k) * 2.0**-24, _round_normal(x, k))


def _round_normal(x: torch.Tensor, k: int) -> torch.Tensor:
    drop = 24 - k
    i = x.contiguous().view(torch.int32)
    lsb = (i >> drop) & 1
    i = (i + ((1 << (drop - 1)) - 1) + lsb) & ~((1 << drop) - 1)
    return i.view(torch.float32)


def bits(t: float) -> int:
    return round(-math.log2(t))


def noise_seed(seed: int) -> int:
    """The first 8 bytes (big-endian, top bit cleared) of sha256("tolerance-map noise <seed>"):
    a stream of its own, not torch.Generator(seed)'s, which the organizers' generators draw from."""
    digest = hashlib.sha256(f"tolerance-map noise {seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def _sign_noise(shape, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(noise_seed(seed))
    return torch.randint(0, 2, shape, generator=gen, dtype=torch.float64).mul_(2).sub_(1)


def _relative_noise(h: torch.Tensor, t: float, seed: int, mask: torch.Tensor) -> torch.Tensor:
    z = _sign_noise(h.shape, seed).to(h.device)
    # Zeros stay bit-identical: 0 * (1 - t) is -0.0 once t > 1, a change of sign bit only.
    return torch.where(h == 0, h, (h.double() * (1 + t * z * mask)).float())


def _ones(x: torch.Tensor) -> torch.Tensor:
    return torch.ones(x.shape[-2:], dtype=torch.float64, device=x.device)


def precision(inp, out, t, seed):
    """Round every tensor of the output: (H, tau) for QR, L for Cholesky, (Q, w) for eigh."""
    if isinstance(out, tuple):
        return tuple(round_bits(x, bits(t)) for x in out)
    return round_bits(out, bits(t))


def input_precision(adapter):
    """The audit's kind of control: a correct routine on a reduced-precision input."""
    return lambda inp, out, t, seed: adapter.reference(round_bits(inp, bits(t)))


# QR: the output is (H, tau), Householder form.
def r_noise(inp, out, t, seed):
    h, tau = out
    return _relative_noise(h, t, seed, _ones(h).triu()), tau


def tau_scale(inp, out, t, seed):
    h, tau = out
    return h, (tau.double() * (1 + t)).float()


def reflector_noise(inp, out, t, seed):
    h, tau = out
    return _relative_noise(h, t, seed, _ones(h).tril(-1)), tau


# Cholesky: the output is L, lower triangular.
def l_noise(inp, out, t, seed):
    return _relative_noise(out, t, seed, _ones(out).tril())


def upper_leak(inp, out, t, seed):
    """Entry (i, j) above the diagonal becomes +-t L[j, i], its mirror image's size times t."""
    z = _sign_noise(out.shape, seed).to(out.device)
    return (out.double() + (t * z * out.double().mT).triu(1)).float()


# eigh: the output is (Q, w), eigenvectors as columns, eigenvalues ascending.
def value_noise(inp, out, t, seed):
    q, w = out
    return q, _relative_noise(w, t, seed, 1)


def vector_noise(inp, out, t, seed):
    q, w = out
    return _relative_noise(q, t, seed, 1), w


def vector_tilt(inp, out, t, seed):
    """q_{k+1} += t q_k for the closest pair (k, k+1) of each matrix: Q^T Q - I gets t at
    (k, k+1) and (k+1, k) and t^2 at (k+1, k+1); the eigen residual is t |w_{k+1} - w_k| q_k."""
    q, w = out
    k = w.diff().argmin(-1)
    b = torch.arange(q.shape[0], device=q.device)
    q = q.double()
    q[b, :, k + 1] += t * q[b, :, k]
    return q.float(), w


def order_swap(inp, out, t, seed):
    """Per matrix, swap the one adjacent eigenpair (k, k+1) whose gap is the largest strictly
    below t max(|w|max, 1), the checker's sort scale (the lowest k of a tie); none below, no
    change. Q and w are permuted together, so only the order test can see it. The swapped gap
    is nondecreasing in t, so the threshold is the smallest adjacent gap above the sort
    tolerance, over the scale."""
    q, w = out
    if w.shape[-1] < 2:
        return out
    scale = w.abs().amax(-1, keepdim=True).clamp_min(1.0)
    gap = w.diff(dim=-1)
    below = gap < t * scale
    k = torch.where(below, gap, -math.inf).argmax(-1, keepdim=True)  # the first of a tie
    swap = below.any(-1, keepdim=True).long()
    i = torch.arange(w.shape[-1], device=w.device)
    perm = i + swap * ((i == k).long() - (i == k + 1).long())
    return q.gather(-1, perm.unsqueeze(-2).expand(q.shape)), w.gather(-1, perm)


F, O = qr_v2.FACTOR_MSG, qr_v2.ORTH_MSG
QR_DEFECTS = {d.name: d for d in (
    Defect("precision", "discrete", (O,), precision),
    Defect("r_noise", "continuous", (F,), r_noise),
    Defect("tau_scale", "continuous", (O,), tau_scale),
    Defect("reflector_noise", "continuous", (O, F), reflector_noise),
    Defect("input_precision", "discrete", (F,), input_precision(qr_v2)),
)}
TRI, RECON = cholesky.TRI_MSG, cholesky.RECON_MSG
CHOLESKY_DEFECTS = {d.name: d for d in (
    Defect("precision", "discrete", (RECON,), precision),
    Defect("l_noise", "continuous", (RECON,), l_noise),
    Defect("upper_leak", "continuous", (TRI,), upper_leak),
    Defect("input_precision", "discrete", (RECON,), input_precision(cholesky)),
)}
EIGEN, EORTH, SORT = eigh.EIGEN_MSG, eigh.ORTH_MSG, eigh.SORT_MSG
EIGH_DEFECTS = {d.name: d for d in (
    Defect("precision", "discrete", (EORTH,), precision),
    # SORT rejects value_noise first where eigenvalues are equal or close (repeated, clustered,
    # some diagonal and mixed batches), and on dense inputs at cond 0 (the covered ones) on one of
    # two at n = 176 and on all from n = 352 (MATH.md 5.3).
    Defect("value_noise", "continuous", (EIGEN, SORT), value_noise),
    Defect("vector_noise", "continuous", (EORTH,), vector_noise),
    Defect("vector_tilt", "continuous", (EORTH,), vector_tilt),
    Defect("order_swap", "continuous", (SORT,), order_swap),
    Defect("input_precision", "discrete", (EIGEN,), input_precision(eigh)),
)}
DEFECTS = {"qr_v2": QR_DEFECTS, "cholesky": CHOLESKY_DEFECTS, "eigh": EIGH_DEFECTS}
