"""Defects and the k-bit rounding, independent of any checker."""
import hashlib
import math

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from tolerance_map.adapters import cholesky, eigh, qr_v2
from tolerance_map.defects import (CHOLESKY_DEFECTS, DEFECTS, EIGH_DEFECTS, PRECISION_DIAL,
                                 QR_DEFECTS, Defect, _sign_noise, bits, noise_seed, round_bits)
from tolerance_map.search import FLOOR, identical


def test_t0_is_the_output_itself_whatever_the_defect_does():
    out = torch.ones(2)
    assert Defect("boom", "continuous", (), lambda *args: 1 / 0).apply(None, out, 0.0, 1) is out


def samples():
    """(input, output) per adapter; the eigh spectrum has an equal pair for order_swap."""
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(2, 8, 8, generator=gen)
    spd = a @ a.mT / 8 + torch.eye(8)
    q = torch.linalg.qr(torch.randn(2, 8, 8, generator=gen, dtype=torch.float64)).Q
    w = torch.tensor([-1.0, -1.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0], dtype=torch.float64).expand(2, 8)
    sym = ((q * w.unsqueeze(-2)) @ q.mT).float()
    return {"qr_v2": (a, qr_v2.reference(a)), "cholesky": (spd, cholesky.reference(spd)),
            "eigh": (sym, (q.float(), w.float()))}


UNTOUCHED = {  # what each defect must leave as it is; it must change something else
    ("qr_v2", "r_noise"): lambda o: (o[0].tril(-1), o[1]),
    ("qr_v2", "tau_scale"): lambda o: o[0],
    ("qr_v2", "reflector_noise"): lambda o: (o[0].triu(), o[1]),
    ("cholesky", "precision"): lambda o: o.triu(1),
    ("cholesky", "l_noise"): lambda o: o.triu(1),
    ("cholesky", "upper_leak"): lambda o: o.tril(),
    ("cholesky", "input_precision"): lambda o: o.triu(1),
    ("eigh", "value_noise"): lambda o: o[0],
    ("eigh", "vector_noise"): lambda o: o[1],
    ("eigh", "vector_tilt"): lambda o: o[1],
    ("eigh", "order_swap"): lambda o: o[1],
}


@pytest.mark.parametrize("adapter, name", [(a, d) for a in DEFECTS for d in DEFECTS[a]])
def test_smallest_dial_value_changes_the_output_where_it_should(adapter, name):
    d = DEFECTS[adapter][name]
    inp, out = samples()[adapter]
    if (adapter, name) == ("eigh", "input_precision"):  # what eigh gives on the unrounded input
        out = eigh.reference(inp)
    got = d.apply(inp, out, PRECISION_DIAL[0] if d.kind == "discrete" else FLOOR, 1)
    assert not identical(got, out)
    keep = UNTOUCHED.get((adapter, name), lambda o: ())
    assert identical(keep(got), keep(out))


@pytest.mark.parametrize("name, region", [("r_noise", torch.triu), ("reflector_noise",
                                                                    lambda x: torch.tril(x, -1))])
def test_qr_noise_changes_exactly_its_part_of_h(name, region):
    gen = torch.Generator().manual_seed(0)
    h, tau = torch.randn(2, 8, 8, generator=gen), torch.rand(2, 8, generator=gen) + 1
    h2, tau2 = QR_DEFECTS[name].apply(None, (h, tau), 0.5, 1)
    ones = torch.ones(8, 8, dtype=torch.bool)
    assert torch.equal(h2 != h, region(ones).expand(h.shape)) and torch.equal(tau2, tau)


@pytest.mark.parametrize("name", ["l_noise", "upper_leak"])
def test_noise_follows_the_seed(name):
    apply = CHOLESKY_DEFECTS[name].apply
    out = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(0)).tril()
    assert identical(apply(None, out, 0.1, 101), apply(None, out, 0.1, 101))
    assert not identical(apply(None, out, 0.1, 101), apply(None, out, 0.1, 202))


ROUND32 = 2.0**-24  # the float32 output's own rounding, relative


@pytest.mark.parametrize("t", [1e-3, 0.3])
def test_tau_scale_changes_tau_by_exactly_t_relative(t):
    tau = torch.rand(3, 16, generator=torch.Generator().manual_seed(0)) + 1
    h = torch.randn(3, 16, 16)
    h2, tau2 = QR_DEFECTS["tau_scale"].apply(None, (h, tau), t, 1)
    exact = (1 + t) * tau.double()
    assert ((tau2.double() - exact).abs() <= ROUND32 * exact.abs()).all() and h2 is h


@pytest.mark.parametrize("t", [1e-3, 0.3])
def test_upper_leak_puts_exactly_t_times_the_mirror_entry_above_the_diagonal(t):
    low = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(0)).tril()
    up = CHOLESKY_DEFECTS["upper_leak"].apply(None, low, t, 1).double().triu(1)
    want = t * low.double().mT.triu(1).abs()
    assert ((up.abs() - want).abs() <= ROUND32 * want).all()
    assert (up != 0).sum() == (want != 0).sum() > 0


@pytest.mark.parametrize("t", [1e-3, 0.3])
def test_vector_tilt_adds_exactly_t_q_k_to_the_closest_pairs_second_vector(t):
    gen = torch.Generator().manual_seed(0)
    w = torch.tensor([[-3.0, -1.0, 0.0, 0.25, 2.0, 5.0], [-2.0, 1.0, 1.1, 4.0, 4.5, 9.0]])
    q = torch.linalg.qr(torch.randn(2, 6, 6, generator=gen, dtype=torch.float64)).Q.float()
    q2, w2 = EIGH_DEFECTS["vector_tilt"].apply(None, (q, w), t, 1)
    for b, k in ((0, 2), (1, 1)):  # the closest pairs: (0, 0.25) and (1, 1.1)
        change = q2[b].double() - q[b].double()
        assert torch.equal(change[:, [j for j in range(6) if j != k + 1]], torch.zeros(6, 5,
                                                                                      dtype=torch.float64))
        err = change[:, k + 1] - t * q[b, :, k].double()
        assert err.norm() <= ROUND32 * q2[b, :, k + 1].double().norm()
        assert abs(q[b, :, k].double().norm() - 1) < 1e-6  # so the change has 2-norm t
    assert w2 is w


@pytest.mark.parametrize("w, t, k", [
    # Scale max(|w|max, 1) = 4; adjacent gaps 0.1, 0.9, 0.5, 0.5, 0.05, 0.95, 1.
    ([0.0, 0.1, 1.0, 1.5, 2.0, 2.05, 3.0, 4.0], 0.01, None),  # bound 0.04: no gap below it
    ([0.0, 0.1, 1.0, 1.5, 2.0, 2.05, 3.0, 4.0], 0.02, 4),  # bound 0.08: only 0.05
    ([0.0, 0.1, 1.0, 1.5, 2.0, 2.05, 3.0, 4.0], 0.125, 0),  # bound 0.5, met by 0.5, not undercut
    ([0.0, 0.1, 1.0, 1.5, 2.0, 2.05, 3.0, 4.0], 0.2, 2),  # 0.5 at k = 2 and 3: the lowest k
    ([0.0, 0.1, 1.0, 1.5, 2.0, 2.05, 3.0, 4.0], 0.24, 5),  # bound 0.96: 0.95, not 0.9
    # Scale 1; the gap at the odd boundary (positions 1/2) is the only large one.
    ([0.0, 2.0**-20, 1.0, 1.0 + 2.0**-20], 0.5, 0),
    ([0.0, 2.0**-20, 1.0, 1.0 + 2.0**-20], 1.01, 1),
])
def test_order_swap_swaps_exactly_the_largest_pair_with_gap_below_t_scale(w, t, k):
    """One adjacent pair (k, k + 1), w and Q's columns together: the largest gap strictly below
    t max(|w|max, 1), the lowest k of a tie; none below, nothing changes."""
    w = torch.tensor([w])
    n = w.shape[-1]
    q = torch.arange(float(n * n)).reshape(1, n, n)
    q2, w2 = EIGH_DEFECTS["order_swap"].apply(None, (q, w), t, 1)
    perm = list(range(n))
    if k is not None:
        perm[k], perm[k + 1] = k + 1, k
    assert torch.equal(w2, w[:, perm]) and torch.equal(q2, q[:, :, perm]), (w2, perm)


def test_order_swap_picks_its_pair_per_matrix():
    w = torch.tensor([[0.0, 0.1, 0.3, 1.0], [0.0, 0.2, 0.25, 1.0]])
    q = torch.arange(32.0).reshape(2, 4, 4)
    q2, w2 = EIGH_DEFECTS["order_swap"].apply(None, (q, w), 0.25, 1)  # bound 0.25
    for b, perm in ((0, [0, 2, 1, 3]), (1, [1, 0, 2, 3])):  # gaps 0.2 at k = 1; 0.2 at k = 0
        assert torch.equal(w2[b], w[b, perm]) and torch.equal(q2[b], q[b][:, perm]), b


def generator_draws(seed: int, n: int) -> torch.Tensor:
    """The organizers' generators seed torch.Generator(seed) and draw randn first (CPU stream)."""
    return torch.randn(n, generator=torch.Generator().manual_seed(seed)).double()


@pytest.mark.parametrize("seed", [101, 202])
def test_noise_seed_is_the_pinned_digest_not_the_seed(seed):
    digest = hashlib.sha256(f"tolerance-map noise {seed}".encode()).digest()
    assert noise_seed(seed) == int.from_bytes(digest[:8], "big") >> 1 != seed


def test_sign_noise_has_no_linear_correlation_with_torch_generator_seed_randn_draws():
    """Measures the linear (Pearson) correlation of the sign noise with the first randn draws of
    torch.Generator().manual_seed(seed) on the CPU, taken as signs, values and sizes, at lags
    0..16 (randn pairs draws 8 apart): over 100 seeds its mean is within 5 standard errors of 0.
    Those draws are what the organizers' generators start from, but their generators are not
    called here, so their later draws and transformations are not tested."""
    n, seeds = 4096, range(1, 101)
    se = (1 / n) ** 0.5 / len(seeds) ** 0.5
    for lag in range(17):
        for f in (torch.sign, lambda a: a, torch.abs):
            mean = sum(torch.corrcoef(torch.stack([
                _sign_noise((n,), s)[:n - lag], f(generator_draws(s, n))[lag:]]))[0, 1].item()
                for s in seeds) / len(seeds)
            assert abs(mean) < 5 * se, (lag, mean / se)


def test_noise_does_not_reuse_the_generators_seeded_stream():
    """Seed s must not give the noise the stream torch.Generator().manual_seed(s) gives the input."""
    for s in (0, 101, 202):
        same_stream = torch.randint(0, 2, (64,), generator=torch.Generator().manual_seed(s),
                                    dtype=torch.float64).mul_(2).sub_(1)
        assert not torch.equal(_sign_noise((64,), s), same_stream), s


def slow_round(x: float, k: int) -> float:
    """x to k significant bits, ties to even, exponent unbounded (subnormals included)."""
    if x == 0 or not math.isfinite(x):
        return x
    m, e = math.frexp(x)  # x = m 2**e, 0.5 <= |m| < 1, so m 2**k has k integer bits
    return math.ldexp(round(m * 2**k), e - k)  # round() is half to even


def f32(xs) -> torch.Tensor:
    return torch.tensor(xs, dtype=torch.float32)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("k", range(2, 24))
def test_round_bits_matches_the_slow_reference(k):
    """Random bit patterns over every finite float32, subnormals included."""
    raw = torch.randint(-2**31, 2**31, (4000,), dtype=torch.int64,
                        generator=torch.Generator().manual_seed(k)).to(torch.int32)
    x = raw.view(torch.float32)
    x = x[torch.isfinite(x)]
    x = torch.cat([x, x[:200].abs() * 2.0**-126 * 2.0**-20])  # more subnormals
    want = f32([slow_round(v, k) for v in x.tolist()])
    assert same_bits(round_bits(x, k), want)


def test_round_bits_ties_signs_zeros_carry_and_overflow():
    assert same_bits(round_bits(f32([1.25, 1.75, 2.5, -1.25, -1.75]), 2),
                     f32([1.0, 2.0, 2.0, -1.0, -2.0]))  # ties to even
    assert same_bits(round_bits(f32([0.0, -0.0]), 5), f32([0.0, -0.0]))
    assert same_bits(round_bits(f32([1.9999999, -1.9999999]), 4), f32([2.0, -2.0]))  # carry
    top = torch.finfo(torch.float32).max
    assert same_bits(round_bits(f32([top, -top]), 8), f32([math.inf, -math.inf]))


def test_precision_dial_stops_at_2_bits():
    assert [bits(t) for t in PRECISION_DIAL] == list(range(23, 1, -1))
    with pytest.raises(ValueError, match="2"):
        round_bits(f32([1.0]), 1)


class SameDevice(TorchFunctionMode):
    """Refuse any op whose tensor arguments sit on different devices, as CUDA does for most."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        devices = {x.device for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)}
        if len(devices) > 1:
            raise RuntimeError(f"{func.__name__} mixes devices {devices}")
        return func(*args, **(kwargs or {}))


DEVICES = ["cpu", "meta", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["vector_tilt", "order_swap"])
def test_index_tensors_live_on_the_output_device(name, device):
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(3, 16, generator=gen).sort().values
    q = torch.linalg.qr(torch.randn(3, 16, 16, generator=gen)).Q
    want = EIGH_DEFECTS[name].apply(None, (q, w), 0.3, 1)
    with SameDevice():
        got = EIGH_DEFECTS[name].apply(None, (q.to(device), w.to(device)), 0.3, 1)
    assert all(g.device.type == device for g in got)
    if device != "meta":
        assert all(torch.equal(g.cpu(), x) for g, x in zip(got, want))
