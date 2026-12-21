"""Closed-form thresholds from each checker's tolerances, to first order in t.

The qr_v2 checker rejects when ||triu(H) - Q^T A||_1 > 20 n eps32 ||A||_1 (factor test)
or ||Q^T Q - I||_1 > 100 n eps32 (orthogonality test), eps32 = 2**-23. Both are MATRIX
1-norms (max column sum), which is what the orthogonality models below estimate.

Factor test.
- r_noise: dR = t Z o R with |z| = 1, and Q is untouched, so the residual is exactly
  t ||R||_1. Taking ||R||_1 ~ ||A||_1 (equal column scales): threshold t = 20 n eps32.
- input_precision: (Q, R) is the exact QR of A~ = A + dA, so R - Q^T A = Q^T dA. Rounding to
  k bits gives dA entries of rms ROUND_RMS t |A_ij|; Q^T spreads each column of dA into
  Gaussian entries of sd ROUND_RMS t ||a_j||_2 / sqrt(n), whose 1-norm, n sqrt(2/pi) times
  that, is ROUND_RMS t ||a_j||_1 for a Gaussian column a_j. Threshold: 20 n eps32 / ROUND_RMS.

Orthogonality test. Q = H_1 ... H_n, H_i = I - tau_i v_i v_i^T = I - 2 u_i u_i^T exactly.
If a defect turns H_i into a symmetric H_i' with H_i'^2 - I = 4 s_i u_i u_i^T, then to first
order Q'^T Q' - I = E = 4 sum_i s_i w_i w_i^T with w_i = (H_{i+1} ... H_n)^T u_i.
Assumptions (the random-reflector model):
  A1. The column below the diagonal at step i is a generic dense vector x of length m = n - i
      + 1 >> 1, so u_i = (+-e_i + x/||x||) / sqrt(2) up to O(m**-1/2).
  A2. x/||x|| is independent of the trailing Householder product, so w_i = (+-e_i + r_i) /
      sqrt(2) with r_i a uniform random unit vector on coordinates i+1..n, entries
      ~ N(0, 1 / (n - i)).
  A3. The largest column sum of |E| is that of the last column (it sees every r_i), and each
      entry of it is Gaussian, so E|entry| = sqrt(2 / pi) * sd. Sums -> integrals.
Under A1-A3, entry k of E's last column is 2 [s_k r_k[n] + sum_{i<k} s_i r_i[k] r_i[n]].
- tau_scale: tau -> (1 + t) tau gives s_i = t (tau v^T v = 2). With m = n - k, the entry's
  variance is 4 t^2 [1/m + sum_{j=m+1}^{n-1} 1/j^2] ~ 4 t^2 (2/m - 1/n), so ||E||_1 =
  sqrt(2/pi) 2 t sum_m sqrt(2/m - 1/n) -> sqrt(2/pi) 2 t sqrt(n) int_0^1 sqrt(2/u - 1) du
  = 2 sqrt(2/pi) (pi/2 + 1) sqrt(n) t. The sum is below the integral by O(1/sqrt(n))
  relative: 17.4% at n = 32, 7.3% at 176, 3.0% at 1024 (tests/test_qr.py).
- precision: rounding tau (in [1, 2)) to k bits is an absolute error d uniform on (-t, t),
  t = 2**-k, and s_i = d / tau_i. Taking tau_i ~ 1 (long reflectors): s_i of random sign with
  rms t / sqrt(3), the tau_scale estimate divided by sqrt(3). The rounding of v adds a reflector_noise-sized term, O(log n) not O(sqrt n), and is
  left out, as is the rounding of R (factor test), which needs a larger t.
- reflector_noise: v_j -> v_j (1 + t z_j), z_j = +-1, gives s_i = t sum_j z_j (x_j/||x||)^2,
  of sd t sqrt(3 / m) (Gaussian fourth moment). The entry's sd is 3 sqrt(2) t / m, so
  ||E||_1 = (6 / sqrt(pi)) t (ln n + gamma), gamma = Euler's constant (harmonic sum).
Where A1-A2 fail the estimate does not apply: upper and diagonal inputs (no reflectors: the
defect has no effect) and band inputs (short reflectors).

The cholesky checker rejects when ||triu(L, 1)||_1 > 8 n eps32 ||A||_1 (triangular test) or
||L L^T - A||_1 > 20 n eps32 ||A||_1 (reconstruction test, computed in float32).
- input_precision: L' is the exact factor of A + dA, dA_ij = d_ij A_ij with d the rounding
  error (below), so the residual is ||dA||_1 = (t / (4 ln 2)) ||A||_1 (mean rounding size).
  Not QR's slope: here the residual is dA itself, not dA rotated by Q^T, so each column sum
  is a sum of |d_ij| |A_ij| (mean size ROUND_MEAN), not a Gaussian mix of them (rms ROUND_RMS).
  Assumes A's mantissas spread over [1, 2); it does not hold for exactly representable
  entries (the diagonal case's 1.0).
The other three use the dense model, the organizers' "dense" case: A = X X^T / n + damping,
X Gaussian, so L = R^T / sqrt(n) with X^T = Q R: strictly lower entries N(0, 1/n),
L_jj^2 ~ chi^2_{n-j+1} / n, A_jj ~ 1, off-diagonal A_ij ~ N(0, 1/n), damping <= 0.01 left out.
Then ||A||_1 = 1 + sqrt(2n/pi) (expected column sums; the max over columns is left out).
- upper_leak: entry (i, j), i < j, is +-t L_ji, so ||triu||_1 = t max_j sum_{i<j} |L_ji|
  = t sqrt(2n/pi) (the last row of L). Exact and linear in t; the dense model gives the norms.
- l_noise: dL = t Z o L. Residual entry (i, j) is t sum_{k <= min(i, j)} (z_ik + z_jk) L_ik L_jk.
  Column 1 has one term: its diagonal is 2 t L_11^2 ~ 2t, and entry i > 1 is t (z_i1 + z_11)
  A_i1, zero or 2 t |A_i1| with probability 1/2 each, so its column sum is t (2 + sqrt(2n/pi)).
  A late column sums many terms of size 1/n: Gaussian entries of sd t sqrt(2/n)
  (sum_k L_ik^2 L_jk^2 = 1/n), column sum 2 t sqrt(n/pi); its diagonal, of sd 2 t sqrt(3/n),
  is left out. ||residual||_1 = t max(2 + sqrt(2n/pi), 2 sqrt(n/pi)), the late column from
  n = 37 on. Also left out: the max over columns (raises the norm), and in the late column the
  entries that one term dominates (small i, L_ii ~ 1), whose mean size is below the Gaussian's
  by up to sqrt(2) (lowers it); net within 10% at n = 256, 512 (tests/test_cholesky.py).
- precision: the same with z replaced by the rounding error, rms t sqrt(1 / (8 ln 2)).
The float32 residual of the correct L (its rounding and the checker's float32 product) is
left out of every model.

The eigh checker (adapters/eigh.py) has four tolerances: sort 100, eigen 200, orth 100 and
recon 400, each times n eps32. Recon is never the first to reject a defect here. Dense model, the
organizers' "dense" case at cond 0: A = (X + X^T) / 2, X Gaussian, so off-diagonal entries are
N(0, 1/2), ||A||_1 = n / sqrt(pi), |w|max = sqrt(2n) (semicircle edge), and the entries of Q are N(0, 1/n),
so ||q_j||_1 = sqrt(2n / pi).
- vector_tilt (orth): Q^T Q - I is t at (k, k+1) and (k+1, k) and t^2 at (k+1, k+1), so
  ||.||_1 = t + t^2. Exact for any input; t^2 is left out.
- order_swap (sort): a swapped pair of gap g fails iff g > 100 n eps32 scale, and at dial t
  each matrix swaps the one adjacent pair whose gap is the largest strictly below t scale. The
  swapped gap is nondecreasing in t, so the threshold is the smallest adjacent gap above the
  tolerance over the scale, and 100 n eps32 is a LOWER bound, reached only where such a gap
  exists; with no adjacent gap of the float32 reference values above the tolerance the row is
  always-pass, which says no single adjacent swap is seen, not that every misordering is. Its ratio is taken from
  the rejected end of the bracket, which is above the bound (ratio > 1); the accepted end, and
  so the middle, can fall below it.
- value_noise (eigen): the residual's column j is t z_j w_j q_j, so ||.||_1 = t |w|max ||q||_1
  = 2 n t / sqrt(pi), which is 2 t ||A||_1.
- vector_noise (orth): entry (i, j) of Q^T dQ + dQ^T Q is t sum_k q_ki q_kj (z_ki + z_kj), with
  sd t sqrt(2 / n). The column sum is n sqrt(2/pi) t sqrt(2/n) = 2 t sqrt(n / pi). Its eigen
  residual is about sqrt(5) t ||A||_1, so the eigen test's threshold, 200 n eps32 / sqrt(5), is
  above the orth threshold, 50 n eps32 sqrt(pi / n), for every n: the orth test rejects first.
- precision (orth): vector_noise with z replaced by the rounding error, of rms ROUND_RMS t. Rounding
  w is a value_noise of the same rms, whose threshold is larger.
- input_precision (eigen): Q', w' are exact for A + dA, so A Q' - Q' diag(w') = -dA Q'. Its
  entries have sd ROUND_RMS t / sqrt(2), so ||.||_1 = n ROUND_RMS t / sqrt(pi) = ROUND_RMS t ||A||_1.
  The recon residual is ||dA||_1 = ROUND_MEAN t ||A||_1 against a tolerance twice as large.
The maxima over columns and over the batch are left out, as above.
The measured / predicted ratio is what these first-order models leave out.
"""
import math

from tolerance_map.adapters import cholesky, eigh, qr_v2

EPS32 = 2.0**-23
FACTOR_RTOL, ORTH_RTOL = 20.0, 100.0
TRI_RTOL, RECON_RTOL = 8.0, 20.0
SORT_RTOL, EIGEN_RTOL, EIGH_ORTH_RTOL = 100.0, 200.0, 100.0
EULER_GAMMA = 0.5772156649015329
# Rounding to k significand bits, t = 2**-k, mantissa log-uniform on [1, 2): the relative
# error is t U / M, U uniform on (-1, 1). Its rms is t sqrt(E[1/M^2] / 3) = t sqrt(1 / (8 ln 2)),
# its mean size t E[1/M] / 2 = t / (4 ln 2).
ROUND_RMS, ROUND_MEAN = math.sqrt(1 / (8 * math.log(2))), 1 / (4 * math.log(2))


def _dense_a1(n):  # ||A||_1 / A_jj of the dense Cholesky model
    return 1 + math.sqrt(2 * n / math.pi)


def _dense_l_noise(n):  # ||L dL^T + dL L^T||_1 / (t ||A||_1) in the dense Cholesky model
    return max(2 + math.sqrt(2 * n / math.pi), 2 * math.sqrt(n / math.pi)) / _dense_a1(n)


def _tau_scale(n):  # ||Q'^T Q' - I||_1 / t for tau -> (1 + t) tau
    return 2 * math.sqrt(2 / math.pi) * (math.pi / 2 + 1) * math.sqrt(n)


# The generator inputs a model covers, as (case, cond) pairs; None matches any value.
# QR: the column scaling of cond > 0 leaves Q, and so every orthogonality model, unchanged;
# it scales dA with A (input_precision) but breaks ||R||_1 ~ ||A||_1 (r_noise).
# Cholesky: cond only sets the dense case's damping (<= 0.01, left out).
# eigh: cond > 0 scales the dense case two-sided, which the dense model does not cover.
DENSE, DENSE_COND0, EVERY_CASE = (("dense", None),), (("dense", 0),), ((None, None),)

QF, QO = qr_v2.FACTOR_MSG, qr_v2.ORTH_MSG
CT, CR = cholesky.TRI_MSG, cholesky.RECON_MSG
ES, EE, EO = eigh.SORT_MSG, eigh.EIGEN_MSG, eigh.ORTH_MSG
_MODELS = {  # (adapter, defect) -> (the checker test modelled, as the adapter reports it in
    #          rejected_by; its tolerance factor; d||residual||_1 / dt in units of the scale;
    #          the inputs the model covers)
    ("qr_v2", "r_noise"): (QF, FACTOR_RTOL, lambda n: 1.0, DENSE_COND0),
    ("qr_v2", "input_precision"): (QF, FACTOR_RTOL, lambda n: ROUND_RMS, DENSE),
    ("qr_v2", "tau_scale"): (QO, ORTH_RTOL, _tau_scale, DENSE),
    ("qr_v2", "precision"): (QO, ORTH_RTOL, lambda n: _tau_scale(n) / math.sqrt(3), DENSE),
    ("qr_v2", "reflector_noise"): (
        QO, ORTH_RTOL, lambda n: 6 / math.sqrt(math.pi) * (math.log(n) + EULER_GAMMA), DENSE),
    ("cholesky", "upper_leak"): (CT, TRI_RTOL, lambda n: (_dense_a1(n) - 1) / _dense_a1(n), DENSE),
    ("cholesky", "l_noise"): (CR, RECON_RTOL, _dense_l_noise, DENSE),
    ("cholesky", "precision"): (CR, RECON_RTOL, lambda n: ROUND_RMS * _dense_l_noise(n), DENSE),
    ("cholesky", "input_precision"): (CR, RECON_RTOL, lambda n: ROUND_MEAN, DENSE),
    ("eigh", "vector_tilt"): (EO, EIGH_ORTH_RTOL, lambda n: 1.0, EVERY_CASE),
    ("eigh", "order_swap"): (ES, SORT_RTOL, lambda n: 1.0, EVERY_CASE),
    ("eigh", "value_noise"): (EE, EIGEN_RTOL, lambda n: 2.0, DENSE_COND0),
    ("eigh", "vector_noise"): (EO, EIGH_ORTH_RTOL, lambda n: 2 * math.sqrt(n / math.pi), DENSE_COND0),
    ("eigh", "precision"): (
        EO, EIGH_ORTH_RTOL, lambda n: ROUND_RMS * 2 * math.sqrt(n / math.pi), DENSE_COND0),
    ("eigh", "input_precision"): (EE, EIGEN_RTOL, lambda n: ROUND_RMS, DENSE_COND0),
}


LOWER_BOUNDS = {("eigh", "order_swap")}  # predict() is a lower bound on the threshold here


def predict(adapter: str, defect: str, n: int) -> float | None:
    """The threshold t, or None where there is no closed form."""
    if (adapter, defect) not in _MODELS:
        return None
    _, rtol, slope, _ = _MODELS[adapter, defect]
    return rtol * n * EPS32 / slope(n)


def modelled_test(adapter: str, defect: str) -> str | None:
    """The checker test predict() describes. A ratio means something only on a row this test
    rejected; where another test rejects first, the model says nothing about the threshold."""
    model = _MODELS.get((adapter, defect))
    return model and model[0]


def covers(adapter: str, defect: str, case: str, cond: int) -> bool:
    """Whether the model behind predict() applies to this generator input."""
    model, case = _MODELS.get((adapter, defect)), case.lower()  # as the generators read it
    return model is not None and any(c in (None, case) and k in (None, cond) for c, k in model[3])


def coverage(adapter: str, defect: str) -> str:
    """The covered inputs, in words."""
    if (adapter, defect) not in _MODELS:
        return "no closed form"
    return ", ".join(f"{c or 'every case'}{'' if k is None else f' at cond {k}'}"
                     for c, k in _MODELS[adapter, defect][3])
