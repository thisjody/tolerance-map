"""Closed-form QR thresholds from the checker's two tolerances, to first order in t.

The qr_v2 checker rejects when ||triu(H) - Q^T A||_1 > 20 n eps32 ||A||_1 (factor test)
or ||Q^T Q - I||_1 > 100 n eps32 (orthogonality test), eps32 = 2**-23. Both are MATRIX
1-norms (max column sum), which is what the orthogonality models below estimate.

Factor test (r_noise, input_precision): an error of relative size t in R (or a backward
error of relative size t in A) gives a factor residual of about t ||A||_1, taking
||R||_1 ~ ||A||_1. Threshold: t = 20 n eps32.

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
- tau_scale: tau -> (1 + t) tau gives s_i = t (tau v^T v = 2). The entry's sd is
  2 t sqrt(2 / m), m = n - k, so ||E||_1 = sum_m sqrt(2/pi) 2 t sqrt(2/m) = (8 / sqrt(pi)) sqrt(n) t.
- precision: rounding tau (in [1, 2)) to k bits is a relative error uniform on (-t, t),
  t = 2**-k: s_i of random sign with rms t / sqrt(3), the tau_scale estimate divided by
  sqrt(3). The rounding of v adds a reflector_noise-sized term, O(log n) not O(sqrt n), and is
  left out, as is the rounding of R (factor test), which needs a larger t.
- reflector_noise: v_j -> v_j (1 + t z_j), z_j = +-1, gives s_i = t sum_j z_j (x_j/||x||)^2,
  of sd t sqrt(3 / m) (Gaussian fourth moment). The entry's sd is 3 sqrt(2) t / m, so
  ||E||_1 = (6 / sqrt(pi)) t (ln n + gamma), gamma = Euler's constant (harmonic sum).
Where A1-A2 fail the estimate does not apply: upper and diagonal inputs (no reflectors: the
defect has no effect) and band inputs (short reflectors).
The measured / predicted ratio is what these first-order models leave out.
"""
import math

EPS32 = 2.0**-23
FACTOR_RTOL, ORTH_RTOL = 20.0, 100.0
EULER_GAMMA = 0.5772156649015329

_SLOPE = {  # defect -> (tolerance factor, d||residual||_1 / dt for that test, in units of the scale)
    "r_noise": (FACTOR_RTOL, lambda n: 1.0),
    "input_precision": (FACTOR_RTOL, lambda n: 1.0),
    "tau_scale": (ORTH_RTOL, lambda n: 8 * math.sqrt(n / math.pi)),
    "precision": (ORTH_RTOL, lambda n: 8 * math.sqrt(n / math.pi) / math.sqrt(3)),
    "reflector_noise": (ORTH_RTOL, lambda n: 6 / math.sqrt(math.pi) * (math.log(n) + EULER_GAMMA)),
}


def predict(defect: str, n: int) -> float:
    rtol, slope = _SLOPE[defect]
    return rtol * n * EPS32 / slope(n)
