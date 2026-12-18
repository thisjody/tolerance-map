"""Closed-form QR thresholds from the checker's two tolerances, to first order.

The qr_v2 checker rejects when ||triu(H) - Q^T A||_1 > 20 n eps32 ||A||_1 (factor test)
or ||Q^T Q - I||_1 > 100 n eps32 (orthogonality test), eps32 = 2**-23.

- r_noise, input_precision: an error of relative size t in R (or a backward
  error of relative size t in A) gives a factor residual of about t ||A||_1, taking
  ||R||_1 ~ ||A||_1. Threshold: t = 20 n eps32.
- tau_scale, reflector_noise: a reflector I - tau v v^T with tau scaled by (1 + t) has
  ||H^T H - I||_2 = 4t (tau v^T v = 2); summing n such rank-one terms along roughly
  orthogonal directions gives ||Q^T Q - I|| ~ 4t. Threshold: t = 100 n eps32 / 4.
  Relative noise on the reflectors is bounded the same way, and so is rounding
  (precision), which perturbs every tau by up to t relative before R matters.
The measured / predicted ratio is what these first-order models leave out.
"""
EPS32 = 2.0**-23
FACTOR_RTOL, ORTH_RTOL = 20.0, 100.0

_MODEL = {  # defect -> (tolerance factor, first-order constant)
    "r_noise": (FACTOR_RTOL, 1.0),
    "precision": (ORTH_RTOL, 4.0),
    "input_precision": (FACTOR_RTOL, 1.0),
    "tau_scale": (ORTH_RTOL, 4.0),
    "reflector_noise": (ORTH_RTOL, 4.0),
}


def predict(defect: str, n: int) -> float:
    rtol, const = _MODEL[defect]
    return rtol * n * EPS32 / const
