# checker-map: design

Working name. Private until its gate passes.

## What it is

A competition checker accepts an answer when a computed error is under a tolerance. checker-map measures
how wrong an answer can be before the checker rejects it, and reports that as a map: for each problem,
matrix family and size, the smallest planted defect the checker still accepts.

It is a measurement of what a checker admits. It is not a bug report: GPU MODE's tolerances are deliberate
(reference-kernels issue #148: reduced-precision inner math "is legitimately admitted by these tolerances").

## Prior work (cite, never claim the method)

- Fountoulakis, Mahoney et al., arXiv 2611.21570, and its record repo
  the-numerical-proving-ground/gpumode-kernel-audit-2026: one degraded control per problem
  (vendor routine on reduced-precision INPUT), 1,054 QR evaluations. The search code is not released.
- "Measuring the Checker", arXiv 2609.22220: checker scoring by planted faults, the "tolerance blind band",
  for allclose-style checkers on ML operators.
- Demmel et al., "How to grade the accuracy of the BLAS", arXiv 2609.12307: tests built to resist gaming.

What is new here is narrow: residual-based linear-algebra checkers, defects planted in the OUTPUT on a
dial, and the per-size acceptance threshold.

## Parts (each replaceable without touching the others)

| part | job | first instance |
|---|---|---|
| `adapters/` | wrap one checker: `generate(spec) -> input`, `reference(input) -> output`, `check(input, output) -> (ok, reason)` | `qr_v2` (GPU MODE `problems/linalg/qr_v2/reference.py`, loaded from a pinned checkout, never copied in) |
| `defects/` | spoil a correct output by a dial `t >= 0`; `t = 0` returns the output unchanged | see below |
| `search.py` | for one (adapter, defect, spec): the largest `t` accepted and the smallest rejected, by bisection on a monotone dial; reports non-monotone verdicts instead of hiding them | shared |
| `predict.py` | the same threshold from the checker's closed-form tolerance, where one exists | QR: 20 n eps32, 100 n eps32 |
| `report.py` | the map as CSV plus a short Markdown table: measured, predicted, ratio | shared |
| `replay.py` | re-run recorded evaluations from the audit's `qr/sweep.csv` and compare verdict and scaled residual row by row | QR degraded control |

The checker source is an input, not part of this repo. `CHECKER_MAP_REFKERNELS` points at a checkout of
gpu-mode/reference-kernels at the pinned commit in `pins.toml`; the adapter refuses to run if the checker
file's sha256 differs from the pin.

## Defects for QR (output is `(H, tau)`, Householder form)

The checker rebuilds Q from `(H, tau)`, so Q is orthogonal by construction unless `tau` or the reflector
part of H is damaged. That splits the ladder:

1. `precision(bits)`: round H and tau to a lower-precision float type and back (float16, bfloat16, and a
   generic k-significand-bit rounding). Discrete dial.
2. `r_noise(t)`: add relative noise of size `t` to R = triu(H) only. Leaves Q exact; exercises the factor
   test alone.
3. `tau_scale(t)`: multiply tau by `(1 + t)`. Breaks orthogonality; exercises the orthogonality test.
4. `reflector_noise(t)`: relative noise on the strictly lower part of H. Damages Q and the factor test together.
5. `input_precision(bits)`: the audit's control, for comparison: correct routine on a reduced-precision input.

Noise is seeded. Every defect states which checker test it is expected to trip.

## Reference answer

`torch.geqrf` in float64 on the float32 input, cast to float32. On a GPU the vendor routine in float32 is
also available as a second reference; the two must both pass the checker before any defect is planted.

## Two venues

- **GPU (one spot T4):** `replay.py` only. The organizers' generator draws from the CUDA random stream when
  a GPU is present, so the audit's exact inputs exist only on a GPU.
- **CPU (lid sandboxes):** the map. Inputs come from the same generator code on the CPU stream: the same
  families, different draws. The map says so.

## Non-goals

No kernel is written, timed or ranked. No entrant is named. No claim about allclose-style checkers.
No dependence on judge-kit.
