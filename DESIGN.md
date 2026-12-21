# tolerance-map: design

## What it is

A competition checker accepts an answer when a computed error is under a tolerance. tolerance-map measures
how wrong an answer can be before the checker rejects it, and reports that as a map: for each problem,
matrix family and size, the largest planted defect the checker still accepts.

It is a measurement of what a checker admits. It is not a bug report: the organizers' own files call the eigh gates "intentionally broad" and say
the QR target "is still FP32 accuracy"; a contributor's review on reference-kernels issue #148 reads the
tolerances the same way (reduced-precision inner math "is legitimately admitted by these tolerances").

## Prior work

- Fountoulakis, Melnichenko et al. (nine authors), arXiv 2611.21570, and its record repo
  the-numerical-proving-ground/gpumode-kernel-audit-2026: one degraded control per problem
  (vendor routine on reduced-precision INPUT), 1,054 QR evaluations. The record ships its replay and
  build scripts; the software that searched for failing inputs is not in it.
- "Measuring the Checker", arXiv 2609.22220: checker scoring by planted faults, the "tolerance blind band",
  for allclose-style checkers on ML operators.
- Demmel et al., "How to grade the accuracy of the BLAS", arXiv 2609.12307: tests built to resist gaming.

What differs here is narrow: residual-based linear-algebra checkers, defects planted in the OUTPUT on a
dial, and the per-size acceptance threshold.

## Parts (each replaceable without touching the others)

| part | job | first instance |
|---|---|---|
| `adapters/` | wrap one checker: `generate(spec) -> input`, `reference(input) -> output`, `check(input, output) -> (ok, reason)` | `qr_v2`, `cholesky`, `eigh` (GPU MODE `problems/linalg/*/reference.py`, loaded from a pinned checkout and hash-checked, never copied in); `fake` for the tests |
| `defects.py` | spoil a correct output by a dial `t >= 0`; `t = 0` returns the output unchanged | see below |
| `search.py` | for one (adapter, defect, spec): the largest `t` accepted and the smallest rejected, by bisection on a monotone dial; reports `always-pass`, `always-fail`, `non-monotone`, `no-effect` and `reference-rejected` as such, never as a number | shared |
| `predict.py` | the same threshold derived from the checker's tolerances, with its assumptions stated; "no closed form" where none holds; never a fitted constant | all three adapters |
| `report.py` | the map as CSV plus a short Markdown table: measured, predicted, ratio; grid points whose generated inputs are bit-identical (sha256 of the tensors) are measured once, under the one that the most of the defects run cover (`covers()`; the first of a tie in grid order), and the row names the others (`same_input_as`) | shared |
| `replay.py` | re-run recorded evaluations from the audit's `qr/sweep.csv` and compare verdict and scaled residual row by row | QR degraded control |

The checker source is an input, not part of this repo. `TOLERANCE_MAP_REFKERNELS` points at a checkout of
gpu-mode/reference-kernels at the pinned commit in `pins.toml`; the adapter refuses to run if the checker
file's sha256 differs from the pin.

The headers of `map.md` and `replay.md` name the code commit and a `source hash:`; `map.csv` carries
the source hash in a column, and `replay.csv` carries neither. The source hash is measured from the
files that ran: the sha256 of `sha256sum`-style lines ("digest, two
spaces, path"), sorted by path, for the `*.py` files under `src/tolerance_map` and `pins.toml`,
`pyproject.toml`, `uv.lock`, nothing else (`.gitattributes` keeps them LF on every checkout).
`python -m tolerance_map source-hash` prints it; from a checkout, `(find src/tolerance_map -type f
-name '*.py'; printf '%s\n' pins.toml pyproject.toml uv.lock) | LC_ALL=C sort | xargs sha256sum |
sha256sum` gives the same value. A commit that is only declared (a container has no `.git`) can be
checked against it; a declared value that is not 7 to 40 hex characters is not printed.

## Adapters and their defects

Every defect is seeded, returns the output bit-identical at `t = 0`, and names the checker test it is
expected to trip. The noise of the noise defects is a random sign from `torch.Generator` seeded with
`noise_seed(seed)`: the first 8 bytes, big-endian, of sha256 of the text `tolerance-map noise <seed>`,
shifted right one bit. The organizers' generators seed their own `torch.Generator` with `seed` itself,
so the noise does not come from the stream that drew the input. (Before this, it did. A test found no
linear correlation between the noise signs and `torch.Generator(seed)`'s normal draws,
`tests/test_defects.py`; that is narrower than no dependence, and it does not use the organizers'
generator.) A defect that cannot change an output (for example noise on reflectors that are all
zero) is reported `no-effect`, never `always-pass`.

**QR** (`qr_v2`; output `(H, tau)`, Householder form; tolerances 20 n eps32 on the factor residual and
100 n eps32 on orthogonality). The checker rebuilds Q from `(H, tau)`, so Q is orthogonal by construction
unless `tau` or the reflector part of H is damaged.

1. `precision(bits)`: round H and tau to k significand bits. Discrete dial.
2. `r_noise(t)`: relative noise on R = triu(H) only. Leaves Q exact; exercises the factor test alone.
3. `tau_scale(t)`: multiply tau by `(1 + t)`, so `|tau' - tau| = t |tau|` entrywise. Exercises the
   orthogonality test.
4. `reflector_noise(t)`: relative noise on the strictly lower part of H.
5. `input_precision(bits)`: the audit's control: the correct routine on a reduced-precision input.

**Cholesky** (`cholesky`; output L; tolerances 20 n eps32 on reconstruction and 8 n eps32 on
triangularity, plus a strictly positive diagonal).

1. `precision(bits)`, 2. `l_noise(t)` on the lower triangle, 3. `upper_leak(t)`: noise above the diagonal
(the triangularity test): entry (i, j), i < j, becomes `+-t L[j, i]`, so `|triu(L', 1)| = t |tril(L, -1)|^T`
entrywise, 4. `input_precision(bits)`.

**Eigendecomposition** (`eigh`; output `(Q, w)`; four tolerances, each times n eps32: ordering 100,
eigen residual 200, orthogonality 100, reconstruction 400).

1. `precision(bits)`, 2. `value_noise(t)` on the eigenvalues, 3. `vector_noise(t)` on the eigenvectors,
4. `vector_tilt(t)`: mix a fraction t of one eigenvector into its neighbour (`q_{k+1} += t q_k` for the
closest pair of each matrix: a change of 2-norm t, every other column untouched), 5. `order_swap(t)`: per matrix, swap
the one adjacent eigenpair `(k, k+1)` whose gap is the largest strictly below `t max(|w|max, 1)`, the
ordering test's scale (the lowest k of a tie; none below, no change), with its eigenvectors; only the
ordering test can see it. The swapped gap is nondecreasing in t, so the threshold is the smallest adjacent
gap above the sort tolerance over the scale, and `always-pass` means no adjacent gap of the float32 reference
eigenvalues exceeds the tolerance: no single adjacent swap is seen, a statement about the checker on that
input, not that it would miss every misordering),
6. `input_precision(bits)`.

## Reference answer

The library routine (`torch.geqrf`, `torch.linalg.cholesky_ex`, `torch.linalg.eigh`) in float64 on the
float32 input, cast to float32. It must pass the checker before any defect is planted; if it does not,
the row is reported `reference-rejected`.

## Two venues

- **GPU (one spot T4):** `replay.py` only. The organizers' generator draws from the CUDA random stream when
  a GPU is present, so the audit's inputs can only be drawn on a GPU, and above n = 32 the one GPU tried
drew different matrices, as far as the residuals show (inferred, not observed; README, "Checked against a
published result").
- **CPU (the author's build box):** the map. Inputs come from the same generator code on the CPU stream: the same
  families, different draws. The map says so.

## Non-goals

No kernel is written, timed or ranked. No entrant is named. No claim about allclose-style checkers.
No dependence on any other tool of the author's.
