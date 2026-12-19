# checker-map

How wrong can an answer be before a numerical checker rejects it?

A competition for fast numerical kernels accepts an entry when a computed error is under a tolerance.
checker-map plants a known defect in a correct answer, turns the defect up until the checker rejects it,
and records where that happens. The result is a map: for each problem, kind of defect, matrix family and
size, the largest defect the checker still accepts.

It is run here on the three linear-algebra checkers of the 2026 GPU MODE kernel competitions: batched
QR, Cholesky and symmetric eigendecomposition.

This is a measurement of what each checker admits. It is not a bug report. The organizers chose these
tolerances on purpose, and say so: reduced-precision arithmetic inside a kernel "is legitimately admitted
by these tolerances" (reference-kernels issue #148). The map shows how much room that leaves at each size.
No entry and no entrant is examined or named.

## What it found

All numbers below are from the files in `results/`, each of which names the commit that produced it.

**The room grows with the matrix size, as the tolerances say it should.** Every tolerance is a constant
times n times float32's rounding unit, so the Cholesky checker, which rejects noise on the factor above
about one part in 20,000 for a 32 x 32 matrix, accepts it up to about one part in 570 for 1024 x 1024.
Median over every matrix family tested:

| problem | defect | accepted up to, n = 32 | n = 1024 |
|---|---|---|---|
| Cholesky | relative noise on the factor L | 4.89e-05 | 1.75e-03 |
| eigh | a fraction of one eigenvector mixed into its neighbour | 3.81e-04 | 1.22e-02 |
| QR | the output `(H, tau)` rounded to k significant bits | 16 bits kept | 13 bits kept |
| QR | a correct routine run on an input rounded to k bits | 13 bits kept | 8 bits kept |

(Sources: `results/cholesky/map.md`, `results/eigh/map.md`, `results/eigh_1024/map.md`,
`results/qr_v2/map.md`. For the two rounding rows the map gives the middle of the last accepted and first
rejected dial values: 2.16e-05 and 1.73e-04 for the output, 1.73e-04 and 5.52e-03 for the input.)

The last row is the control an earlier audit used: bfloat16 keeps 8 significant bits. At n = 1024 the
median case accepts it.

**Where a formula can be derived from the tolerance, the measurement follows it.** `predict.py` derives a
threshold for each defect from the checker's own tolerances, states its assumptions, and names the inputs
the model covers. Nothing is fitted. On the covered inputs, measured divided by predicted:

| problem | defect | n = 32 | n = 1024 |
|---|---|---|---|
| QR | noise on R | 1.11 | 1.02 |
| QR | tau scaled by (1 + t) | 0.752 | 0.908 |
| QR | input rounded to k bits | 0.961 | 0.961 |
| Cholesky | noise on L | 0.757 | 0.999 |
| Cholesky | noise above the diagonal | 1.18 | 1.09 |
| eigh | eigenvector mixed into its neighbour | 0.998 | 0.998 |

The predictions cover dense, well-conditioned inputs (each map's header lists exactly which). For the
other matrix families the map gives the measurement alone.

**Three things the search reports as what they are, not as a number:**

- `no-effect`, 160 rows: the defect cannot change that output. QR, 120 rows: for a triangular or diagonal
  input the Householder reflectors are zero, so scaling or noise on them does nothing. Cholesky, 40 rows:
  the factor of a diagonal matrix has nothing below the diagonal to mirror above it.
- `always-pass`, 50 rows, all one eigh defect: swapping two neighbouring eigenpairs cannot be seen by the
  ordering test when their eigenvalues are equal or closer than its tolerance, at any setting of the dial.
- `non-monotone`, 1 row (Cholesky, n = 32): rounding the input to 14 bits makes one nearly singular
  matrix indefinite, and rounding it to 13 bits does not. The checker's verdict follows.
  `verification/a3_cholesky_nonmonotone.log` has the evidence.

## Checked against a published result, and what that check is worth

An independent audit of the competition (Fountoulakis, Melnichenko et al., arXiv 2611.21570; record at
the-numerical-proving-ground/gpumode-kernel-audit-2026) ran one degraded control through the QR checker:
the vendor routine on a bfloat16-rounded input, 1,054 evaluations on an NVIDIA B200. `replay.py`
regenerates those evaluations and compares them with the record.

Run on one NVIDIA T4 with the audit's torch build (`results/replay_t4/replay.md`):

| n | rows | accepted in the record | accepted here |
|---|---|---|---|
| 32 | 150 | 0 | 0 |
| 176 | 150 | 0 | 0 |
| 352 | 150 | 15 | 15 |
| 512 | 150 | 15 | 15 |
| 1024 | 150 | 105 | 105 |
| 2048 | 150 | 146 | 145 |
| 4096 | 150 | 150 | 150 |

Read this table with care. **It is an exact replay only at n = 32.** There, all 150 rows reproduce the
record's residual to every digit. From n = 176 up, only the `diagonal` family matches (its residual does
not depend on the random draws); the other 810 rows differ, and 90 of them are upper-triangular inputs,
for which a different residual can only mean a different input. The organizers' generator draws on the
GPU, and a T4 does not produce the B200's draws. So above n = 32 the table compares the same families,
checker, control and torch build on different matrices. The counts agree to within one. Nine verdicts at
n = 2048 differ row by row; those are different draws near the tolerance. The record's own README says a
replay needs a B200; that run has not been done.

The four rows skipped use the audit's own matrix generator, which is not the organizers'.

## How it relates to earlier work

The method is not ours. Scoring a benchmark's checker by planting faults, and the "tolerance blind band",
are from "Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles" (arXiv 2609.22220),
which studies comparison-against-a-reference checkers on machine-learning operators. Tests built to
resist gaming are the subject of Demmel et al., "How to grade the accuracy of the BLAS"
(arXiv 2609.12307). The audit above showed the effect on this competition with one control per problem.

What differs here: the checkers are residual tests for matrix factorizations; the defect is planted in
the output and turned on a dial; and the result is the acceptance threshold at each size, beside a
derivation of what it should be.

## Run it

Python 3.12 and [uv](https://docs.astral.sh/uv/). The checkers are not in this repository. Clone
gpu-mode/reference-kernels at the commit in `pins.toml` and point at it:

```
git clone https://github.com/gpu-mode/reference-kernels /tmp/refkernels
git -C /tmp/refkernels checkout 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
export CHECKER_MAP_REFKERNELS=/tmp/refkernels
uv sync
uv run pytest -q
uv run python -m checker_map map --adapter cholesky --cases dense --sizes 32 176 --conds 1 --seeds 101 --out /tmp/out
```

Each checker file is loaded only if its sha256 matches `pins.toml`, and nothing else from the checkout is
executed. Their code is under the June 9 Researcher Reciprocity License; none of it is copied here.

`python -m checker_map replay` needs the audit record's `qr/sweep.csv` and, to draw the recorded inputs,
a GPU. `vertex/` holds the container and job used for the T4 run.

## Layout

- `src/checker_map/adapters/`: one small module per checker, and the pinned loader.
- `defects.py`: the defects, each on a dial, each naming the checker test it should trip.
- `search.py`: the threshold search. `predict.py`: the derivations. `report.py`: the map.
- `replay.py`: the comparison with the audit's record.
- `results/`: the maps and the replay. `verification/`: evidence for `VERIFICATION.md`.

See `DESIGN.md` for the parts and `VERIFICATION.md` for what was checked, on which commit, and what was not.
