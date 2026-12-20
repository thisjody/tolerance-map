# checker-map

How wrong can an answer be before a numerical checker rejects it?

A competition for fast numerical kernels accepts an entry when a computed error is under a tolerance.
checker-map plants a known defect in a correct answer, turns the defect up until the checker rejects it,
and records where that happens. The result is a map: for each problem, kind of defect, matrix family and
size, the largest defect the checker still accepts.

It is run here on the three linear-algebra checkers of the 2026 GPU MODE kernel competitions: batched
QR, Cholesky and symmetric eigendecomposition.

This is a measurement of what each checker admits. It is not a bug report. The tolerances are a design
choice, stated in the organizers' own files: the eigh checker's gates are "intentionally broad,
dimension-scaled", to "admit reasonable approximate or low-bit internal strategies"
(`eigh_py/reference.py`), and the QR task allows low-bit work inside a kernel while "the target tolerance
is still FP32 accuracy" (`qr_v2/task.yml`). A contributor's review in their tracker reads the QR
tolerances the same way (issue #148). The map shows how much room those gates leave at each size. No
entry and no entrant is examined or named.

## Where to start

- This page: what was measured and what came out.
- [`MATH.md`](MATH.md): the acceptance tests and perturbations in symbols, the derivation of every
  predicted threshold, and the two results that are not thresholds. Written to be checked.
- [`VERIFICATION.md`](VERIFICATION.md): what was tested, on which commit, and what was not.
- "Run it", below: the suite and a small map in a few minutes on a laptop CPU.
- "Feedback", at the end: how to send a correction.

## What it found

All numbers below are from the files in `results/`, each of which names the commit that produced it. The
maps were run on a CPU: the organizers' generator then draws the same matrix families as the competition
but not its exact matrices, in batches of 4 (smaller at the largest sizes: 2 at n = 1024 for QR and
Cholesky and at n = 512 for eigh, 1 at n = 1024 for eigh), with one or two seeds per setting.

**The room grows with the matrix size, as the tolerances say it should.** Every tolerance is a constant
times n times float32's machine epsilon, so the Cholesky checker, which still accepts noise on the factor
at about one part in 21,000 for a 32 x 32 matrix, accepts it at about one part in 580 for 1024 x 1024.
The largest defect accepted, median over every matrix family tested:

| problem | defect | n = 32 | n = 1024 |
|---|---|---|---|
| Cholesky | relative noise on the factor L | 4.81e-05 | 1.72e-03 |
| eigh | a fraction of one eigenvector mixed into its neighbour | 3.77e-04 | 1.20e-02 |
| QR | the output `(H, tau)` rounded to k significant bits | 16 bits | 13 bits |
| QR | a correct routine run on an input rounded to k bits | 13 bits | 8 bits |

(Sources: `results/cholesky/map.csv`, `results/eigh/map.csv`, `results/eigh_1024/map.csv`,
`results/qr_v2/map.csv`, column `accepted`. The first rejected value is one search step above: at most
4.4% for the two noise rows, one bit fewer for the two rounding rows.)

The last row is the kind of control an earlier audit used: bfloat16 keeps 8 significant bits. At n = 1024
the median case accepts it. At n = 2048 (`results/qr_v2_2048/`, batch 1) the same two rows read 12 bits
and 7 bits.

![Measured and predicted thresholds against n](docs/figures/thresholds.png)

**Where a formula can be derived from the tolerance, the median measurement follows it within about a
factor of two, and not always row by row.** `predict.py` derives a threshold for each defect from the
checker's own tolerances, states its assumptions, and names the inputs the model covers. Nothing is
fitted. Measured divided by predicted on the covered inputs, as median [min, max] (rows):

| problem | defect | n = 32 | n = 1024 |
|---|---|---|---|
| QR | precision | 0.758 [0.758, 0.758] (6) | 1.07 [1.07, 1.07] (6) |
| QR | r_noise | 1.11 [1.11, 1.11] (2) | 1.02 [1.02, 1.02] (2) |
| QR | tau_scale | 0.752 [0.739, 0.764] (6) | 0.908 [0.908, 0.908] (6) |
| QR | reflector_noise | 1.19 [0.941, 1.44] (6) | 1.2 [1.17, 1.24] (6) |
| QR | input_precision | 0.961 [0.961, 0.961] (6) | 0.961 [0.961, 0.961] (6) |
| Cholesky | precision | 0.568 [0.568, 0.568] (8) | 0.654 [0.654, 0.654] (8) |
| Cholesky | l_noise | 0.757 [0.737, 0.812] (8) | 0.999 [0.977, 1.05] (8) |
| Cholesky | upper_leak | 1.18 [1.13, 1.28] (8) | 1.09 [1.07, 1.13] (8) |
| Cholesky | input_precision | 0.816 [0.816, 0.816] (7) | 0.51 [0.0255, 0.816] (8) |
| eigh | precision | 0.613 [0.613, 0.613] (2) | 0.867 [0.867, 0.867] (1) |
| eigh | value_noise | 1.19 [1.15, 1.24] (2) | 0.62 [0.62, 0.62] (1) |
| eigh | vector_noise | 0.796 [0.796, 0.796] (2) | 0.947 [0.947, 0.947] (1) |
| eigh | vector_tilt | 0.998 [0.998, 0.998] (66) | 0.998 [0.998, 0.998] (22) |
| eigh | order_swap | 1.43 [1.02, 44.2] (54) | 1.15 [0.998, 162] (12) |
| eigh | input_precision | 0.769 [0.769, 0.769] (2) | 0.769 [0.769, 0.769] (1) |

Every median is between 0.51 and 1.43 at these two sizes. Over all sizes measured the medians run from
0.451 to 1.43 and single rows from 0.0255 to 471 (the low median is Cholesky `precision` at n = 176; the
high row is `order_swap`, a lower bound). Three rows need reading with care. For Cholesky `input_precision`
the model covers dense inputs at every conditioning setting, and at n = 1024 the worst covered row is at
0.0255 of the prediction: rounding a poorly conditioned input can make it indefinite long before the
residual model says the checker should object. For eigh `order_swap` the prediction is a lower bound, so
its ratio runs high by design. For eigh `value_noise` the model holds up to n = 176; from n = 352 the
ordering test rejects first, which the model does not describe (`MATH.md` 5.3). The rows counted are those that produced a threshold. Which inputs each
model covers is listed in each map's header: dense inputs only, and for some defects one conditioning
setting only. For every other matrix family the map gives the measurement alone.

![Measured over predicted, all fifteen pairs](docs/figures/ratios.png)

**Three things the search reports as what they are, not as a number:**

- `no-effect`, 160 rows: the defect cannot change that output. QR, 120 rows: for a triangular or diagonal
  input the Householder reflectors are zero, so scaling or noise on them does nothing. Cholesky, 40 rows:
  the factor of a diagonal matrix has nothing below the diagonal to mirror above it. (The n = 2048 QR map
  adds 24 more of the first kind.)
- `always-pass`, 50 rows, all one eigh defect: swapping two neighbouring eigenpairs cannot be seen by the
  ordering test when their eigenvalues are equal or closer than its tolerance, at any setting of the dial.
- `non-monotone`, 1 row (Cholesky, n = 32): rounding the input to 14 bits makes one nearly singular
  matrix indefinite, and rounding it to 13 bits does not. The checker's verdict follows.
  `verification/a3_cholesky_nonmonotone.log` has the evidence, and `MATH.md` section 8 the explanation.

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
not depend on the random draws); the other 810 rows differ, and 90 of them are upper-triangular inputs.
A QR routine that leaves a triangular input unreflected, as LAPACK's does, gives such an input a residual
that depends on the input alone, so those rows point to different inputs; the 15 upper-triangular rows at
n = 32 match the record exactly. That the GPU routine behaves this way at larger n is assumed, not
checked. The organizers' generator draws on the
GPU, and a T4 does not produce the B200's draws. So above n = 32 the table compares the same families,
checker, control and torch build on different matrices. The counts agree to within one. Nine verdicts at
n = 2048 differ row by row; those are different draws near the tolerance. The record's own README says a
replay needs a B200; that run has not been done.

The four rows skipped use the audit's own matrix generator, which is not the organizers'.

![Recorded against regenerated residuals by n](docs/figures/replay.png)

## How it relates to earlier work

The method is not new here. Scoring a benchmark's checker by planting faults, and the "tolerance blind band",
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
executed. Their code is under the June 9 Researcher Reciprocity License. No file of theirs is copied here;
the adapters name their checkers' messages, case names and tolerance constants.

`python -m checker_map replay` needs the audit record's `qr/sweep.csv` and a CUDA GPU. Any CUDA GPU draws
the recorded inputs at n = 32; above that, as far as this work can tell, only the audit's model does. `vertex/` holds the container and job used for the T4 run.

## Layout

- `src/checker_map/adapters/`: one small module per checker, and the pinned loader.
- `src/checker_map/defects.py`: the defects, each on a dial, each naming the checker test it should trip.
- `search.py`: the threshold search. `predict.py`: the derivations. `report.py`: the map.
- `replay.py`: the comparison with the audit's record.
- `results/`: the maps and the replay. `verification/`: evidence for `VERIFICATION.md`.
- `docs/figures/`: the figures and the script that draws them from `results/`.

See `DESIGN.md` for the parts, `MATH.md` for the derivations and `VERIFICATION.md` for what was
checked, on which commit, and what was not.

## Feedback

Corrections are wanted, on the mathematics most of all. `MATH.md` ends with the questions where a
second opinion would help most.

- Open an issue on this repository, one point per issue, citing the section of `MATH.md` or the file
  and line. A one-line "section 5.1, A2 is wrong because ..." is enough.
- If something does not run, paste the command and the output.
- If a statement here reads stronger than its evidence, say which one. That is the most useful kind.

Every correction is fixed with a failing check first where one is possible, and is credited in
`VERIFICATION.md` unless you ask otherwise.
