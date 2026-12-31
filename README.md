# tolerance-map

An independent audit of the 2026 GPU MODE kernel competitions ran one deliberately degraded answer
through each checker. For QR it was the vendor's routine fed an input rounded to bfloat16, and at
n = 1024 its record has 105 of 150 passing. One control per problem shows whether the checker admits that
one answer, input by input. It does not show how much room the gate leaves, or how that room changes with size.

tolerance-map measures that room. The Cholesky checker accepts noise on its factor at about one part in 19,500 for
a 32 x 32 matrix and about one part in 530 for 1024 x 1024: 36 times the room, where the tolerance grows 32 times.

How wrong can an answer be before a numerical checker rejects it?

A competition for fast numerical kernels accepts an entry when a computed error is under a tolerance.
tolerance-map plants a known defect in a correct answer, turns the defect up until the checker rejects it,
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

## How it fits together

```mermaid
flowchart LR
    pins["pins.toml: commit and sha256 of each checker file"] --> loader
    ref["gpu-mode/reference-kernels, checked out at the pinned commit"] --> loader
    loader["pinned loader: loads a checker only if its hash matches"] --> adapter
    adapter["adapter: generate an input, compute the correct output, run the checker"]
    adapter -->|correct output| defect["defect on a dial t (t = 0 changes nothing)"]
    defect -->|spoiled output| checker["the organizers' checker"]
    checker -->|accept or reject| search["search: scan or bisect t to the last accepted and first rejected value"]
    search -->|next t| defect
    search --> report["report: map.csv and map.md, each distinct input measured once; the room grows with n (Cholesky noise: 5.13e-05 at n = 32, 1.87e-03 at n = 1024)"]
    predict["predict.py: threshold derived from the checker's own tolerances"] --> report
    report --> docs["verification/docs_check.py: recomputes this page's numbers from results/"]
    record["audit record: qr/sweep.csv"] --> replay["replay.py: regenerate and compare row by row (CUDA GPU); exact at n = 32, 150 of 150 rows"]
    adapter --> replay
```

## How it was verified

The code is frozen at `8eea29c`; the commits after it change only results, figures, logs, documents and the docs check.
From a fresh clone on the build box ([lid](https://github.com/thisjody/lid)), the suite gives 469 passed and 2 skipped (the CUDA cases). 41 planted bugs were all
caught on the last full probe run, two commits before the code commit; the last code change has its own
failing-first log. There were 13 blind reviews, and every fix they led to in the tool's code (`src/`)
started with a failing test. A security scan of the code found nothing. `verification/docs_check.py` recomputes this page's
tables and headline counts from `results/`, and fails when one of those is planted wrong. What was checked, on which
commit, and what was not: [`VERIFICATION.md`](VERIFICATION.md).

## Where to start

- This page: what was measured and what came out.
- [`MATH.md`](MATH.md): the acceptance tests and perturbations in symbols, the derivation of every
  predicted threshold, and the two results that are not thresholds. Written to be checked.
- [`VERIFICATION.md`](VERIFICATION.md): what was tested, on which commit, and what was not.
- "Run it", below: the suite and a small map in a few minutes on a laptop CPU.
- "Feedback", at the end: how to send a correction.

## What it found

All numbers below are from the files in `results/`; each `map.md` and `replay.md` there names the commit
that produced it. The
maps were run on a CPU: the organizers' generator then draws the same matrix families as the competition
but not its exact matrices, in batches of 4 (smaller at the largest sizes: 2 at n = 1024 for QR and
Cholesky and at n = 512 for eigh, 1 at n = 1024 for eigh), with one or two seeds per setting.

The grid the maps run over names more inputs than it has: the organizers' generator ignores or clamps
the conditioning setting for most matrix families, ignores the seed for two, and builds two families the
same way. The map generates every grid point's input, measures each distinct input once, and records the
other grid points that produced it (`map.csv`, column `same_input_as`). Over the five maps, 886 grid points give 650 distinct inputs and 3,286 rows,
one row for each defect on each distinct input. Every number on this page is over those rows.

**The room grows with the matrix size, about as the tolerances predict.** Every tolerance is a constant
times n times float32's machine epsilon, so the Cholesky checker, which still accepts noise on the factor
at about one part in 19,500 for a 32 x 32 matrix, accepts it at about one part in 530 for 1024 x 1024:
36 times the room, where the tolerance itself grows 32 times.
The largest defect accepted, median over the distinct inputs of every matrix family tested:

| problem | defect | n = 32 | n = 1024 |
|---|---|---|---|
| Cholesky | relative noise on the factor L | 5.13e-05 | 1.87e-03 |
| eigh | a fraction of one eigenvector mixed into its neighbour | 3.77e-04 | 1.20e-02 |
| QR | the output `(H, tau)` rounded to k significant bits | 16 bits | 13 bits |
| QR | a correct routine run on an input rounded to k bits | 13 bits | 8 bits |

(Sources: `results/cholesky/map.csv`, `results/eigh/map.csv`, `results/eigh_1024/map.csv`,
`results/qr_v2/map.csv`, column `accepted`. The first rejected value is one search step above: at most
4.4% for the noise and tilt rows, one bit fewer for the two rounding rows.)

The last row is the kind of control an earlier audit used: bfloat16 keeps 8 significant bits. At n = 1024
the median case accepts it: 44 of the 50 inputs of this map (batch 2), every family but `band`. The
audit's own record at that size, on its batches of 60, its conditioning settings and the vendor's
float32 routine, has 105 of 150 passing; the two are not the same experiment. At n = 2048 (`results/qr_v2_2048/`, batch 1) the same two rows read 12 bits
and 7 bits.

![Measured and predicted thresholds against n: every defect's threshold grows with n, close to the line derived from the tolerances](docs/figures/thresholds.png)

**Where an estimate can be derived from the tolerance (14 of the 15 defects), the measurement is between
0.45 and 1.52 times it on the dense family, wherever the test the estimate describes is the one that
rejects.** For the
fifteenth, `order_swap`, the derivation gives a lower bound only. `predict.py` derives a threshold for each defect from the
checker's own tolerances, states its assumptions, and names the inputs the model covers. Nothing is
fitted. Measured divided by predicted, as median [min, max] (rows), over the covered rows that the test the
model describes rejected. Measured is the geometric middle of the last accepted and first rejected
values; for `order_swap`, whose prediction is a lower bound, the ratio is the first rejected value over
the bound:

| problem | defect | n = 32 | n = 1024 |
|---|---|---|---|
| QR | precision | 0.758 [0.758, 0.758] (6) | 1.07 [1.07, 1.07] (6) |
| QR | r_noise | 1.11 [1.11, 1.11] (2) | 1.02 [1.02, 1.02] (2) |
| QR | tau_scale | 0.752 [0.739, 0.764] (6) | 0.908 [0.908, 0.908] (6) |
| QR | reflector_noise | 0.901 [0.901, 1.22] (5) | 1.33 [1.29, 1.36] (6) |
| QR | input_precision | 0.961 [0.961, 0.961] (6) | 0.961 [0.961, 0.961] (6) |
| Cholesky | precision | 0.568 [0.568, 0.568] (6) | 0.654 [0.654, 0.654] (6) |
| Cholesky | l_noise | 0.889 [0.812, 0.966] (6) | 1.04 [1.02, 1.08] (6) |
| Cholesky | upper_leak | 1.18 [1.13, 1.28] (6) | 1.07 [1.07, 1.13] (6) |
| Cholesky | input_precision | 0.816 [0.816, 0.816] (5) | 0.816 [0.816, 0.816] (2) |
| eigh | precision | 0.613 [0.613, 0.613] (2) | 0.867 [0.867, 0.867] (1) |
| eigh | value_noise | 1.19 [1.15, 1.24] (2) | another test rejects first (1) |
| eigh | vector_noise | 0.739 [0.707, 0.771] (2) | 0.916 [0.916, 0.916] (1) |
| eigh | vector_tilt | 0.998 [0.998, 0.998] (45) | 0.998 [0.998, 0.998] (16) |
| eigh | order_swap | 1.46 [1.03, 5.24e+03] (45) | 1.66 [1.01, 164] (14) |
| eigh | input_precision | 0.769 [0.769, 0.769] (2) | 0.769 [0.769, 0.769] (1) |

On the 485 covered rows where the test the model describes is the one that rejects, the ratio runs
from 0.451 to 1.52, and the medians by defect and size from 0.451 to 1.33. On 22 covered rows a different
test rejects first, and those carry no ratio. On the 194 `order_swap` rows the prediction is a lower bound
(ratios 1.01 to 5,243).
These counts are over every size measured, not only the two in the table.
Of the 485, 196 are eigh `vector_tilt`, whose prediction is exact by construction (ratios 0.998 to
1.004); the other 289 are all the dense family, and 134 of them are on the one-bit dials, whose ratios
can only fall on a coarse grid. On the continuous dials other than `vector_tilt`, 155 rows, the ratio
runs from 0.707 to 1.38.

The 22 rows are three cases. In each the model says nothing about the threshold, so the map gives the
measurement and names the test that rejected (`map.csv`, `compared_with = other_test`):

- **Cholesky `input_precision`, 15 rows from n = 176 up, at the ill-conditioned settings.** Rounding a
  poorly conditioned input can make it indefinite, so that no Cholesky factor exists, in most of these
  rows well before the residual reaches the tolerance. The checker then rejects on its positive-diagonal
  test (`MATH.md` section 8). At n = 1024 that is 4 of the 6 covered rows.
- **eigh `value_noise`, 6 rows from n = 176 up.** The ordering test rejects before the eigen-equation
  test the model describes (`MATH.md` 5.3): one of the two rows at n = 176 and every row above it.
- **QR `reflector_noise`, 1 row at n = 32.** The factor test rejects just before the orthogonality test
  the model describes; the two thresholds are close for this defect at that size.

The rows counted are those that produced a threshold. Which inputs each
model covers is listed in each map's header: dense inputs only, and for some defects one conditioning
setting only, except eigh `vector_tilt` (exact) and `order_swap` (a lower bound), which cover every
family. For every other matrix family the map gives the measurement alone.

![Measured over predicted, all fifteen pairs: every median sits within a factor of two of 1; eigh order_swap's prediction is a lower bound](docs/figures/ratios.png)

**Three things the search reports as what they are, not as a number:**

- `no-effect`, 120 rows: the defect cannot change that output. QR, 100 rows: for a triangular or diagonal
  input the Householder reflectors are zero, so scaling or noise on them does nothing. Cholesky, 20 rows:
  the factor of a diagonal matrix has nothing below the diagonal to mirror above it. (The n = 2048 QR map
  adds 20 more of the first kind.)
- `always-pass`, 2 rows, both eigh `order_swap` at n = 1024 (the rank-deficient and nearly rank-deficient
  families): no two
  neighbouring eigenvalues there are further apart than the ordering test's tolerance, so swapping any
  neighbouring pair is not seen. Other misorderings can still be.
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
GPU; that the T4 drew different matrices from the audit's B200 is inferred, not observed, since the
record holds residuals, not inputs. So above n = 32 the table compares the same families,
checker, control and torch build on different matrices. The counts agree to within one. Nine verdicts at
n = 2048 differ row by row: eight `band` inputs within about 10% of the tolerance on either side, and one
`mixed` input whose scaled residual moved from 22.2 to 16.2. The record's own README says a
replay needs a B200; that run is next, not done.

The four rows skipped use the audit's own matrix generator, which is not the organizers'.

![Recorded against regenerated residuals by n: on the line at n = 32, scattered around it above that size](docs/figures/replay.png)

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

Python 3.12 and [uv](https://docs.astral.sh/uv/), on Linux x86-64, or on a Mac with Apple silicon and
macOS 14 or later (the lock file has no other macOS build of PyTorch; the Mac path is untried). The checkers are not in this repository. Clone
gpu-mode/reference-kernels at the commit in `pins.toml` and point at it:

```
git clone https://github.com/thisjody/tolerance-map && cd tolerance-map
git clone https://github.com/gpu-mode/reference-kernels /tmp/refkernels
git -C /tmp/refkernels checkout 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
export TOLERANCE_MAP_REFKERNELS=/tmp/refkernels
uv sync
uv run pytest -q
uv run python -m tolerance_map map --adapter cholesky --cases dense --sizes 32 176 --conds 1 --seeds 101 --out /tmp/out
```

The suite takes under a minute on 8 cores (469 passed, 2 skipped: the two GPU cases). The map takes a
few seconds and is written to `/tmp/out/cholesky/map.md` and `map.csv`. A map of another adapter can go
into the same `--out`; a second map of the same adapter there is refused unless you pass `--force`. PyTorch prints a warning that
NumPy is not installed; it is not used. Some tests make a git commit in a temporary directory, with
signing turned off, a throwaway identity, and git's global and system configuration replaced by an empty
file (git 2.32 or later; on an older git, or with `GIT_TEMPLATE_DIR` or `GIT_CONFIG_COUNT` exported, your
own hooks and templates can still run while they are made). The tool's own `git rev-parse` and
`git status` read your configuration as git always does. Without
`TOLERANCE_MAP_REFKERNELS` the tests that need the checkout are skipped; set to a wrong path, they fail
and name it. `verification/walkthrough.log` is these steps run from a fresh clone
on Linux. macOS and Windows have not been tried.

Each checker file is loaded only if its sha256 matches `pins.toml`, and nothing else from the checkout is
executed. Their code is under the June 9 Researcher Reciprocity License. No file of theirs is copied here;
the adapters name their checkers' messages, case names and tolerance constants.

`python -m tolerance_map replay` needs the audit record's `qr/sweep.csv` and a CUDA GPU. On the one GPU tried (a T4)
the n = 32 rows match the record exactly; above that only the `diagonal` rows match, and the record's README says a replay
needs the audit's GPU model, which has not been tried. `vertex/` holds the container and job used for the T4 run.

## Layout

- `src/tolerance_map/adapters/`: one small module per checker, and the pinned loader.
- `src/tolerance_map/defects.py`: the defects, each on a dial, each naming the checker test it should trip.
- `search.py`: the threshold search. `predict.py`: the derivations. `report.py`: the map.
- `replay.py`: the comparison with the audit's record.
- `results/`: the maps and the replay. `verification/`: evidence for `VERIFICATION.md`.
- `docs/figures/`: the figures and the script that draws them from `results/` (and one from a log in
  `verification/`).

See `DESIGN.md` for the parts, `MATH.md` for the derivations and `VERIFICATION.md` for what was
checked, on which commit, and what was not.

A related check, for an AI eval's scorer rather than a numerical checker: [scorer-check](https://github.com/thisjody/scorer-check) tests that a reference attempt
scores high, and that empty, "I don't know", wrong and tampering attempts score low.

The story behind this repo is on epistemic.sh: [tolerance-map](https://epistemic.sh/repos/tolerance-map/). It opens from
[what it can't do](https://epistemic.sh/repos/what-it-cant-do/), which ties this repo to the others.

## Feedback

Corrections are wanted, on the mathematics most of all. `MATH.md` ends with the questions where a
second opinion would help most.

- Open an issue on this repository, one point per issue, citing the section of `MATH.md` or the file
  and line. A one-line "section 5.1, A2 is wrong because ..." is enough.
- If something does not run, paste the command and the output.
- If a statement here reads stronger than its evidence, say which one. That is the most useful kind.

Every correction is fixed with a failing check first where one is possible, and is credited in
`VERIFICATION.md` unless you ask otherwise.
