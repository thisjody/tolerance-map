# Verification

What was checked, on which commit, how, and what was not. The plan this follows was written before any
code (`VERIFICATION_PLAN.md`).

**Code commit: `5cdb0396139947a3a819a7cf63bceaa50cce5e7e`.** Nothing under `src/`, `tests/`, `pins.toml`,
`pyproject.toml` or `uv.lock` changes after it. Later commits add `results/`, `README.md`, this file,
`verification/docs_check.py` and its logs, `MATH.md`, `docs/figures/`, and wording fixes to `DESIGN.md`. Each `map.md` in `results/`
names that commit, read from the git checkout it ran in. `results/replay_t4/replay.md` names it too, but
there it is the value declared when the container was built, not read from a checkout.

The project was called checker-map until the commit "rename to tolerance-map". Files made before the
rename say `checker_map` and `CHECKER_MAP_*`, and are left as they ran: `briefs/`, `verification/red/*.log`,
`verification/*.log`, `verification/mutants_run*.json` and everything under `results/`.

"The desk" below is the author's working session: the author and the AI coding agent he directs. The
build box is the author's own build machine. Each line says where its evidence is. "Desk record" means the evidence is in the build logs and the
desk's notes, not in this repository; take those lines as the author's statement.

## What ran

| check | result | evidence |
|---|---|---|
| Suite | 367 passed, 2 skipped (the two CUDA-device cases; no GPU on that machine) | `verification/mutants_run3.json` shows the same totals in the agent sandbox; the build-box run at the commit is desk record |
| Each core test shown to fail when the code is broken | a log per item | `verification/red/` |
| Property test of the search (random monotone thresholds over 12 orders of magnitude: accepted < threshold <= rejected) | passes; fails on the planted break | `tests/test_search.py`, `verification/red/c_accepted_bound_overshoots.log` |
| Planted-bug probe: 20 single-line bugs, one at a time, full suite each | first run 14 caught, 6 survived; each survivor got a test shown failing on its bug; re-run twice since, the last on code identical to the commit: 20 caught | `verification/mutants.md`, `mutants_run{1,2,3}.json` |
| Blind review 1, whole tree at an earlier commit | its report listed 10 defects, the most serious being that the GPU run was not an exact replay above n = 32; addressed as the 9 items of `briefs/04_review_fixes.md`, each with a failing test first | the brief and the commits after it; the report itself is desk record |
| Blind review 2, of that fix diff | no measurement error; 9 defects on provenance, replay wording and tests; addressed as `briefs/05_provenance_and_tests.md` | as above |
| Blind review 3, of the last fix round and of the README and this file | no measurement error; 6 code points (open, listed below) and 11 documentation defects (fixed in the README, `DESIGN.md`, this file and the docs check) | the commits after it; the report is desk record |
| Blind review 4, of `MATH.md` and the figures | no wrong number in `results/`; found that the note attributed eigh `value_noise` to the wrong test above n = 176, that the stated range of ratio medians held only at the two tabulated sizes, wrong batch sizes for eigh, and 14 lesser points; fixed in the documents, with points 8 and 9 below left open in the code | the commits after it; the report is desk record |
| Blind review 5, of the corrections after review 4 | two wrong figures in the corrected text (a ratio range and a count of families) and nine imprecisions; fixed | as above |
| Blind review 6, whole code tree at the commit | no bug in the measurement code; found that the maps repeat inputs (the generator clamps the conditioning setting for most families) and that every published summary had counted the repeats, which moved several medians and counts; fixed in the documents and the docs check by counting distinct inputs (`verification/inputs.py`); points 10 to 13 below left open in the code | the commits after it; the report is desk record |
| Blind review 7, of the distinct-input correction | the rule had missed three kinds of repeated input (two families that are one computation, two families the seed does not change, single-matrix mixed batches); rule extended, numbers recomputed and compared with the reviewer's own | `verification/inputs.py`; the report is desk record |
| Economy review | about 7% of `src/` priced as cuttable at an earlier commit and the firm cuts made; a second read at the code commit priced 3 of 888 lines | commits; the report is desk record |
| Live run: the audit's degraded QR control on a GPU | 1,050 rows regenerated; exact match with the record at n = 32 (150 of 150); a re-draw above that, with accepted counts by n within one of the record | `results/replay_t4/`; that it ran on a Vertex AI spot NVIDIA T4 from an image built at the commit is desk record |
| Maps | QR (n to 1024, and 2048 at batch 1), Cholesky (n to 1024), eigh (n to 512, and 1024 at batch 1) | `results/` |
| The README's "Run it" steps from a fresh clone | on Linux (Debian, x86-64, 8 cores): clone, pinned checkout of the checkers, `uv sync`, the suite (367 passed, 2 skipped, 39 s), the small map, the docs check; and the error when the checkout variable is unset | `verification/walkthrough.log`, run at the commit before this one, same code |
| Docs against results | passed from a fresh clone; shown to fail on planted errors | `verification/docs_check.py`, `verification/red/docs_check_planted.log`; last section |

Reviewers 1 and 2 re-derived prediction formulas from the organizers' tolerance code; reviewer 2 checked
four by algebra and two by simulation and found no fitted constant (desk record).

## Known open points in the code (from the blind reviews; not yet fixed)

None changes a number in `results/`. Point 10 changed how those numbers are summarized, and the
summaries in the documents were corrected for it.

1. **The replay's commit is declared, not bound.** The container build takes the commit as an argument
   and only checks it is not empty. A build from a modified tree could carry a clean-looking commit.
2. **`provenance()` trusts `git status` to succeed** and inherits `GIT_DIR`; under a failing index or
   inside another repository's hook it could report a commit as clean, or the wrong repository's commit.
3. **The replay's sentence that a differing upper-triangular row "proves a different input"** assumes the
   GPU QR routine leaves a triangular input unreflected (tau exactly zero), as LAPACK's does. The 15 such
   rows at n = 32 match the record exactly; at larger n the assumption is not checked. The README states
   it as an assumption; `replay.md` still prints "proves".
4. **"(N covered rows)" in each `map.md`** counts covered rows that produced a threshold, not all covered
   rows.
5. **Without `TOLERANCE_MAP_REFKERNELS`, most of `tests/test_qr.py` and all of `tests/test_cholesky.py` error
   instead of skipping.**
6. **One provenance test is vacuous outside a git checkout.**
7. **The coverage label for Cholesky `input_precision` is too wide.** `predict.py` marks the dense family
   at every conditioning setting as covered. From n = 176 up, 15 covered rows at the
   ill-conditioned settings are rejected by the positive-diagonal test: the rounded input stops being
   positive definite before the residual model applies (`MATH.md` section 8), so those rows should not
   carry a ratio. They include the 0.0255 to 0.204 rows at n = 1024.
8. **The eigh `value_noise` model is applied at every n.** It describes the eigen-equation test, which
   rejects first only up to n = 176. From n = 352 the ordering test rejects first (`MATH.md` 5.3) and
   those rows should not carry a ratio against this model.
9. **Two comments in the code are out of date:** `defects.py` says the ordering test trips `value_noise`
   only for equal eigenvalues, and `adapters/eigh.py` says every eigh test runs in float64 (the ordering
   test runs on the float32 eigenvalues).

10. **The maps repeat inputs.** `report.py` takes the full grid over the conditioning setting, and the
    generator maps several settings to the same matrices: 1,190 of the 4,476 rows repeat another row, with
    identical results. The `map.md` files summarize all rows; `README.md`, `MATH.md` and the figures
    count each distinct input once. The fix in code is to drop repeated inputs when the grid is built.
11. **`replay.md`'s "median" column is the upper of the two middle values** of 150, not their mean; it
    differs from the median in the third digit at four sizes. The README does not quote that column.
12. **Thin tests.** `write_map`'s summary columns are tested only on equal values; four perturbations
    (`tau_scale`, `upper_leak`, `vector_tilt`, `order_swap`) have no test that their size is exactly t,
    only that the threshold lands within a factor of two of the prediction; the planted-bug probe has
    no bug in `report.py`. The desk recomputed every row of every `map.md` and of `replay.md` from the
    CSVs in review 6 and they match (desk record).
13. **Rough edges for someone running it.** Three provenance tests make a git commit and will fail or
    prompt where commits must be signed. With the checkout variable set to a wrong path, test
    collection aborts. The lock file has a macOS wheel for Apple silicon on macOS 14 or later only.
    `--out results` would overwrite the committed maps. The noise seed is the generator's seed; that
    the two streams are independent was not checked. `predict.py` says the `order_swap` ratio is at
    least 1; some rows read 0.998 because the ratio uses the middle of the bracket.

## What did not run, and what is not covered

- **No security scan has been run on this code.** Two narrower checks were made by reading: the
  repository and its history hold no credential, cloud project name or private path beyond a user name
  in test logs; and the only outside code executed is the three checker files, each run from the exact
  bytes whose sha256 was just compared with `pins.toml`, with no change to the import path.
- **No exact replay of the audit above n = 32.** That appears to need the audit's GPU model, an NVIDIA
  B200. Why a T4 draws different matrices is not established here.
- **The maps ran on the build box's host, not in its sealed, network-less sandboxes.** The sandbox path
  installs only hash-pinned wheels from PyPI, and the CPU build of PyTorch used here is served from
  PyTorch's own index. The checker files are still pinned by hash.
- **The maps use the CPU random stream**, batch 4 (QR and Cholesky: 2 at n = 1024, QR 1 at 2048; eigh: 2
  at n = 512, 1 at 1024), one or two seeds. They cover
  the same matrix families as the competition, not its exact matrices.
- **Sizes:** no map at n = 4096 (one checker evaluation takes about 6 seconds there on the build box; desk
  record). QR at n = 2048 is in `results/qr_v2_2048/`; eigh stops at 1024.
- **Eigh's 18 LAPACK-style generator cases** are exercised by the tests but are not in the map.
- **The predictions cover dense inputs only**, and for some defects one conditioning setting. On covered
  rows, over all sizes and counting each distinct input once: 487 rows where the model's own test rejects
  (ratios 0.451 to 1.52), 20 where another test rejects first (down to 0.0255), and 171 where the
  prediction is only a lower bound (up to 471). The README gives every pair at two sizes.
- **Non-monotone verdicts narrower than the search grid** (4 octaves, then bisection) are not detected.
- **The "Run it" steps were walked on Linux only**, with a warm package cache. macOS and Windows are
  untried.
- **The CUDA-device tests were skipped** where the suite ran. The T4 run exercised `replay.py` only.
- **The planted-bug probe has no bug in the provenance code**, so it says nothing about that code.
- **Nothing binds a `map.csv` to the `map.md` beside it** beyond their having been written together.
- **Only these three checkers**, at the pinned commit of reference-kernels. Nothing here is a statement
  about any entry's kernel.
- **Citations:** the arXiv identifiers were checked on arxiv.org and the issue text on GitHub by the desk;
  the description of LAPACK's test ratio and threshold in `MATH.md` was read from LAPACK's test sources by
  a reviewer; Higham's theorems were not re-read. None can be checked from this repository.
- **`MATH.md` has been read by an AI reviewer, not yet by a mathematician.** Its derivations are checked
  against the measurements only through the ratios.
- **`verification/a3_cholesky_nonmonotone.log` was made before the code commit**, when the dial still went
  down to 1 bit; the script it reproduces is printed in the log, not kept as a file.

## How it was built

This code was written by AI coding agents directed by the author. The agents' commits carry no AI
attribution line, by instruction in the briefs; the authorship is stated here instead.

Five coding-agent jobs on a build box ([lid](https://github.com/thisjody/lid)), each in a throwaway
sandbox, each given a written brief (`briefs/`). The desk read every diff, ran the suite on the box, and
merged. Desk record: no credential was in any sandbox, and each job's network log showed 0 blocked
requests, with requests going to the model API, package indexes and GitHub.

## Docs against results

`verification/docs_check.py` recomputes the numbers `README.md` states from the files in `results/`: both
tables as whole rows, the fractions and bit counts in the text, the status counts and which problem each
status belongs to, the replay table and its row counts. It also checks that every result's `.md` names the
code commit and is not marked dirty, and that nothing under `src/`, `tests/`, `pins.toml`,
`pyproject.toml` or `uv.lock` changed after that commit.

- An earlier version passed from a fresh clone on the build box (desk record). This version passes on the
  current tree.
- Shown to fail: with three numbers changed in a scratch copy of the README (one ratio's minimum, two
  swapped bit counts, one status count) it reported exactly those three and exited non-zero
  (`verification/red/docs_check_planted.log`).
- It counts each distinct input once and fails if two rows for one input disagree. It checks the headline
  counts and ranges the README and `MATH.md` state over all sizes, and `MATH.md`'s ratio table and
  predicted thresholds, against `results/`, and was shown to
  fail on two planted errors there (`verification/red/docs_check_math_planted.log`).
- It does not check prose that is not a number, the other numbers in `MATH.md`, the derivations, the
  figures, the citations, this file, `vertex/`, or whether a `map.csv` was produced by the run its
  `map.md` describes.
