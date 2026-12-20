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
| Planted-bug probe, run 4, after the last code round: the 20 and 13 more (report.py, the four perturbation sizes, the replay median, provenance) | 33 caught, none survived | `verification/mutants.md`, `mutants_run4.json`; run in the agent sandbox |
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

## Open points in the code

Still open:

- **The lock file has a macOS wheel for Apple silicon on macOS 14 or later only** (from point 13).
- **The replay container still declares its commit** rather than reading it from a checkout (point 1);
  what changed is that the header now also carries a source hash measured from the files that ran, so a
  declared commit can be checked against it (below).

Closed in the last code round (the commits after "rename to tolerance-map"; each with a test shown
failing first, logs `verification/red/r6_*.log`). The maps in `results/` were made before these changes,
so they show the old behaviour where it differs:

1. Declared commit: every header (`map.md`, `replay.md`, a `source_hash` column of `map.csv`) carries a
   `source hash:` measured from the running files (`DESIGN.md`); `python -m tolerance_map source-hash`
   prints it.
2. `provenance()` runs git without `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, and reports
   `(state unknown: git status failed)` instead of clean when `git status` fails.
3. `replay.md` says a differing upper-triangular row indicates a different input, under the stated
   LAPACK-like assumption, checked only where rows match the record exactly.
4. The label counts every covered row and says how many gave a threshold.
5. Without `TOLERANCE_MAP_REFKERNELS` the checkout tests skip with one reason; set to a wrong path, the
   same tests fail with a message naming it, and collection goes on.
6. The provenance tests run in a real temporary checkout and assert its commit exactly.
7. and 8. Each model names the checker test it describes; a covered row another test rejected first gets
   no ratio, is marked `compared_with = other_test` in `map.csv`, and is counted in `map.md` with that
   test. `covers()` is unchanged.
9. Both comments corrected.
10. The map drops a grid point whose generated input is bit-identical to an earlier one's (sha256 of the
    tensors), and `map.md` says how many; `verification/inputs.py` finds no repeat in a map made now
    (a test runs it on a small map).
11. `replay.md`'s median is `statistics.median`.
12. Tests added for `write_map`'s summaries on unequal rows and for the exact size of the four
    perturbations (sizes now stated in `DESIGN.md`); the planted-bug probe has mutants in `report.py`,
    in the four sizes and in the provenance code (`verification/mutants.md`).
13. The test commits pass `commit.gpgsign=false` and a throwaway identity; a non-empty `--out` is refused
    without `--force`; the noise has its own seeded stream (`DESIGN.md`; no correlation with the input
    draws was measurable before, `tests/test_defects.py`); the `order_swap` ratio, against a lower bound,
    is taken from the rejected end of the bracket, which is above the bound by construction (the accepted
    end is not: it falls below the bound in 63 rows of `results/`).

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
- **The planted-bug probe has three bugs in the provenance code** (`verification/mutants.md`), not one
  per line of it.
- **Nothing binds a `map.csv` to the `map.md` beside it** beyond their having been written together and,
  for a map made since the last code round, carrying the same source hash; the maps in `results/` predate it.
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
