# Verification

What was checked, on which commit, how, and what was not. The plan this follows was written before any
code (`VERIFICATION_PLAN.md`).

**Code commit: `28bd3cecb9f6800393d214af14a9abb06b18e9a4`.** Nothing under `src/`, `tests/`, `pins.toml`,
`pyproject.toml` or `uv.lock` changes after it. Later commits add `results/`, the figures and their script, the
walkthrough and failing-first logs, a licence, and corrections to `README.md`, `MATH.md`, `DESIGN.md`,
`VERIFICATION_PLAN.md`, this file and `verification/docs_check.py`. Each `map.md` in `results/`
names that commit, read from the git checkout it ran in, and a source hash measured from the files that
ran. `results/replay_t4/replay.md` names the commit too, but there it is the value declared when the
container was built; its source hash is measured, and is the same as the maps'.

The project was called checker-map until the commit "rename to tolerance-map". Files made before the
rename say `checker_map` and `CHECKER_MAP_*`, and are left as they ran: `briefs/`, `verification/red/*.log`,
`verification/*.log`, `verification/mutants_run*.json` and everything under `results/`.

"The desk" below is the author's working session: the author and the AI coding agent he directs. The
build box is the author's own build machine. Each line says where its evidence is. "Desk record" means the evidence is in the build logs and the
desk's notes, not in this repository; take those lines as the author's statement.

## What ran

| check | result | evidence |
|---|---|---|
| Suite | 445 passed, 2 skipped (the two CUDA-device cases; no GPU on that machine), from a fresh clone on the build box of a later commit with the same code | `verification/walkthrough.log`; the agent sandbox's runs are in `verification/mutants.md` |
| Each core test shown to fail when the code is broken | a log per item | `verification/red/` |
| Property test of the search (random monotone thresholds over 12 orders of magnitude: accepted < threshold <= rejected) | passes; fails on the planted break | `tests/test_search.py`, `verification/red/c_accepted_bound_overshoots.log` |
| Planted-bug probe: 20 small bugs, one at a time, full suite each | first run 14 caught, 6 survived; each survivor got a test shown failing on its bug; re-run twice at earlier commits: 20 caught | `verification/mutants.md`, `mutants_run{1,2,3}.json` |
| Planted-bug probe, runs 4 to 6, through the last three code rounds: the 20 and 18 more (`report.py`, the four perturbation sizes, the replay, provenance, the row label) | run 5, the full set, on the code and tests six commits before the code commit: 38 caught, none survived. Two of those six commits change `report.py` and `tests/test_eigh.py` (the row label); run 6 re-ran the seven `report.py` bugs after them: 7 caught. The other 31 were not re-run on the final tests | `verification/mutants.md`, `mutants_run{4,5,6}.json`; run in the agent sandbox |
| Blind review 1, whole tree at an earlier commit | its report listed 10 defects, the most serious being that the GPU run was not an exact replay above n = 32; addressed as the 9 items of `briefs/04_review_fixes.md`, each with a failing test first | the brief and the commits after it; the report itself is desk record |
| Blind review 2, of that fix diff | no measurement error; 9 defects on provenance, replay wording and tests; addressed as `briefs/05_provenance_and_tests.md` | as above |
| Blind review 3, of the last fix round and of the README and this file | no measurement error; 6 code points (closed since, below) and 11 documentation defects (fixed in the README, `DESIGN.md`, this file and the docs check) | the commits after it; the report is desk record |
| Blind review 4, of `MATH.md` and the figures | no wrong number in `results/`; found that the note attributed eigh `value_noise` to the wrong test above n = 176, that the stated range of ratio medians held only at the two tabulated sizes, wrong batch sizes for eigh, and 14 lesser points; fixed in the documents; its two code points were closed in round 6 | the commits after it; the report is desk record |
| Blind review 5, of the corrections after review 4 | two wrong figures in the corrected text (a ratio range and a count of families) and nine imprecisions; fixed | as above |
| Blind review 6, whole code tree at the commit | no bug in the measurement code; found that the maps repeat inputs (the generator clamps the conditioning setting for most families) and that every published summary had counted the repeats, which moved several medians and counts; fixed first in the documents and the docs check by counting distinct inputs (`verification/inputs.py`), then in the map itself in rounds 6 to 8 | the commits after it; the report is desk record |
| Blind review 7, of the distinct-input correction | the rule had missed three kinds of repeated input (two families that are one computation, two families the seed does not change, single-matrix mixed batches); rule extended, numbers recomputed and compared with the reviewer's own | `verification/inputs.py`; the report is desk record |
| Blind review 8, of code round 6 (the rename and the thirteen open points) | no wrong measurement in the maps; found that which label a repeated input kept depended on the order of the grid, that a dropped grid point left no trace in `map.csv`, one misleading label, a refusal on the wrong directory, and weak tests; addressed as `briefs/07_review_of_round_six.md` and `briefs/08_row_label.md`, each item with a failing test first | the briefs and the commits after them; the report is desk record |
| Blind review 9, of rounds 7 and 8, at the code commit | no wrong result: the reviewer could name no command on these grids that prints a wrong number, label or summary; 16 lesser points, grouped below as open items 1 to 9, 11 and 12 | the list below; the report is desk record |
| Security scan (Claude Security plugin, whole repository less `briefs/`, `results/` and the logs, medium effort) at the code commit | no findings; 17 researchers over five components (the package, the adapters, `vertex/`, the verification scripts, the tests), none proposed a candidate. It read the code; it ran nothing. The same scan two rounds earlier also found nothing | desk record |
| Secret scan of the whole history (gitleaks 8.21.2, every commit of every branch) | no leaks | desk record |
| Blind review 10, of these documents after the results were regenerated | no wrong number in `results/` or in the tables; found two stale figures in `MATH.md` 5.2 and 6, that "dense only" was wrong for two eigh perturbations, that the headline range read as more evidence than it is (196 of its 485 rows are an exact identity), overstated sentences on the replay's cause and on the 8-bit control, contradictions in this file, and leftover internal wording; each corrected | the commits after it; the report is desk record |
| Economy review | about 7% of `src/` priced as cuttable at an earlier commit and the firm cuts made; at the code commit, 3 of 1,082 lines of `src/` and 9 of 1,512 of `tests/` priced removable (firm or probable), not taken, since any change to `src/` would re-issue every result | commits; the report is desk record |
| Live run: the audit's degraded QR control on a GPU, at the code commit | 1,050 rows regenerated; exact match with the record at n = 32 (150 of 150); a re-draw above that, with accepted counts by n within one of the record; no non-finite value; row for row the same as the run at the earlier code commit | `results/replay_t4/`; that it ran on a Vertex AI spot NVIDIA T4 from an image built at the commit is desk record |
| Maps, at the code commit | QR (n to 1024, and 2048 at batch 1), Cholesky (n to 1024), eigh (n to 512, and 1024 at batch 1): 886 grid points, 650 distinct inputs, 3,286 rows. The QR (to 1024), Cholesky and eigh (to 512) maps, also run one code round earlier before the label fixes, agree with these in every measured column (2,970 rows; desk record) | `results/` |
| The README's "Run it" steps from a fresh clone | on Linux (Debian, x86-64, 8 cores): clone, pinned checkout of the checkers, `uv sync`, the suite with the checkout variable unset (135 passed, 276 skipped) and set (445 passed, 2 skipped), the small map, the refusal to overwrite it, the docs check | `verification/walkthrough.log`, run at the commit before the one that added the log |
| Docs against results | passed from a fresh clone; shown to fail on planted errors | `verification/docs_check.py`, `verification/red/docs_check_planted.log`; last section |

Reviewers 1 and 2 re-derived prediction formulas from the organizers' tolerance code; reviewer 2 checked
four by algebra and two by simulation and found no fitted constant (desk record).

## Open points in the code

From blind review 9, read at the code commit and not fixed. None changes a number in `results/`.

1. **Replay, non-finite values.** `replay.py` takes the largest residual over a row's chunks with
   Python's `max`, which is order-dependent with NaN: a row whose output is NaN only in a later chunk
   would come out finite, would not be counted as non-finite and would enter the median. `replay.md`'s
   sentence that a non-finite value "never matches, and is counted in its own column" is then too
   strong. Its count of upper-triangular rows that "indicate a different input" would include a
   non-finite row, which is not evidence about the input. Only our side is guarded: a NaN or blank cell
   in the audit's record is not handled. The replay in `results/` has no non-finite value on either
   side, and the test of this behaviour stubs the function that has the gap.
2. **"Clean" means what `git status` says under the user's own git configuration.** With
   `status.showUntrackedFiles=no`, an untracked package directory that shadows a module is not reported;
   `--assume-unchanged` or `--skip-worktree` hides an edit; a stale `.pyc` is outside both git and the
   source hash. In the first two the source hash does change, so a header would contradict itself, but
   nothing compares the two automatically. (From git's documentation, not run.)
3. **Outside a git checkout, the tool recognizes git's English message.** With a localized git, a tree
   unpacked from an archive reports `code commit: unknown (...)` and ignores `TOLERANCE_MAP_CODE_COMMIT`.
   The container is not affected. Some provenance tests assert git's exact English messages and would
   fail under another locale or another git's wording. `unknown (<git's message>)` could put an absolute
   path in a header (git's "dubious ownership" message).
4. **The test commits are isolated from the user's git configuration only on git 2.32 or later**, and
   not from an exported `GIT_TEMPLATE_DIR` or `GIT_CONFIG_COUNT`; on an older git the test of that
   isolation passes without testing it. The README says so.
5. **`map` checks `--out` only if it is a directory.** If `<out>/<adapter>` is an existing regular file,
   or is not writable, the whole grid runs and then the write fails.
6. **The row label also picks the noise.** A noise perturbation is seeded from the label's seed. Where
   the generator ignores the seed (Cholesky `diagonal`), two seeds are one input, measured once with the
   first seed's signs; `--seeds 202 101` would measure it with other signs. The test that reverses the
   grid reverses families and conditioning settings, not seeds.
7. **Repeated grid arguments** (`--cases dense dense`, `--seeds 101 101`, `--sizes 32 32`) are not
   refused: a row can name itself in `same_input_as`, or rows are written twice while the header counts
   them once.
8. **Thin tests.** Every test of grouping and labelling on real inputs needs the checkers' checkout;
   without it two of the planted bugs there are caught by nothing. No test reaches the error raised when
   the generator returns a different input the second time. The noise-seed test recomputes the formula
   instead of pinning a value. One test's name still says inputs are "dropped".
9. **Failing-first logs** (`verification/red/r7_*.log`, `r8_label.log`): they cite commits of the agent
   sandbox's own history, which are not objects in this repository; one of four failures in `r7_1.log`
   is a missing column, not a wrong value; `r7_6.log`'s median test is red only because the table gained
   a column; `r7_7.log` has no section for one of its items. They, and `verification/walkthrough.log`, carry the paths and user name of the machine they ran on.
10. **Two code comments are off** (blind review 10): `predict.py`'s docstring calls the rounding of
    tau a relative error where `MATH.md` 5.1 correctly says absolute, and a comment in `defects.py`
    says the ordering test takes over `value_noise` from n = 352, where the maps show it from 176.
    Changing them would change the source hash every result carries.
11. **The lock file has a macOS wheel for Apple silicon on macOS 14 or later only.**
12. **The replay container declares its commit** instead of reading it from a checkout; the header also
    carries the measured source hash, which can be compared with `python -m tolerance_map source-hash`
    at that commit (the docs check does this for every file in `results/`).

Closed in code rounds 6 to 8 (each with a test shown failing first, logs `verification/red/r6_*.log`,
`r7_*.log`, `r8_label.log`); the numbering is the earlier list's:

1. and 2. Every header carries a `source hash:` measured from the running files (`DESIGN.md`), and
   `map.csv` carries it in a column. `provenance()` runs git without any `GIT_*` variable, reports
   `state unknown` when `git status` fails and `unknown` for a repository git cannot read, and prints a
   declared commit only if it is 7 to 40 hex characters.
3. `replay.md` says a matching row is consistent with the same input, not proof of it, and states the
   LAPACK-like assumption about triangular inputs as an assumption this code does not check.
4. The label counts every covered row and says how many gave a threshold.
5. and 6. Without `TOLERANCE_MAP_REFKERNELS` the checkout tests skip with one reason; set to a wrong
   path they fail and name it; a checker with the wrong hash fails collection. The provenance tests run
   in a real temporary checkout.
7. and 8. Each model names the checker test it describes. A covered row that another test rejected
   first carries no ratio (`compared_with = other_test`); a covered row with no threshold is
   `no_threshold`.
9. Both comments corrected.
10. The map measures each distinct input once: it compares the generated tensors (sha256), records the
    other grid points that gave the same input (`same_input_as`), names per family how many grid points
    were measured under another label, and labels the row by the grid point the most of the
    perturbations have a model covering. `verification/inputs.py` finds no repeat in these maps.
11. `replay.md`'s median is `statistics.median`; a non-finite value of ours is kept out of it (but see
    open point 1).
12. Tests added for the summaries, for the exact size of four perturbations, for the label rule and for
    `input_digest`; the planted-bug probe has 18 more bugs.
13. The test commits are unsigned with a throwaway identity; `map` refuses a non-empty
    `<out>/<adapter>` without `--force`; the noise has its own seeded stream (`DESIGN.md`); the
    `order_swap` ratio, against a lower bound, is taken from the first rejected value, which is above
    the bound (the last accepted value is below it in 48 of the 171 rows).

On the noise stream: before round 6 the noise signs were drawn from a generator seeded like the
organizers' input generator. A test found no linear correlation between those signs and
`torch.Generator(seed)`'s normal draws. That is a narrower statement than "no dependence", and it did
not use the organizers' generator. The noise now has its own seed, and every noise threshold in
`results/` was measured with it; the medians of the accepted values moved by a few percent
from the maps made before (Cholesky `l_noise` at n = 32: 4.91e-05 then, 5.13e-05 now), and some ratio
medians more (the same row at n = 32: 0.757 then, 0.889 now; QR `reflector_noise` at n = 32: 1.19 then,
0.901 now, one row fewer).

## What did not run, and what is not covered

- **The security scan read the code; it ran nothing**, and it left `briefs/`, `results/` and the logs
  out as holding no code. The only outside code this tool executes is the three checker files, each run
  from the exact bytes whose sha256 was just compared with `pins.toml`.
- **No exact replay of the audit above n = 32.** That appears to need the audit's GPU model, an NVIDIA
  B200. That the T4 drew different matrices is inferred from the residuals, not observed, and why is
  not established here.
- **The maps ran on the build box's host, not in its sealed, network-less sandboxes.** The sandbox path
  installs only hash-pinned wheels from PyPI, and the CPU build of PyTorch used here is served from
  PyTorch's own index. The checker files are still pinned by hash.
- **The maps use the CPU random stream**, batch 4 (QR and Cholesky: 2 at n = 1024, QR 1 at 2048; eigh: 2
  at n = 512, 1 at 1024), one or two seeds. They cover
  the same matrix families as the competition, not its exact matrices.
- **Sizes:** no map at n = 4096 (one checker evaluation takes about 6 seconds there on the build box; desk
  record). QR at n = 2048 is in `results/qr_v2_2048/`; eigh stops at 1024.
- **Eigh's 18 LAPACK-style generator cases** are exercised by the tests but are not in the map.
- **The predictions cover dense inputs only**, and for some defects one conditioning setting, except
  eigh `vector_tilt` (exact) and `order_swap` (a lower bound), which cover every family. On covered
  rows, over all sizes: 485 rows where the model's own test rejects
  (ratios 0.451 to 1.52), 22 where another test rejects first (no ratio), and 171 where the
  prediction is only a lower bound (ratios up to 477). The README gives every pair at two sizes.
- **Non-monotone verdicts narrower than the search grid** (4 octaves, then bisection) are not detected.
- **The "Run it" steps were walked on Linux only**, with a warm package cache. macOS and Windows are
  untried.
- **The CUDA-device tests were skipped** where the suite ran. The T4 run exercised `replay.py` only.
- **The planted-bug probe has three bugs in the provenance code** (`verification/mutants.md`), not one
  per line of it.
- **Nothing binds a `map.csv` to the `map.md` beside it** beyond their having been written together and
  carrying the same source hash.
- **Only these three checkers**, at the pinned commit of reference-kernels. Nothing here is a statement
  about any entry's kernel.
- **Citations:** the arXiv identifiers were checked on arxiv.org and the issue text on GitHub by the desk;
  the description of LAPACK's test ratio and threshold in `MATH.md` was read from LAPACK's test sources by
  a reviewer; Higham's theorems were not re-read. None can be checked from this repository.
- **`MATH.md` has been read by an AI reviewer, not yet by a mathematician.** Its derivations are checked
  against the measurements only through the ratios.
- **`verification/a3_cholesky_nonmonotone.log` was made at an earlier code commit**, when the dial still went
  down to 1 bit; the script it reproduces is printed in the log, not kept as a file.

## How it was built

This code was written by AI coding agents directed by the author. The agents' commits carry no AI
attribution line, by instruction in the briefs; the authorship is stated here instead.

A coding-agent job for each of the eight briefs, on a build box ([lid](https://github.com/thisjody/lid)), each in a throwaway
sandbox, each given a written brief (`briefs/`). The desk read every diff, ran the suite on the box, and
merged. Desk record: no credential was in any sandbox, and each job's network log showed 0 blocked
requests, with requests going to the model API, package indexes and GitHub.

## Docs against results

`verification/docs_check.py` recomputes the numbers `README.md` states from the files in `results/`: both
tables as whole rows, the fractions and bit counts in the text, the status counts and which problem each
status belongs to, the replay table and its row counts. It also checks that every result's `.md` names the
code commit and is not marked dirty, and that nothing under `src/`, `tests/`, `pins.toml`,
`pyproject.toml` or `uv.lock` changed after that commit.

- It passes from a fresh clone on the build box (`verification/walkthrough.log`).
- Shown to fail, in a scratch copy of that fresh clone: with five numbers changed in the README and two
  in `MATH.md` it reported each and exited non-zero; with one result's source hash changed it reported
  that file; restored, it passed (`verification/red/docs_check_planted.log`).
- It fails if `verification/inputs.py` finds a repeated input in a map, if a ratio appears on a row not
  marked `compared_with = model` (or the reverse), or if a result's source hash is not that of the code
  in the tree. It checks the headline counts and ranges the README and `MATH.md` state over all sizes,
  and `MATH.md`'s ratio table and predicted thresholds.
- It does not check prose that is not a number, the other numbers in `MATH.md`, the derivations, the
  figures, the citations, this file, `vertex/`, or whether a `map.csv` was produced by the run its
  `map.md` describes.
