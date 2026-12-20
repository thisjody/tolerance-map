# Job tm-round6: rename to tolerance-map, and close the open code points

Read `DESIGN.md`, then `VERIFICATION.md` section "Known open points in the code" (points 1 to 13), then
`src/` and `tests/`. This is the last code round before the repository is made public. No measured
threshold is known to be wrong. Each item in part B: a failing test first, shown RED (log under
`verification/red/`, named `r6_<item>.log`), then the fix, one commit per item.

Set up as in `briefs/01_qr_core.md` (uv, Python 3.12, the two pinned inputs cloned to `/tmp/refkernels`
and `/tmp/audit`). NEVER copy any file from either into this repo.

## Part A: rename (first, one commit, no behaviour change)

The project is now **tolerance-map**. Use `git mv`, then edit.

- Package `src/checker_map` becomes `src/tolerance_map`; `python -m checker_map` becomes
  `python -m tolerance_map`; the project name in `pyproject.toml` becomes `tolerance-map`; regenerate
  `uv.lock` with `uv lock` (no dependency may change version: check the diff).
- Environment variables: `CHECKER_MAP_REFKERNELS` becomes `TOLERANCE_MAP_REFKERNELS`,
  `CHECKER_MAP_CODE_COMMIT` becomes `TOLERANCE_MAP_CODE_COMMIT`. No fallback to the old names.
- `vertex/` (Dockerfile, cloudbuild.yaml, job.yaml, replay.sh): image name `tolerance-map-replay`,
  output paths `tolerance-map/...`, the variables above.
- Every mention in `README.md`, `MATH.md`, `DESIGN.md`, `VERIFICATION.md`, `VERIFICATION_PLAN.md`,
  `verification/*.py`, `verification/mutants.md`, `docs/figures/make.py`, tests and comments. The GitHub
  address becomes `github.com/thisjody/tolerance-map`.
- Do NOT edit: `briefs/` (history), `verification/red/*.log`, `verification/*.log`,
  `verification/mutants_run*.json`, anything under `results/`. Those record what ran under the old name.
  Add one line to `VERIFICATION.md` saying so: files made before the rename say `checker_map`.
- The suite must pass after this commit exactly as before it (367 passed, 2 skipped on the build box).

## Part B: the open points

Numbers below are the point numbers in `VERIFICATION.md`.

- **7 and 8 (one mechanism).** A ratio against a prediction is meaningful only when the test the model
  describes is the test that rejected. Give every prediction in `predict.py` the name of the checker test
  it models (the string the adapter reports in `rejected_by`). In `report.py`, a covered row whose
  `rejected_by` is a different test gets no ratio: it is counted and listed in `map.md` as "another test
  rejected first" with that test's name. `map.csv` keeps the raw columns and gains one column saying which
  of the three a row is: `model`, `other_test`, or empty (not covered). Do not narrow `covers()` by hand
  to make the rows disappear.
- **10.** Drop repeated inputs when the grid is built, not when it is summarized. The rule is the one in
  `verification/inputs.py` (`input_key`): read it, then implement the rule in `src/` from the generators'
  behaviour (the conditioning setting the generator actually uses; batch-of-one `mixed`; families that
  ignore the seed). Prefer measuring to listing: where it is cheap, decide that two grid points are the
  same input by hashing the generated tensors, and keep the first. `map.md` states how many grid points
  were dropped as repeats. `verification/inputs.py` stays as an independent check and must then report
  zero repeats on a new map (add a test on a small map).
- **4.** The "(N covered rows)" label counts all covered rows, and says separately how many produced a
  threshold.
- **11.** `replay.md`'s median is `statistics.median`.
- **3.** `replay.md` no longer prints "proves". Fixed text: a differing upper-triangular row indicates a
  different input, assuming the GPU routine leaves a triangular input unreflected (tau exactly zero), as
  LAPACK's does; say that the assumption is checked only where rows match the record exactly.
- **1 and 2 (provenance).**
  - Every header (`map.md`, `map.csv`, `replay.md`) also prints `source hash:` a sha256 over the sorted
    list of (relative path, sha256 of bytes) for the files under `src/tolerance_map` plus `pins.toml`,
    `pyproject.toml` and `uv.lock`, computed from the files that are running. A declared commit can then
    be checked against a measured hash. Add `python -m tolerance_map source-hash` that prints it.
  - The git calls run with `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE` removed from their
    environment. If `git status` fails, the header says `code commit: <sha> (state unknown: git status
    failed)`, never clean.
- **5, 6 and 13 (tests and rough edges).**
  - Without `TOLERANCE_MAP_REFKERNELS`, tests that need the checkout skip with one clear reason; with it
    set to a path that does not exist, collection does not abort: the same tests fail with one clear
    message naming the variable.
  - The provenance tests that make a commit pass `-c commit.gpgsign=false -c user.name=t -c
    user.email=t@example.invalid` and assert something in a real temporary checkout (none may be vacuous
    outside a git checkout).
  - `--out` pointing at an existing non-empty directory is refused unless `--force` is given.
  - The `order_swap` lower-bound ratio is computed from the accepted end of the bracket, so "at least 1"
    is true of the printed number, or the text is changed to match what is printed. Say which you did.
  - The noise used by the noise perturbations must not come from a stream seeded identically to the
    input generator's. First write a test that shows whether today's noise is correlated with the input
    (report the result either way in REPORT.md). Then seed the noise from a value derived from the seed
    and a fixed label, documented in `DESIGN.md`.
- **9.** Correct the two stale comments (`defects.py` on `value_noise` and the ordering test;
  `adapters/eigh.py` on which tests run in float64).
- **12 (thin tests).** Add: `write_map`'s summary columns on rows with unequal values (median, min, max,
  counts, checked by hand in the test); for `tau_scale`, `upper_leak`, `vector_tilt` and `order_swap`, a
  test that the perturbation's size is exactly t in the norm `DESIGN.md` states; and at least two planted
  bugs in `report.py` in `verification/mutants.py`.

## Part C

- Re-run `verification/mutants.py` on the final suite. Update `verification/mutants.md`. A surviving
  mutant gets a test, RED first.
- Update `VERIFICATION.md`'s open-points section: move each closed point to a short "closed in the last
  round" list with one line on how; leave anything you did not close, in its own words. Do not touch the
  numbers quoted in `README.md`, `MATH.md` or `VERIFICATION.md`, and do not edit `verification/docs_check.py`
  beyond the rename: the desk regenerates every result at the final commit and corrects the numbers.
- Smoke only: one small map per adapter into `/tmp/out` (n = 32) to see the new columns. Do not write
  under `results/`. Do not run full maps.
- In every file you leave in the repo, cite a commit by its SUBJECT LINE only, never by sha.

## Rules

- Write `/tmp/job/REPORT.md` EARLY (after part A) and update it after each item, so a timeout loses
  nothing. Commit after each item.
- Never run a command that needs approval: no wildcard or recursive deletes, no `sudo`. If refused, take
  another path and note it.
- Write and edit files with your file tools only. Do not use `git stash`.
- Small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran.
- REPORT.md: per item, what changed and the RED log; the noise-correlation result; the mutant re-run
  summary; suite counts; lines added and removed in `src/` and `tests/`; what you did not do. Then
  `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in one line and
move on; the desk runs both on the patches.
