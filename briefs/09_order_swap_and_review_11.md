# Job tm-round9: order_swap's reach, and the whole-tree review's points

Read `DESIGN.md`, `MATH.md` section 9, then `src/tolerance_map/` and `tests/`. A whole-tree review found
one wrong result and several smaller points. Each item in part A: a failing test first, shown RED (log
under `verification/red/`, named `r9_<item>.log`; it must show the wrong behaviour, not a missing name),
then the fix, one commit per item.

Set up as in `briefs/01_qr_core.md`, with the variable named `TOLERANCE_MAP_REFKERNELS`. NEVER copy any
file from the two pinned inputs into this repo.

## Part A

1. **`order_swap` cannot reach half the adjacent pairs (wrong result).** `defects.order_swap` swaps
   only pairs (2i, 2i+1). A gap between positions 2i+1 and 2i+2 is never swapped at any t, so a row
   reported `always-pass` can be one where the checker WOULD reject a swap the dial never makes (the
   reviewer found this for all 25 `always-pass` rows in `results/eigh*`: e.g. eigh `spectrum` at
   n = 1024 has an adjacent gap of 0.2 at positions 511/512 against a sort tolerance of 0.0122).
   - New definition, per matrix of the batch: at dial t, swap the ONE adjacent pair (k, k+1) whose gap
     is the largest gap strictly below `t * scale` (scale as now, the checker's own
     `max(|w|max, 1)`), Q's columns with it; if no gap is below `t * scale`, change nothing. Ties: the
     lowest k. Then the swapped gap is nondecreasing in t, the verdict is monotone, the threshold is
     the smallest adjacent gap above the sort tolerance divided by scale, and `always-pass` means no
     adjacent gap exceeds the tolerance, which is a statement about the checker.
   - RED test: a matrix whose only gap above the tolerance sits at an odd boundary (positions 1/2 of a
     4x4 with eigenvalues like 0, 1e-9, 1, 1+1e-9): the old code reports always-pass, the new code a
     threshold at that gap. Use the real eigh checker (needs the checkout) and also a unit test on the
     permutation itself without the checkout.
   - Update the `order_swap` docstring, `DESIGN.md`'s size statement for it, and the size test for it
     (tests/: "swaps exactly the pairs with gap < t scale" becomes "swaps exactly the largest such pair").
   - `predict.py`: the lower bound stays `100 n eps32` (in units of the scale); its docstring describes
     the new definition. The ratio stays rejected / bound.
2. **`map.md`'s "measured" column vs "predicted"** (`report.py`). The measured median [min, max] is over
   every family's threshold rows; the predicted value beside it applies only to covered inputs. Split
   it: "measured, all inputs" and "measured, covered" columns (covered = rows with a prediction and a
   threshold), so the predicted column sits next to the measurement it predicts. Test on hand-built
   rows.
3. **The ratio's value is untested.** Add a test that asserts, on hand-built rows, `ratio ==
   sqrt(accepted * rejected) / predicted` for a non-bound model and `rejected / predicted` for the bound.
   Add the mutant `math.sqrt(r.accepted * r.rejected)` -> `r.accepted` to `verification/mutants.py`.
4. **The chunked replay test** (`tests/test_qr.py`, `test_chunked_and_whole_batch_verdicts_agree`):
   put the spoiled matrix in the LAST chunk, and add a case where only the orthogonality test fails, so
   `all(oks)` -> `oks[0]` and `max(fs)` -> `fs[0]` are caught. Add both as mutants.
5. **Replay non-finite** (VERIFICATION open point 1): in `replay.py`, a row whose per-chunk residuals
   contain any non-finite value is non-finite (do not rely on `max` with NaN); a non-finite row is not
   counted among the upper-triangular rows that "indicate a different input"; a non-finite or blank
   value in the RECORD is counted apart too and left out of the median and max (a blank cell must not
   raise). Test through the real `replay_row` path (a fake control that returns NaN only in a later
   chunk), not a stub.
6. **`verification/mutants.py`**: run the suite unmutated first and abort with a clear message if it
   fails; catch `subprocess.TimeoutExpired` per mutant and record it as "timeout" (not caught).
7. **`verification/docs_check.py`**: the "no code changed" check also compares the working tree
   (`git diff --stat CODE_COMMIT -- src tests ...` without `HEAD`, plus untracked files under those
   paths); `next(float(r["predicted"]) ...)` picks a covered row explicitly. Do not change any expected
   number in it.
8. **Small ones, one commit:**
   - `__main__.py`: refuse repeated values in `--cases`, `--conds`, `--seeds`, `--sizes`, `--defects`
     (argparse error, before any work); refuse an unknown case for the adapter before provenance is
     sampled (the adapter's case list; if the generator has no list, say so in REPORT.md and skip).
   - The header prints the case names, not only their count.
   - `predict.py` docstring: the rounding of tau is an absolute error on (-t, t) for tau in [1, 2)
     (as MATH.md 5.1 says), not "relative"; the `vector_noise` sentence compares thresholds, not a
     residual with a threshold.
   - `defects.py`: the module docstring says every dial is a relative size except `order_swap`'s (a gap
     cutoff in units of the scale); the `value_noise` comment says the ordering test rejects first from
     n = 176 on some dense inputs and on all from 352.
   - `verification/inputs.py`: "Three kinds of repeat" -> the number listed; the `distinct()` docstring
     says what its key prefers; item 3's sentence no longer describes runs made before inputs were
     deduplicated.
   - `docs/figures/make.py`: remove the dead `keep` filter; the caption says value_noise's line stops
     where another test rejects first, not where "its model stops".
   - `tests/conftest.py`: rename the helper and the tests named "within_2x" for a discrete defect to say
     what the window is (accepted/2 to 2*rejected), or tighten the window to what the name says; say
     which in REPORT.md.

## Part B

- Re-run `verification/mutants.py` on the final suite, the FULL set (unmutated run first). Update
  `verification/mutants.md`. A survivor gets a test, RED first.
- Smoke: eigh, n = 32 and 176, batch 1 and 4, the full case list, conds 0 2 4, seeds 101 202, all
  defects, into `/tmp/out`: report the `order_swap` statuses by case and n (how many `always-pass`
  remain and in which families), and the new map.md columns for two defects.
- Do not edit `README.md`, `MATH.md`, `VERIFICATION.md` or anything under `results/`: the desk
  regenerates every result and corrects the documents.
- In every file you leave in the repo, cite a commit by its SUBJECT LINE only, never by sha.

## Rules

- Write `/tmp/job/REPORT.md` EARLY and update it after each item. Commit after each item.
- Never run a command that needs approval: no wildcard or recursive deletes, no `sudo`.
- Write and edit files with your file tools only. Do not use `git stash`.
- Small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran.
- REPORT.md: per item, what changed and the RED log; the smoke results; the mutant run; suite counts
  with and without the variable; lines added and removed in `src/` and `tests/`; what you did not do.
  Then `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in one line and
move on; the desk runs both on the patches.
