# Job ca-fix2: provenance, the replay's wording, three weak tests

Read `DESIGN.md`, then `src/checker_map/` and `tests/`. A blind review of the last fix diff found the
items below. No measured threshold is wrong; these are about what the results say produced them, and
about tests. Small job. Each item in part A: a failing test first, shown RED (log under
`verification/red/`), then the fix, one commit per item.

Set up as in `briefs/01_qr_core.md` (uv, Python 3.12, the two pinned inputs cloned to `/tmp/refkernels`
and `/tmp/audit`, `CHECKER_MAP_REFKERNELS=/tmp/refkernels`). NEVER copy any file from either into this repo.

## Part A

1. **`base.provenance()`** must be right in five situations it now gets wrong:
   - sampled FIRST: both commands call it before any work and before writing anything, and use that
     value in the header (a long map must not report a commit made while it ran);
   - "dirty" only when code is modified: `git status --porcelain -- src pins.toml pyproject.toml uv.lock`,
     so the tool's own output under `results/` never makes it dirty;
   - an enclosing repository is not ours: use the commit only if `git rev-parse --show-toplevel` resolves
     to this repo's root; otherwise it is not a git checkout;
   - no git binary (`OSError`) is "not a git checkout", not a crash after the work is done;
   - when it is not a git checkout and the environment variable `CHECKER_MAP_CODE_COMMIT` is set, report
     `code commit: <value> (from CHECKER_MAP_CODE_COMMIT)`. The GPU image has no `.git`; the desk sets
     this at build time.
   - the checker sha256 in the header is the pin `load_pinned` enforced for the file that ran (load it
     first), not a second read of the file from disk.
2. **The replay's per-n verdict states a cause it has not measured** (`replay.py`). A row whose
   `factor_scaled` equals the record shows the same input; a row that differs can be a different input OR
   the same input through a different build of the vendor routine. And the `diagonal` case matches
   whatever the draws. Change the per-n line to say what was measured: "k of N rows match the record's
   factor_scaled", and report the count separately for rows of the `diagonal` case and all other cases.
   Then one sentence of interpretation, fixed text: an `upper`-case row that differs proves a different
   input (Q is diag(+-1) for a triangular matrix, so its residual depends on the input alone); count
   those and print the count. Treat `ours == recorded` as a match before dividing (a recorded 0).
3. **Three tests that cannot fail or are weaker than they read:**
   - `tests/test_defects.py`, the eigh `input_precision` case of the smallest-dial test: `out` is
     hand-built, so a fresh `eigh` never equals it and the assertion passes even if rounding did nothing.
     Use `eigh.reference(sym)` as `out` there.
   - `tests/test_eigh.py`, the `value_noise` on `repeated` test: assert the ordering message exactly.
   - `tests/test_adapters.py` imports `test_eigh`, which skips at module level without
     `CHECKER_MAP_REFKERNELS`, so the three wrong-hash tests (which build their own fake checkout and
     need no variable) are skipped too. Guard only what needs the checkout.
4. **Remove `organizers = partial(load_pinned, REL_PATH)`** and its imports from the three adapters; tests
   call `load_pinned(module.REL_PATH)`.
5. **Small ones, one commit:** `predict.covers()` compares cases case-insensitively (the generator
   lowercases); `map.md` gives the number of covered rows beside each ratio summary and labels
   `order_swap`'s prediction "lower bound"; `environment()`'s CUDA line about the replay does not belong
   in `map.md`; `predict.py`'s tau_scale docstring quotes the gap between the sum and the closed form at
   n = 32 and 176 as well as 1024; `verification/mutants.md` says "continuous" where it means "discrete".

## Part B

- Re-run `verification/mutants.py` on the final suite (after part A). Update `verification/mutants.md`:
  results, and the test locations that moved. If a mutant now survives, give it a test, RED first.
- Delete `results/smoke/` and `results/eigh_smoke/` (the desk regenerates full results at the final
  commit) and the repo-root `REPORT.md`.
- In every file you leave in the repo, cite a commit by its SUBJECT LINE only, never by sha: your shas do
  not exist once the desk applies the patches. Fix existing citations in `verification/mutants.md`.

## Rules

- Never run a command that needs approval: no wildcard or recursive deletes (remove the two results
  folders with `git rm -r` on the named paths), no `sudo`. If refused, take another path and note it.
- Write and edit files with your file tools only. Do not use `git stash`.
- Small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran.
- Write your report ONLY to `/tmp/job/REPORT.md` (not in the repo): per item, what changed and the RED
  log; the mutant re-run summary; lines added and removed in `src/` and `tests/`; what you did not do.
  Then `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in one line and
move on; the desk runs both on your patches.
