# Job tm-round7: fixes from the independent review of the last round

Read `DESIGN.md`, then `src/tolerance_map/` and `tests/`. An independent reviewer read the last round
(brief 06) and found the items below. No measured threshold is wrong. Small job. Each item in part A: a
failing test first, shown RED (log under `verification/red/`, named `r7_<item>.log`), then the fix, one
commit per item. A RED log must show the behaviour that was wrong (a wrong value, a wrong label, a row
lost), not a missing attribute or column: where the old code lacks the name your test uses, write the
test against behaviour.

Set up as in `briefs/01_qr_core.md`, with the variable now named `TOLERANCE_MAP_REFKERNELS`. NEVER copy
any file from the two pinned inputs into this repo.

## Part A

1. **Repeats: keep the labels, and do not let grid order decide coverage** (`report.map_rows`).
   Today the first grid point with a given input is kept and the others vanish: `--cases mixed dense` at
   batch 1 keeps the row labelled `mixed`, which no model covers, so the prediction and ratio are lost;
   and a family whose every grid point repeats another family's input (eigh `rowscale` at the usual
   conds) disappears from `map.csv` with only a count in the header.
   - Generate every grid point's input first and group grid points by digest; measure once per group.
   - The row's label (case, cond, seed) is the first grid point of the group that a model covers for
     ANY of the defects being run, else the first grid point. The result must not depend on the order
     of `--cases` or `--conds` beyond that documented tie-break; test with the order reversed.
   - `map.csv` gains a column `same_input_as`: the group's other grid points as `case/cond/seed`
     joined by `;` (empty when there are none).
   - `map.md`'s header lists, per case, how many of its grid points were measured under another
     label, and names any case that has no row of its own.
   - Do not hold every input in memory at once if it can be avoided at n = 2048 (digest, then
     regenerate the kept ones), and say in REPORT.md what you did.
2. **`input_digest`** accepts a tensor or a tuple of tensors. For anything else it does not guess from
   `repr`: such an input is never treated as a repeat (document it; the `fake` adapter's `None` input
   must give one row per grid point). Unit tests: dtype, shape, a non-contiguous view against its
   contiguous copy, a tuple against its parts in another order, two tensors differing in one interior
   entry.
3. **`compared_with` says what happened.** Values: `model` (covered, status threshold, rejected by the
   modelled test), `other_test` (covered, status threshold, rejected by another test), `no_threshold`
   (covered, any other status: non-monotone, always-pass, always-fail, no-effect, reference-rejected),
   empty (not covered). `map.md`'s text matches. Replace `r.get("compared_with")` with a plain lookup
   and fix the hand-built test rows instead.
4. **`--out`.** `map` writes to `<out>/<adapter>`; refuse only if THAT directory exists and is
   non-empty (so a second adapter into the same `--out` is allowed, and a second run of the same
   adapter is refused). `replay` keeps its check on `--out`. One sentence in README "Run it".
5. **Provenance.**
   - `provenance(root=...)` and the source hash describe the same tree; the hash is computed once per
     run and passed to both the header and the csv column.
   - The source hash covers the package's `*.py` files and the three root files only (an untracked
     `.DS_Store` must not change it). Add a `.gitattributes` that keeps line endings LF for the hashed
     files, so a Windows checkout gives the same value. Update the shell pipeline in `DESIGN.md` and
     check by hand that it gives the same value.
   - git runs with every `GIT_*` variable removed from its environment except those needed to find the
     binary's own config (keep it simple: drop all names starting with `GIT_`).
   - A repository with no commit, or one git refuses to read, is `code commit: unknown (<git's
     message, one line>)`, not "not a git checkout".
   - `TOLERANCE_MAP_CODE_COMMIT` is reported only if it is 7 to 40 hex characters; otherwise the
     header says the declared value was not a commit id and does not print it.
6. **Replay.** A non-finite `factor_scaled_ours` is counted as differing, reported in its own count,
   and left out of the median and maximum (state how many). `replay.md` and the module docstring say a
   match within `MATCH_RTOL` (print its value) is consistent with the same input, and that the
   triangular-input assumption is not checked by this code.
7. **Tests.**
   - A real eigh `order_swap` row (small n, needs the checkout) whose printed ratio is at least 1.
   - `noise_seed` pinned: assert its value for two seeds, computed in the test from hashlib, and that
     it differs from the seed.
   - Rename `test_noise_is_not_correlated_with_the_input_draws` and its docstring to say exactly what
     it measures (linear correlation of the noise signs with `torch.Generator(seed)`'s `randn` draws)
     and that it does not use the organizers' generator.
   - `tests/test_adapters.py`: the subprocess runs with `PYTEST_ADDOPTS` removed; the "exactly the
     tests that skipped now fail" check covers `test_adapters.py` too.
   - `tests/test_eigh.py`: at collection, catch only the missing-variable and missing-file cases (give
     them their own exception type in `base.py`); a hash mismatch must fail loudly.
   - `make_repo` also sets `GIT_CONFIG_GLOBAL` and `GIT_CONFIG_SYSTEM` to an empty file, so hooks and
     templates from the user's configuration cannot run.
   - RED for the eigh half of the `other_test` rule (a dense n = 352 `value_noise` row must carry no
     ratio): revert the rule in the test's own scratch copy or assert against the pre-rule behaviour,
     and show the failure.
8. **Wording, one commit:** `DESIGN.md` says `map.csv` carries the source hash in a column and
   `replay.csv` carries neither (or add it to `replay.csv`: say which you did); `vertex/replay.sh` line
   3 says "that run belongs on a CPU host" (no machine name); README's sentence that git configuration
   "does not matter" becomes what is true after item 7.

## Part B

- Re-run `verification/mutants.py` on the final suite; update `verification/mutants.md`; a survivor
  gets a test, RED first. Add one mutant for the label choice of item 1.
- Smoke: one small map per adapter into `/tmp/out` (n = 32, the full case list, conds as in brief 06's
  smoke) and one eigh map with `--cases` reversed; report the `same_input_as` and per-case header
  lines, and confirm the measured columns of rows present in both orders are identical.
- Do not edit `README.md`, `MATH.md` or `VERIFICATION.md` beyond the sentences named above, and do not
  edit `verification/docs_check.py` or anything under `results/`: the desk regenerates results and
  corrects the documents.
- In every file you leave in the repo, cite a commit by its SUBJECT LINE only, never by sha.

## Rules

- Write `/tmp/job/REPORT.md` EARLY and update it after each item. Commit after each item.
- Never run a command that needs approval: no wildcard or recursive deletes, no `sudo`. If refused, take
  another path and note it.
- Write and edit files with your file tools only. Do not use `git stash`.
- Small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran.
- REPORT.md: per item, what changed and the RED log; the smoke results; the mutant re-run summary; suite
  counts with and without the variable; lines added and removed in `src/` and `tests/`; what you did
  not do. Then `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in one line and
move on; the desk runs both on the patches.
