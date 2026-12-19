# Job ca-fix: fixes from the blind review, the test-gap probe, then the economy cuts

Read `DESIGN.md`, `VERIFICATION_PLAN.md`, `pins.toml`, then all of `src/checker_map/` and `tests/`. A blind
review and an economy review of commit 18f9bdf produced the items below. Each one was checked by the desk.

**Hard time limit. Full maps are NOT your job.** Order: part A, part B, part C, part D. After EACH part:
commit, update `REPORT.md` (repo root AND `/tmp/job/REPORT.md`), commit. Then `touch /tmp/job/DONE`. A
finished, reported part is worth more than a started one. Do not regenerate `results/qr_v2`,
`results/cholesky` or `results/replay_t4`; the desk does, at the frozen commit.

Set up as in `briefs/01_qr_core.md` (uv, Python 3.12, the two pinned inputs cloned to `/tmp/refkernels`
and `/tmp/audit`, `CHECKER_MAP_REFKERNELS=/tmp/refkernels`). NEVER copy any file from either into this repo.

## Part A: correctness and claims. Every item: a failing test first, shown RED (log under `verification/red/`), then the fix.

1. **The hash pin does not bind everything that runs** (`adapters/base.py:load_pinned`). The checker file
   does `from task import input_t, output_t`. We put its directory on `sys.path`, so an unhashed `task.py`
   from the checkout executes; and if a module named `task` is already in `sys.modules`, the checker binds
   to that one. Fix: for the duration of the exec, install a stub module `task` holding the two names as
   `typing.TypeVar`s, restore whatever `sys.modules["task"]` was before, and never touch `sys.path`.
   Tests: a checkout whose `task.py` raises on import still loads; a pre-existing `sys.modules["task"]` is
   neither used nor left changed; two adapters load in one process and each checks with its own module;
   the bytes executed are the bytes hashed.
2. **QR `input_precision` prediction is off by about 2.35x** (`predict.py`). The residual is
   `Q^T (A~ - A)`; rounding to k bits gives entries of rms `ROUND_RMS * t`, as the eigh `input_precision`
   line already uses. Use the same slope for QR and Cholesky if the same algebra applies (check Cholesky;
   say what you found). Add `r_noise` and `input_precision` to QR's prediction test.
3. **Two derivations have an unstated shortcut** (`predict.py`). Cholesky `l_noise` adds column 1's
   diagonal term to the generic column's off-diagonal sum; column 1's own off-diagonal sum is
   `t * sqrt(2n/pi)`. QR `tau_scale` uses entry variance `2/m` where it is `2/m - 1/n`; exact integration
   gives `(pi/2 + 1) sqrt(n)`. Re-derive both. Correct the formula if the corrected one is still closed
   form; otherwise keep it and state the approximation and its size. No fitted constants.
4. **`vector_tilt` and `order_swap` build index tensors on the CPU** (`defects.py`): pass the device of the
   tensor they index. Test with a device parameter that runs on CPU and is skipped-if-no-CUDA for cuda.
5. **The "predicted" and "ratio" columns apply a dense-matrix model to every family without saying so**
   (`report.py`, all `map.md`). Give each prediction the set of generator cases its model covers (in
   `predict.py`, next to the formula). `map.csv` keeps `predicted` and `ratio` only on rows the model
   covers (empty elsewhere); `map.md` computes the ratio summary over covered rows and says in its header
   which cases those are. Delete the sentence in `predict.py` claiming measured/predicted is below 1.
6. **Result headers must say what produced them.** `map.md` and `replay.md` headers gain: the code commit
   (`git rev-parse HEAD` of the repo if it is a git checkout, plus "dirty" if the tree is modified; else
   the string "not a git checkout"), the checker file's sha256, and the pinned reference-kernels commit.
7. **The replay must say whether its inputs matched the record** (`replay.py`). On a GPU other than the
   audit's, the generator draws different matrices for n >= 176 (see the correction at the end of
   `results/replay_t4/replay.md`). Add to `replay.md`: per n, how many rows have `factor_scaled` equal to
   the recorded value to 1e-9 relative, and a one-line verdict per n: "same inputs" if all rows match,
   else "different draws". Replace the header's "the audit's stream, if the GPU and torch match" with that
   measured statement. Write `replay.csv` with LF. Test: chunked and whole-batch verdicts agree (use a
   batch larger than `CHUNK` at small n, or lower `CHUNK` through a parameter).
8. **`round_bits` at k = 1 rounds exact ties wrongly, and subnormals are rounded on an absolute grid.**
   Stop the precision dial at 2 bits and say so in the docstring, unless a correct k = 1 is a two-line
   fix. Tests: exact ties to even, zero, negative zero, negatives, a carry into the next binade, overflow
   to inf at the top of the range, k from 2 to 23 against a slow reference written with `math.frexp`.
9. **Small ones, one commit:** `search.py` docstring says a checker that rejects at FLOOR "rejects the
   correct answer too" (false: the reference passed first); `measure` with a discrete defect and no dial
   must raise a clear error, not IndexError; `value_noise` (eigh) can be rejected first by the ordering
   test, so its `expects` names both; `tests/test_eigh.py` calls the loader at import time, so collection
   errors when the env var is unset: skip cleanly instead.

## Part B: the test-gap probe

Plant each mutant below, ONE AT A TIME, run the suite, record caught or survived, restore. Write
`verification/mutants.md`: the table with the result and the test that caught it. For every survivor
that changes a result, a verdict or a stated claim, add a test, show it RED on that mutant, and say so in
the table. A survivor you judge harmless gets one line saying why. (Line numbers are from 18f9bdf; find
the code by what it does.)

| # | where | change |
|---|---|---|
| 1 | search.py bisect loop condition | `> RESOLUTION` to `> 2 * RESOLUTION` |
| 2 | search.py bisect | `if ok:` to `if not ok:` |
| 3 | search.py grid | drop `+ [ceiling]` |
| 4 | search.py scan non-monotone check | `any(oks[first_reject:])` to `oks[-1]` |
| 5 | search.py measure | skip the reference-rejected branch |
| 6 | search.py no-effect check | top of the dial `dial[-1]` to `dial[0]` |
| 7 | search.py identical | byte compare to `torch.equal(a, b)` |
| 8 | defects.py round_bits | `24 - k` to `23 - k` |
| 9 | defects.py round_bits | drop `+ lsb` |
| 10 | defects.py `_sign_noise` | `manual_seed(seed)` to `manual_seed(0)` |
| 11 | defects.py `_relative_noise` | `t` to `2 * t` |
| 12 | defects.py `_relative_noise` | drop the zero guard |
| 13 | defects.py r_noise | `.triu()` to `.triu(1)` |
| 14 | base.py load_pinned | never refuse on a hash mismatch |
| 15 | base.py load_pinned | execute `path.read_bytes()` read a second time instead of the hashed bytes |
| 16 | predict.py | QR factor tolerance 20.0 to 10.0 |
| 17 | predict.py | `ROUND_RMS` halved by changing its constant |
| 18 | replay.py | `verdict_agrees` `==` to `!=` |
| 19 | replay.py | `all(oks)` to `any(oks)` |
| 20 | replay.py | `rel_diff` divides by ours instead of recorded |

Also fix these weak tests found by the review: `test_first_rejection_is_the_named_test[reflector_noise]`
cannot fail because `expects` lists both messages (assert which test rejects at the threshold for the
dense case instead); the Cholesky and eigh prediction tests bound the bracket ends, which admits a true
threshold up to 4x off on discrete dials (bound the geometric middle, and for discrete dials assert the
predicted value lies within one dial step of the bracket).

## Part C: economy cuts in `src/` (behaviour must not change; the tests from A and B pass UNCHANGED)

1. `adapters/base.py`: one `bind(rel_path)` returning `(generate, check)`; the three adapters keep their
   data and `reference()`. Delete the unused `Adapter` Protocol.
2. `defects.py`: hoist the `t == 0` guard into `Defect` (rename the field to `fn`, add `apply`). With the
   guard structural, replace the "bit-identical at t = 0" tests by a test that it is structural (one
   test) plus, for every defect, a test that the smallest dial value CHANGES the output where it should.
3. `report.py:map_rows`: `itertools.product` for the nested loops, same row order; generate the input and
   the reference once per spec, not once per defect.
4. `__main__.py`: `choices=list(CONTROLS)`.
Report lines removed and added per file. Lines removed must exceed lines added in `src/`.

## Part D: one parametrized `tests/test_adapters.py`

Move the blocks the three adapter test files share (fixture, first-rejection, reference-passes, wrong
hash) into one file parametrized over the adapters. The three files keep only what is specific to them.
Same assertions, same parameters. Do this in its own commit, after part C is green.

Then commit a smoke map for each adapter (n = 32 and 176, one cond, one seed) under `results/smoke/`,
produced by the final code, so the desk can see the new headers and columns.

## Rules

- Never run a command that needs approval: no wildcard or recursive deletes (use a fresh `mktemp -d`), no
  `sudo`. If a command is refused, take another path at once and note it; never wait.
- Write and edit files with your file tools only: no `sed -i`, no shell or Python heredocs that write files.
- Commit in small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran. A number in a doc must come from a file you committed. In REPORT.md cite
  commits by their subject line as well as their sha: your shas change when the desk applies the patches.
- Do not write a README or VERIFICATION.md; the desk writes them.
- `REPORT.md`: per part, what changed, each RED shown with its log path, the mutant table summary,
  lines added and removed in `src/` and `tests/`, what you did not do.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in REPORT.md in
one line and move on; the desk runs both on your patches.
