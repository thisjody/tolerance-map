# Report: ca-fix

Status: parts A, B, C and D are committed.

## Setup

`uv sync` (Python 3.12, torch 2.16.0+cpu). `/tmp/refkernels` is at 5b8c7e9 and `/tmp/audit` at edb3b47.
The three checker files' sha256 match `pins.toml`. Nothing was copied into the repo. 6 CPUs.
The suite at the start (13ac18b "src HEAD"): 302 passed in 15.13 s.

## Part A: correctness and claims

Each item has a failing test first. Its RED log is under `verification/red/`, and the fix is in the same commit.

| item | commit | RED log | what changed |
|---|---|---|---|
| 1 hash pin | 72deca3 "load_pinned: stub the task module, never touch sys.path" | `a1_task_py_unhashed.log` (2 failed) | `load_pinned` puts a stub `task` module (two `TypeVar`s) in `sys.modules` for the exec, then restores what was there. `sys.path` is not touched. New `tests/test_adapters.py`: a raising `task.py` in the checkout is not run; a planted `sys.modules["task"]` is neither used nor changed; qr_v2 and cholesky load in one process and each checks with its own module; a file that changes after hashing runs the hashed bytes. |
| 2 QR input_precision | 56f76aa "predict: QR input_precision slope is ROUND_RMS; test r_noise and input_precision" | `a2_qr_input_precision_prediction.log` (ratio 2.26 at n = 32 and 512) | The slope is `ROUND_RMS` (the residual is Q^T dA). The QR prediction test now covers all five defects. **Cholesky keeps `ROUND_MEAN`**: its residual is dA itself, not dA rotated by Q^T, so each column sum is a sum of the entries' mean size, not a Gaussian mix with their rms. The docstring says so. |
| 3 derivations | f0fee7d "predict: re-derive tau_scale (pi/2 + 1) and Cholesky l_noise (max of column 1 and a late column)" | `a3_derivation_shortcuts.log` (2 of 3 failed) | Both corrections stay closed form. tau_scale: `2 sqrt(2/pi) (pi/2 + 1) sqrt(n)` (precision is that over sqrt(3)). A new test sums the model's own series at n = 1024 and requires the closed form within 5%; the old constant was 11.8% off. l_noise: `max(2 + sqrt(2n/pi), 2 sqrt(n/pi))` (column 1 vs a late column; the late one wins from n = 37). The docstring names what is left out: the max over columns, and the Gaussian overstatement (up to sqrt(2)) of entries one term dominates. A new test bounds the net error at 10% at n = 256 and 512; the old formula was 10.9% off at 256. |
| 4 devices | bf00445 "defects: build vector_tilt and order_swap index tensors on the output's device" | `a4_index_tensors_on_cpu.log` (2 failed) | `torch.arange(..., device=...)`. The test runs on cpu and `meta` under a `TorchFunctionMode` that refuses ops mixing devices (as CUDA does), plus cuda if available (skipped here). |
| 5 coverage | b196ab3 "predict: each model names the inputs it covers; map gives predicted and ratio only there" | `a5_prediction_on_every_family.log` | Each `_MODELS` entry carries the (case, cond) pairs it covers, with the reasons in a comment. `map.csv` leaves `predicted` and `ratio` empty elsewhere; `map.md` lists the covered inputs per defect in its header, and its ratio summary uses covered rows only. The "measured / predicted < 1" sentence is deleted. |
| 6 provenance | be68f48 "map.md and replay.md headers name the code commit, the checker sha256 and the pinned commit" | `a6_headers_lack_provenance.log` (first an ImportError, then 2 header asserts failing once `provenance()` existed) | `base.provenance(rel_path)`: `git rev-parse HEAD` (+ " dirty" if `git status --porcelain` is non-empty; "not a git checkout" otherwise), the checker file's sha256, and the pinned reference-kernels commit. |
| 7 replay inputs | 4df102e "replay: per-n input match against the record, LF csv, chunk as a parameter" | `a7_replay_input_match.log` (3 failed) | `replay.md` gives, per n, "same inputs" / "different draws" with k of N rows whose factor_scaled matches the record to 1e-9 relative. The CUDA header line no longer says "the audit's stream, if the GPU and torch match". `replay.csv` is LF. `replay_row(chunk=)` is a parameter; a test checks that chunk 5 and chunk 12 give the same result on a batch-12 mixed row. |
| 8 round_bits | 8fdd3e7 "round_bits: k >= 2, subnormals keep k significant bits; dial stops at 2 bits" | `a8_round_bits.log` (23 failed: k = 2..23 on subnormals, and the dial) | The dial is 23..2 bits; `round_bits(x, 1)` raises. A correct k = 1 is not a two-line fix: its tie-to-even bit is the exponent's lowest. Subnormals are scaled by 2**24 into the normal range and back (both exact), so they keep k significant bits like every other value. Tests: random bit patterns over all finite float32 (and extra subnormals) for k = 2..23 against a `math.frexp` reference, ties to even, +-0, negatives, a carry into the next binade, overflow to inf. `test_large_t_is_rejected_by_the_factor_test_which_runs_first` now uses t = 0.25 (k = 2) instead of 0.5. |
| 9 small ones | b131396 "search docstring, discrete defect needs a dial, value_noise names the sort test, eigh tests skip without a checkout" | `a9_small_ones.log` (IndexError; sort rejected value_noise on `repeated`; collection error with the env var unset) | Docstring corrected; `measure` raises `ValueError` for a discrete defect with no dial; `value_noise` expects (eigen, sort); `test_eigh.py` skips at module level without `CHECKER_MAP_REFKERNELS`. |

Suite after part A: 347 passed, 2 skipped (the cuda device params) in 15.99 s.

Lines, 13ac18b..b131396: src/ +155 -60, tests/ +272 -5.

## Part B: the test-gap probe

Commits: 541a7a3 "tests: catch the surviving mutants; first rejection is expects[0]; prediction tests
bound the middle", bfb3718 "verification: mutant table, harness, raw runs and RED logs for the survivors".

The table is in `verification/mutants.md`. Each of the 20 mutants was planted alone in a scratch worktree,
the full suite ran, and the file was restored. Run 1 (the part A suite): 14 caught, 6 survived (6, 7, 10,
13, 19, 20). I judged every survivor as changing a result, a verdict or a stated claim, so none is waved
off as harmless. Each got a test, shown RED on its mutant in `verification/red/b_mutant{06,07,10,13,19,20}.log`.
Run 2 (at 541a7a3): 20 of 20 caught. Raw runs: `verification/mutants_run{1,2}.json`; harness
`verification/mutants.py`.

Weak tests fixed: the first-rejection test asserts `expects[0]` (the test expected first on dense
input), not membership in `expects`, and `reflector_noise` now lists orth first. The Cholesky and eigh
prediction tests bound the geometric middle within 2x on continuous dials, and on discrete dials require
the prediction within one dial step of the bracket (fixture `near_prediction` in `tests/conftest.py`).
These were not shown RED: they are stricter assertions, not fixes for a bug.

Suite at 541a7a3: 354 passed, 2 skipped. Lines, 960d768..bfb3718: src/ +2 -2 (`expects` order and
its comment), tests/ +81 -20.

## Part C: economy cuts

Commits: 094e72c "adapters: one bind(rel_path) for generate and check; drop the Adapter protocol",
3d14354 "defects: the t = 0 guard lives in Defect.apply; test it once, and that the smallest dial value
acts", 26a23ce "map_rows: itertools.product, one input and reference per spec", 116ff7e "replay --target
choices come from CONTROLS".

1. `base.bind(rel_path)` returns `(generate, check)`, loaded and hash-checked on first use. The
   `Adapter` Protocol is gone; the module docstring states the four names an adapter provides. Each
   adapter keeps its data and `reference()`, plus `organizers = partial(load_pinned, REL_PATH)`. I kept
   that one line because the part A and B tests call `adapter.organizers()` and had to pass unchanged.
2. `Defect.fn` holds the defect, and `Defect.apply` returns the output itself at t = 0. The thirteen
   per-function guards are gone. The three `test_t0_is_bit_identical` tests are replaced by
   `test_t0_is_the_output_itself_whatever_the_defect_does` (a defect whose `fn` raises) and
   `test_smallest_dial_value_changes_the_output_where_it_should`, one case per defect of every
   adapter (15). At the smallest dial value (FLOOR, or 23 bits), it checks that the output changes and
   that the part the defect must not touch is bit-identical. `samples()` builds the eigh output with an
   equal eigenvalue pair, so order_swap has something to swap at FLOOR.
3. `map_rows` iterates `itertools.product(zip(sizes, batches), cases, conds, seeds)` in the same
   order. `search.prepare(adapter, spec)` builds the input, the reference and the reference's
   verdict once per spec, and `measure(..., prepared)` reuses them for every defect. `measure`
   without `prepared` behaves as before.
4. `--target` choices are `list(CONTROLS)`.

Behaviour: the suite (tests from A and B unchanged) passes: 355 passed, 2 skipped. I also ran
`map` for each adapter (3 cases, n = 8 and 16, cond 0 and 2, seeds 1 and 2, batch 2) at ab9dc73 and
at 116ff7e. The three `map.csv` files are byte-identical; `map.md` differs only in the commit line.

| file (src/) | added | removed |
|---|---|---|
| `__main__.py` | 2 | 2 |
| `adapters/base.py` | 11 | 12 |
| `adapters/cholesky.py` | 5 | 13 |
| `adapters/eigh.py` | 5 | 13 |
| `adapters/qr_v2.py` | 5 | 13 |
| `defects.py` | 7 | 23 |
| `report.py` | 17 | 21 |
| `search.py` | 11 | 5 |
| **src/ total** | **63** | **102** |

tests/: +48 -40 (test_defects +46 -3; the t = 0 tests and their fixtures removed from the three adapter files).

## Part D: one parametrized `tests/test_adapters.py`

Commit e532756 "tests: one parametrized test_adapters.py for first rejection, reference passes and wrong
hash", after part C was green.

`test_first_rejection_is_the_named_test`, `test_reference_passes` and `test_refuses_checker_with_wrong_sha256`
now live once in `tests/test_adapters.py`, parametrized over the three adapters. The assertions are the
same. The parameters are the same too: each adapter's `SPEC`, `ORGANIZER_SPECS` and `CASE_SPECS` stay in
its own test file, and `test_adapters.py` reads them from there. Collected counts by test, before and
after: first rejection 5 + 4 + 6 = 15, reference passes 62 + 57 + 104 = 223, wrong hash 1 + 1 + 1 = 3.
The shared fixture had nothing left to move: after part C only test_qr.py uses `dense`. Suite:
355 passed, 2 skipped in 17.80 s. With `CHECKER_MAP_REFKERNELS` unset, test_adapters.py and
test_eigh.py skip (2 skipped). tests/: +42 -89.

Smoke maps (da780fe "results/smoke: one small map per adapter from e532756"): `results/smoke/<adapter>/`
for every case of each adapter, n = 32 and 176, cond 0, seed 101, batch 4, produced from a clean tree
at e532756. Each header shows the commit, the checker's sha256 and the pinned commit, and lists the
inputs each model covers. Each took under half a minute here. From `results/smoke/qr_v2/map.md`, input_precision measured / predicted on dense is now 0.961
(n = 32) and 0.699 (n = 176).

## Lines

| range | src/ | tests/ |
|---|---|---|
| part A, 13ac18b..960d768 | +155 -60 | +272 -5 |
| part B, 960d768..ab9dc73 | +2 -2 | +81 -20 |
| part C, ab9dc73..6174bdd | +63 -102 | +48 -40 |
| part D, 6174bdd..e532756 | 0 | +42 -89 |
| total, 13ac18b..e532756 | +213 -157 (809 -> 865 lines) | +426 -137 |

Part A's growth in src/ is `provenance()` (15 lines), the coverage table and its helpers in
predict.py, the re-derivations in its docstring, and replay's per-n input match.

## Not done

- Full maps (the desk runs them). `results/qr_v2`, `results/cholesky`, `results/replay_t4` and
  `results/eigh_smoke` were not regenerated, so their headers and predicted columns are the old ones.
- The replay was not re-run into `results/`. The tests exercise its new per-n lines, and so did one
  uncommitted CPU run at n = 32 against the audit's sweep.csv.
- The cuda device test is skipped here (no GPU).
- `test_round_bits_matches_bfloat16_and_float16` stays in test_qr.py. It is not adapter-specific, but
  part D moved only the shared blocks.
- The scratch worktree used for the mutants is still registered in `.git/worktrees`; removing its
  directory would have been a recursive delete.

## Gate block

`/desk-review` and the claude-security plugin are not available in this sandbox. Tested sha: e532756
(code and tests; suite 355 passed, 2 skipped) and da780fe (adds results/smoke). The report commits follow.

## Process notes

- RED logs are pytest output captured with `tee` or `>`. The mutant RED logs were written by the
  harness. I wrote one empty scratch file in `/tmp/scr` with a shell heredoc before switching to the
  file tools. These files were copied with `cp`: `verification/mutants.py` and the two JSON runs
  (from /tmp/scr), `results/smoke/*` (from a `mktemp -d` output dir), and REPORT.md to /tmp/job.
  No repo source or test file was written by a shell.
- For the part A item 8 RED log I stashed the fix (`git stash push src/checker_map/defects.py`),
  ran the tests and popped it. I also stashed the part C edits while committing part B.
- Running two torch suites at once on 6 CPUs slowed both by more than an order of magnitude. Some
  wall times inside `verification/mutants_run{1,2}.json` are inflated by this. Every suite timing
  quoted above came from a run with nothing alongside it.
