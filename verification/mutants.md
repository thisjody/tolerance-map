# Test-gap probe: 20 planted mutants

Each mutant was planted alone, as an exact string replacement, in a scratch `git worktree` of the commit
named below. The full suite ran (`pytest -q tests`), the failing tests were recorded, and the file was
restored with `git checkout`. The harness is `verification/mutants.py`. Its raw output is
`verification/mutants_run1.json` (suite at the commit "REPORT: part A"),
`verification/mutants_run2.json` (suite at the commit "tests: catch the surviving mutants; first
rejection is expects[0]; prediction tests bound the middle") and `verification/mutants_run3.json`
(suite at the commit "small ones: case-insensitive coverage, covered rows and lower bound in map.md, no
replay line in map.md, tau_scale gap at three sizes, mutants.md discrete"). Some wall times in the run 1
and run 2 JSON are inflated because another suite ran alongside.

Run 1: 14 caught, 6 survived. Every survivor changed a result, a verdict or a stated claim, so each got
a test. Each new test is shown RED on its mutant in `verification/red/b_mutantNN.log`. Run 2: 20 caught.
Run 3, on the final suite: 20 caught. Mutant 20's anchor was shortened to
`abs(ours - rec) / rec if rec` because the line around it changed (a recorded 0 that we also get is now
a match); the replacement is the same.

The column on the right is run 3. Since run 2 the shared tests (`test_first_rejection_is_the_named_test`,
`test_refuses_checker_with_wrong_sha256`) moved from the three adapter test files to
`tests/test_adapters.py`, parametrized by adapter; that is why mutant 8 now fails 42 tests, not 36.

| # | where | change | run 1 | run 2 | run 3: caught by (failures) |
|---|---|---|---|---|---|
| 1 | search.py bisect loop | `> RESOLUTION` to `> 2 * RESOLUTION` | caught | caught | test_search `test_planted_threshold_within_one_step[60000.0]`, the property test (2) |
| 2 | search.py bisect | `if ok:` to `if not ok:` | caught | caught | test_adapters `test_first_rejection_is_the_named_test[cholesky-l_noise]` and others (23) |
| 3 | search.py grid | drop `+ [ceiling]` | caught | caught | test_search `test_planted_threshold_within_one_step[60000.0]`, the property test (2) |
| 4 | search.py scan | `any(oks[first_reject:])` to `oks[-1]` | caught | caught | test_search `test_degenerate_checkers_reported_by_name[non_monotone-non-monotone-continuous]` (1) |
| 5 | search.py measure | skip the reference-rejected branch | caught | caught | test_search `test_rejected_reference_is_not_searched` (1) |
| 6 | search.py no-effect check | `dial[-1]` to `dial[0]` | **survived** | caught | test_search `test_no_effect_is_judged_at_the_top_of_the_dial` (1), added after run 1. It changed a status: a discrete defect that acts only at large t was reported `no-effect` instead of `always-pass`. RED: `b_mutant06.log` |
| 7 | search.py identical | byte compare to `torch.equal(a, b)` | **survived** | caught | test_search `test_identical_compares_bits_not_values` (1), added after run 1. It breaks the docstring's claim (-0.0 != 0.0, NaN == NaN) and the bit-identity the t = 0 tests rely on. RED: `b_mutant07.log` |
| 8 | defects.py round_bits | `24 - k` to `23 - k` | caught | caught | test_adapters `test_first_rejection_is_the_named_test[cholesky-precision]` and others (42) |
| 9 | defects.py round_bits | drop `+ lsb` | caught | caught | test_defects `test_round_bits_matches_the_slow_reference[3]` and others (13) |
| 10 | defects.py `_sign_noise` | `manual_seed(seed)` to `manual_seed(0)` | **survived** | caught | test_defects `test_noise_follows_the_seed[l_noise]`, `[upper_leak]` (2), added after run 1. Every seed got the same noise, against "every defect is seeded" (DESIGN.md), and the map's per-seed rows changed. RED: `b_mutant10.log` |
| 11 | defects.py `_relative_noise` | `t` to `2 * t` | caught | caught | test_cholesky `test_prediction_within_2x_and_flat_in_n_on_dense[l_noise]` and the slope tests (4) |
| 12 | defects.py `_relative_noise` | drop the zero guard | caught | caught | test_qr `test_zero_reflectors_are_no_effect_not_always_pass[reflector_noise-diagonal]`, `[...-upper]` (2) |
| 13 | defects.py r_noise | `.triu()` to `.triu(1)` | **survived** | caught | test_defects `test_qr_noise_changes_exactly_its_part_of_h[r_noise-triu]` (1), added after run 1. R's diagonal was never spoiled, which changes every r_noise threshold. RED: `b_mutant13.log` |
| 14 | base.py load_pinned | never refuse on a hash mismatch | caught | caught | test_adapters `test_refuses_checker_with_wrong_sha256[qr_v2]`, `[cholesky]`, `[eigh]`, and `test_wrong_sha256_tests_run_without_the_variable`, which runs those three in a subprocess (4) |
| 15 | base.py load_pinned | exec a second `read_bytes()` | caught | caught | test_adapters `test_executes_the_bytes_it_hashed` (1) |
| 16 | predict.py | QR factor tolerance 20 to 10 | caught | caught | test_qr `test_prediction_within_2x_and_flat_in_n_on_dense[r_noise]` (1) |
| 17 | predict.py | `ROUND_RMS` halved | caught | caught | the three `test_prediction_..._on_dense[precision]`/`[input_precision]` (3) |
| 18 | replay.py | `verdict_agrees` `==` to `!=` | caught | caught | test_qr `test_replay_on_cpu_labels_its_stream` (1) |
| 19 | replay.py | `all(oks)` to `any(oks)` | **survived** | caught | test_qr `test_chunked_and_whole_batch_verdicts_agree`, which since run 1 spoils one matrix of twelve, so chunks disagree (1). A batch with one failing chunk was reported passing. RED: `b_mutant19.log` |
| 20 | replay.py | `rel_diff` divides by ours | **survived** | caught | test_qr `test_rel_diff_is_relative_to_the_record`, added after run 1, and `test_replay_states_per_n_what_it_measured` (2). It changes the rel_diff column and the per-n medians in replay.md. RED: `b_mutant20.log` |

Weak tests fixed in the commit "tests: catch the surviving mutants; first rejection is expects[0];
prediction tests bound the middle":

- `test_first_rejection_is_the_named_test` (all three adapters) now asserts that the rejecting test is
  `expects[0]`, the test expected first on dense input. Before, it accepted any message in `expects`.
  `reflector_noise` now lists (orth, factor): orth rejects it first on dense.
- The Cholesky and eigh prediction tests use the `near_prediction` fixture (`tests/conftest.py`).
  On a continuous dial the geometric middle must be within 2x of the prediction. On a discrete dial
  the prediction must lie within one dial step of the bracket. Before, the bracket ends were bounded,
  which admitted a true threshold up to 4x off on discrete dials.
