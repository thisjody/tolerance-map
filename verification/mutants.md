# Test-gap probe: 41 planted mutants

Runs 1 to 3 below had mutants 1 to 20. Run 4 adds mutants 21 to 33: 33 caught, none survived. Run 5,
after the review of round six, re-anchors four of them and adds mutants 34 to 38 (section "Run 5" at
the end): 38 caught, none survived. Run 6, after the label rule changed, re-anchors mutant 34 and
re-runs only the seven mutants in `report.py` (section "Run 6"): 7 caught. Run 7, after the whole-tree
review, re-anchors mutants 29 and 37, adds mutants 39 to 41, and runs all 41 after an unmutated run
(section "Run 7"): 41 caught, none survived, no timeout.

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

## Run 4

Suite at the commit "verification: RED log for the thin-test item" (406 passed, 2 skipped without a
mutant), raw output `verification/mutants_run4.json`. Mutant 10's anchor follows the line it plants in,
which became `manual_seed(noise_seed(seed))`; the replacement is the same. Mutant 1's wall time is
inflated: smoke maps ran alongside it. 33 caught, none survived, so no test was added.

New mutants:

| # | where | change |
|---|---|---|
| 21 | report.py `_spread` | median to mean |
| 22 | report.py `write_map` | statuses counted over threshold rows only |
| 23 | report.py `map_rows` | never drop a repeated input |
| 24 | report.py `map_rows` | never mark a row `other_test` |
| 25 | report.py `map_rows` | lower-bound ratio from the accepted end |
| 26 | defects.py `tau_scale` | `(1 + t)` to `(1 + t + t * t)` |
| 27 | defects.py `upper_leak` | `t` to `t * t` |
| 28 | defects.py `vector_tilt` | adds `t q_{k+1}` instead of `t q_k` |
| 29 | defects.py `order_swap` | `< t * scale` to `<=` |
| 30 | replay.py | median back to the upper middle value |
| 31 | adapters/base.py `provenance` | a failing `git status` reads clean |
| 32 | adapters/base.py `provenance` | git inherits `GIT_DIR` and friends |
| 33 | adapters/base.py `source_hash` | `__pycache__` hashed too |

Caught by (failures). Mutants 2, 8, 21, 22 and 25 also fail
`test_checkout_tests_skip_without_the_variable_and_fail_naming_it_on_a_wrong_path`, which runs three
test files in a subprocess and so sees their failures.

| # | run 4: caught by (failures) |
|---|---|
| 1 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 2 | test_adapters `test_first_rejection_is_the_named_test` and others (26) |
| 3 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 4 | test_search `test_degenerate_checkers_reported_by_name` (1) |
| 5 | test_search `test_rejected_reference_is_not_searched` (1) |
| 6 | test_search `test_no_effect_is_judged_at_the_top_of_the_dial` (1) |
| 7 | test_search `test_identical_compares_bits_not_values` (1) |
| 8 | test_adapters `test_first_rejection_is_the_named_test` and others (44) |
| 9 | test_defects `test_round_bits_matches_the_slow_reference`, `test_round_bits_ties_signs_zeros_carry_and_overflow` (13) |
| 10 | test_defects `test_noise_follows_the_seed`, `test_noise_does_not_reuse_the_generators_seeded_stream` (3) |
| 11 | test_cholesky `test_l_noise_residual_slope_matches_the_model`, `test_prediction_within_2x_and_flat_in_n_on_dense` and others (4) |
| 12 | test_qr `test_zero_reflectors_are_no_effect_not_always_pass` (2) |
| 13 | test_defects `test_qr_noise_changes_exactly_its_part_of_h` (1) |
| 14 | test_adapters `test_refuses_checker_with_wrong_sha256`, `test_wrong_sha256_tests_run_without_the_variable` (4) |
| 15 | test_adapters `test_executes_the_bytes_it_hashed` (1) |
| 16 | test_qr `test_prediction_within_2x_and_flat_in_n_on_dense` (1) |
| 17 | the three `test_prediction_..._on_dense[precision]`/`[input_precision]` (3) |
| 18 | test_qr `test_replay_on_cpu_labels_its_stream`, `test_replay_table_median_is_the_median` (2) |
| 19 | test_qr `test_chunked_and_whole_batch_verdicts_agree` (1) |
| 20 | test_qr `test_rel_diff_is_relative_to_the_record`, `test_replay_states_per_n_what_it_measured` (2) |
| 21 | test_qr `test_map_md_summary_columns_on_unequal_rows` (2) |
| 22 | test_qr `test_map_md_summary_columns_on_unequal_rows` (2) |
| 23 | test_cholesky `test_the_map_drops_repeated_inputs_when_the_grid_is_built` (1) |
| 24 | test_cholesky `test_a_covered_row_rejected_by_another_test_gets_no_ratio`, test_eigh `test_value_noise_has_a_ratio_only_where_the_eigen_test_rejects` (2) |
| 25 | test_qr `test_a_lower_bound_ratio_is_at_least_1_as_printed` (2) |
| 26 | test_defects `test_tau_scale_changes_tau_by_exactly_t_relative` (2) |
| 27 | test_defects `test_upper_leak_puts_exactly_t_times_the_mirror_entry_above_the_diagonal`, test_cholesky `test_prediction_within_2x_and_flat_in_n_on_dense` (3) |
| 28 | test_defects `test_vector_tilt_adds_exactly_t_q_k_to_the_closest_pairs_second_vector`, test_eigh `test_prediction_within_2x_on_dense` (3) |
| 29 | test_defects `test_order_swap_swaps_exactly_the_pairs_closer_than_t_scale` (1) |
| 30 | test_qr `test_replay_table_median_is_the_median` (1) |
| 31 | test_adapters `test_provenance_says_state_unknown_when_git_status_fails` (1) |
| 32 | test_adapters `test_provenance_ignores_git_variables_naming_another_repository` (1) |
| 33 | test_adapters `test_source_hash_is_over_the_running_files_and_the_three_root_files` (1) |

## Run 5

Suite at the commit "wording: which result files carry the source hash, replay.sh names no machine,
what git configuration the tests keep out" (445 passed, 2 skipped without a mutant), raw output
`verification/mutants_run5.json`. Mutant 3's wall time is inflated: the smoke maps ran alongside it.
38 caught, none survived, so no test was added for a survivor.

Re-anchored, because the line they plant in changed this round (the intent is the same):

| # | now |
|---|---|
| 23 | report.py `map_rows`: every grid point gets a group of its own (`object()` key), so no input is ever a repeat |
| 24 | report.py `map_rows`: a covered row with a threshold is `model` whichever test rejected |
| 32 | adapters/base.py `provenance`: git inherits every `GIT_*` variable |
| 33 | adapters/base.py `source_hash`: every file of the package hashed, not only `*.py` |

New mutants:

| # | where | change |
|---|---|---|
| 34 | report.py `map_rows` | the label ignores coverage: always the group's first grid point |
| 35 | report.py `map_rows` | a covered row with no threshold is `model`, not `no_threshold` |
| 36 | adapters/base.py `provenance` | a declared commit is any 1 to 64 letters and digits |
| 37 | replay.py `_matches` | a non-finite factor_scaled can match |
| 38 | adapters/base.py `provenance` | the source hash is the running tree's, whatever `root` is |

Caught by (failures):

| # | run 5: caught by (failures) |
|---|---|
| 1 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 2 | test_adapters `test_first_rejection_is_the_named_test` and others (27) |
| 3 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 4 | test_search `test_degenerate_checkers_reported_by_name`, test_report `test_compared_with_says_what_happened` (2) |
| 5 | test_search `test_rejected_reference_is_not_searched`, test_report `test_compared_with_says_what_happened` (3) |
| 6 | test_search `test_no_effect_is_judged_at_the_top_of_the_dial` (1) |
| 7 | test_search `test_identical_compares_bits_not_values` (1) |
| 8 | test_adapters `test_first_rejection_is_the_named_test` and others (44) |
| 9 | test_defects `test_round_bits_matches_the_slow_reference`, `test_round_bits_ties_signs_zeros_carry_and_overflow` (13) |
| 10 | test_defects `test_noise_follows_the_seed`, `test_noise_does_not_reuse_the_generators_seeded_stream` (3) |
| 11 | test_cholesky `test_l_noise_residual_slope_matches_the_model`, `test_prediction_within_2x_and_flat_in_n_on_dense`, test_eigh `test_prediction_within_2x_on_dense` (4) |
| 12 | test_qr `test_zero_reflectors_are_no_effect_not_always_pass` (2) |
| 13 | test_defects `test_qr_noise_changes_exactly_its_part_of_h` (1) |
| 14 | test_adapters `test_refuses_checker_with_wrong_sha256`, the two subprocess tests, `test_a_checker_with_the_wrong_sha256_fails_collection` and the skip check (7) |
| 15 | test_adapters `test_executes_the_bytes_it_hashed` (1) |
| 16 | test_qr `test_prediction_within_2x_and_flat_in_n_on_dense` (1) |
| 17 | the three `test_prediction_..._on_dense[precision]`/`[input_precision]` (3) |
| 18 | test_qr `test_replay_on_cpu_labels_its_stream`, `test_replay_table_median_is_the_median`, `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max` (3) |
| 19 | test_qr `test_chunked_and_whole_batch_verdicts_agree` (1) |
| 20 | test_qr `test_rel_diff_is_relative_to_the_record`, `test_replay_states_per_n_what_it_measured` (2) |
| 21 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 22 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 23 | test_cholesky `test_the_map_drops_repeated_inputs_when_the_grid_is_built`, the four eigh repeat tests (6) |
| 24 | test_cholesky `test_a_covered_row_rejected_by_another_test_gets_no_ratio`, test_eigh `test_value_noise_has_a_ratio_only_where_the_eigen_test_rejects`, test_report `test_compared_with_says_what_happened` (3) |
| 25 | test_qr `test_a_lower_bound_ratio_is_at_least_1_as_printed`, test_eigh `test_a_real_order_swap_row_prints_a_lower_bound_ratio_of_at_least_1`, the skip check (3) |
| 26 | test_defects `test_tau_scale_changes_tau_by_exactly_t_relative` (2) |
| 27 | test_defects `test_upper_leak_puts_exactly_t_times_the_mirror_entry_above_the_diagonal`, test_cholesky `test_prediction_within_2x_and_flat_in_n_on_dense` (3) |
| 28 | test_defects `test_vector_tilt_adds_exactly_t_q_k_to_the_closest_pairs_second_vector`, test_eigh `test_prediction_within_2x_on_dense` (3) |
| 29 | test_defects `test_order_swap_swaps_exactly_the_pairs_closer_than_t_scale` (1) |
| 30 | test_qr `test_replay_table_median_is_the_median`, `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max` (2) |
| 31 | test_adapters `test_provenance_says_state_unknown_when_git_status_fails` (1) |
| 32 | test_adapters `test_provenance_drops_every_git_variable`, `test_provenance_ignores_git_variables_naming_another_repository` (2) |
| 33 | test_adapters `test_source_hash_is_over_the_running_files_and_the_three_root_files`, the skip check (2) |
| 34 | test_eigh `test_a_repeated_input_is_labelled_by_the_grid_point_a_model_covers[cases0]`, `test_reversing_the_grid_changes_no_measurement_and_no_group` (2) |
| 35 | test_report `test_compared_with_says_what_happened` (5) |
| 36 | test_adapters `test_a_declared_commit_that_is_not_a_commit_id_is_not_printed` (3 of its 5 cases: the other two contain characters the mutant's pattern also refuses) |
| 37 | test_qr `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max` (1) |
| 38 | test_adapters `test_provenance_hashes_the_tree_whose_commit_it_names` (1) |

"The skip check" is `test_checkout_tests_skip_without_the_variable_and_fail_naming_it_on_a_wrong_path`,
which runs four test files in a subprocess and so sees their failures.

## Run 6

Only the mutants in `report.py` (21 to 25, 34, 35), on the suite at the commit "mutants: re-anchor
mutant 34 on the new label rule", raw output `verification/mutants_run6.json`. Under each mutant the suite
ran 447 tests, 2 of them skipped. Wall times are inflated:
two smoke maps ran alongside. 7 caught, none survived.

Mutant 34 is re-anchored, because the label is now the grid point the most of the defects run cover
(`max` over the group, the first of a tie): `key=lambda s: sum(covers(` to
`key=lambda s: 0 * sum(covers(`, so every grid point ties and the group's first labels the row. The
intent is the same: the label ignores coverage.

| # | run 6: caught by (failures) |
|---|---|
| 21 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 22 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 23 | test_cholesky `test_the_map_drops_repeated_inputs_when_the_grid_is_built`, the four eigh repeat tests and test_eigh `test_the_label_is_the_grid_point_the_most_defects_cover` (6) |
| 24 | test_cholesky `test_a_covered_row_rejected_by_another_test_gets_no_ratio`, test_eigh `test_value_noise_has_a_ratio_only_where_the_eigen_test_rejects`, test_report `test_compared_with_says_what_happened` (3) |
| 25 | test_qr `test_a_lower_bound_ratio_is_at_least_1_as_printed`, test_eigh `test_a_real_order_swap_row_prints_a_lower_bound_ratio_of_at_least_1`, the skip check (3) |
| 34 | test_eigh `test_a_repeated_input_is_labelled_by_the_grid_point_a_model_covers[cases0]`, `test_reversing_the_grid_changes_no_measurement_and_no_group`, `test_the_label_is_the_grid_point_the_most_defects_cover` (3) |
| 35 | test_report `test_compared_with_says_what_happened` (5) |

## Run 7

All 41 mutants on the suite at the commit "mutants.py: write no bytecode instead of a fresh cache per
run, which recompiled torch every run", raw output `verification/mutants_run7.json`. The harness now runs
the suite unmutated first and stops if it fails; here the unmutated run passed (469 passed, 2 skipped).
It records a mutant whose suite runs over 1800 s as `timeout` (none here), and gives each result a
`status`. It writes no bytecode (`PYTHONDONTWRITEBYTECODE=1`): a mutant of the same size, written in the
same second as the file it replaces, would otherwise run as cached unmutated bytecode. The unmutated run
and mutants 1 to 3 took 12 to 14 minutes each because a smoke map ran alongside; the rest took about 50 s.
41 caught, none survived, so no test was added for a survivor.

Re-anchored, because the line they plant in changed (the intent is the same):

| # | now |
|---|---|
| 29 | defects.py `order_swap`: `below = gap < t * scale` to `<=` (order_swap now swaps the one pair with the largest gap below the cutoff) |
| 37 | replay.py `_matches`: `return _both_finite(r) and r["rel_diff"]` to `return r["rel_diff"]` (a row with a non-finite value on either side can match) |

New mutants:

| # | where | change |
|---|---|---|
| 39 | report.py `map_rows` | the ratio of a model that is not a bound is accepted / predicted, not sqrt(accepted * rejected) / predicted |
| 40 | replay.py `replay_row` | the row's verdict is the first chunk's, `all(oks)` to `oks[0]` |
| 41 | replay.py `replay_row` | the row's factor_scaled is the first chunk's, `max(fs)` to `fs[0]` |

Caught by (failures). "The skip check" is as in run 5.

| # | run 7: caught by (failures) |
|---|---|
| 1 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 2 | test_adapters `test_first_rejection_is_the_named_test`, test_eigh `test_order_swap_reaches_a_gap_at_an_odd_boundary` and others (28) |
| 3 | test_search `test_planted_threshold_within_one_step`, the property test (2) |
| 4 | test_search `test_degenerate_checkers_reported_by_name`, test_report `test_compared_with_says_what_happened` (2) |
| 5 | test_search `test_rejected_reference_is_not_searched`, test_report `test_compared_with_says_what_happened` (3) |
| 6 | test_search `test_no_effect_is_judged_at_the_top_of_the_dial` (1) |
| 7 | test_search `test_identical_compares_bits_not_values` (1) |
| 8 | test_adapters `test_first_rejection_is_the_named_test`, test_defects `test_round_bits_matches_the_slow_reference` and others (45) |
| 9 | test_defects `test_round_bits_matches_the_slow_reference`, `test_round_bits_ties_signs_zeros_carry_and_overflow` (13) |
| 10 | test_defects `test_noise_follows_the_seed`, `test_noise_does_not_reuse_the_generators_seeded_stream` (3) |
| 11 | test_cholesky `test_l_noise_residual_slope_matches_the_model`, `test_prediction_within_2x_or_one_dial_step_and_flat_in_n_on_dense`, test_eigh `test_prediction_within_2x_or_one_dial_step_on_dense` (4) |
| 12 | test_qr `test_zero_reflectors_are_no_effect_not_always_pass` (2) |
| 13 | test_defects `test_qr_noise_changes_exactly_its_part_of_h` (1) |
| 14 | test_adapters `test_refuses_checker_with_wrong_sha256`, the two subprocess tests, `test_a_checker_with_the_wrong_sha256_fails_collection` and the skip check (7) |
| 15 | test_adapters `test_executes_the_bytes_it_hashed` (1) |
| 16 | test_qr `test_prediction_within_2x_and_flat_in_n_on_dense` (1) |
| 17 | the three prediction tests' `[precision]`/`[input_precision]` cases (3) |
| 18 | test_qr `test_replay_on_cpu_labels_its_stream`, `test_replay_table_median_is_the_median`, `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max`, `test_non_finite_and_blank_values_on_either_side_are_counted_apart` (4) |
| 19 | test_qr `test_chunked_and_whole_batch_verdicts_agree` (both cases), `test_a_nan_in_a_later_chunk_makes_the_row_non_finite`, `test_non_finite_and_blank_values_on_either_side_are_counted_apart` (4) |
| 20 | test_qr `test_rel_diff_is_relative_to_the_record`, `test_replay_states_per_n_what_it_measured`, `test_non_finite_and_blank_values_on_either_side_are_counted_apart` (3) |
| 21 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 22 | test_qr `test_map_md_summary_columns_on_unequal_rows`, the skip check (2) |
| 23 | test_cholesky `test_the_map_drops_repeated_inputs_when_the_grid_is_built`, the four eigh repeat tests and test_eigh `test_the_label_is_the_grid_point_the_most_defects_cover` (6) |
| 24 | test_cholesky `test_a_covered_row_rejected_by_another_test_gets_no_ratio`, test_eigh `test_value_noise_has_a_ratio_only_where_the_eigen_test_rejects`, test_report `test_compared_with_says_what_happened` (3) |
| 25 | test_qr `test_a_lower_bound_ratio_is_at_least_1_as_printed`, test_eigh `test_a_real_order_swap_row_prints_a_lower_bound_ratio_of_at_least_1`, test_report `test_the_ratio_is_its_stated_formula[eigh-order_swap]`, the skip check (4) |
| 26 | test_defects `test_tau_scale_changes_tau_by_exactly_t_relative` (2) |
| 27 | test_defects `test_upper_leak_puts_exactly_t_times_the_mirror_entry_above_the_diagonal`, test_cholesky `test_prediction_within_2x_or_one_dial_step_and_flat_in_n_on_dense` (3) |
| 28 | test_defects `test_vector_tilt_adds_exactly_t_q_k_to_the_closest_pairs_second_vector`, test_eigh `test_prediction_within_2x_or_one_dial_step_on_dense` (3) |
| 29 | test_defects `test_order_swap_swaps_exactly_the_largest_pair_with_gap_below_t_scale` (the case where the cutoff meets a gap; 1) |
| 30 | test_qr `test_replay_table_median_is_the_median`, `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max` (2) |
| 31 | test_adapters `test_provenance_says_state_unknown_when_git_status_fails` (1) |
| 32 | test_adapters `test_provenance_drops_every_git_variable`, `test_provenance_ignores_git_variables_naming_another_repository` (2) |
| 33 | test_adapters `test_source_hash_is_over_the_running_files_and_the_three_root_files`, the skip check (2) |
| 34 | test_eigh `test_a_repeated_input_is_labelled_by_the_grid_point_a_model_covers[cases0]`, `test_reversing_the_grid_changes_no_measurement_and_no_group`, `test_the_label_is_the_grid_point_the_most_defects_cover` (3) |
| 35 | test_report `test_compared_with_says_what_happened` (5) |
| 36 | test_adapters `test_a_declared_commit_that_is_not_a_commit_id_is_not_printed` (3 of its 5 cases) |
| 37 | test_qr `test_a_non_finite_factor_scaled_differs_and_stays_out_of_median_and_max` (1) |
| 38 | test_adapters `test_provenance_hashes_the_tree_whose_commit_it_names` (1) |
| 39 | test_report `test_the_ratio_is_its_stated_formula[qr_v2-r_noise]` (1) |
| 40 | test_qr `test_chunked_and_whole_batch_verdicts_agree` (both cases), `test_a_nan_in_a_later_chunk_makes_the_row_non_finite`, `test_non_finite_and_blank_values_on_either_side_are_counted_apart` (4) |
| 41 | test_qr `test_chunked_and_whole_batch_verdicts_agree` (both cases; 2) |
