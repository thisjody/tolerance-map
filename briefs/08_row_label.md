# Job tm-round8: the row label for a repeated input

Read `briefs/07_review_of_round_six.md` item 1 and `report.map_rows`. One item, small.

The label rule "first grid point of the group covered for ANY defect run" does not do its job for eigh:
`order_swap` and `vector_tilt` cover every case, so every grid point is "covered" and the first one
labels the row. With `--cases mixed dense` at batch 1 the row is labelled `mixed` and the dense-only
models (`value_noise`, `vector_noise`, `precision`, `input_precision`) lose their prediction on an input
that is a dense matrix.

Change the rule: the label is the grid point of the group that the MOST of the defects being run cover
(`covers()`), ties broken by grid order. Then no prediction that any label of the group would have
received is lost unless two labels are covered by different defects; if that can happen for the three
real adapters with their full case lists, say so in REPORT.md with the example, and state in `map.md`'s
text what the rule is.

- Failing test first, shown RED against the current code (`verification/red/r8_label.log`): eigh, all
  defects, `--cases mixed dense` at a batch-1 size where mixed is a dense matrix: the row must be
  labelled `dense` and `value_noise` must carry a prediction. Replace
  `test_a_model_covering_every_case_makes_the_first_grid_point_the_label`, which pins the old behaviour.
- Update `DESIGN.md`'s sentence on the rule, mutant 34 in `verification/mutants.py` if its anchor moved,
  and re-run only the mutants in `report.py`; update `verification/mutants.md` with what you ran.
- Smoke: eigh n = 32, batch 1, full case list forward and reversed, conds 0 2 4, seeds 101 202, into
  `/tmp/out` and `/tmp/out_rev`: report how many rows differ in label between the two orders, and
  confirm no row differs in predicted, ratio, compared_with or any measured column when keyed by the
  set of grid points behind it.
- Run the full suite at the end; report counts with and without `TOLERANCE_MAP_REFKERNELS`.

Set up as in `briefs/01_qr_core.md`, with the variable named `TOLERANCE_MAP_REFKERNELS`. NEVER copy any
file from the two pinned inputs into this repo. Do not edit `README.md`, `MATH.md`, `VERIFICATION.md`,
`verification/docs_check.py` or anything under `results/`.

## Rules

- Write `/tmp/job/REPORT.md` early and keep it current. Commit after each step.
- Never run a command that needs approval: no wildcard or recursive deletes, no `sudo`.
- Write and edit files with your file tools only. Do not use `git stash`.
- Small plain-message commits. No AI attribution trailer. Do not push. Cite commits by subject line.
- State only what you ran. Then `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in one line and
move on; the desk runs both on the patches.
