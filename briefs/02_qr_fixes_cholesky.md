# Job ca-chol: three QR fixes, then the Cholesky adapter

Read `DESIGN.md`, `VERIFICATION_PLAN.md`, `pins.toml`, then all of `src/checker_map/` and `tests/`. The QR
core exists and its suite is green. Keep the tool small: say in your report how many lines `src/` gained.

**Order matters. You have a hard time limit.** Do part A, commit, write a first `REPORT.md` and commit it.
Then part B, commit, update `REPORT.md`, commit. Then the results in part C. Then run
`touch /tmp/job/DONE`. If you are short of time, finish and report what you have: a committed, reported
part A is worth more than an unfinished part B.

## Set up (inside this sandbox; you have internet while you run)

As in `briefs/01_qr_core.md`: `uv`, Python 3.12, clone the two pinned inputs to `/tmp/refkernels` and
`/tmp/audit`, export `CHECKER_MAP_REFKERNELS=/tmp/refkernels`. NEVER copy any file from either into this
repo.

## Part A: three fixes to the QR work

1. **The orthogonality prediction is wrong by 5 to 30 times and drifts with n.** In `results/qr_v2/map.md`
   the measured/predicted ratio for `tau_scale` falls from 0.13 at n = 32 to 0.028 at n = 1024, and
   `reflector_noise` and `precision` behave the same way. `predict.py` bounds `||Q^T Q - I||` in the
   2-norm; the checker uses the matrix 1-norm, which for these perturbations grows with n. Derive the
   1-norm estimate, state its assumptions in the docstring, and show measured/predicted near 1 and flat
   in n. If no closed form holds within a factor of 2 across n, say so, drop the prediction for that
   defect (report it as "no closed form") and keep the measurement. Do not fit a constant to the data and
   call it a prediction.
2. **"always-pass" is reported where the defect does nothing.** For the `diagonal` and `upper` cases the
   reflectors and tau are zero, so `tau_scale` and `reflector_noise` return the output unchanged at every
   `t`. That is not a checker that accepts everything. Detect it (the spoiled output is bit-identical to
   the reference at the ceiling) and report the status `no-effect`, distinct from `always-pass`. Test it.
3. **Add n = 2048 and 4096 to the QR map** (batch 1) if they run within 15 minutes total on this
   sandbox's CPUs; if not, add 2048 only and say so.

Each fix is a failing test first, shown RED (save the output under `verification/red/`), then the fix.

## Part B: the Cholesky adapter

`src/checker_map/adapters/cholesky.py` wraps the organizers' `problems/linalg/cholesky_py/reference.py`
(sha256 in `pins.toml`; refuse on mismatch). Read that file and its `task.yml` to learn the output form,
the generator's cases, and the checker's tests and messages. Note that `validation.py` in the same
directory holds a second, separate gate (`MAX_RELATIVE_RESIDUAL = 5.0e-4`): read it, and say in your report
what it checks and whether the leaderboard path applies it. Do not wrap it unless it judges the same
output; if it does, expose it as a second `check` so the map can show both.

Defects for a Cholesky factor L (seeded, `t = 0` bit-identical, each naming the checker test it should trip):
- `precision(bits)`: round L to k significand bits (reuse `round_bits`);
- `l_noise(t)`: relative noise on the lower triangle;
- `upper_leak(t)`: put noise of relative size t ABOVE the diagonal (exercises the triangularity test);
- `input_precision(bits)`: the audit's control, the reference routine on a reduced-precision input.

Reuse `search.py` and `report.py` unchanged where you can. If `defects.py` needs restructuring to hold two
problems, do it once, cleanly, and keep QR's results byte-identical (re-run the QR tests).
`predict.py` gains the Cholesky thresholds from the checker's two tolerances, under the same rule as
fix 1: a derivation or "no closed form".

Tests: the same three rows as QR (reference passes for every generator case at small n; each defect
bit-identical at 0 and tripping its named test at large t; the adapter refuses a checker file whose hash
differs).

## Part C: results

- Re-run the QR map with the fixes and commit `results/qr_v2/`.
- Run the Cholesky map on CPU for every generator case, n in 32, 176, 352, 512, 1024 (larger if it fits
  the time), the cond values the task uses, seeds 101 and 202. Commit `results/cholesky/`.

## Rules

- Never run a command that needs approval: no wildcard or recursive deletes (use a fresh `mktemp -d`), no
  `sudo`. If a command is refused, take another path at once and note it; never wait.
- Write and edit files with your file tools, not shell heredocs.
- Commit in small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran. A number in a doc must come from a file you committed.
- Do not write a README; the desk writes it from your results.
- `REPORT.md` at the repo root AND a copy at `/tmp/job/REPORT.md`: what you built, each RED shown with its
  log path, lines added and removed in `src/` and `tests/`, what you did not do, any problem with
  DESIGN.md, the headline numbers with the file each came from, the final sha.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in REPORT.md and
do not substitute your own review for it; the desk runs both on your patches. Do not spend your time
limit looking for them.
