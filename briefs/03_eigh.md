# Job ca-eigh: three small fixes, then the eigh adapter

Read `DESIGN.md`, `VERIFICATION_PLAN.md`, `pins.toml`, then all of `src/checker_map/` and `tests/`. QR and
Cholesky exist. Keep the tool small and say how many lines `src/` gained.

**You have a hard time limit and the full maps are NOT your job.** The desk runs full maps on the host
after you finish. You run only small smoke maps (n = 32 and 176, one cond, one seed) to show the code
works. Order: part A, commit, write `REPORT.md` (repo root and `/tmp/job/REPORT.md`), commit. Part B,
commit, update both reports, commit. Then `touch /tmp/job/DONE`. Do not start anything long after that.

## Set up (inside this sandbox; you have internet while you run)

As in `briefs/01_qr_core.md`: `uv`, Python 3.12, clone the two pinned inputs to `/tmp/refkernels` and
`/tmp/audit`, export `CHECKER_MAP_REFKERNELS=/tmp/refkernels`. NEVER copy any file from either into this
repo.

## Part A: three small fixes

1. **`tests/test_qr.py::test_map_has_n_2048_at_batch_1` tests a committed results file, not code.** It is
   red whenever the map has not been regenerated. Remove it. If the thing it protected is "the map
   command accepts one batch per size, including batch 1", test that on the code with a tiny run.
2. **`results/*/map.csv` is written with CRLF line endings** (the csv module's default). Write `\n`.
   Failing test first. Do not regenerate the committed results; the desk does.
3. **One Cholesky row is `non-monotone`** (`input_precision`, n = 32; find it in
   `results/cholesky/map.csv`). Reproduce it, find out why the checker rejects a smaller defect and
   accepts a larger one there, and write the explanation in REPORT.md with the evidence (the verdict at
   each dial value and the checker's message). If it is a property of the input and checker, leave the
   status as it is. If it is a bug in our code, fix it with a failing test first.

## Part B: the eigh adapter

`src/checker_map/adapters/eigh.py` wraps the organizers' `problems/linalg/eigh_py/reference.py` (sha256
in `pins.toml`; refuse on mismatch). Read that file and its `task.yml` for the output form, the
generator's cases, and the checker's tests, tolerances and messages (it has three tolerance factors).

Defects for an eigendecomposition (eigenvalues w, eigenvectors V), seeded, `t = 0` bit-identical, each
naming the checker test it should trip:
- `precision(bits)`: round w and V to k significand bits;
- `value_noise(t)`: relative noise on the eigenvalues only;
- `vector_noise(t)`: relative noise on the eigenvectors only;
- `vector_tilt(t)`: mix a fraction t of one eigenvector into its neighbour (breaks orthogonality while
  each column stays close to an eigenvector);
- `input_precision(bits)`: the audit's control, the reference routine on a reduced-precision input (the
  audit used float8 e4m3 for eigh; our k-bit rounding covers the range, say which k is nearest).

If the checker tests eigenvalue ordering or accuracy separately, add one defect that exercises it and
say so. Reuse `search.py`, `report.py`, `adapters/base.py` unchanged where you can.
`predict.py`: a derivation from the checker's tolerances, or "no closed form". Never a fitted constant.

Tests, as for the other two adapters: the reference passes for every generator case at small n; each
defect is bit-identical at 0 and trips its named test at large t; the adapter refuses a checker file whose
hash differs. Show the new tests RED once by breaking the code under test; save the output under
`verification/red/`.

Commit a smoke map under `results/eigh_smoke/` (n = 32 and 176 only).

## Rules

- Never run a command that needs approval: no wildcard or recursive deletes (use a fresh `mktemp -d`), no
  `sudo`. If a command is refused, take another path at once and note it; never wait.
- Write and edit files with your file tools only, never shell or Python heredocs.
- Commit in small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran. A number in a doc must come from a file you committed.
- Do not write a README; the desk writes it from your results.
- `REPORT.md`: what you built, each RED shown with its log path, lines added and removed in `src/` and
  `tests/`, what you did not do, any problem with DESIGN.md, the final sha.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in REPORT.md in
one line and move on; the desk runs both on your patches. Do not spend time looking for them.
