# Job ca-qr-core: the shared core and the QR adapter

Read `DESIGN.md`, `VERIFICATION_PLAN.md` and `pins.toml` first. Build exactly what DESIGN.md describes for
QR, nothing more. This is a small tool: aim for under 600 lines in `src/`, and say in your report if you
went over and why.

## Set up (inside this sandbox; you have internet while you run)

- Use `uv`. Python 3.12. Runtime dependency: `torch` (CPU build: add the index
  `https://download.pytorch.org/whl/cpu` in `pyproject.toml` under `[tool.uv]`, pinned to it for torch only).
  Dev dependencies: `pytest`, `hypothesis`. No others without a reason stated in your report.
- Clone `https://github.com/gpu-mode/reference-kernels` into `/tmp/refkernels`, check out the commit in
  `pins.toml`, and export `CHECKER_MAP_REFKERNELS=/tmp/refkernels`. Clone
  `https://github.com/the-numerical-proving-ground/gpumode-kernel-audit-2026` into `/tmp/audit` at its pinned
  commit. NEVER copy any file from either into this repo. They are under other licenses.

## Build

1. `src/checker_map/adapters/base.py`: the three-function adapter protocol from DESIGN.md.
2. `src/checker_map/adapters/qr_v2.py`: loads the organizers' `problems/linalg/qr_v2/reference.py` from
   `$CHECKER_MAP_REFKERNELS` by path (it does `from task import ...`, so put its directory on `sys.path`
   for the import only), verifies the file's sha256 against `pins.toml` and refuses on mismatch.
   `reference()` is `torch.geqrf` in float64 cast to float32.
3. `src/checker_map/adapters/fake.py`: a fake checker with a threshold you set, plus always-pass,
   always-fail and non-monotone variants. Used by the tests; kept in `src/` because it documents the protocol.
4. `src/checker_map/defects.py`: the five QR defects in DESIGN.md. Seeded. `t = 0` returns the output
   bit-identical. The k-bit rounding must not depend on a float type torch lacks on CPU.
5. `src/checker_map/search.py`: bisection for the acceptance threshold on a continuous dial (geometric, on
   log t, between a floor and a ceiling you justify), and a scan for a discrete dial. It must detect and
   report always-pass, always-fail and non-monotone verdicts as such, never as a number.
6. `src/checker_map/predict.py`: the closed-form threshold for QR from the checker's two tolerances.
7. `src/checker_map/report.py`: `results/<adapter>/map.csv` (one row per adapter, defect, case, n, cond,
   seed: measured accept/reject bounds, predicted, ratio, which checker message rejected it) and a short
   `map.md` table.
8. `src/checker_map/replay.py`: given the audit's `qr/sweep.csv` and a target name, regenerate each row's
   input with the organizers' generator, apply the stated control (for `geqrf_bf16in`: `torch.geqrf` on the
   bfloat16-rounded input), run the checker, and write a row-by-row comparison of `pass_v2` and
   `factor_scaled` (ours vs recorded), plus totals by `n`. It must record `torch.cuda.is_available()`, the
   device name and the torch version in its output, because the generator draws from the CUDA stream when
   a GPU is present and the recorded inputs exist only there. On CPU it still runs and labels itself
   "different input stream".
9. `src/checker_map/__main__.py`: `python -m checker_map map --adapter qr_v2 --cases ... --sizes ...
   --seeds ... --out results/` and `python -m checker_map replay --sweep PATH --target NAME --out DIR`.
   argparse only.

## Tests (rows a, b, c of VERIFICATION_PLAN.md)

- a. Against the fake checkers: the search returns the planted threshold within one bisection step; the
  three degenerate fakes are reported by name.
- b. Each QR defect at `t = 0` is bit-identical; each trips the checker test it names at a large `t` (assert
  on the organizers' rejection message); the reference passes for every case in the organizers' list at
  n <= 176.
- c. A Hypothesis property test: for random monotone fake thresholds across 12 orders of magnitude,
  `accepted < threshold <= rejected` always.
- Show each of a, b, c RED once by breaking the code under test (not the test), save the failing output
  under `verification/red/`, then restore. Keep the suite under two minutes on 4 CPUs.

## First results

Run the QR map on CPU for the organizers' cases (dense, upper, diagonal, rankdef, nearrank, clustered,
band, nearcollinear, rowscale, mixed), n in 32, 176, 352, 512, 1024, cond in 0, 2, 4, seeds 101 and 202,
batch 4 (batch 2 at 1024). Commit `results/qr_v2/`. If 1024 is too slow in this sandbox, stop at 512 and
say so. Also run `replay` on CPU for `geqrf_bf16in` and commit its output, labelled as the CPU stream.

## Rules

- Never run a command that needs approval: no wildcard or recursive deletes (use a fresh `mktemp -d`), no
  `sudo`. If a command is refused, take another path at once and note it; never wait.
- Write and edit files with your file tools, not shell heredocs.
- Commit in small plain-message commits. No AI attribution trailer. Do not push.
- State only what you ran. A number in a doc must come from a file you committed.
- Do not write a README; the desk writes it from your results.
- Finish: `uv run pytest -q` green; write `REPORT.md` at the repo root (what you built, each RED shown with
  its log path, lines in `src/` and `tests/`, what you did not do, any problem with DESIGN.md, the map's
  headline numbers with the file they came from, the final sha); commit it; then `touch /tmp/job/DONE`.

> **Gate block.** Before you report: (1) run `/desk-review` on your final diff (results to session, never posted); (2) run the claude-security plugin, diff scope, on your final diff; (3) list each finding with its disposition (fixed in <sha> / not a bug, because <reason>). Do not push. Report the sha you tested. **Economy:** before writing a helper, check the stdlib and the dependencies already declared; one abstraction, not a copied block; no tests named after review rounds; nothing that backs no claim. Report lines added and removed.

If `/desk-review` or the claude-security plugin is not available in this sandbox, say so in REPORT.md and
do not substitute your own review for it; the desk runs both on your patches.
