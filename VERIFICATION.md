# Verification

What was checked, on which commit, how, and what was not. The plan this follows was written before any
code (`VERIFICATION_PLAN.md`).

**Code commit: `5cdb0396139947a3a819a7cf63bceaa50cce5e7e`.** Later commits add only `results/`, this file
and `README.md`; nothing under `src/`, `tests/`, `pins.toml`, `pyproject.toml` or `uv.lock` changes after
it. Every file in `results/` names that commit in its header.

## What ran

| check | result | where it ran | evidence |
|---|---|---|---|
| Suite | 367 passed, 2 skipped (the two CUDA-device cases; no GPU on that machine) | build box host, from a git clone at the commit | `tests/` |
| Each core test shown to fail when the code is broken | a log per item | agent sandboxes | `verification/red/` |
| Property test of the search (random monotone thresholds over 12 orders of magnitude: accepted < threshold <= rejected) | passes; fails on the planted break | as above | `tests/test_search.py`, `verification/red/c_accepted_bound_overshoots.log` |
| Planted-bug probe: 20 single-line bugs, one at a time, full suite each | first run 14 caught, 6 survived; each survivor got a test shown failing on its bug; re-run on the final suite: 20 caught | agent sandbox | `verification/mutants.md`, `mutants_run{1,2,3}.json` |
| Blind review 1, whole tree at an earlier commit | 10 findings, the most serious being that the GPU run was not an exact replay above n = 32; all addressed, each fix with a failing test first | isolated reviewer, read-only | commit log |
| Blind review 2, of the fix diff | no measurement error; 9 findings on provenance, replay wording and tests; all addressed | isolated reviewer, read-only | commit log |
| Economy review | about 7% of `src/` priced as cuttable; the firm cuts were made | isolated reviewer, read-only | commit log |
| Live run: the audit's degraded QR control on a GPU | 1,050 rows regenerated; exact match with the record at n = 32 (150 of 150); a re-draw above that, with accepted counts by n within one of the record | Vertex AI, one spot NVIDIA T4, image built from the commit | `results/replay_t4/` |
| Maps | QR (n to 1024, and 2048 at batch 1), Cholesky (n to 1024), eigh (n to 512, and 1024 at batch 1) | build box host, CPU, from a git clone at the commit | `results/` |
| Docs against results from a fresh clone | passed, and shown to fail on planted errors | build box host | `verification/docs_check.py`, last section |

Two reviewers re-derived prediction formulas independently from the organizers' tolerance code: the
second checked four by algebra and two by simulation. None is a fitted constant.

## What did not run, and what is not covered

- **No security scan has been run on this code.**
- **The last round of fixes (provenance, the replay's wording, three tests) was read by the desk only.** It
  has had no independent review.
- **No exact replay of the audit above n = 32.** That needs the audit's GPU model, an NVIDIA B200.
- **The maps ran on the build box's host, not in its sealed, network-less sandboxes.** The sandbox path
  installs only hash-pinned wheels from PyPI, and the CPU build of PyTorch used here is served from
  PyTorch's own index. The inputs are still pinned by hash, and each result names its commit.
- **The maps use the CPU random stream.** The organizers' generator draws on the GPU when one is present,
  so the maps cover the same matrix families as the competition but not its exact matrices.
- **Sizes:** no map at n = 4096 (one checker evaluation takes about 6 seconds there on this machine). QR at
  n = 2048 is in `results/qr_v2_2048/` (batch 1); eigh stops at 1024.
- **Eigh's 18 LAPACK-style generator cases** are exercised by the tests (the reference passes them) but
  are not in the map.
- **The predictions cover dense inputs only**, and for some defects only one conditioning setting. Each
  map's header lists the inputs covered. Elsewhere the map gives the measurement without a prediction.
- **Non-monotone verdicts narrower than the search grid** (4 octaves, then bisection) are not detected.
- **The CUDA-device tests were skipped** where the suite ran. The T4 run exercised `replay.py` only.
- **Only these three checkers**, at the pinned commit of reference-kernels. Nothing here is a statement
  about any entry's kernel.
- **Checker messages:** the trailing digits of the residual printed in a checker's message can differ
  between runs with different thread counts. Thresholds did not.

## How it was built

Five coding-agent jobs on a build box ([lid](https://github.com/thisjody/lid)), each in a throwaway
sandbox with no credential in it, each given a written brief (`briefs/`). The desk read every diff, ran
the suite on the box, and merged. Each job's network record was clean (0 blocked requests; requests went
to the model API, package indexes and GitHub).

## Docs against results

`verification/docs_check.py` recomputes every number in `README.md` from the files in `results/` (the
medians and bit counts, each measured/predicted ratio, the status counts, the replay table and its row
counts), checks that every result file names the code commit and is not marked dirty, and checks that
nothing under `src/`, `tests/`, `pins.toml`, `pyproject.toml` or `uv.lock` changed after that commit.

- Run on the build box from a fresh clone of the commit that added the script: it passed.
- Shown to fail: with three numbers changed in a scratch copy of the README (one replay count, one
  ratio, one status count) it reported exactly those three and exited non-zero.
- It does not check prose claims that are not numbers, the citations, or this file.
