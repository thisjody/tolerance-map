# replay of `geqrf_bf16in` from the audit's qr/sweep.csv

- torch 2.12.1+cu130
- torch.cuda.is_available() = True
- device: Tesla T4
- input stream: CUDA
- code commit: 8eea29c87a1159cda6f79de4c53db4d9aaea5643 (from TOLERANCE_MAP_CODE_COMMIT)
- source hash: c62a614273d6284c7dbd14c56835c754fc403dd9a8fc9eeb6648cdbc5139590b
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sweep.csv sha256: cbf376c5493a808b239957e121ee2b5c31a24059e36ad137f6a6e19ca5b4e968
- rows: 1054, replayed: 1050, skipped: 4
- a row matches the record when its factor_scaled equals the recorded one to MATCH_RTOL = 1e-09 relative; a non-finite factor_scaled of ours (any chunk's), or a non-finite or blank one in the record, never matches, and is counted in its own column and left out of the median and max
- A row that matches is consistent with the same input; it does not prove it. A row that differs can be a different input, or the same input through a different build of the vendor routine.
- n = 32: 150 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 135 of 135)
- n = 176: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- n = 352: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- n = 512: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- n = 1024: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- n = 2048: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- n = 4096: 15 of 150 rows match the record's factor_scaled (diagonal case: 15 of 15; other cases: 0 of 135)
- An `upper`-case row that differs indicates a different input, assuming the GPU routine leaves a triangular input unreflected (tau exactly zero), as LAPACK's does; Q is then diag(+-1) and the residual depends on the input alone. This code does not check that assumption. 90 such rows (a row with a non-finite value on either side is not counted here).

| n | rows | pass recorded | pass ours | verdicts agree | factor_scaled ours non-finite | factor_scaled recorded non-finite or blank | factor_scaled rel. diff median | max |
|---|---|---|---|---|---|---|---|---|
| 32 | 150 | 0 | 0 | 150 | 0 | 0 | 0 | 0 |
| 176 | 150 | 0 | 0 | 150 | 0 | 0 | 0.0323 | 0.537 |
| 352 | 150 | 15 | 15 | 150 | 0 | 0 | 0.0276 | 0.479 |
| 512 | 150 | 15 | 15 | 150 | 0 | 0 | 0.0156 | 0.539 |
| 1024 | 150 | 105 | 105 | 150 | 0 | 0 | 0.0141 | 0.289 |
| 2048 | 150 | 146 | 145 | 141 | 0 | 0 | 0.0146 | 1.36 |
| 4096 | 150 | 150 | 150 | 150 | 0 | 0 | 0.00842 | 0.646 |
