# eigh acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 5cdb0396139947a3a819a7cf63bceaa50cce5e7e
- checker problems/linalg/eigh_py/reference.py sha256: 56c91b22d96a078dcb2d77c89b8f5a74e6873a2ccee5c22b6853c04b9e666c7c
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512], batch [4, 4, 4, 2], cases 11, cond [0, 2, 4], seeds [101, 202]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense at cond 0
- value_noise: dense at cond 0
- vector_noise: dense at cond 0
- vector_tilt: every case
- order_swap: every case
- input_precision: dense at cond 0

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 0.000141 | 8.63e-05 [8.63e-05, 0.00138] | 0.613 [0.613, 0.613] (2 covered rows) | threshold 66 | Q is not orthogonal enough 60, A @ Q - Q @ diag(L) is too large 6 |
| value_noise | 32 | 0.000381 | 0.000338 [0.00019, 0.000761] | 1.19 [1.15, 1.24] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 54, eigenvalues must be sorted in ascending order 12 |
| vector_noise | 32 | 5.98e-05 | 4.61e-05 [4.22e-05, 0.00019] | 0.796 [0.796, 0.796] (2 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| vector_tilt | 32 | 0.000381 | 0.000381 [0.000381, 0.000381] | 0.998 [0.998, 0.998] (66 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| order_swap | 32 | 0.000381 (lower bound) | 0.000544 [0.000389, 0.0169] | 1.43 [1.02, 44.2] (54 covered rows) | threshold 54, always-pass 12 | eigenvalues must be sorted in ascending order 54 |
| input_precision | 32 | 0.0018 | 0.00138 [0.00138, 0.00276] | 0.769 [0.769, 0.769] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 66 |
| precision | 176 | 0.00033 | 0.000345 [0.000345, 0.011] | 1.05 [1.05, 1.05] (2 covered rows) | threshold 66 | Q is not orthogonal enough 60, A @ Q - Q @ diag(L) is too large 6 |
| value_noise | 176 | 0.0021 | 0.00135 [0.000876, 0.00421] | 1.11 [1.1, 1.13] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 54, eigenvalues must be sorted in ascending order 12 |
| vector_noise | 176 | 0.00014 | 0.000125 [0.000114, 0.00105] | 0.876 [0.862, 0.89] (2 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| vector_tilt | 176 | 0.0021 | 0.00211 [0.00211, 0.00211] | 1 [1, 1] (66 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| order_swap | 176 | 0.0021 (lower bound) | 0.00218 [0.00211, 0.132] | 1.04 [1, 62.9] (60 covered rows) | threshold 60, always-pass 6 | eigenvalues must be sorted in ascending order 60 |
| input_precision | 176 | 0.00988 | 0.011 [0.00552, 0.011] | 1.12 [1.12, 1.12] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 66 |
| precision | 352 | 0.000467 | 0.000345 [0.000345, 0.0221] | 0.74 [0.74, 0.74] (2 covered rows) | threshold 66 | Q is not orthogonal enough 60, A @ Q - Q @ diag(L) is too large 6 |
| value_noise | 352 | 0.0042 | 0.00248 [0.00175, 0.00843] | 0.734 [0.702, 0.766] (2 covered rows) | threshold 66 | eigenvalues must be sorted in ascending order 18, A @ Q - Q @ diag(L) is too large 48 |
| vector_noise | 352 | 0.000198 | 0.000178 [0.000175, 0.00211] | 0.89 [0.88, 0.9] (2 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| vector_tilt | 352 | 0.0042 | 0.00421 [0.00421, 0.00421] | 1 [1, 1] (66 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| order_swap | 352 | 0.0042 (lower bound) | 0.00428 [0.00421, 1.98] | 1.02 [1, 471] (60 covered rows) | threshold 60, always-pass 6 | eigenvalues must be sorted in ascending order 60 |
| input_precision | 352 | 0.0198 | 0.0221 [0.00552, 0.0221] | 1.12 [1.12, 1.12] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 66 |
| precision | 512 | 0.000563 | 0.000691 [0.000691, 0.0221] | 1.23 [1.23, 1.23] (2 covered rows) | threshold 66 | Q is not orthogonal enough 60, A @ Q - Q @ diag(L) is too large 6 |
| value_noise | 512 | 0.0061 | 0.00358 [0.00248, 0.0122] | 0.694 [0.676, 0.713] (2 covered rows) | threshold 66 | eigenvalues must be sorted in ascending order 24, A @ Q - Q @ diag(L) is too large 42 |
| vector_noise | 512 | 0.000239 | 0.000219 [0.00021, 0.00304] | 0.916 [0.916, 0.916] (2 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| vector_tilt | 512 | 0.0061 | 0.00609 [0.00609, 0.00609] | 0.998 [0.998, 0.998] (66 covered rows) | threshold 66 | Q is not orthogonal enough 66 |
| order_swap | 512 | 0.0061 (lower bound) | 0.00622 [0.00609, 0.00643] | 1.02 [0.998, 1.05] (50 covered rows) | threshold 50, always-pass 16 | eigenvalues must be sorted in ascending order 50 |
| input_precision | 512 | 0.0287 | 0.0221 [0.011, 0.0442] | 0.769 [0.769, 0.769] (2 covered rows) | threshold 66 | A @ Q - Q @ diag(L) is too large 66 |
