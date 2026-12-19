# eigh acceptance map

- torch 2.16.0+cpu, threads 6
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- sizes [32, 176], batch [4, 4], cases 11, cond [0], seeds [101]

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 0.000141 | 8.63e-05 [8.63e-05, 0.00138] | 0.613 [0.613, 9.81] | threshold 11 | Q is not orthogonal enough 10, A @ Q - Q @ diag(L) is too large 1 |
| value_noise | 32 | 0.000381 | 0.000389 [0.00019, 0.000761] | 1.02 [0.499, 2] | threshold 11 | A @ Q - Q @ diag(L) is too large 9, eigenvalues must be sorted in ascending order 2 |
| vector_noise | 32 | 5.98e-05 | 4.61e-05 [4.22e-05, 0.00019] | 0.771 [0.707, 3.18] | threshold 11 | Q is not orthogonal enough 11 |
| vector_tilt | 32 | 0.000381 | 0.000381 [0.000381, 0.000381] | 0.998 [0.998, 0.998] | threshold 11 | Q is not orthogonal enough 11 |
| order_swap | 32 | 0.000381 | 0.0105 [0.000438, 0.0169] | 27.4 [1.15, 44.2] | threshold 9, always-pass 2 | eigenvalues must be sorted in ascending order 9 |
| input_precision | 32 | 0.0018 | 0.00138 [0.00138, 0.00138] | 0.769 [0.769, 0.769] | threshold 11 | A @ Q - Q @ diag(L) is too large 11 |
| precision | 176 | 0.00033 | 0.000345 [0.000345, 0.011] | 1.05 [1.05, 33.5] | threshold 11 | Q is not orthogonal enough 10, A @ Q - Q @ diag(L) is too large 1 |
| value_noise | 176 | 0.0021 | 0.00143 [0.00105, 0.00421] | 0.68 [0.502, 2.01] | threshold 11 | A @ Q - Q @ diag(L) is too large 9, eigenvalues must be sorted in ascending order 2 |
| vector_noise | 176 | 0.00014 | 0.000125 [0.000121, 0.00105] | 0.89 [0.862, 7.52] | threshold 11 | Q is not orthogonal enough 11 |
| vector_tilt | 176 | 0.0021 | 0.00211 [0.00211, 0.00211] | 1 [1, 1] | threshold 11 | Q is not orthogonal enough 11 |
| order_swap | 176 | 0.0021 | 0.00218 [0.00211, 0.132] | 1.04 [1, 62.9] | threshold 10, always-pass 1 | eigenvalues must be sorted in ascending order 10 |
| input_precision | 176 | 0.00988 | 0.011 [0.00552, 0.011] | 1.12 [0.559, 1.12] | threshold 11 | A @ Q - Q @ diag(L) is too large 11 |
