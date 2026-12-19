# eigh acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 5cdb0396139947a3a819a7cf63bceaa50cce5e7e
- checker problems/linalg/eigh_py/reference.py sha256: 56c91b22d96a078dcb2d77c89b8f5a74e6873a2ccee5c22b6853c04b9e666c7c
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [1024], batch [1], cases 11, cond [0, 2], seeds [101]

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
| precision | 1024 | 0.000796 | 0.000691 [0.000691, 0.0442] | 0.867 [0.867, 0.867] (1 covered row) | threshold 22 | Q is not orthogonal enough 20, A @ Q - Q @ diag(L) is too large 2 |
| value_noise | 1024 | 0.0122 | 0.00756 [0.00496, 0.0174] | 0.62 [0.62, 0.62] (1 covered row) | threshold 22 | eigenvalues must be sorted in ascending order 13, A @ Q - Q @ diag(L) is too large 9 |
| vector_noise | 1024 | 0.000338 | 0.00032 [0.00031, 0.00609] | 0.947 [0.947, 0.947] (1 covered row) | threshold 22 | Q is not orthogonal enough 22 |
| vector_tilt | 1024 | 0.0122 | 0.0122 [0.0122, 0.0122] | 0.998 [0.998, 0.998] (22 covered rows) | threshold 22 | Q is not orthogonal enough 22 |
| order_swap | 1024 | 0.0122 (lower bound) | 0.014 [0.0122, 1.98] | 1.15 [0.998, 162] (12 covered rows) | threshold 12, always-pass 10 | eigenvalues must be sorted in ascending order 12 |
| input_precision | 1024 | 0.0575 | 0.0442 [0.0221, 0.0884] | 0.769 [0.769, 0.769] (1 covered row) | threshold 22 | A @ Q - Q @ diag(L) is too large 22 |
