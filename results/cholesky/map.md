# cholesky acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 5cdb0396139947a3a819a7cf63bceaa50cce5e7e
- checker problems/linalg/cholesky_py/reference.py sha256: b0334971a413f3a19be634574d54f3885cfdeb1089594df7f1f2759954a0a2ea
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 6, cond [1, 2, 4, 5], seeds [101, 202]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense
- l_noise: dense
- upper_leak: dense
- input_precision: dense

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 0.000152 | 8.63e-05 [4.32e-05, 0.000173] | 0.568 [0.568, 0.568] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 32 | 6.46e-05 | 4.89e-05 [3.87e-05, 6.04e-05] | 0.757 [0.737, 0.812] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 32 | 3.73e-05 | 8.1e-05 [2.62e-05, 0.000402] | 1.18 [1.13, 1.28] (8 covered rows) | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 32 | 0.000212 | 0.000173 [2.7e-06, 0.000345] | 0.816 [0.816, 0.816] (7 covered rows) | threshold 47, non-monotone 1 | L @ L.T does not reconstruct A 42, output diagonal must be strictly positive 5 |
| precision | 176 | 0.000765 | 0.000345 [0.000345, 0.000691] | 0.451 [0.451, 0.903] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 176 | 0.000325 | 0.000297 [0.00021, 0.000368] | 0.954 [0.954, 0.954] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 176 | 0.000184 | 0.000469 [0.000125, 0.00218] | 1.12 [1.09, 1.19] (8 covered rows) | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 176 | 0.00116 | 0.000691 [2.7e-06, 0.00138] | 1.19 [0.148, 1.19] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 33, output diagonal must be strictly positive 15 |
| precision | 352 | 0.00149 | 0.000691 [0.000691, 0.00138] | 0.463 [0.463, 0.463] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 352 | 0.000633 | 0.000593 [0.00042, 0.000737] | 0.979 [0.979, 0.979] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 352 | 0.000358 | 0.000876 [0.000242, 0.0046] | 1.09 [1.03, 1.12] (8 covered rows) | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 352 | 0.00233 | 0.00138 [5.39e-06, 0.00276] | 0.89 [0.0371, 1.19] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 32, output diagonal must be strictly positive 16 |
| precision | 512 | 0.00215 | 0.00138 [0.00138, 0.00276] | 0.644 [0.644, 0.644] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 512 | 0.000911 | 0.000915 [0.00062, 0.000998] | 1 [1, 1] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 512 | 0.000515 | 0.00132 [0.000338, 0.00622] | 1.07 [1.06, 1.11] (8 covered rows) | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 512 | 0.00338 | 0.00207 [5.39e-06, 0.00276] | 0.612 [0.051, 0.816] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 32, output diagonal must be strictly positive 16 |
| precision | 1024 | 0.00422 | 0.00276 [0.00276, 0.00552] | 0.654 [0.654, 0.654] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 1024 | 0.00179 | 0.00175 [0.00124, 0.00218] | 0.999 [0.977, 1.05] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 1024 | 0.00101 | 0.00263 [0.000676, 0.0129] | 1.09 [1.07, 1.13] (8 covered rows) | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 1024 | 0.00677 | 0.00414 [2.7e-06, 0.00552] | 0.51 [0.0255, 0.816] (8 covered rows) | threshold 48 | L @ L.T does not reconstruct A 28, output diagonal must be strictly positive 20 |
