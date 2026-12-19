# cholesky acceptance map

- torch 2.16.0+cpu, threads 6
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: e532756e7b1590026b0dad61673ed0031dd2cd9b
- checker problems/linalg/cholesky_py/reference.py sha256: b0334971a413f3a19be634574d54f3885cfdeb1089594df7f1f2759954a0a2ea
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176], batch [4, 4], cases 6, cond [0], seeds [101]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense
- l_noise: dense
- upper_leak: dense
- input_precision: dense

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 0.000152 | 8.63e-05 [8.63e-05, 8.63e-05] | 0.568 [0.568, 0.568] | threshold 6 | L @ L.T does not reconstruct A 6 |
| l_noise | 32 | 6.46e-05 | 4.89e-05 [3.87e-05, 5.24e-05] | 0.737 [0.737, 0.737] | threshold 6 | L @ L.T does not reconstruct A 6 |
| upper_leak | 32 | 3.73e-05 | 7.75e-05 [2.95e-05, 0.000402] | 1.13 [1.13, 1.13] | threshold 5, no-effect 1 | output is not lower triangular enough 3, L @ L.T does not reconstruct A 2 |
| input_precision | 32 | 0.000212 | 0.000173 [8.63e-05, 0.000173] | 0.816 [0.816, 0.816] | threshold 6 | L @ L.T does not reconstruct A 6 |
| precision | 176 | 0.000765 | 0.000691 [0.000345, 0.000691] | 0.903 [0.903, 0.903] | threshold 6 | L @ L.T does not reconstruct A 6 |
| l_noise | 176 | 0.000325 | 0.000292 [0.00021, 0.00032] | 0.954 [0.954, 0.954] | threshold 6 | L @ L.T does not reconstruct A 6 |
| upper_leak | 176 | 0.000184 | 0.00042 [0.000141, 0.00218] | 1.14 [1.14, 1.14] | threshold 5, no-effect 1 | output is not lower triangular enough 3, L @ L.T does not reconstruct A 2 |
| input_precision | 176 | 0.00116 | 0.00104 [0.000345, 0.00138] | 1.19 [1.19, 1.19] | threshold 6 | L @ L.T does not reconstruct A 5, output diagonal must be strictly positive 1 |
