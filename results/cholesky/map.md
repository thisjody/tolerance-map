# cholesky acceptance map

- torch 2.16.0+cpu, threads 1
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 6, cond [1, 2, 4, 5], seeds [101, 202]

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 0.000118 | 8.63e-05 [4.32e-05, 0.000173] | 0.731 [0.365, 1.46] | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 32 | 5.02e-05 | 4.89e-05 [3.87e-05, 6.04e-05] | 0.975 [0.772, 1.2] | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 32 | 3.73e-05 | 8.1e-05 [2.62e-05, 0.000402] | 2.17 [0.703, 10.8] | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 32 | 0.000212 | 0.000173 [2.7e-06, 0.000345] | 0.816 [0.0128, 1.63] | threshold 47, non-monotone 1 | L @ L.T does not reconstruct A 42, output diagonal must be strictly positive 5 |
| precision | 176 | 0.000675 | 0.000345 [0.000345, 0.000691] | 0.512 [0.512, 1.02] | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 176 | 0.000286 | 0.000297 [0.00021, 0.000368] | 1.04 [0.732, 1.29] | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 176 | 0.000184 | 0.000469 [0.000125, 0.00218] | 2.55 [0.679, 11.8] | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 176 | 0.00116 | 0.000691 [2.7e-06, 0.00138] | 0.594 [0.00232, 1.19] | threshold 48 | L @ L.T does not reconstruct A 33, output diagonal must be strictly positive 15 |
| precision | 352 | 0.00136 | 0.000691 [0.000691, 0.00138] | 0.507 [0.507, 1.01] | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 352 | 0.000578 | 0.000593 [0.00042, 0.000737] | 1.03 [0.725, 1.27] | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 352 | 0.000358 | 0.000876 [0.000242, 0.0046] | 2.45 [0.674, 12.8] | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 352 | 0.00233 | 0.00138 [5.39e-06, 0.00276] | 0.594 [0.00232, 1.19] | threshold 48 | L @ L.T does not reconstruct A 32, output diagonal must be strictly positive 16 |
| precision | 512 | 0.00199 | 0.00138 [0.00138, 0.00276] | 0.694 [0.694, 1.39] | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 512 | 0.000845 | 0.000915 [0.00062, 0.000998] | 1.08 [0.733, 1.18] | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 512 | 0.000515 | 0.00132 [0.000338, 0.00622] | 2.55 [0.656, 12.1] | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 512 | 0.00338 | 0.00207 [5.39e-06, 0.00276] | 0.612 [0.00159, 0.816] | threshold 48 | L @ L.T does not reconstruct A 32, output diagonal must be strictly positive 16 |
| precision | 1024 | 0.004 | 0.00276 [0.00276, 0.00552] | 0.69 [0.69, 1.38] | threshold 48 | L @ L.T does not reconstruct A 48 |
| l_noise | 1024 | 0.0017 | 0.00175 [0.00124, 0.00218] | 1.03 [0.729, 1.28] | threshold 48 | L @ L.T does not reconstruct A 48 |
| upper_leak | 1024 | 0.00101 | 0.00263 [0.000676, 0.0129] | 2.59 [0.666, 12.7] | threshold 40, no-effect 8 | output is not lower triangular enough 24, L @ L.T does not reconstruct A 16 |
| input_precision | 1024 | 0.00677 | 0.00414 [2.7e-06, 0.00552] | 0.612 [0.000398, 0.816] | threshold 48 | L @ L.T does not reconstruct A 28, output diagonal must be strictly positive 20 |
