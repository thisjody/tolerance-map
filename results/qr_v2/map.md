# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 6
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 10, cond [0, 2, 4], seeds [101, 202]

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 9.54e-05 | 2.16e-05 [2.16e-05, 0.000345] | 0.226 [0.226, 3.62] | threshold 60 | Q is not orthogonal enough 38, R - Q.T @ A is too large 22 |
| r_noise | 32 | 7.63e-05 | 9.52e-05 [4.76e-05, 0.000338] | 1.25 [0.624, 4.43] | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 32 | 9.54e-05 | 1.26e-05 [5.45e-06, 1.65e-05] | 0.132 [0.0572, 0.173] | threshold 48, always-pass 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| reflector_noise | 32 | 9.54e-05 | 3.41e-05 [1.85e-05, 4.61e-05] | 0.358 [0.194, 0.483] | threshold 48, always-pass 12 | Q is not orthogonal enough 35, R - Q.T @ A is too large 13 |
| input_precision | 32 | 7.63e-05 | 0.000173 [8.63e-05, 0.000345] | 2.26 [1.13, 4.53] | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 176 | 0.000525 | 8.63e-05 [2.16e-05, 0.00138] | 0.165 [0.0411, 2.63] | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 176 | 0.00042 | 0.000508 [0.00031, 0.00435] | 1.21 [0.738, 10.4] | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 176 | 0.000525 | 3.22e-05 [5.95e-06, 5.02e-05] | 0.0614 [0.0113, 0.0958] | threshold 48, always-pass 12 | Q is not orthogonal enough 48 |
| reflector_noise | 176 | 0.000525 | 0.000129 [2.23e-05, 0.000201] | 0.246 [0.0425, 0.383] | threshold 48, always-pass 12 | Q is not orthogonal enough 41, R - Q.T @ A is too large 7 |
| input_precision | 176 | 0.00042 | 0.000691 [0.000345, 0.00276] | 1.65 [0.823, 6.58] | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 352 | 0.00105 | 8.63e-05 [4.32e-05, 0.00276] | 0.0823 [0.0411, 2.63] | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 352 | 0.000839 | 0.00109 [0.00064, 0.0124] | 1.3 [0.763, 14.8] | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 352 | 0.00105 | 4.76e-05 [1e-05, 8e-05] | 0.0454 [0.00953, 0.0763] | threshold 48, always-pass 12 | Q is not orthogonal enough 48 |
| reflector_noise | 352 | 0.00105 | 0.000229 [4.76e-05, 0.000381] | 0.218 [0.0454, 0.363] | threshold 48, always-pass 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| input_precision | 352 | 0.000839 | 0.00138 [0.000691, 0.00552] | 1.65 [0.823, 6.58] | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 512 | 0.00153 | 0.000173 [4.32e-05, 0.00276] | 0.113 [0.0283, 1.81] | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 512 | 0.00122 | 0.00161 [0.000945, 0.0216] | 1.32 [0.774, 17.7] | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 512 | 0.00153 | 5.91e-05 [1.19e-05, 9.72e-05] | 0.0387 [0.0078, 0.0637] | threshold 48, always-pass 12 | Q is not orthogonal enough 48 |
| reflector_noise | 512 | 0.00153 | 0.000353 [7.03e-05, 0.000544] | 0.231 [0.046, 0.357] | threshold 48, always-pass 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| input_precision | 512 | 0.00122 | 0.00276 [0.00138, 0.011] | 2.26 [1.13, 9.05] | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 1024 | 0.00305 | 0.000173 [4.32e-05, 0.00552] | 0.0566 [0.0141, 1.81] | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 1024 | 0.00244 | 0.00343 [0.00189, 0.0618] | 1.41 [0.774, 25.3] | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 1024 | 0.00305 | 8.45e-05 [1.7e-05, 0.000148] | 0.0277 [0.00557, 0.0486] | threshold 48, always-pass 12 | Q is not orthogonal enough 48 |
| reflector_noise | 1024 | 0.00305 | 0.000593 [0.0001, 0.000998] | 0.194 [0.0329, 0.327] | threshold 48, always-pass 12 | Q is not orthogonal enough 45, R - Q.T @ A is too large 3 |
| input_precision | 1024 | 0.00244 | 0.00552 [0.00276, 0.0442] | 2.26 [1.13, 18.1] | threshold 60 | R - Q.T @ A is too large 60 |
