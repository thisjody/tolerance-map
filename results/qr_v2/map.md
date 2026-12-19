# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 5cdb0396139947a3a819a7cf63bceaa50cce5e7e
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 10, cond [0, 2, 4], seeds [101, 202]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense
- r_noise: dense at cond 0
- tau_scale: dense
- reflector_noise: dense
- input_precision: dense

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 2.85e-05 | 2.16e-05 [2.16e-05, 0.000345] | 0.758 [0.758, 0.758] (6 covered rows) | threshold 60 | Q is not orthogonal enough 38, R - Q.T @ A is too large 22 |
| r_noise | 32 | 7.63e-05 | 9.52e-05 [4.76e-05, 0.000338] | 1.11 [1.11, 1.11] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 32 | 1.64e-05 | 1.26e-05 [5.45e-06, 1.65e-05] | 0.752 [0.739, 0.764] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| reflector_noise | 32 | 2.79e-05 | 3.41e-05 [1.85e-05, 4.61e-05] | 1.19 [0.941, 1.44] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 35, R - Q.T @ A is too large 13 |
| input_precision | 32 | 0.00018 | 0.000173 [8.63e-05, 0.000345] | 0.961 [0.961, 0.961] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 176 | 6.68e-05 | 8.63e-05 [2.16e-05, 0.00138] | 1.29 [1.29, 1.29] (6 covered rows) | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 176 | 0.00042 | 0.000508 [0.00031, 0.00435] | 1 [1, 1] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 176 | 3.86e-05 | 3.22e-05 [5.95e-06, 5.02e-05] | 0.809 [0.809, 0.809] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| reflector_noise | 176 | 0.000108 | 0.000129 [2.23e-05, 0.000201] | 1.32 [1.2, 1.44] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 41, R - Q.T @ A is too large 7 |
| input_precision | 176 | 0.000988 | 0.000691 [0.000345, 0.00276] | 0.699 [0.699, 0.699] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 352 | 9.44e-05 | 8.63e-05 [4.32e-05, 0.00276] | 0.914 [0.914, 0.914] (6 covered rows) | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 352 | 0.000839 | 0.00109 [0.00064, 0.0124] | 1.04 [1.04, 1.04] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 352 | 5.45e-05 | 4.76e-05 [1e-05, 8e-05] | 0.882 [0.873, 0.892] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| reflector_noise | 352 | 0.000192 | 0.000229 [4.76e-05, 0.000381] | 1.14 [1.09, 1.19] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| input_precision | 352 | 0.00198 | 0.00138 [0.000691, 0.00552] | 0.699 [0.699, 1.4] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 512 | 0.000114 | 0.000173 [4.32e-05, 0.00276] | 1.14 [0.758, 1.52] (6 covered rows) | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 512 | 0.00122 | 0.00161 [0.000945, 0.0216] | 1.03 [1.02, 1.05] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 512 | 6.58e-05 | 5.91e-05 [1.19e-05, 9.72e-05] | 0.884 [0.87, 0.899] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| reflector_noise | 512 | 0.000265 | 0.000353 [7.03e-05, 0.000544] | 1.33 [1.28, 1.39] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 42, R - Q.T @ A is too large 6 |
| input_precision | 512 | 0.00287 | 0.00276 [0.00138, 0.011] | 0.961 [0.961, 0.961] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| precision | 1024 | 0.000161 | 0.000173 [4.32e-05, 0.00552] | 1.07 [1.07, 1.07] (6 covered rows) | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 1024 | 0.00244 | 0.00343 [0.00189, 0.0618] | 1.02 [1.02, 1.02] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 1024 | 9.3e-05 | 8.45e-05 [1.7e-05, 0.000148] | 0.908 [0.908, 0.908] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| reflector_noise | 1024 | 0.00048 | 0.000593 [0.0001, 0.000998] | 1.2 [1.17, 1.24] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 45, R - Q.T @ A is too large 3 |
| input_precision | 1024 | 0.00575 | 0.00552 [0.00276, 0.0442] | 0.961 [0.961, 0.961] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
