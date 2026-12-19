# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 6
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: e532756e7b1590026b0dad61673ed0031dd2cd9b
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176], batch [4, 4], cases 10, cond [0], seeds [101]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense
- r_noise: dense at cond 0
- tau_scale: dense
- reflector_noise: dense
- input_precision: dense

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 32 | 2.85e-05 | 2.16e-05 [2.16e-05, 0.000173] | 0.758 [0.758, 0.758] | threshold 10 | Q is not orthogonal enough 6, R - Q.T @ A is too large 4 |
| r_noise | 32 | 7.63e-05 | 8.45e-05 [5.48e-05, 0.000327] | 1.11 [1.11, 1.11] | threshold 10 | R - Q.T @ A is too large 10 |
| tau_scale | 32 | 1.64e-05 | 1.26e-05 [9.68e-06, 1.65e-05] | 0.764 [0.764, 0.764] | threshold 8, no-effect 2 | Q is not orthogonal enough 7, R - Q.T @ A is too large 1 |
| reflector_noise | 32 | 2.79e-05 | 2.62e-05 [1.94e-05, 4.22e-05] | 0.941 [0.941, 0.941] | threshold 8, no-effect 2 | Q is not orthogonal enough 6, R - Q.T @ A is too large 2 |
| input_precision | 32 | 0.00018 | 0.000173 [8.63e-05, 0.000173] | 0.961 [0.961, 0.961] | threshold 10 | R - Q.T @ A is too large 10 |
| precision | 176 | 6.68e-05 | 8.63e-05 [2.16e-05, 0.00138] | 1.29 [1.29, 1.29] | threshold 10 | Q is not orthogonal enough 8, R - Q.T @ A is too large 2 |
| r_noise | 176 | 0.00042 | 0.00042 [0.000327, 0.00435] | 1 [1, 1] | threshold 10 | R - Q.T @ A is too large 10 |
| tau_scale | 176 | 3.86e-05 | 3.22e-05 [5.95e-06, 4.86e-05] | 0.809 [0.809, 0.809] | threshold 8, no-effect 2 | Q is not orthogonal enough 8 |
| reflector_noise | 176 | 0.000108 | 0.000137 [2.23e-05, 0.000184] | 1.44 [1.44, 1.44] | threshold 8, no-effect 2 | Q is not orthogonal enough 7, R - Q.T @ A is too large 1 |
| input_precision | 176 | 0.000988 | 0.000691 [0.000345, 0.00138] | 0.699 [0.699, 0.699] | threshold 10 | R - Q.T @ A is too large 10 |
