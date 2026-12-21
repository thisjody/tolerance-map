# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 8eea29c87a1159cda6f79de4c53db4d9aaea5643
- source hash: c62a614273d6284c7dbd14c56835c754fc403dd9a8fc9eeb6648cdbc5139590b
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 10 (dense, upper, diagonal, rankdef, nearrank, clustered, band, nearcollinear, rowscale, mixed), cond [0, 2, 4], seeds [101, 202]
- 300 grid points, 250 distinct inputs: a grid point whose generated input is bit-identical to another's (sha256 of the tensors) is measured once, under the label of the one that the most of the defects run have a model covering (the first of a tie, in the order cases x cond x seed as given); map.csv same_input_as names the others
- grid points measured under another label, per case: dense 0 of 30, upper 0 of 30, diagonal 10 of 30, rankdef 0 of 30, nearrank 0 of 30, clustered 20 of 30, band 0 of 30, nearcollinear 0 of 30, rowscale 20 of 30, mixed 0 of 30

predicted is given only for the inputs each defect's model covers (predict.py):
- precision: dense
- r_noise: dense at cond 0
- tau_scale: dense
- reflector_noise: dense
- input_precision: dense

A covered row has a ratio only if the checker test its model describes is the one that rejected (map.csv compared_with = model). A covered row that another test rejected first has no ratio (compared_with = other_test); it is counted below as "another test rejected first", with that test. A covered row with no threshold (non-monotone, always-pass, always-fail, no-effect, reference-rejected) has compared_with = no_threshold; a row the model does not cover has it empty.

measured = sqrt(accepted * rejected), the geometric middle of the final bracket, over the covered rows the modelled test rejected (compared_with = model: what predicted describes) and over every row with a threshold (all inputs); ratio = measured / predicted, except against a lower bound, where ratio = rejected / predicted, at least 1 by construction. Counts are over the distinct inputs of the grid cases x cond x seed.

| defect | n | predicted | measured, covered median [min, max] | measured, all inputs median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|---|
| precision | 32 | 2.85e-05 | 2.16e-05 [2.16e-05, 2.16e-05] | 2.16e-05 [2.16e-05, 0.000345] | 0.758 [0.758, 0.758] (6 covered rows, 6 with a threshold) | threshold 50 | Q is not orthogonal enough 34, R - Q.T @ A is too large 16 |
| r_noise | 32 | 7.63e-05 | 8.45e-05 [8.45e-05, 8.45e-05] | 9.78e-05 [4.76e-05, 0.000338] | 1.11 [1.11, 1.11] (2 covered rows, 2 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| tau_scale | 32 | 1.64e-05 | 1.24e-05 [1.22e-05, 1.26e-05] | 1.26e-05 [5.45e-06, 1.65e-05] | 0.752 [0.739, 0.764] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 38, R - Q.T @ A is too large 2 |
| reflector_noise | 32 | 2.79e-05 | 2.51e-05 [2.51e-05, 3.4e-05] | 3.29e-05 [1.7e-05, 4.22e-05] | 0.901 [0.901, 1.22] (6 covered rows, 6 with a threshold; another test rejected first on 1: R - Q.T @ A is too large 1) | threshold 40, no-effect 10 | Q is not orthogonal enough 33, R - Q.T @ A is too large 7 |
| input_precision | 32 | 0.00018 | 0.000173 [0.000173, 0.000173] | 0.000173 [8.63e-05, 0.000345] | 0.961 [0.961, 0.961] (6 covered rows, 6 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| precision | 176 | 6.68e-05 | 8.63e-05 [8.63e-05, 8.63e-05] | 8.63e-05 [2.16e-05, 0.00138] | 1.29 [1.29, 1.29] (6 covered rows, 6 with a threshold) | threshold 50 | Q is not orthogonal enough 40, R - Q.T @ A is too large 10 |
| r_noise | 176 | 0.00042 | 0.00042 [0.00042, 0.00042] | 0.000544 [0.00031, 0.00435] | 1 [1, 1] (2 covered rows, 2 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| tau_scale | 176 | 3.86e-05 | 3.12e-05 [3.12e-05, 3.12e-05] | 3.22e-05 [5.95e-06, 5.02e-05] | 0.809 [0.809, 0.809] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 40 |
| reflector_noise | 176 | 0.000108 | 0.000137 [0.000125, 0.000148] | 0.000136 [2.3e-05, 0.00019] | 1.27 [1.16, 1.38] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 35, R - Q.T @ A is too large 5 |
| input_precision | 176 | 0.000988 | 0.000691 [0.000691, 0.000691] | 0.000691 [0.000345, 0.00276] | 0.699 [0.699, 0.699] (6 covered rows, 6 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| precision | 352 | 9.44e-05 | 8.63e-05 [8.63e-05, 8.63e-05] | 8.63e-05 [4.32e-05, 0.00276] | 0.914 [0.914, 0.914] (6 covered rows, 6 with a threshold) | threshold 50 | Q is not orthogonal enough 40, R - Q.T @ A is too large 10 |
| r_noise | 352 | 0.000839 | 0.000876 [0.000876, 0.000876] | 0.00112 [0.00064, 0.0124] | 1.04 [1.04, 1.04] (2 covered rows, 2 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| tau_scale | 352 | 5.45e-05 | 4.81e-05 [4.76e-05, 4.86e-05] | 4.76e-05 [1e-05, 8e-05] | 0.882 [0.873, 0.892] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 40 |
| reflector_noise | 352 | 0.000192 | 0.000243 [0.000236, 0.000249] | 0.000249 [4.86e-05, 0.000357] | 1.26 [1.23, 1.3] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 38, R - Q.T @ A is too large 2 |
| input_precision | 352 | 0.00198 | 0.00138 [0.00138, 0.00276] | 0.00138 [0.000691, 0.00552] | 0.699 [0.699, 1.4] (6 covered rows, 6 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| precision | 512 | 0.000114 | 0.000129 [8.63e-05, 0.000173] | 0.000129 [4.32e-05, 0.00276] | 1.14 [0.758, 1.52] (6 covered rows, 6 with a threshold) | threshold 50 | Q is not orthogonal enough 40, R - Q.T @ A is too large 10 |
| r_noise | 512 | 0.00122 | 0.00126 [0.00124, 0.00128] | 0.00161 [0.000945, 0.0216] | 1.03 [1.02, 1.05] (2 covered rows, 2 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| tau_scale | 512 | 6.58e-05 | 5.81e-05 [5.72e-05, 5.91e-05] | 5.72e-05 [1.19e-05, 9.72e-05] | 0.884 [0.87, 0.899] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 40 |
| reflector_noise | 512 | 0.000265 | 0.000343 [0.000338, 0.000349] | 0.000338 [7.42e-05, 0.000544] | 1.3 [1.28, 1.32] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 38, R - Q.T @ A is too large 2 |
| input_precision | 512 | 0.00287 | 0.00276 [0.00276, 0.00276] | 0.00276 [0.00138, 0.011] | 0.961 [0.961, 0.961] (6 covered rows, 6 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| precision | 1024 | 0.000161 | 0.000173 [0.000173, 0.000173] | 0.000173 [4.32e-05, 0.00552] | 1.07 [1.07, 1.07] (6 covered rows, 6 with a threshold) | threshold 50 | Q is not orthogonal enough 40, R - Q.T @ A is too large 10 |
| r_noise | 1024 | 0.00244 | 0.00248 [0.00248, 0.00248] | 0.00364 [0.00189, 0.0618] | 1.02 [1.02, 1.02] (2 covered rows, 2 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
| tau_scale | 1024 | 9.3e-05 | 8.45e-05 [8.45e-05, 8.45e-05] | 8.45e-05 [1.7e-05, 0.000148] | 0.908 [0.908, 0.908] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 40 |
| reflector_noise | 1024 | 0.00048 | 0.000637 [0.00062, 0.000654] | 0.00062 [0.0001, 0.00112] | 1.33 [1.29, 1.36] (6 covered rows, 6 with a threshold) | threshold 40, no-effect 10 | Q is not orthogonal enough 39, R - Q.T @ A is too large 1 |
| input_precision | 1024 | 0.00575 | 0.00552 [0.00552, 0.00552] | 0.00552 [0.00276, 0.0442] | 0.961 [0.961, 0.961] (6 covered rows, 6 with a threshold) | threshold 50 | R - Q.T @ A is too large 50 |
