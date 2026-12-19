# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 5cdb0396139947a3a819a7cf63bceaa50cce5e7e
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [2048], batch [1], cases 10, cond [0, 2, 4], seeds [101, 202]

predicted and ratio are given only for the inputs each defect's model covers (predict.py), and the ratio summary is over those rows:
- precision: dense
- r_noise: dense at cond 0
- tau_scale: dense
- reflector_noise: dense
- input_precision: dense

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted. Counts are over cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 2048 | 0.000228 | 0.000345 [8.63e-05, 0.011] | 1.14 [0.758, 1.52] (6 covered rows) | threshold 60 | Q is not orthogonal enough 48, R - Q.T @ A is too large 12 |
| r_noise | 2048 | 0.00488 | 0.00686 [0.00386, 0.179] | 1.02 [1.02, 1.02] (2 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
| tau_scale | 2048 | 0.000132 | 0.000125 [2.11e-05, 0.000219] | 0.949 [0.949, 0.949] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| reflector_noise | 2048 | 0.000879 | 0.00119 [0.000242, 0.00225] | 1.34 [1.28, 1.41] (6 covered rows) | threshold 48, no-effect 12 | Q is not orthogonal enough 48 |
| input_precision | 2048 | 0.0115 | 0.011 [0.00552, 0.0884] | 0.961 [0.961, 0.961] (6 covered rows) | threshold 60 | R - Q.T @ A is too large 60 |
