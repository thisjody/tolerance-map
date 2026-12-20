# qr_v2 acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 28bd3cecb9f6800393d214af14a9abb06b18e9a4
- source hash: 165518b2c0045b2160a1ec587961f9212f787bd713bb20fe2ae08a957695e0d5
- checker problems/linalg/qr_v2/reference.py sha256: 56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [2048], batch [1], cases 10, cond [0, 2, 4], seeds [101, 202]
- 60 grid points, 44 distinct inputs: a grid point whose generated input is bit-identical to another's (sha256 of the tensors) is measured once, under the label of the one that the most of the defects run have a model covering (the first of a tie, in the order cases x cond x seed as given); map.csv same_input_as names the others
- grid points measured under another label, per case: dense 0 of 6, upper 0 of 6, diagonal 2 of 6, rankdef 0 of 6, nearrank 0 of 6, clustered 4 of 6, band 0 of 6, nearcollinear 0 of 6, rowscale 4 of 6, mixed 6 of 6
- no row of its own: mixed

predicted is given only for the inputs each defect's model covers (predict.py):
- precision: dense
- r_noise: dense at cond 0
- tau_scale: dense
- reflector_noise: dense
- input_precision: dense

A covered row has a ratio only if the checker test its model describes is the one that rejected (map.csv compared_with = model). A covered row that another test rejected first has no ratio (compared_with = other_test); it is counted below as "another test rejected first", with that test. A covered row with no threshold (non-monotone, always-pass, always-fail, no-effect, reference-rejected) has compared_with = no_threshold; a row the model does not cover has it empty.

measured = sqrt(accepted * rejected), the geometric middle of the final bracket; ratio = measured / predicted, except against a lower bound, where ratio = rejected / predicted, at least 1 by construction. Counts are over the distinct inputs of the grid cases x cond x seed.

| defect | n | predicted | measured median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|
| precision | 2048 | 0.000228 | 0.000345 [8.63e-05, 0.011] | 1.14 [0.758, 1.52] (6 covered rows, 6 with a threshold) | threshold 44 | Q is not orthogonal enough 34, R - Q.T @ A is too large 10 |
| r_noise | 2048 | 0.00488 | 0.00686 [0.00386, 0.179] | 1.02 [1.02, 1.02] (2 covered rows, 2 with a threshold) | threshold 44 | R - Q.T @ A is too large 44 |
| tau_scale | 2048 | 0.000132 | 0.000125 [2.11e-05, 0.000219] | 0.949 [0.949, 0.949] (6 covered rows, 6 with a threshold) | threshold 34, no-effect 10 | Q is not orthogonal enough 34 |
| reflector_noise | 2048 | 0.000879 | 0.00119 [0.000229, 0.00218] | 1.29 [1.24, 1.35] (6 covered rows, 6 with a threshold) | threshold 34, no-effect 10 | Q is not orthogonal enough 34 |
| input_precision | 2048 | 0.0115 | 0.011 [0.00552, 0.0884] | 0.961 [0.961, 0.961] (6 covered rows, 6 with a threshold) | threshold 44 | R - Q.T @ A is too large 44 |
