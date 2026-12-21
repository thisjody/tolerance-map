# eigh acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 8eea29c87a1159cda6f79de4c53db4d9aaea5643
- source hash: c62a614273d6284c7dbd14c56835c754fc403dd9a8fc9eeb6648cdbc5139590b
- checker problems/linalg/eigh_py/reference.py sha256: 56c91b22d96a078dcb2d77c89b8f5a74e6873a2ccee5c22b6853c04b9e666c7c
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512], batch [4, 4, 4, 2], cases 11 (dense, spectrum, psd, rankdef, nearrank, repeated, clustered, diagonal, band, rowscale, mixed), cond [0, 2, 4], seeds [101, 202]
- 264 grid points, 180 distinct inputs: a grid point whose generated input is bit-identical to another's (sha256 of the tensors) is measured once, under the label of the one that the most of the defects run have a model covering (the first of a tie, in the order cases x cond x seed as given); map.csv same_input_as names the others
- grid points measured under another label, per case: dense 0 of 24, spectrum 0 of 24, psd 0 of 24, rankdef 0 of 24, nearrank 0 of 24, repeated 16 of 24, clustered 16 of 24, diagonal 12 of 24, band 16 of 24, mixed 0 of 24, rowscale 24 of 24
- no row of its own: rowscale

predicted is given only for the inputs each defect's model covers (predict.py):
- precision: dense at cond 0
- value_noise: dense at cond 0
- vector_noise: dense at cond 0
- vector_tilt: every case
- order_swap: every case
- input_precision: dense at cond 0

A covered row has a ratio only if the checker test its model describes is the one that rejected (map.csv compared_with = model). A covered row that another test rejected first has no ratio (compared_with = other_test); it is counted below as "another test rejected first", with that test. A covered row with no threshold (non-monotone, always-pass, always-fail, no-effect, reference-rejected) has compared_with = no_threshold; a row the model does not cover has it empty.

measured = sqrt(accepted * rejected), the geometric middle of the final bracket, over the covered rows the modelled test rejected (compared_with = model: what predicted describes) and over every row with a threshold (all inputs); ratio = measured / predicted, except against a lower bound, where ratio = rejected / predicted, at least 1 by construction. Counts are over the distinct inputs of the grid cases x cond x seed.

| defect | n | predicted | measured, covered median [min, max] | measured, all inputs median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|---|
| precision | 32 | 0.000141 | 8.63e-05 [8.63e-05, 8.63e-05] | 8.63e-05 [8.63e-05, 0.00138] | 0.613 [0.613, 0.613] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 42, A @ Q - Q @ diag(L) is too large 3 |
| value_noise | 32 | 0.000381 | 0.000455 [0.000438, 0.000473] | 0.000338 [0.00019, 0.000761] | 1.19 [1.15, 1.24] (2 covered rows, 2 with a threshold) | threshold 45 | A @ Q - Q @ diag(L) is too large 41, eigenvalues must be sorted in ascending order 4 |
| vector_noise | 32 | 5.98e-05 | 4.41e-05 [4.22e-05, 4.61e-05] | 4.61e-05 [4.22e-05, 0.00019] | 0.739 [0.707, 0.771] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| vector_tilt | 32 | 0.000381 | 0.000381 [0.000381, 0.000381] | 0.000381 [0.000381, 0.000381] | 0.998 [0.998, 0.998] (45 covered rows, 45 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| order_swap | 32 | 0.000381 (lower bound) | 0.000544 [0.000389, 1.98] | 0.000544 [0.000389, 1.98] | 1.46 [1.03, 5.24e+03] (45 covered rows, 45 with a threshold) | threshold 45 | eigenvalues must be sorted in ascending order 45 |
| input_precision | 32 | 0.0018 | 0.00138 [0.00138, 0.00138] | 0.00138 [0.00138, 0.00276] | 0.769 [0.769, 0.769] (2 covered rows, 2 with a threshold) | threshold 45 | A @ Q - Q @ diag(L) is too large 45 |
| precision | 176 | 0.00033 | 0.000345 [0.000345, 0.000345] | 0.000345 [0.000345, 0.011] | 1.05 [1.05, 1.05] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 42, A @ Q - Q @ diag(L) is too large 3 |
| value_noise | 176 | 0.0021 | 0.00237 [0.00237, 0.00237] | 0.00131 [0.000876, 0.00421] | 1.13 [1.13, 1.13] (2 covered rows, 2 with a threshold; another test rejected first on 1: eigenvalues must be sorted in ascending order 1) | threshold 45 | A @ Q - Q @ diag(L) is too large 39, eigenvalues must be sorted in ascending order 6 |
| vector_noise | 176 | 0.00014 | 0.000119 [0.000118, 0.000121] | 0.000121 [0.000114, 0.00105] | 0.852 [0.843, 0.862] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| vector_tilt | 176 | 0.0021 | 0.00211 [0.00211, 0.00211] | 0.00211 [0.00211, 0.00211] | 1 [1, 1] (45 covered rows, 45 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| order_swap | 176 | 0.0021 (lower bound) | 0.00218 [0.00211, 1.98] | 0.00218 [0.00211, 1.98] | 1.06 [1.02, 953] (45 covered rows, 45 with a threshold) | threshold 45 | eigenvalues must be sorted in ascending order 45 |
| input_precision | 176 | 0.00988 | 0.011 [0.011, 0.011] | 0.011 [0.00552, 0.011] | 1.12 [1.12, 1.12] (2 covered rows, 2 with a threshold) | threshold 45 | A @ Q - Q @ diag(L) is too large 45 |
| precision | 352 | 0.000467 | 0.000345 [0.000345, 0.000345] | 0.000345 [0.000345, 0.0221] | 0.74 [0.74, 0.74] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 42, A @ Q - Q @ diag(L) is too large 3 |
| value_noise | 352 | 0.0042 | - | 0.00248 [0.00175, 0.00843] | - (2 covered rows, 2 with a threshold; another test rejected first on 2: eigenvalues must be sorted in ascending order 2) | threshold 45 | eigenvalues must be sorted in ascending order 10, A @ Q - Q @ diag(L) is too large 35 |
| vector_noise | 352 | 0.000198 | 0.000175 [0.000175, 0.000175] | 0.000175 [0.000175, 0.00211] | 0.88 [0.88, 0.88] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| vector_tilt | 352 | 0.0042 | 0.00421 [0.00421, 0.00421] | 0.00421 [0.00421, 0.00421] | 1 [1, 1] (45 covered rows, 45 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| order_swap | 352 | 0.0042 (lower bound) | 0.00421 [0.00421, 1.98] | 0.00421 [0.00421, 1.98] | 1.02 [1.02, 477] (45 covered rows, 45 with a threshold) | threshold 45 | eigenvalues must be sorted in ascending order 45 |
| input_precision | 352 | 0.0198 | 0.0221 [0.0221, 0.0221] | 0.0221 [0.00552, 0.0221] | 1.12 [1.12, 1.12] (2 covered rows, 2 with a threshold) | threshold 45 | A @ Q - Q @ diag(L) is too large 45 |
| precision | 512 | 0.000563 | 0.000691 [0.000691, 0.000691] | 0.000691 [0.000691, 0.0221] | 1.23 [1.23, 1.23] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 42, A @ Q - Q @ diag(L) is too large 3 |
| value_noise | 512 | 0.0061 | - | 0.00366 [0.00248, 0.0122] | - (2 covered rows, 2 with a threshold; another test rejected first on 2: eigenvalues must be sorted in ascending order 2) | threshold 45 | eigenvalues must be sorted in ascending order 14, A @ Q - Q @ diag(L) is too large 31 |
| vector_noise | 512 | 0.000239 | 0.000219 [0.000219, 0.000219] | 0.000219 [0.00021, 0.00304] | 0.916 [0.916, 0.916] (2 covered rows, 2 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| vector_tilt | 512 | 0.0061 | 0.00609 [0.00609, 0.00609] | 0.00609 [0.00609, 0.00609] | 0.998 [0.998, 0.998] (45 covered rows, 45 with a threshold) | threshold 45 | Q is not orthogonal enough 45 |
| order_swap | 512 | 0.0061 (lower bound) | 0.00622 [0.00609, 1.98] | 0.00622 [0.00609, 1.98] | 1.03 [1.01, 328] (45 covered rows, 45 with a threshold) | threshold 45 | eigenvalues must be sorted in ascending order 45 |
| input_precision | 512 | 0.0287 | 0.0221 [0.0221, 0.0221] | 0.0221 [0.011, 0.0442] | 0.769 [0.769, 0.769] (2 covered rows, 2 with a threshold) | threshold 45 | A @ Q - Q @ diag(L) is too large 45 |
