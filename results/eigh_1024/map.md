# eigh acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 8eea29c87a1159cda6f79de4c53db4d9aaea5643
- source hash: c62a614273d6284c7dbd14c56835c754fc403dd9a8fc9eeb6648cdbc5139590b
- checker problems/linalg/eigh_py/reference.py sha256: 56c91b22d96a078dcb2d77c89b8f5a74e6873a2ccee5c22b6853c04b9e666c7c
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [1024], batch [1], cases 11 (dense, spectrum, psd, rankdef, nearrank, repeated, clustered, diagonal, band, rowscale, mixed), cond [0, 2], seeds [101]
- 22 grid points, 16 distinct inputs: a grid point whose generated input is bit-identical to another's (sha256 of the tensors) is measured once, under the label of the one that the most of the defects run have a model covering (the first of a tie, in the order cases x cond x seed as given); map.csv same_input_as names the others
- grid points measured under another label, per case: dense 0 of 2, spectrum 0 of 2, psd 0 of 2, rankdef 0 of 2, nearrank 0 of 2, repeated 1 of 2, clustered 1 of 2, diagonal 0 of 2, band 1 of 2, rowscale 1 of 2, mixed 2 of 2
- no row of its own: mixed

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
| precision | 1024 | 0.000796 | 0.000691 [0.000691, 0.000691] | 0.000691 [0.000691, 0.0442] | 0.867 [0.867, 0.867] (1 covered row, 1 with a threshold) | threshold 16 | Q is not orthogonal enough 14, A @ Q - Q @ diag(L) is too large 2 |
| value_noise | 1024 | 0.0122 | - | 0.00744 [0.00496, 0.0174] | - (1 covered row, 1 with a threshold; another test rejected first on 1: eigenvalues must be sorted in ascending order 1) | threshold 16 | eigenvalues must be sorted in ascending order 8, A @ Q - Q @ diag(L) is too large 8 |
| vector_noise | 1024 | 0.000338 | 0.00031 [0.00031, 0.00031] | 0.00031 [0.00031, 0.00609] | 0.916 [0.916, 0.916] (1 covered row, 1 with a threshold) | threshold 16 | Q is not orthogonal enough 16 |
| vector_tilt | 1024 | 0.0122 | 0.0122 [0.0122, 0.0122] | 0.0122 [0.0122, 0.0122] | 0.998 [0.998, 0.998] (16 covered rows, 16 with a threshold) | threshold 16 | Q is not orthogonal enough 16 |
| order_swap | 1024 | 0.0122 (lower bound) | 0.0198 [0.0122, 1.98] | 0.0198 [0.0122, 1.98] | 1.66 [1.01, 164] (16 covered rows, 14 with a threshold) | threshold 14, always-pass 2 | eigenvalues must be sorted in ascending order 14 |
| input_precision | 1024 | 0.0575 | 0.0442 [0.0442, 0.0442] | 0.0442 [0.0221, 0.0884] | 0.769 [0.769, 0.769] (1 covered row, 1 with a threshold) | threshold 16 | A @ Q - Q @ diag(L) is too large 16 |
