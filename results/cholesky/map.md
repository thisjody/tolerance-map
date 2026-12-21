# cholesky acceptance map

- torch 2.16.0+cpu, threads 2
- torch.cuda.is_available() = False
- device: cpu
- input stream: CPU: different input stream from the audit's; expect different draws, not the recorded inputs
- code commit: 8eea29c87a1159cda6f79de4c53db4d9aaea5643
- source hash: c62a614273d6284c7dbd14c56835c754fc403dd9a8fc9eeb6648cdbc5139590b
- checker problems/linalg/cholesky_py/reference.py sha256: b0334971a413f3a19be634574d54f3885cfdeb1089594df7f1f2759954a0a2ea
- reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df
- sizes [32, 176, 352, 512, 1024], batch [4, 4, 4, 4, 2], cases 6 (dense, diagonal, spectrum, lowrank, rowscale, tridiagonal), cond [1, 2, 4, 5], seeds [101, 202]
- 240 grid points, 160 distinct inputs: a grid point whose generated input is bit-identical to another's (sha256 of the tensors) is measured once, under the label of the one that the most of the defects run have a model covering (the first of a tie, in the order cases x cond x seed as given); map.csv same_input_as names the others
- grid points measured under another label, per case: dense 10 of 40, diagonal 20 of 40, spectrum 0 of 40, lowrank 10 of 40, rowscale 10 of 40, tridiagonal 30 of 40

predicted is given only for the inputs each defect's model covers (predict.py):
- precision: dense
- l_noise: dense
- upper_leak: dense
- input_precision: dense

A covered row has a ratio only if the checker test its model describes is the one that rejected (map.csv compared_with = model). A covered row that another test rejected first has no ratio (compared_with = other_test); it is counted below as "another test rejected first", with that test. A covered row with no threshold (non-monotone, always-pass, always-fail, no-effect, reference-rejected) has compared_with = no_threshold; a row the model does not cover has it empty.

measured = sqrt(accepted * rejected), the geometric middle of the final bracket, over the covered rows the modelled test rejected (compared_with = model: what predicted describes) and over every row with a threshold (all inputs); ratio = measured / predicted, except against a lower bound, where ratio = rejected / predicted, at least 1 by construction. Counts are over the distinct inputs of the grid cases x cond x seed.

| defect | n | predicted | measured, covered median [min, max] | measured, all inputs median [min, max] | ratio median [min, max] | statuses | rejected by |
|---|---|---|---|---|---|---|---|
| precision | 32 | 0.000152 | 8.63e-05 [8.63e-05, 8.63e-05] | 8.63e-05 [4.32e-05, 0.000173] | 0.568 [0.568, 0.568] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| l_noise | 32 | 6.46e-05 | 5.74e-05 [5.24e-05, 6.24e-05] | 5.24e-05 [3.87e-05, 6.44e-05] | 0.889 [0.812, 0.966] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| upper_leak | 32 | 3.73e-05 | 4.41e-05 [4.22e-05, 4.76e-05] | 6.09e-05 [2.62e-05, 0.000402] | 1.18 [1.13, 1.28] (6 covered rows, 6 with a threshold) | threshold 28, no-effect 4 | output is not lower triangular enough 20, L @ L.T does not reconstruct A 8 |
| input_precision | 32 | 0.000212 | 0.000173 [0.000173, 0.000173] | 0.000173 [2.7e-06, 0.000345] | 0.816 [0.816, 0.816] (6 covered rows, 5 with a threshold) | threshold 31, non-monotone 1 | L @ L.T does not reconstruct A 26, output diagonal must be strictly positive 5 |
| precision | 176 | 0.000765 | 0.000345 [0.000345, 0.000691] | 0.000518 [0.000345, 0.000691] | 0.451 [0.451, 0.903] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| l_noise | 176 | 0.000325 | 0.000303 [0.000297, 0.00031] | 0.000297 [0.00021, 0.000368] | 0.934 [0.914, 0.954] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| upper_leak | 176 | 0.000184 | 0.000201 [0.000201, 0.000219] | 0.000319 [0.000125, 0.00218] | 1.09 [1.09, 1.19] (6 covered rows, 6 with a threshold) | threshold 28, no-effect 4 | output is not lower triangular enough 20, L @ L.T does not reconstruct A 8 |
| input_precision | 176 | 0.00116 | 0.00138 [0.000691, 0.00138] | 0.000691 [2.7e-06, 0.00138] | 1.19 [0.594, 1.19] (6 covered rows, 6 with a threshold; another test rejected first on 3: output diagonal must be strictly positive 3) | threshold 32 | L @ L.T does not reconstruct A 19, output diagonal must be strictly positive 13 |
| precision | 352 | 0.00149 | 0.000691 [0.000691, 0.000691] | 0.00104 [0.000691, 0.00138] | 0.463 [0.463, 0.463] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| l_noise | 352 | 0.000633 | 0.00064 [0.00064, 0.00064] | 0.00063 [0.00042, 0.000737] | 1.01 [1.01, 1.01] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| upper_leak | 352 | 0.000358 | 0.000381 [0.000368, 0.000402] | 0.000639 [0.000242, 0.0046] | 1.06 [1.03, 1.12] (6 covered rows, 6 with a threshold) | threshold 28, no-effect 4 | output is not lower triangular enough 20, L @ L.T does not reconstruct A 8 |
| input_precision | 352 | 0.00233 | 0.00276 [0.00276, 0.00276] | 0.00138 [5.39e-06, 0.00276] | 1.19 [1.19, 1.19] (6 covered rows, 6 with a threshold; another test rejected first on 4: output diagonal must be strictly positive 4) | threshold 32 | L @ L.T does not reconstruct A 18, output diagonal must be strictly positive 14 |
| precision | 512 | 0.00215 | 0.00138 [0.00138, 0.00138] | 0.00138 [0.00138, 0.00276] | 0.644 [0.644, 0.644] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| l_noise | 512 | 0.000911 | 0.000915 [0.000915, 0.000945] | 0.000915 [0.00062, 0.00109] | 1 [1, 1.04] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| upper_leak | 512 | 0.000515 | 0.000544 [0.000544, 0.000574] | 0.000907 [0.000338, 0.00622] | 1.06 [1.06, 1.11] (6 covered rows, 6 with a threshold) | threshold 28, no-effect 4 | output is not lower triangular enough 20, L @ L.T does not reconstruct A 8 |
| input_precision | 512 | 0.00338 | 0.00276 [0.00276, 0.00276] | 0.00207 [5.39e-06, 0.00276] | 0.816 [0.816, 0.816] (6 covered rows, 6 with a threshold; another test rejected first on 4: output diagonal must be strictly positive 4) | threshold 32 | L @ L.T does not reconstruct A 18, output diagonal must be strictly positive 14 |
| precision | 1024 | 0.00422 | 0.00276 [0.00276, 0.00276] | 0.00276 [0.00276, 0.00552] | 0.654 [0.654, 0.654] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| l_noise | 1024 | 0.00179 | 0.00186 [0.00183, 0.00193] | 0.00189 [0.00124, 0.00206] | 1.04 [1.02, 1.08] (6 covered rows, 6 with a threshold) | threshold 32 | L @ L.T does not reconstruct A 32 |
| upper_leak | 1024 | 0.00101 | 0.00109 [0.00109, 0.00115] | 0.00181 [0.000676, 0.0129] | 1.07 [1.07, 1.13] (6 covered rows, 6 with a threshold) | threshold 28, no-effect 4 | output is not lower triangular enough 20, L @ L.T does not reconstruct A 8 |
| input_precision | 1024 | 0.00677 | 0.00552 [0.00552, 0.00552] | 0.00414 [2.7e-06, 0.00552] | 0.816 [0.816, 0.816] (6 covered rows, 6 with a threshold; another test rejected first on 4: output diagonal must be strictly positive 4) | threshold 32 | L @ L.T does not reconstruct A 16, output diagonal must be strictly positive 16 |
