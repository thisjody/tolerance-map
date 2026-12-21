# tolerance-map: the mathematics, for a reviewer

This note is for a reader who wants to check the reasoning. It gives, for three numerical checkers,
the exact acceptance tests, the exact perturbations planted, the derivation of each predicted
threshold, the measurements beside the predictions, and the two results that are not thresholds.
Everything here can be checked against `src/tolerance_map/predict.py` (the derivations, as a docstring),
`src/tolerance_map/defects.py` (the perturbations) and the files in `results/`.

**The part most in need of a check** is section 5: the first-order models, and in particular the
random-reflector model for QR orthogonality (5.1), which carries the most assumptions. Section 12 lists
the open questions. A perturbation here is what the code and `README.md` call a defect.

## 1. The result in one paragraph

Three competition checkers for batched float32 QR, Cholesky and symmetric eigendecomposition accept an
answer when a residual is below $`c\,n\,\varepsilon`$ times a scale, with $`\varepsilon = 2^{-23}`$ and $`c`$
between 8 and 400. This work plants a known relative perturbation of size $`t`$ in a correct answer and finds the
largest $`t`$ each checker accepts. Three things come out. The accepted $`t`$ grows with $`n`$, like $`n`$,
$`\sqrt n`$ or $`n/\ln n`$ depending on the perturbation (section 6). For 14 perturbations an estimate
of the threshold can be derived from the checker's own rule with no fitted constant, and wherever the
test the derivation describes is the one that rejects, the measurement is between 0.45 and 1.52 times
the derived value, row by row (section 7). For a fifteenth the derivation gives a lower bound. At $`n = 1024`$ the QR checker accepts, in the median
case, a correct factorization (float64, cast to float32) of an input rounded to 8 significant bits:
44 of the 50 inputs of the map at that size, batch 2. The audit's record, on its own batches of 60,
conditioning settings and the vendor's float32 routine, has 105 of 150 passing; the two are not the
same experiment.

## 2. Earlier work, and what is different here

The method is not new here.

- Scoring a benchmark's checker by planting faults, and the term "tolerance blind band", are from
  "Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles" (arXiv 2609.22220). It
  studies checkers that compare against a reference output, on machine-learning operators.
- An independent audit of this competition (Fountoulakis, Melnichenko et al., arXiv 2611.21570) ran one
  degraded control per problem through the checkers: the vendor routine on an input first rounded to a
  lower precision (bfloat16 for QR and Cholesky; for eigendecomposition the 8-bit format the audit
  calls float8 e4m3).
- Demmel et al., "How to grade the accuracy of the BLAS" (arXiv 2609.12307), is on tests built to
  resist gaming.

What is added: the checkers here are residual tests for matrix factorizations; the perturbation is on a
continuous dial, so the result is a threshold and not a pass/fail count; and each threshold is set
beside a derivation of what it should be.

## 3. Setting

Notation. $`\varepsilon = 2^{-23}`$ (`torch.finfo(float32).eps`). $`\|\cdot\|_1`$ is the matrix 1-norm,
the largest absolute column sum; it is the only norm the checkers use. Inputs are batches of
$`n \times n`$ float32 matrices. A batch is accepted when every matrix in it passes.

The checkers are the organizers' files, loaded from a pinned commit and verified by hash; none of
their code is in this repository.

**QR** (`qr_v2`). The answer is $`(H, \tau)`$ in LAPACK's compact form: $`R = \mathrm{triu}(H)`$, and the
strictly lower part of $`H`$ holds the Householder vectors $`v_i`$ (unit leading entry implied), with
$`Q = H_1 \cdots H_n`$, $`H_i = I - \tau_i v_i v_i^{\mathsf T}`$. The checker forms $`Q`$ from $`(H, \tau)`$ in
float32, then in float64 requires

```math
\|R - Q^{\mathsf T} A\|_1 \le 20\,n\,\varepsilon\,\|A\|_1 \quad\text{(factor)},\qquad
\|Q^{\mathsf T} Q - I\|_1 \le 100\,n\,\varepsilon \quad\text{(orthogonality)}.
```

**Cholesky** (`cholesky_py`). The answer is $`L`$. In order, in float32:

```math
\|\mathrm{triu}(L, 1)\|_1 \le 8\,n\,\varepsilon\,\|A\|_1,\qquad L_{ii} > 0,\qquad
\|L L^{\mathsf T} - A\|_1 \le 20\,n\,\varepsilon\,\|A\|_1 .
```

**Symmetric eigendecomposition** (`eigh_py`). The answer is $`(Q, w)`$, eigenvectors as columns. In
order, the first on the float32 eigenvalues and the rest in float64:

```math
w_{i+1} - w_i \ge -100\,n\,\varepsilon\,\max(\max_j |w_j|,\, 1) \quad\text{(order)},
```

```math
\|AQ - Q\,\mathrm{diag}(w)\|_1 \le 200\,n\,\varepsilon\,\|A\|_1,\quad
\|Q^{\mathsf T} Q - I\|_1 \le 100\,n\,\varepsilon,\quad
\|Q\,\mathrm{diag}(w)\,Q^{\mathsf T} - A\|_1 \le 400\,n\,\varepsilon\,\|A\|_1 .
```

**Why the tolerance carries a factor $`n`$.** The organizers' files state the form, and for QR and eigh
the intent, but no derivation; the Cholesky files give no rationale for the constants. The QR task file calls its gate
"the LAPACK-style factor residual, which uses `rtol = 20 * n * eps32`" and says "the target tolerance is
still FP32 accuracy". The eigh checker's comment reads: "Intentionally broad, dimension-scaled residual
gates. Eigh has sign and eigenspace non-uniqueness, and we want to admit reasonable approximate or
low-bit internal strategies without comparing against reference eigenvectors."

The rest of this paragraph is this note's reading, not a statement of theirs. The form is the
convention of LAPACK's test suite, whose QR test reports $`\|R - Q^{\mathsf T} A\|_1 / (n\,\|A\|_1\,u)`$
and $`\|I - Q^{\mathsf T} Q\|_1 / (n\,u)`$ against a threshold, with $`u = 2^{-24}`$ and a threshold of 30
in its distributed test input: $`15\,n\,\varepsilon`$ in this note's $`\varepsilon`$. The QR factor gate
here is 1.33 times that and the orthogonality gate 6.7 times. The scaling by $`n`$ reflects the proven
worst-case backward-error bounds for these factorizations, which grow polynomially in $`n`$ and are known
to be pessimistic (Higham, *Accuracy and Stability of Numerical Algorithms*, the chapters on Cholesky
and on QR; the theorem statements were not re-read for this note). Errors observed in practice can be
far below the gate. For example, the reference answer of section 8's example has a scaled reconstruction residual of
0.0135 against a limit of 20. A gate that is safe for every backward-stable routine at every $`n`$ is, by
the same token, room for a perturbed answer. This note measures that room.

## 4. The experiment

**Reference answer.** $`y_0`$ is the library routine (`torch.geqrf`, `torch.linalg.cholesky_ex`,
`torch.linalg.eigh`) run in float64 on the float32 input and cast to float32. It must pass the checker
before anything is planted.

**Perturbations.** Each is a map $`y_0 \mapsto y_t`$ with $`y_0`$ returned bit-identical at $`t = 0`$. $`z`$
denotes a seeded matrix of independent signs $`\pm 1`$, and $`\circ`$ the entrywise product, so
$`|t\,z \circ X| = t\,|X|`$ entrywise. $`\mathrm{rd}_k`$ rounds each float32 entry to $`k`$ significant bits
(ties to even), and its dial is $`t = 2^{-k}`$, $`k = 23, \dots, 2`$.

| problem | name | $`y_t`$ |
|---|---|---|
| QR | `r_noise` | $`R \to R \circ (1 + t z)`$; $`Q`$ untouched |
| QR | `tau_scale` | $`\tau \to (1 + t)\,\tau`$ |
| QR | `reflector_noise` | $`v_i \to v_i \circ (1 + t z)`$ on the stored (strictly lower) entries |
| QR | `precision` | $`(H, \tau) \to \mathrm{rd}_k(H, \tau)`$ |
| QR | `input_precision` | the reference answer for $`\mathrm{rd}_k(A)`$, judged against $`A`$ |
| Cholesky | `l_noise` | $`L \to L \circ (1 + t z)`$ on the lower triangle |
| Cholesky | `upper_leak` | $`L_{ij} \to \pm t\,L_{ji}`$ for $`i < j`$ |
| Cholesky | `precision`, `input_precision` | as for QR |
| eigh | `value_noise` | $`w \to w \circ (1 + t z)`$ |
| eigh | `vector_noise` | $`Q \to Q \circ (1 + t z)`$ |
| eigh | `vector_tilt` | $`q_{k+1} \to q_{k+1} + t\,q_k`$ for the closest pair $`(w_k, w_{k+1})`$ |
| eigh | `order_swap` | swap the one adjacent eigenpair whose gap is the largest below $`t \max(\max_j \lvert w_j \rvert, 1)`$ |
| eigh | `precision`, `input_precision` | as for QR |

`input_precision` is the kind of control the audit used: bfloat16 is $`k = 8`$.

**Threshold.** For a continuous dial, the verdict is evaluated on a grid of $`t`$ from $`2^{-24}`$ to
$`2^{16}`$ in steps of 4 octaves; the single accept-to-reject step is then bisected geometrically until
rejected/accepted $`\le 2^{1/16}`$ (4.4%). Both ends of the final bracket are recorded. A discrete dial
is scanned at every $`k`$. A row is one (problem, perturbation, matrix family, $`n`$, conditioning setting,
seed), on a batch of 4, reduced at the large sizes: 2 at $`n = 1024`$ and 1 at $`n = 2048`$ for QR, 2 at
$`n = 1024`$ for Cholesky, 2 at $`n = 512`$ and 1 at $`n = 1024`$ for eigh.

**What is reported when there is no threshold.** `no-effect`: the perturbation leaves the output
bit-identical at its largest setting (noise on reflectors that are all zero). `always-pass`: accepted
at every setting, and the output did change. `non-monotone`: the grid's verdicts are not accept...accept,
reject...reject. Non-monotonicity narrower than 4 octaves on a continuous dial is not detected.

**Grid points and distinct inputs.** The maps run over a plain grid of family, conditioning setting and
seed, and the organizers' generator maps several grid points to the same matrices: it ignores or clamps
the conditioning setting for most families (the Cholesky dense family uses $`\max(c_A, 2)`$), it draws
nothing random for the diagonal families of Cholesky and eigh, its eigh `rowscale` family is its dense
family at a fixed scaling, and a `mixed` batch of one matrix is another family's matrix. The map
generates every grid point's input, compares the tensors themselves (a sha256 of their bytes), measures
each distinct input once, and records the other grid points that gave it in `map.csv`
(`same_input_as`). A row is labelled by the grid point that the most of the perturbations have a model
covering, so in these maps no prediction is lost to the order of the grid (the families each model covers are
nested; `report.py` says when that could fail). Over the five maps, 886 grid points give
650 distinct inputs and 3,286 rows. `verification/inputs.py` is an independent rule for the same thing,
written from reading the generators; the docs check fails if it finds a repeat in a map.

**Inputs.** The organizers' generator, on the CPU random stream: the same matrix families as the
competition, not its matrices. QR: 10 families; Cholesky: 6; eigh: 11. The derivations below cover the
family called `dense` only, and say so where they need one conditioning setting; the two eigh
perturbations whose prediction does not depend on the input (`vector_tilt`, exact; `order_swap`, a
lower bound) cover every family.

## 5. Derivations

Every prediction has the form

```math
t^* = \frac{c\,n\,\varepsilon}{s(n)},
```

where $`c`$ is the checker's constant for the test that rejects first and $`s(n)`$ is the first-order
residual per unit $`t`$, in units of the test's scale. All are first order in $`t`$. None has a fitted
constant. Left out of every model: the float32 rounding of the correct answer itself, and the maximum
over columns and over the batch where an expected column sum is used.

**Rounding to $`k`$ bits.** Write an entry as $`\pm M\,2^e`$, $`M \in [1, 2)`$. Rounding to $`k`$ bits changes
it by a relative amount $`t\,U / M`$, with $`t = 2^{-k}`$ and $`U`$ taken uniform on $`(-1, 1)`$. Taking $`M`$
log-uniform on $`[1, 2)`$: $`\mathbb E[M^{-2}] = 3 / (8 \ln 2)`$ and $`\mathbb E[M^{-1}] = 1 / (2 \ln 2)`$, so
the relative error has

```math
\text{rms } \rho_2\,t,\ \ \rho_2 = (8 \ln 2)^{-1/2} \approx 0.425; \qquad
\text{mean size } \rho_1\,t,\ \ \rho_1 = (4 \ln 2)^{-1} \approx 0.361 .
```

### 5.1 QR

*Dense model:* $`A`$ has independent standard Gaussian entries (conditioning setting $`c_A > 0`$ then
scales column $`j`$ by a factor running from $`1`$ down to $`10^{-c_A}`$).

**`r_noise` (factor test).** $`Q`$ is untouched and $`R = Q^{\mathsf T} A`$ to rounding, so the residual is
$`t\,z \circ R`$ with 1-norm exactly $`t\,\|R\|_1`$. Taking $`\|R\|_1 \approx \|A\|_1`$ (columns of equal
scale, so unscaled inputs only): $`s = 1`$, $`t^* = 20\,n\,\varepsilon`$.

**`input_precision` (factor test).** $`(Q, R)`$ is the exact QR of $`A + \delta A`$, so
$`R - Q^{\mathsf T} A = Q^{\mathsf T} \delta A`$. Column $`j`$ of $`\delta A`$ has entries of rms
$`\rho_2\,t\,|A_{ij}|`$. Multiplying by $`Q^{\mathsf T}`$ turns it into a vector with approximately
Gaussian entries of standard deviation $`\rho_2\,t\,\|a_j\|_2 / \sqrt n`$, whose expected 1-norm is
$`n \sqrt{2/\pi}`$ times that. For a Gaussian column, $`\|a_j\|_1 \approx \sqrt{2/\pi}\,\sqrt n\,\|a_j\|_2`$,
so the column's 1-norm is $`\rho_2\,t\,\|a_j\|_1`$. Hence $`s = \rho_2`$ and
$`t^* = 20\,n\,\varepsilon / \rho_2`$. Column scaling scales $`\delta A`$ with $`A`$, so every conditioning
setting is covered.

**Orthogonality: the random-reflector model.** Write $`H_i = I - 2 u_i u_i^{\mathsf T}`$ with $`u_i`$ a unit
vector. Suppose a perturbation turns $`H_i`$ into a symmetric $`H_i'`$ with
$`H_i'^2 - I = 4 s_i\,u_i u_i^{\mathsf T}`$. Then to first order

```math
E := Q'^{\mathsf T} Q' - I = 4 \sum_i s_i\,w_i w_i^{\mathsf T},\qquad
w_i = (H_{i+1} \cdots H_n)^{\mathsf T} u_i .
```

Assumptions:

- **A1.** The column below the diagonal at step $`i`$ is a generic dense vector $`x`$ of length
  $`m = n - i + 1 \gg 1`$, so $`u_i = (\pm e_i + x / \|x\|) / \sqrt 2`$ up to $`O(m^{-1/2})`$.
- **A2.** $`x / \|x\|`$ is independent of the trailing Householder product, so
  $`w_i = (\pm e_i + r_i) / \sqrt 2`$ with $`r_i`$ a uniformly random unit vector on coordinates
  $`i + 1, \dots, n`$: entries approximately $`N(0, 1/(n - i))`$.
- **A3.** The largest absolute column sum of $`E`$ is that of the last column, which sees every $`r_i`$;
  each of its entries is approximately Gaussian, so its expected size is $`\sqrt{2/\pi}`$ times its
  standard deviation; sums over $`i`$ are replaced by integrals.

Under A1 to A3, entry $`k`$ of the last column of $`E`$ is
$`2\,[\,s_k\,r_k[n] + \sum_{i<k} s_i\,r_i[k]\,r_i[n]\,]`$.

**`tau_scale`.** $`\tau \to (1 + t)\tau`$ with $`\tau\,v^{\mathsf T} v = 2`$ gives $`s_i = t`$ for every $`i`$.
Write $`m = n - k`$ from here on (not the $`m`$ of A1). The variance of entry $`k < n`$ is
$`4 t^2\,[\,1/m + \sum_{j=m+1}^{n-1} j^{-2}\,] \approx 4 t^2\,(2/m - 1/n)`$, so

```math
\|E\|_1 \approx \sqrt{\tfrac{2}{\pi}}\;2 t \sum_{m=1}^{n} \sqrt{\tfrac{2}{m} - \tfrac{1}{n}}
\;\longrightarrow\; \sqrt{\tfrac{2}{\pi}}\;2 t\,\sqrt n \int_0^1 \sqrt{\tfrac{2}{u} - 1}\;du
= 2 \sqrt{\tfrac{2}{\pi}}\,\bigl(\tfrac{\pi}{2} + 1\bigr)\,\sqrt n\;t .
```

So $`s(n) \approx 4.10 \sqrt n`$ and $`t^* = 100\,\sqrt n\,\varepsilon / 4.10`$. Two things are left out,
of opposite sign:

- With the exact variances $`1/m + \sum_{j>m} j^{-2}`$, $`m = 1, \dots, n - 1`$, the sum is below the
  integral by 17.4% at $`n = 32`$, 7.3% at 176 and 3.0% at 1024. The prediction uses the integral.
- The diagonal entry $`k = n`$ is $`2 \sum_{i<n} s_i\,r_i[n]^2`$, which for $`s_i = t`$ is not zero-mean: its
  mean under A1 and A2 is $`2 t H_{n-1}`$ ($`H`$ the harmonic number), growing like $`2 t \ln n`$. A3 treats
  every entry as zero-mean and so misses it. (The short reflectors that dominate the harmonic sum
  violate A1, so $`2 t H_{n-1}`$ overstates the mean by a constant multiple of $`t`$.)

The measured ratio rises from 0.75 at $`n = 32`$ to 0.91 at 1024, the direction these two corrections
give together. They are not in `predict.py`.

**`precision`.** Rounding $`\tau \in [1, 2)`$ to $`k`$ bits is an absolute error $`\delta`$ uniform on
$`(-t, t)`$, and $`s_i = \delta / \tau_i`$. Taking $`\tau_i \approx 1`$ (true for long reflectors; on short ones
$`\tau`$ approaches 2): $`s_i`$ of random sign and rms $`t / \sqrt 3`$, so the `tau_scale` estimate divided by $`\sqrt 3`$:
$`s(n) \approx 2.37 \sqrt n`$. Left out: the rounding of $`v`$ (a `reflector_noise`-sized term, of order
$`\ln n`$, not $`\sqrt n`$) and the rounding of $`R`$ (factor test, which needs a larger $`t`$).

**`reflector_noise`.** $`v_j \to v_j (1 + t z_j)`$ gives $`s_i = t \sum_j z_j\,(x_j / \|x\|)^2`$, of
standard deviation $`t \sqrt{3/m}`$ (Gaussian fourth moment). The entry's standard deviation is then
$`3\sqrt 2\,t / m`$, and summing over $`m`$,

```math
\|E\|_1 \approx \frac{6}{\sqrt \pi}\,(\ln n + \gamma)\,t,
```

with $`\gamma`$ Euler's constant. $`t^* = 100\,n\,\varepsilon\,\sqrt\pi / (6 (\ln n + \gamma))`$.

This is the weakest model in the note. The harmonic sum is dominated by small $`m`$, exactly where A1
($`m \gg 1`$) and the Gaussian approximation fail, and the last column need not be the largest. The
measured ratio's median is 0.90 at $`n = 32`$ and between 1.26 and 1.33 at every larger size, with no trend toward 1. Read it as the right order of
growth, $`n / \ln n`$, with a constant that is not established.

Where A1 and A2 fail the estimate is not offered: upper-triangular and diagonal inputs (no reflectors,
the perturbation has no effect) and banded inputs (short reflectors).

### 5.2 Cholesky

*Dense model:* the organizers' dense family is $`A = X X^{\mathsf T} / n + d\,I`$, $`X`$ Gaussian,
$`d \le 0.01`$ (left out). With $`X^{\mathsf T} = Q R`$, $`L = R^{\mathsf T} / \sqrt n`$: strictly lower
entries of $`L`$ are $`N(0, 1/n)`$, $`L_{jj}^2 \sim \chi^2_{n-j+1} / n`$, $`A_{jj} \approx 1`$, off-diagonal
$`A_{ij} \approx N(0, 1/n)`$. Expected column sum: $`\|A\|_1 \approx 1 + \sqrt{2n/\pi}`$.

**`upper_leak` (triangular test).** Entry $`(i, j)`$, $`i < j`$, becomes $`\pm t\,L_{ji}`$, so
$`\|\mathrm{triu}\|_1 = t \max_j \sum_{i<j} |L_{ji}| \approx t \sqrt{2n/\pi}`$ (the last row of $`L`$).
Exact and linear in $`t`$ given the norms.
$`t^* = 8\,n\,\varepsilon\,(1 + \sqrt{2n/\pi}) / \sqrt{2n/\pi}`$.

**`l_noise` (reconstruction test).** $`\delta L = t\,z \circ L`$, and to first order the residual is
$`L\,\delta L^{\mathsf T} + \delta L\,L^{\mathsf T}`$, with entry
$`t \sum_{k \le \min(i,j)} (z_{ik} + z_{jk})\,L_{ik} L_{jk}`$.

- Column 1 has one term. Its diagonal entry is $`2 t L_{11}^2 \approx 2t`$; entry $`i > 1`$ is
  $`t\,(z_{i1} + z_{11})\,A_{i1}`$, which is $`0`$ or $`2 t |A_{i1}|`$ with probability 1/2 each. Column sum:
  $`t\,(2 + \sqrt{2n/\pi})`$.
- A late column sums many terms of size $`1/n`$: Gaussian entries of standard deviation $`t \sqrt{2/n}`$
  (since $`\sum_k L_{ik}^2 L_{jk}^2 \approx 1/n`$), column sum $`2 t \sqrt{n/\pi}`$.

So $`\|\text{residual}\|_1 \approx t \max(2 + \sqrt{2n/\pi},\ 2\sqrt{n/\pi})`$, the late column from
$`n = 37`$ on, and

```math
t^* = 20\,n\,\varepsilon\;\frac{1 + \sqrt{2n/\pi}}{\max(2 + \sqrt{2n/\pi},\ 2\sqrt{n/\pi})}
\;\longrightarrow\; \frac{20}{\sqrt 2}\,n\,\varepsilon .
```

Left out: the late column's diagonal entry; the maximum over columns (raises the norm); and, in the late
column, the entries one term dominates (lowers it). At $`n = 32`$ the measurement is about 11%
below the model (ratio 0.889); at $`n = 1024`$ it is 4% above (1.04).

**`precision`.** The same with $`z`$ replaced by the rounding error, of rms $`\rho_2 t`$:
$`s(n) \to \rho_2\,s(n)`$. This is the model that fits worst among the estimates (median ratios 0.45 to
0.65). The likely reason: the rounding error of a diagonal entry $`L_{jj}`$ multiplies the whole of
column $`j`$ in the residual, and the maximum over columns finds a column whose diagonal error is near
its largest value $`t`$, not its rms. With sign noise every $`|z_{jj}| = 1`$, so the transfer from `l_noise`
loses this. Not derived here; section 12.

**`input_precision`.** $`L'`$ is the exact factor of $`A + \delta A`$, so the residual is $`\delta A`$ itself
and $`\|\delta A\|_1 \approx \rho_1\,t\,\|A\|_1`$: each column sum is a sum of $`|\delta_{ij}|\,|A_{ij}|`$
with the *mean* rounding size, not a Gaussian mix with the rms as in QR, where $`Q^{\mathsf T}`$ rotates
$`\delta A`$. $`t^* = 20\,n\,\varepsilon / \rho_1 = 80 \ln 2\;n\,\varepsilon`$. This assumes $`A + \delta A`$
is still positive definite; section 8 is about when it is not.

### 5.3 Symmetric eigendecomposition

*Dense model:* $`A = (X + X^{\mathsf T}) / 2`$, $`X`$ Gaussian, unscaled. Off-diagonal entries are
$`N(0, 1/2)`$, so $`\|A\|_1 \approx n / \sqrt\pi`$; $`\max |w| \approx \sqrt{2n}`$ (semicircle edge); entries
of $`Q`$ are approximately $`N(0, 1/n)`$, so $`\|q_j\|_1 \approx \sqrt{2n/\pi}`$.

**`vector_tilt` (orthogonality).** $`Q^{\mathsf T} Q - I`$ is $`t`$ at $`(k, k+1)`$ and $`(k+1, k)`$ and $`t^2`$
at $`(k+1, k+1)`$, so its 1-norm is $`t + t^2`$, for any input. $`t^* = 100\,n\,\varepsilon`$ with $`t^2`$ left
out. Its eigen-equation residual is $`t\,|w_{k+1} - w_k|\,\|q_k\|_1`$, small because the pair is the
closest one.

**`value_noise` (eigen-equation, for $`n \le 176`$).** Column $`j`$ of $`AQ - Q\,\mathrm{diag}(w')`$ is
$`-t z_j w_j q_j`$, so the 1-norm is
$`t \max_j |w_j|\,\|q_j\|_1 \approx t \sqrt{2n}\,\sqrt{2n/\pi} = 2 t\,\|A\|_1`$.
$`t^* = 100\,n\,\varepsilon`$. **From $`n = 352`$ the order test rejects first and this model does not
apply; at $`n = 176`$ it already does so on one of the two rows.** An adjacent pair of gap $`g`$ near the edge of the spectrum, given the signs that push it together, is
reversed by about $`2 t \max|w| - g`$, which exceeds the band $`100\,n\,\varepsilon\,\max|w|`$ at
$`t \approx 50\,n\,\varepsilon + g / (2 \max|w|)`$: $`50\,n\,\varepsilon`$ in the limit of small gaps. Measured over
$`100\,n\,\varepsilon`$ falls accordingly: 1.24 and 1.15 at $`n = 32`$; 1.13 and 0.95 at 176 (the second
rejected by the order test); 0.80 and 0.84 at 352; 0.68 and 0.71 at 512; 0.60 at 1024. Each model in
`predict.py` names the test it describes, and a map row that another test rejected first carries no
ratio (`compared_with = other_test` in `map.csv`); the figures here for those rows are computed from the
`accepted`, `rejected` and `predicted` columns.

**`vector_noise` (orthogonality).** Entry $`(i, j)`$ of $`Q^{\mathsf T} \delta Q + \delta Q^{\mathsf T} Q`$
is $`t \sum_k q_{ki} q_{kj} (z_{ki} + z_{kj})`$, of standard deviation $`t \sqrt{2/n}`$; the column sum is
$`n \sqrt{2/\pi}\;t \sqrt{2/n} = 2 t \sqrt{n/\pi}`$. $`t^* = 50 \sqrt{\pi n}\,\varepsilon`$. (Its
eigen-equation residual, about $`\sqrt 5\,t\,\|A\|_1`$, reaches its own tolerance only at a larger $`t`$.)

**`precision` (orthogonality).** `vector_noise` with the rounding error for $`z`$: $`s \to \rho_2\,s`$.

**`input_precision` (eigen-equation).** $`(Q', w')`$ is exact for $`A + \delta A`$, so
$`A Q' - Q'\,\mathrm{diag}(w') = -\delta A\,Q'`$, with entries of standard deviation
$`\rho_2\,t / \sqrt 2`$ and 1-norm $`\rho_2\,t\,n / \sqrt\pi = \rho_2\,t\,\|A\|_1`$.
$`t^* = 200\,n\,\varepsilon / \rho_2`$.

**`order_swap` (order test).** See section 9. $`100\,n\,\varepsilon`$ is a lower bound on the threshold,
not an estimate of it. A rejection needs a swapped gap above the band, so the rejected end of the
bracket is always above the bound, while the accepted end can be below it; the map takes this ratio
from the rejected end.

## 6. How the threshold scales with $`n`$

The tolerance is proportional to $`n`$. The residual a perturbation of relative size $`t`$ produces, in
units of the test's scale, grows more slowly, so the accepted $`t`$ grows:

| growth of $`t^*`$ | perturbations |
|---|---|
| $`\propto n`$ | QR `r_noise`, `input_precision`; Cholesky, all four (asymptotically); eigh `vector_tilt`, `value_noise`, `input_precision`, `order_swap` (lower bound) |
| $`\propto \sqrt n`$ | QR `tau_scale`, `precision`; eigh `vector_noise`, `precision` |
| $`\propto n / \ln n`$ | QR `reflector_noise` |

From $`n = 32`$ to $`n = 1024`$ the entries of the first group with constant $`s`$ loosen by a factor of 32,
exactly the ratio of sizes. Measured, for eigh `vector_tilt`: accepted up to $`3.77 \times 10^{-4}`$ at
$`n = 32`$ and $`1.20 \times 10^{-2}`$ at $`n = 1024`$, a factor of 32. For Cholesky `l_noise` (median over
all six families), $`5.13 \times 10^{-5}`$ and $`1.87 \times 10^{-3}`$, a factor of 36. On the dense
family alone, the one the model covers, $`5.62 \times 10^{-5}`$ and $`1.83 \times 10^{-3}`$, a factor of
33, where the dense model predicts 28: the measurement is about 11% below the model at $`n = 32`$ and
4% above it at $`n = 1024`$ (5.2).

![Measured and predicted thresholds against n](docs/figures/thresholds.png)

## 7. Measured against predicted

Predicted $`t^*`$ from section 5:

| problem | perturbation | $`c`$ | $`s(n)`$ | $`t^*`$, $`n = 32`$ | $`t^*`$, $`n = 1024`$ |
|---|---|---|---|---|---|
| QR | `r_noise` | 20 | $`1`$ | 7.63e-05 | 2.44e-03 |
| QR | `input_precision` | 20 | $`\rho_2`$ | 1.80e-04 | 5.75e-03 |
| QR | `tau_scale` | 100 | $`4.10 \sqrt n`$ | 1.64e-05 | 9.30e-05 |
| QR | `precision` | 100 | $`2.37 \sqrt n`$ | 2.85e-05 | 1.61e-04 |
| QR | `reflector_noise` | 100 | $`3.39\,(\ln n + \gamma)`$ | 2.79e-05 | 4.80e-04 |
| Cholesky | `upper_leak` | 8 | $`\sqrt{2n/\pi} / (1 + \sqrt{2n/\pi})`$ | 3.73e-05 | 1.01e-03 |
| Cholesky | `l_noise` | 20 | section 5.2 | 6.46e-05 | 1.79e-03 |
| Cholesky | `precision` | 20 | $`\rho_2 \times`$ the above | 1.52e-04 | 4.22e-03 |
| Cholesky | `input_precision` | 20 | $`\rho_1`$ | 2.12e-04 | 6.77e-03 |
| eigh | `vector_tilt` | 100 | $`1`$ | 3.81e-04 | 1.22e-02 |
| eigh | `value_noise` | 200 | $`2`$ (see 5.3 for $`n \ge 352`$) | 3.81e-04 | 1.22e-02 |
| eigh | `vector_noise` | 100 | $`2\sqrt{n/\pi}`$ | 5.98e-05 | 3.38e-04 |
| eigh | `precision` | 100 | $`2 \rho_2 \sqrt{n/\pi}`$ | 1.41e-04 | 7.96e-04 |
| eigh | `input_precision` | 200 | $`\rho_2`$ | 1.80e-03 | 5.75e-02 |
| eigh | `order_swap` | 100 | lower bound | 3.81e-04 | 1.22e-02 |

Measured divided by predicted, as median [min, max] (rows), over the covered rows that the test the
model describes rejected. "Measured" is the geometric middle of the final bracket; for `order_swap`,
whose prediction is a lower bound, the ratio is the first rejected value over the bound. This is the table in `README.md`, which
`verification/docs_check.py` recomputes from `results/`.

| problem | perturbation | $`n = 32`$ | $`n = 1024`$ |
|---|---|---|---|
| QR | `precision` | 0.758 [0.758, 0.758] (6) | 1.07 [1.07, 1.07] (6) |
| QR | `r_noise` | 1.11 [1.11, 1.11] (2) | 1.02 [1.02, 1.02] (2) |
| QR | `tau_scale` | 0.752 [0.739, 0.764] (6) | 0.908 [0.908, 0.908] (6) |
| QR | `reflector_noise` | 0.901 [0.901, 1.22] (5) | 1.33 [1.29, 1.36] (6) |
| QR | `input_precision` | 0.961 [0.961, 0.961] (6) | 0.961 [0.961, 0.961] (6) |
| Cholesky | `precision` | 0.568 [0.568, 0.568] (6) | 0.654 [0.654, 0.654] (6) |
| Cholesky | `l_noise` | 0.889 [0.812, 0.966] (6) | 1.04 [1.02, 1.08] (6) |
| Cholesky | `upper_leak` | 1.18 [1.13, 1.28] (6) | 1.07 [1.07, 1.13] (6) |
| Cholesky | `input_precision` | 0.816 [0.816, 0.816] (5) | 0.816 [0.816, 0.816] (2) |
| eigh | `precision` | 0.613 [0.613, 0.613] (2) | 0.867 [0.867, 0.867] (1) |
| eigh | `value_noise` | 1.19 [1.15, 1.24] (2) | another test rejects first (1) |
| eigh | `vector_noise` | 0.739 [0.707, 0.771] (2) | 0.916 [0.916, 0.916] (1) |
| eigh | `vector_tilt` | 0.998 [0.998, 0.998] (45) | 0.998 [0.998, 0.998] (16) |
| eigh | `order_swap` | 1.46 [1.03, 5.24e+03] (45) | 1.66 [1.01, 164] (14) |
| eigh | `input_precision` | 0.769 [0.769, 0.769] (2) | 0.769 [0.769, 0.769] (1) |

![Measured over predicted, all fifteen pairs](docs/figures/ratios.png)

How to read it:

- **The headline.** On the 485 covered rows where the test the model describes is the one that rejects, the ratio runs
  from 0.451 to 1.52, and the medians by defect and size from 0.451 to 1.33. On 22 covered rows a different
  test rejects first, and those carry no ratio. On the 194 `order_swap` rows the prediction is a lower bound
  (ratios 1.01 to 5,243).
  These counts are over every size measured, not only the two in the table. The lowest median is
  Cholesky `precision` at $`n = 176`$; the highest is QR `reflector_noise` at $`n = 1024`$.
  Of the 485, 196 are eigh `vector_tilt`, whose prediction is exact by construction (ratios 0.998 to
  1.004). The other 289 are all the dense family; 134 of them are on the one-bit dials. On the
  continuous dials other than `vector_tilt`, 155 rows, the ratio runs from 0.707 to 1.38.
- **The discrete dials can only take values a factor of 2 apart**, so their ratios are quantized: the
  geometric middle of a one-bit bracket is within a factor $`\sqrt 2`$ of any threshold inside it. Many
  identical ratios in a row (0.961 six times) are that, not agreement to three digits.
- **Row counts are small** where a model covers one family at one conditioning setting (eigh, 1 or 2
  rows). Those are spot checks, not distributions.
- **Cholesky `input_precision`, 2 rows at $`n = 1024`$ where there were 6 covered.** The other 4 were
  rejected because no factor exists, not on the residual the model describes, and carry no ratio.
  Section 8.
- **eigh `order_swap`.** The prediction is a lower bound; near it in most families, far above it in a few. Section 9.
- **eigh `value_noise`, no ratio at $`n = 1024`$.** A different test rejects first there, and on 6 of the
  9 covered rows in all (5.3).
- **QR `reflector_noise`, 5 rows at $`n = 32`$ where there were 6 covered.** On the sixth the factor test
  rejected just before the orthogonality test; the two thresholds are close for this perturbation at
  that size.
- **Cholesky `precision` (medians 0.45 to 0.65) and eigh `precision` (0.61 at $`n = 32`$)** are the largest
  departures among the models that are estimates. For the first, 5.2 gives the likely reason.

## 8. The non-monotone row, and the low Cholesky ratios

One row of the 3,286 is reported `non-monotone`: Cholesky, `input_precision`, dense, $`n = 32`$, the most
ill-conditioned setting, seed 202. The verdicts by number of bits $`k`$:

| $`k`$ | 23 to 15 | 14 | 13 | 12 and below |
|---|---|---|---|---|
| verdict | accept | reject | accept | reject |

The cause is positive definiteness, not cancellation of rounding errors. One matrix of the batch has
$`\lambda_{\min}(A) = 1.31 \times 10^{-5}`$ and $`\lambda_{\max}(A) = 3.68`$. Rounding the input to $`k`$ bits
adds a symmetric $`\delta A_k`$ whose 2-norm doubles with each bit removed, and passes
$`\lambda_{\min}`$ between $`k = 17`$ ($`1.05 \times 10^{-5}`$) and $`k = 16`$ ($`1.84 \times 10^{-5}`$). By
Weyl's inequality $`A + \delta A_k`$ is certainly positive definite only while
$`\|\delta A_k\|_2 < \lambda_{\min}`$. Past that point it may or may not be, according to the direction
of $`\delta A_k`$, and the $`\delta A_k`$ for different $`k`$ are different matrices:

| $`k`$ | $`\|\delta A_k\|_2`$ | $`\lambda_{\min}(A + \delta A_k)`$ | factorization | checker |
|---|---|---|---|---|
| 15 | $`4.1 \times 10^{-5}`$ | $`+1.6 \times 10^{-5}`$ | exists | accept, scaled residual 3.8 of 20 |
| 14 | $`7.6 \times 10^{-5}`$ | $`-6.5 \times 10^{-6}`$ | fails at the last pivot | reject: diagonal not positive |
| 13 | $`1.5 \times 10^{-4}`$ | $`+1.1 \times 10^{-5}`$ | exists | accept, scaled residual 14.1 of 20 |
| 12 | $`2.8 \times 10^{-4}`$ | $`-1.9 \times 10^{-5}`$ | fails at the last pivot | reject: diagonal not positive |
| 11 | $`7.1 \times 10^{-4}`$ | $`+1.5 \times 10^{-4}`$ | exists | reject: reconstruction residual |

![Smallest eigenvalue of the rounded input by bits kept](docs/figures/nonmonotone.png)

So the checker's verdict follows whether the rounded matrix happens to be positive definite. Where it
is, the residual model of 5.2 holds: it predicts the reconstruction threshold at
$`t^* = 2.12 \times 10^{-4} = 2^{-12.2}`$, and the residual is inside the tolerance at 13 bits and
outside it at 11. The 14-bit rejection is a different event: there is no Cholesky factor to return.
This is a property of the perturbation and the problem, not of the checker's tolerance.
Evidence: `verification/a3_cholesky_nonmonotone.log` (made at an earlier code commit, when the dial
still went down to 1 bit; the map at the code commit confirms its 14- and 13-bit verdicts, and its other
rows were not re-run).

The same event explains why the Cholesky `input_precision` model is compared on so few rows at the
larger sizes. At $`n = 1024`$ the four rows at the two most ill-conditioned settings are rejected by the
positive-diagonal test with bracket middles at 0.0255, 0.051, 0.102 and 0.204 of the predicted
threshold, well before the
reconstruction residual reaches its tolerance. (From $`n = 176`$ up, 15 covered rows in all are rejected by
that test, one of them above the prediction.) The residual model does not describe them. The coverage
label (dense, every conditioning setting) is unchanged; the map gives such a row no ratio, because a
test other than the one the model describes rejected it (`compared_with = other_test`), and the four
figures above are computed from its `accepted`, `rejected` and `predicted` columns.

## 9. Swapping two close eigenpairs

`order_swap` permutes columns of $`Q`$ and entries of $`w`$ together. The eigen-equation, orthogonality and
reconstruction residuals are unchanged by that (a column permutation of $`AQ - Q\,\mathrm{diag}(w)`$
keeps its 1-norm; $`Q^{\mathsf T} Q - I`$ is conjugated by a permutation; the reconstruction is the same
matrix). Only the order test can see it, and it rejects a swapped pair of gap $`g`$ exactly when

```math
g > 100\,n\,\varepsilon\,\max(\max_j |w_j|,\ 1).
```

Two different things are in this.

- **Equal eigenvalues: a property of the problem.** If $`w_k = w_{k+1}`$ the swap changes nothing in $`w`$,
  and any orthonormal basis of the eigenspace is a correct answer. No checker can or should reject it.
- **Distinct eigenvalues closer than the tolerance: a choice of the checker's, and a defensible one.**
  A backward-stable solver returns the exact eigenvalues of $`A + E`$ with
  $`\|E\|_2 \le p(n)\,\varepsilon\,\|A\|_2`$, $`p`$ a low-degree polynomial. By Weyl's inequality each
  returned eigenvalue is determined only to within $`\|E\|_2`$, so a checker cannot fairly demand order
  between two values closer than $`2 \|E\|_2`$. The band here is $`100\,n\,\varepsilon\,\max|w|`$.

The perturbation swaps, in each matrix, the one adjacent pair whose gap is the largest below
$`t \max(\max_j |w_j|, 1)`$, so the swapped gap grows with $`t`$ and every adjacent pair is reachable.
The threshold is then the smallest adjacent gap above the band, over the scale, and
$`100\,n\,\varepsilon`$ is a lower bound on it. For most families some adjacent gap sits just above
the band, so the bound is nearly reached: the median ratio is 1.02 to 1.06 at $`n = 176`$ to 512. It
runs high where a family's smallest adjacent gap above the band is large: to 5,243 at $`n = 32`$
(clustered) and 1,775 (repeated), and 8 to 45 in the spectrum, diagonal, rank-deficient and dense
families at some sizes.

In the maps, 2 rows are `always-pass`, both at $`n = 1024`$ (the rank-deficient and nearly rank-deficient
families, batch 1): no adjacent gap of the float32 reference eigenvalues exceeds the band, which is then
1.2% of the scale. That says no single adjacent swap is seen there; other misorderings of the same values
(a rotation of three, say) can still be rejected. A version of this perturbation used in an earlier
round could swap only pairs at even positions and reported 25 such rows; a review found that those
described the perturbation's reach, not the checker (`VERIFICATION.md`).

One reading of the code that the maps do not test: the scale has a floor of 1, so for a matrix whose
eigenvalues are all much smaller than 1 the band is absolute, not relative. The generator has
low-magnitude families among its 18 LAPACK-style cases, and those are not in the maps.

## 10. The check against the published record

The audit's record contains 1,054 evaluations of its QR control (the vendor routine on a
bfloat16-rounded input) on an NVIDIA B200. `replay.py` regenerates 1,050 of them (the other four use the
audit's own generator) and compares the scaled factor residual with the record.

Run on one NVIDIA T4 with the audit's build of PyTorch:

| $`n`$ | rows | accepted in the record | accepted here |
|---|---|---|---|
| 32 | 150 | 0 | 0 |
| 176 | 150 | 0 | 0 |
| 352 | 150 | 15 | 15 |
| 512 | 150 | 15 | 15 |
| 1024 | 150 | 105 | 105 |
| 2048 | 150 | 146 | 145 |
| 4096 | 150 | 150 | 150 |

![Recorded against regenerated residuals by n](docs/figures/replay.png)

The clusters well off the line at $`n = 2048`$ and 4096 are all in the `mixed` family, where each matrix of
a batch is assigned its structure at random.

- **At $`n = 32`$ it is an exact replay:** all 150 residuals equal the record's to the printed digits.
- **Above $`n = 32`$ it is, as far as this work can tell, a re-draw.** Only the diagonal family matches
  (its residual does not depend on the random draws); the other 810 residuals differ. The generator
  draws on the GPU. That the T4 drew different matrices is inferred, not observed: the record holds
  residuals, not inputs, and the inference rests on the upper-triangular rows (`README.md`), under an
  assumption not checked above $`n = 32`$. On that reading the table compares the same families, checker, control and PyTorch
  build on different matrices. The counts agree to within one; nine verdicts at $`n = 2048`$ differ row
  by row.
- **Why the draws differ is not established.** The record's README says a replay needs a B200.

**A B200 run** (not done). It
would settle one thing: whether this code, on the audit's GPU model, regenerates the record's residuals
row by row above $`n = 32`$. If it does, the comparison above becomes an exact replay at every size. If
it does not, the GPU model is not the cause and the cause is elsewhere (library or driver build). It
would not change the maps, which use the CPU stream, and it says nothing about any entry.

## 11. What was checked, and what was not

`VERIFICATION.md` is the full account. In short:

- **Checked.** A test suite (469 passed, 2 skipped) run on the code of the code commit; a property test of the search (random
  monotone thresholds over 12 orders of magnitude are bracketed); 41 small planted bugs, each caught by
  the suite when last run (of the first 20, 14 were caught at first and the other 6 were given tests;
  `VERIFICATION.md` says on which commits); a security scan of the code at the code commit, with no
  findings; blind reviews by isolated AI reviewers, listed in `VERIFICATION.md`, several of them of
  this note; the tables, headline counts and ranges of `README.md` and of section 7 recomputed from
  `results/` by a script, and the other numbers in both recomputed by a reviewer. The first review found the replay overstated
  (corrected, section 10). The fourth found that this note attributed `value_noise` to the wrong test
  at the larger sizes and stated the range of medians for two sizes as if for all (both corrected). The
  sixth, of the whole code tree, found that the maps repeated some inputs and that the summaries had
  counted the repeats (corrected: the map now measures each distinct input once). The eighth and ninth
  read the code changes that followed. The eleventh found that 25 rows then published as `always-pass`
  described the reach of `order_swap`, not the checker (corrected, section 9). The thirteenth read the
  whole tree at the code commit and rebuilt every `map.md` row from `map.csv`. None found a wrong
  threshold in `results/`.
- **Not checked, or open.** No exact replay above $`n = 32`$. The maps are CPU draws, one or two seeds,
  batches of 4 or fewer. The derivations cover the dense family only (two eigh perturbations excepted, section 4). No map at $`n = 4096`$. The
  points the last review left open in the code are listed in `VERIFICATION.md`; none changes a number in
  `results/`. No human mathematician has read this note. The models' assumptions (A1 to A3
  and the dense models) are checked only through the ratios in section 7.
- **Scope.** Three checkers at one pinned commit. Nothing here is a statement about any entry or
  entrant.

To reproduce: `README.md`, "Run it". The maps need a CPU and PyTorch; the replay needs a CUDA GPU.
The figures are drawn by `docs/figures/make.py` from the result files, and the non-monotone one from
`verification/a3_cholesky_nonmonotone.log`.

## 12. Questions for a reviewer

Corrections of any kind are welcome; `README.md` says how to send them. The points where a second
opinion would help most:

1. **A1 to A3 (5.1).** Is the independence in A2 a fair approximation for Householder QR of a Gaussian
   matrix? A3 is known to miss the non-zero mean of the diagonal entry for `tau_scale`; is there a
   clean closed form with it included?
2. **`reflector_noise` (5.1).** The model leans on small $`m`$, where its assumptions fail. Is there a
   derivation that holds there, or is $`n / \ln n`$ with an unknown constant the most that can be said?
3. **Cholesky `precision` (5.2).** If the diagonal's rounding error and the maximum over columns are the
   missing factor, what is the expected maximum?
4. **eigh `value_noise` above $`n = 176`$ (5.3).** A derivation of the threshold at which the order test
   fires, from the spacing of eigenvalues at the edge of the semicircle.
5. **Section 3's account of the factor $`n`$.** Is it stated correctly, and is there a sharper statement
   of what a backward-stable float32 routine actually achieves as $`n`$ grows?
6. **Section 9.** Is the split between "property of the problem" and "choice of the checker" drawn in
   the right place?
7. **Anything that reads as a claim about the competition or its entrants.** None is intended.
