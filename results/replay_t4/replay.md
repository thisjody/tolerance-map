# replay of `geqrf_bf16in` from the audit's qr/sweep.csv

- torch 2.12.1+cu130
- torch.cuda.is_available() = True
- device: Tesla T4
- input stream: CUDA (the audit's stream, if the GPU and torch match)
- sweep.csv sha256: cbf376c5493a808b239957e121ee2b5c31a24059e36ad137f6a6e19ca5b4e968
- rows: 1054, replayed: 1050, skipped: 4

| n | rows | pass recorded | pass ours | verdicts agree | factor_scaled rel. diff median | max |
|---|---|---|---|---|---|---|
| 32 | 150 | 0 | 0 | 150 | 0 | 0 |
| 176 | 150 | 0 | 0 | 150 | 0.0324 | 0.537 |
| 352 | 150 | 15 | 15 | 150 | 0.0276 | 0.479 |
| 512 | 150 | 15 | 15 | 150 | 0.0158 | 0.539 |
| 1024 | 150 | 105 | 105 | 150 | 0.0141 | 0.289 |
| 2048 | 150 | 146 | 145 | 141 | 0.0147 | 1.36 |
| 4096 | 150 | 150 | 150 | 150 | 0.00847 | 0.646 |

Run: Vertex AI custom job checker-map-replay, one spot NVIDIA T4 (n1-standard-8), image built from commit bfb779a, 2026-12-19 01:32-02:07 UTC.

## Correction (2026-12-18, after blind review): this is a re-draw, not a replay, above n = 32

The audit ran on an NVIDIA B200; this run used a T4. The organizers' generator draws on the GPU, and the
draws matched the audit's only where the committed data shows it:

- n = 32: all 150 rows have `factor_scaled` identical to the audit's record to every digit.
- the `diagonal` case: identical at every n (its residual does not depend on the random draws).
- every other row with n >= 176 (810 rows): `factor_scaled` differs. For the `upper` case that difference
  can only come from a different input, because any QR of an upper-triangular matrix has Q = diag(+-1).

So for n >= 176 the table above compares the same matrix families, checker, control and torch build on
DIFFERENT random draws. The pass counts by n agree with the audit's to within one (2048: 146 recorded,
145 here). The 9 rows whose verdict differs are 8 `band` and 1 `mixed`, all at n = 2048; they are
different draws near the tolerance, not the same inputs. An exact replay needs the audit's GPU model
(the record's README: "A replay needs Linux, an NVIDIA B200").

The commit that added this file (cf39584) says "the 9 that differ are band matrices"; 8 are.
