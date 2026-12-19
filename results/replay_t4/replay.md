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
