# Verification plan (written before any code, 2026-12-18)

(Wording edited at publication; the rows and checks are as planned. "The build box" is the author's
build machine.)

Claims the README will make, and the row that backs each. A row with no claim beside it is cut.

| claim | row | pass criterion | where |
|---|---|---|---|
| The tool reports the checker's real verdicts | a. fakes go red | a fake checker with a known threshold: the search returns that threshold within one bisection step; a fake that always passes / always fails / is non-monotone is reported as such, never as a number | build-box sandbox |
| The code does what it says | b. suite | green; `t = 0` leaves every output bit-identical; every defect trips the test it names | build-box sandbox |
| The search is right for any threshold | c. property test | for random monotone fake checkers, accepted < true threshold <= rejected, always | build-box sandbox |
| Our code is safe to run | e. security scan | claude-security on the frozen sha, findings dispositioned | author |
| No defect a careful reader would find | f. blind review of the final sha | findings fixed or answered | isolated agent |
| It reproduces a published result | g. one live run | T4 replay of the audit's `geqrf_bf16in` rows: verdict agreement and scaled-residual agreement reported row by row, with the count that differ | Vertex spot T4 |
| The docs match the results | j. fresh-clone docs check | every number in README traces to a file in `results/` produced at the frozen sha; VERIFICATION.md says what is not covered | build-box sandbox |
| No more code than the claims need | n. economy lens | one lens pass + ~15 planted mutants on the frozen candidate | build-box sandbox |
| Every fix re-enters | k | failing test first; blind review of the fix diff | as above |

Not claimed, so not run: unattended operation (soak), throughput (load), mutation testing beyond row n.

Cheap rows (a, b, c) run during iteration. Expensive rows (e, f, g-final, j, n) run once on a frozen
candidate before it is shared. The tested sha is the shipped sha.

Not covered, to be stated in VERIFICATION.md: checkers other than the adapters shipped; GPU-stream inputs
for the map (CPU stream used); any statement about entrants' kernels.
