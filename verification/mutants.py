"""Plant each mutant in a scratch worktree one at a time, run the suite, record, restore.

The suite runs unmutated first, and the run stops if it fails. A mutant whose suite runs over
TIMEOUT seconds is recorded as "timeout", neither caught nor survived, and the run goes on.

usage: python mutants.py WORKTREE PYTHON OUT.json [ids...]
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT = 1800  # seconds per suite run

S, D, B, P, R, M = ("src/tolerance_map/search.py", "src/tolerance_map/defects.py",
                    "src/tolerance_map/adapters/base.py", "src/tolerance_map/predict.py",
                    "src/tolerance_map/replay.py", "src/tolerance_map/report.py")
MUTANTS = {
    1: (S, "math.log2(res.rejected / res.accepted) > RESOLUTION",
        "math.log2(res.rejected / res.accepted) > 2 * RESOLUTION"),
    2: (S, "        if ok:\n            res.accepted = mid", "        if not ok:\n            res.accepted = mid"),
    3: (S, "for i in range(steps)] + [ceiling]", "for i in range(steps)]"),
    4: (S, "if any(oks[first_reject:]):", "if oks[-1]:"),
    5: (S, "    if not ok:\n        return Result(\"reference-rejected\"",
        "    if False:\n        return Result(\"reference-rejected\""),
    6: (S, "top = dial[-1] if", "top = dial[0] if"),
    7: (S, "torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))",
        "torch.equal(a, b)"),
    8: (D, "drop = 24 - k", "drop = 23 - k"),
    9: (D, "+ ((1 << (drop - 1)) - 1) + lsb)", "+ ((1 << (drop - 1)) - 1))"),
    10: (D, "manual_seed(noise_seed(seed))", "manual_seed(0)"),
    11: (D, "(1 + t * z * mask)", "(1 + 2 * t * z * mask)"),
    12: (D, "return torch.where(h == 0, h, (h.double() * (1 + t * z * mask)).float())",
         "return (h.double() * (1 + t * z * mask)).float()"),
    13: (D, "_ones(h).triu()", "_ones(h).triu(1)"),
    14: (B, "    if got != pinned:", "    if False:"),
    15: (B, "exec(compile(source,", "exec(compile(path.read_bytes(),"),
    16: (P, "FACTOR_RTOL, ORTH_RTOL = 20.0, 100.0", "FACTOR_RTOL, ORTH_RTOL = 10.0, 100.0"),
    17: (P, "ROUND_RMS, ROUND_MEAN = math.sqrt(1 / (8 * math.log(2))),",
         "ROUND_RMS, ROUND_MEAN = math.sqrt(1 / (8 * math.log(2))) / 2,"),
    18: (R, 'rec["pass_v2_ours"] == rec["pass_v2_recorded"]', 'rec["pass_v2_ours"] != rec["pass_v2_recorded"]'),
    19: (R, "pass_v2_ours=all(oks)", "pass_v2_ours=any(oks)"),
    20: (R, "abs(ours - rec) / rec if rec", "abs(ours - rec) / ours if rec"),
    # Added with the open points of the last code round: report.py, the four perturbation
    # sizes, the replay median and the provenance code.
    21: (M, "return f\"{statistics.median(xs):.3g}", "return f\"{statistics.mean(xs):.3g}"),
    22: (M, 'Counter(r["status"] for r in rs)', 'Counter(r["status"] for r in found)'),
    23: (M, "input_digest(adapter.generate(spec)) or object()", "object()"),
    24: (M, 'else "model" if by == modelled_test(adapter.name, d.name)', 'else "model" if True'),
    25: (M, "(r.rejected if bound else", "(r.accepted if bound else"),
    26: (D, "(tau.double() * (1 + t)).float()", "(tau.double() * (1 + t + t * t)).float()"),
    27: (D, "(t * z * out.double().mT).triu(1)", "(t * t * z * out.double().mT).triu(1)"),
    28: (D, "q[b, :, k + 1] += t * q[b, :, k]", "q[b, :, k + 1] += t * q[b, :, k + 1]"),
    29: (D, "below = gap < t * scale", "below = gap <= t * scale"),
    30: (R, "{statistics.median(diffs):.3g}", "{sorted(diffs)[len(diffs) // 2]:.3g}"),
    31: (B, "if status.returncode else", "if False else"),
    32: (B, 'if not k.startswith("GIT_")}', "}"),
    33: (B, 'pkg.rglob("*.py")', 'pkg.rglob("*") if p.is_file()'),
    # Added with the review of round six: the row label, compared_with, the declared commit,
    # the replay's non-finite values, the tree the source hash describes.
    34: (M, "key=lambda s: sum(covers(", "key=lambda s: 0 * sum(covers("),
    35: (M, '"no_threshold" if r.status != "threshold"', '"model" if r.status != "threshold"'),
    36: (B, '"[0-9a-fA-F]{7,40}"', '"[0-9a-zA-Z]{1,64}"'),
    37: (R, 'return _both_finite(r) and r["rel_diff"]', 'return r["rel_diff"]'),
    38: (B, 'digest or source_hash(root, root / "src" / "tolerance_map")', "digest or source_hash()"),
    # Added with the whole-tree review: the ratio's value, the chunked replay.
    39: (M, "math.sqrt(r.accepted * r.rejected)) / pred", "r.accepted) / pred"),
    40: (R, "pass_v2_ours=all(oks)", "pass_v2_ours=oks[0]"),
    41: (R, "bad[0] if bad else max(fs),", "bad[0] if bad else fs[0],"),
}


def summary(run) -> str:
    return run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-300:]


def main():
    tree, python, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    ids = [int(i) for i in sys.argv[4:]] or list(MUTANTS)
    env = dict(os.environ, PYTHONPATH=str(tree / "src"))
    tests = os.environ.get("MUT_TESTS", "tests").split()
    log_dir = os.environ.get("MUT_LOG_DIR")

    def pytest():
        # A fresh bytecode cache per run: a mutant of the same size, written in the same second
        # as the file it replaces, would otherwise run as the cached unmutated bytecode.
        with tempfile.TemporaryDirectory() as cache:
            return subprocess.run([python, "-m", "pytest", "-q", "-p", "no:warnings", "-p", "no:cacheprovider",
                                   "--tb=short" if log_dir else "--tb=no", "-rf", *tests], cwd=tree,
                                  env=dict(env, PYTHONPYCACHEPREFIX=cache), capture_output=True,
                                  text=True, timeout=TIMEOUT)
    try:  # a failure here would count every mutant as caught
        base = pytest()
    except subprocess.TimeoutExpired:
        sys.exit(f"the unmutated suite fails: it ran over {TIMEOUT} s; no mutant planted")
    if base.returncode:
        sys.exit(f"the unmutated suite fails ({summary(base)}); no mutant planted")
    print("unmutated:", summary(base), flush=True)
    results = json.loads(out.read_text()) if out.exists() else {}
    for i in ids:
        rel, old, new = MUTANTS[i]
        path = tree / rel
        src = path.read_text()
        assert src.count(old) == 1, (i, src.count(old))
        path.write_text(src.replace(old, new))
        try:
            run = pytest()
        except subprocess.TimeoutExpired:
            run = None
        finally:
            subprocess.run(["git", "-C", str(tree), "checkout", "--", rel], check=True)
        if run is None:
            results[str(i)] = dict(file=rel, old=old, new=new, failed=[], status="timeout",
                                   summary=f"timeout after {TIMEOUT} s")
        else:
            if log_dir:
                Path(log_dir, f"b_mutant{i:02d}.log").write_text(
                    f"mutant {i}: {rel}\n- {old}\n+ {new}\n$ pytest {' '.join(tests)}\n\n" + run.stdout)
            failed = re.findall(r"^FAILED (\S+)", run.stdout, re.M)
            results[str(i)] = dict(file=rel, old=old, new=new, failed=failed,
                                   status="caught" if failed else "SURVIVED", summary=summary(run))
        r = results[str(i)]
        print(i, r["status"], r["summary"], r["failed"][:3], flush=True)
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
