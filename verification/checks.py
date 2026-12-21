"""Two checks of docs_check.py, importable without running it."""
import subprocess
from pathlib import Path

CODE_PATHS = ("src", "tests", "pins.toml", "pyproject.toml", "uv.lock")


def code_changes(root: Path, commit: str) -> str:
    """What under CODE_PATHS differs from `commit`: the working tree against it (committed or
    not), and untracked files that .gitignore does not exclude. Empty if nothing."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args, "--", *CODE_PATHS],
                              capture_output=True, text=True)
    diff, new = git("diff", "--stat", commit), git("ls-files", "--others", "--exclude-standard")
    for run in (diff, new):
        if run.returncode:
            return run.stderr.strip() or f"git exited {run.returncode}"
    untracked = new.stdout.split()
    return "\n".join([diff.stdout.strip()] * bool(diff.stdout.strip())
                     + ["untracked: " + ", ".join(untracked)] * bool(untracked))


def covered_prediction(rows, defect: str, n: str) -> float:
    """The predicted threshold of `defect` at `n`, from a row the model covers (one with a
    prediction; the prediction depends on the defect and n alone)."""
    return next(float(r["predicted"]) for r in rows
                if r["defect"] == defect and r["n"] == n and r["predicted"])
