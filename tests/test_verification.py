"""The scripts under verification/, on scratch trees; no checkout needed."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

VERIFICATION = Path(__file__).resolve().parents[1] / "verification"


def load(name):
    spec = importlib.util.spec_from_file_location(name, VERIFICATION / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(tree, *args):
    subprocess.run(["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def scratch_tree(tmp_path, test_body) -> Path:
    """A git tree with src/m.py (x = 1) and one test."""
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "tests").mkdir()
    (tree / "src" / "m.py").write_text("x = 1\n")
    (tree / "tests" / "test_m.py").write_text(f"import m\n\n\ndef test_m():\n{test_body}\n")
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "scratch")
    return tree


def run_mutants(monkeypatch, tree, out, mutants, hang_on=None):
    """mutants.py on `tree`; a pytest run while src/m.py reads `hang_on` times out."""
    mutants_py = load("mutants")
    monkeypatch.setattr(mutants_py, "MUTANTS", mutants)
    monkeypatch.setattr(sys, "argv", ["mutants.py", str(tree), sys.executable, str(out)])
    real = subprocess.run

    def run(cmd, **kwargs):
        if "pytest" in cmd and (tree / "src" / "m.py").read_text() == hang_on:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        return real(cmd, **kwargs)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.delenv("MUT_LOG_DIR", raising=False)
    monkeypatch.delenv("MUT_TESTS", raising=False)
    mutants_py.main()
    return json.loads(out.read_text())


def test_mutants_aborts_if_the_unmutated_suite_fails(tmp_path, monkeypatch):
    tree = scratch_tree(tmp_path, "    assert m.x == 2")
    with pytest.raises(SystemExit, match="unmutated suite fails"):
        run_mutants(monkeypatch, tree, tmp_path / "out.json", {1: ("src/m.py", "x = 1", "x = 3")})
    assert not (tmp_path / "out.json").exists()


def test_code_changes_sees_the_working_tree_and_untracked_files(tmp_path):
    """docs_check's "no code changed" check: a commit's tree, then an uncommitted edit under
    src, then an untracked file under tests; a file outside the code paths is not code."""
    checks = load("checks")
    tree = scratch_tree(tmp_path, "    assert m.x == 1")
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    (tree / "notes.md").write_text("not code\n")
    assert checks.code_changes(tree, commit) == ""
    (tree / "src" / "m.py").write_text("x = 2\n")
    assert "src/m.py" in checks.code_changes(tree, commit)
    git(tree, "checkout", "--", "src/m.py")
    (tree / "tests" / "test_new.py").write_text("")
    assert "tests/test_new.py" in checks.code_changes(tree, commit)


def test_covered_prediction_skips_rows_the_model_does_not_cover():
    checks = load("checks")
    rows = [dict(defect="r_noise", n="32", predicted=""), dict(defect="r_noise", n="32", predicted="0.5"),
            dict(defect="r_noise", n="64", predicted="0.25")]
    assert checks.covered_prediction(rows, "r_noise", "32") == 0.5


def test_a_mutant_that_times_out_is_recorded_as_timeout_and_the_run_goes_on(tmp_path, monkeypatch):
    tree = scratch_tree(tmp_path, "    assert m.x == 1")
    results = run_mutants(monkeypatch, tree, tmp_path / "out.json",
                          {1: ("src/m.py", "x = 1", "x = 2"), 2: ("src/m.py", "x = 1", "x = 3")},
                          hang_on="x = 2\n")
    assert [results[i]["status"] for i in ("1", "2")] == ["timeout", "caught"], results
    assert (tree / "src" / "m.py").read_text() == "x = 1\n"
