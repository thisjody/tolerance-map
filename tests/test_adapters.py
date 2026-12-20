"""What every adapter shares: its defects' first rejection, the reference passing, the pinned
loader, and the provenance of results. Each adapter's own specs live in its test file."""
import csv
import hashlib
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import TypeVar

import pytest

import test_cholesky
import test_eigh
import test_qr
import tolerance_map.__main__
import tolerance_map.replay
from tolerance_map.adapters import base, cholesky, eigh, qr_v2
from tolerance_map.adapters.base import load_pinned, provenance
from tolerance_map.defects import DEFECTS, PRECISION_DIAL
from tolerance_map.predict import modelled_test, predict
from tolerance_map.search import measure
from conftest import needs_checkout

ADAPTERS = {"qr_v2": (qr_v2, test_qr), "cholesky": (cholesky, test_cholesky),
            "eigh": (eigh, test_eigh)}


@pytest.fixture
def fresh_loader():
    load_pinned.cache_clear()
    yield
    load_pinned.cache_clear()


@needs_checkout
@pytest.mark.parametrize("adapter, name", [(a, d) for a in ADAPTERS for d in DEFECTS[a]])
def test_first_rejection_is_the_named_test(adapter, name):
    module, tests = ADAPTERS[adapter]
    d = DEFECTS[adapter][name]
    r = measure(module, d, tests.SPEC, PRECISION_DIAL)
    assert r.status == "threshold", r
    assert r.reason.split(":")[0] == d.expects[0], r.reason


@pytest.mark.parametrize("adapter, name", [(a, d) for a in ADAPTERS for d in DEFECTS[a]
                                           if predict(a, d, 32) is not None])
def test_each_prediction_names_the_test_that_rejects_first_on_dense(adapter, name):
    """The test above checks expects[0] rejects first; the model must describe that test."""
    assert modelled_test(adapter, name) == DEFECTS[adapter][name].expects[0]


@needs_checkout
@pytest.mark.parametrize("adapter, spec", [(a, s) for a, (_, tests) in ADAPTERS.items()
                                           for s in tests.ORGANIZER_SPECS + tests.CASE_SPECS],
                         ids=str)
def test_reference_passes(adapter, spec):
    module = ADAPTERS[adapter][0]
    a = module.generate(spec)
    ok, msg = module.check(a, module.reference(a))
    assert ok, msg


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_refuses_checker_with_wrong_sha256(adapter, tmp_path, monkeypatch, fresh_loader):
    module = ADAPTERS[adapter][0]
    fake = tmp_path / module.REL_PATH
    fake.parent.mkdir(parents=True)
    fake.write_text("raise SystemExit('must not run')\n")
    monkeypatch.setenv("TOLERANCE_MAP_REFKERNELS", str(tmp_path))
    with pytest.raises(RuntimeError, match="refusing"):
        load_pinned(module.REL_PATH)


def run_pytest(refkernels: str | None, *args) -> str:
    """pytest's stdout in a subprocess with TOLERANCE_MAP_REFKERNELS unset or set as given, and
    no PYTEST_ADDOPTS (options of the caller's, such as -k, would change what runs)."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("TOLERANCE_MAP_REFKERNELS", "PYTEST_ADDOPTS")}
    env |= {"COLUMNS": "400"} | ({"TOLERANCE_MAP_REFKERNELS": refkernels} if refkernels else {})
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p",
                           "no:warnings", *args], env=env, capture_output=True, text=True,
                          cwd=Path(__file__).parents[1]).stdout


def test_wrong_sha256_tests_run_without_the_variable():
    """They build their own checkout; nothing they import may skip them."""
    out = run_pytest(None, "-q", __file__, "-k", "test_refuses_checker_with_wrong_sha256")
    assert "3 passed" in out, out


def test_wrong_sha256_tests_run_whatever_pytest_addopts_says(monkeypatch):
    """A --deselect there (unlike a -k, which the command line overrides) would drop one."""
    monkeypatch.setenv("PYTEST_ADDOPTS",
                       "--deselect tests/test_adapters.py::test_refuses_checker_with_wrong_sha256[eigh]")
    test_wrong_sha256_tests_run_without_the_variable()


def test_a_checker_with_the_wrong_sha256_fails_collection(tmp_path):
    """test_eigh.py reads the checker at collection; only a missing checkout may pass there."""
    fake = tmp_path / eigh.REL_PATH
    fake.parent.mkdir(parents=True)
    fake.write_text("_LAPACK_CASE_TYPES = {'planted': 1}\n")
    out = run_pytest(str(tmp_path), "-q", "--collect-only", "tests/test_eigh.py")
    assert "ERROR collecting tests/test_eigh.py" in out and "refusing" in out, out


def test_checkout_tests_skip_without_the_variable_and_fail_naming_it_on_a_wrong_path(tmp_path):
    """Unset: one skip reason. Set to a path that does not exist: collection goes through and
    exactly the tests that skipped now fail, each with a message naming the variable. Every
    test file, this one too, without this test (it would run itself)."""
    files = ["tests/test_qr.py", "tests/test_cholesky.py", "tests/test_eigh.py",
             "tests/test_adapters.py", "--deselect", "tests/test_adapters.py::"
             "test_checkout_tests_skip_without_the_variable_and_fail_naming_it_on_a_wrong_path"]

    def outcomes(out):
        return {m[1]: m[2] for m in re.finditer(
            r"^(tests/\S+::.+?) (PASSED|FAILED|SKIPPED|ERROR)\b", out, re.M)}
    unset = run_pytest(None, "-v", "-rs", *files)
    wrong = run_pytest(str(tmp_path / "missing"), "-v", "-rf", "--tb=no", *files)
    skipped = {t for t, o in outcomes(unset).items() if o == "SKIPPED"}
    assert skipped and set(outcomes(unset).values()) == {"PASSED", "SKIPPED"}, unset
    assert set(re.findall(r"^SKIPPED \[\d+\] \S+: (.*)$", unset, re.M)) == {
        "TOLERANCE_MAP_REFKERNELS is not set"}, unset
    assert {t for t, o in outcomes(wrong).items() if o != "PASSED"} == skipped, wrong
    assert {o for t, o in outcomes(wrong).items() if t in skipped} == {"FAILED"}, wrong
    failed = re.findall(r"^FAILED .*$", wrong, re.M)
    assert len(failed) == len(skipped), wrong
    assert all(f"TOLERANCE_MAP_REFKERNELS={tmp_path / 'missing'}" in f for f in failed), wrong


def use_copied_checkout(tmp_path, monkeypatch):
    """Point the variable at a copy of the pinned qr_v2 checker next to a task.py that must
    never run. Called in the test, not a fixture: without a checkout the test fails, not errors."""
    dst = tmp_path / qr_v2.REL_PATH
    dst.parent.mkdir(parents=True)
    dst.write_bytes(Path(load_pinned(qr_v2.REL_PATH).__file__).read_bytes())
    load_pinned.cache_clear()  # the copy is what the test loads
    (dst.parent / "task.py").write_text("raise RuntimeError('unhashed task.py ran')\n")
    monkeypatch.setenv("TOLERANCE_MAP_REFKERNELS", str(tmp_path))


@needs_checkout
def test_unhashed_task_py_is_not_executed(tmp_path, monkeypatch, fresh_loader):
    use_copied_checkout(tmp_path, monkeypatch)
    path_before = list(sys.path)
    module = load_pinned(qr_v2.REL_PATH)
    assert isinstance(module.input_t, TypeVar) and isinstance(module.output_t, TypeVar)
    assert sys.path == path_before


@needs_checkout
def test_existing_task_module_is_neither_used_nor_changed(tmp_path, monkeypatch, fresh_loader):
    use_copied_checkout(tmp_path, monkeypatch)
    planted = types.ModuleType("task")
    planted.input_t = planted.output_t = "planted"
    monkeypatch.setitem(sys.modules, "task", planted)
    module = load_pinned(qr_v2.REL_PATH)
    assert sys.modules["task"] is planted
    assert module.input_t != "planted" and module.output_t != "planted"


@needs_checkout
def test_two_adapters_load_in_one_process_and_each_checks_with_its_own_module(fresh_loader):
    task_before = sys.modules.get("task")
    q, c = load_pinned(qr_v2.REL_PATH), load_pinned(cholesky.REL_PATH)
    assert q is not c
    assert q.__file__.endswith(qr_v2.REL_PATH) and c.__file__.endswith(cholesky.REL_PATH)
    assert q.check_implementation.__globals__ is vars(q)
    assert c.check_implementation.__globals__ is vars(c)
    for adapter in (qr_v2, cholesky):
        a = adapter.generate(dict(batch=2, n=8, cond=0, seed=1, case="dense"))
        assert adapter.check(a, adapter.reference(a))[0]
    assert sys.modules.get("task") is task_before


@needs_checkout
def test_executes_the_bytes_it_hashed(monkeypatch, fresh_loader):
    """A file that changes after it is hashed: the hashed bytes run, not a second read."""
    real_read = Path.read_bytes
    reads = []

    def read_bytes(self):
        if self.name != "reference.py":
            return real_read(self)
        reads.append(self)
        return real_read(self) if len(reads) == 1 else b"raise RuntimeError('second read ran')\n"

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert hasattr(load_pinned(qr_v2.REL_PATH), "check_implementation")


@needs_checkout
@pytest.mark.parametrize("adapter", [qr_v2, cholesky])
def test_provenance_names_commit_checker_hash_and_pin(adapter, repo):
    root, head = repo
    lines = provenance(adapter.REL_PATH, root=root)
    sha = hashlib.sha256(Path(load_pinned(adapter.REL_PATH).__file__).read_bytes()).hexdigest()
    assert re.fullmatch("[0-9a-f]{40}", head) and lines[0] == f"code commit: {head}", lines
    assert f"checker {adapter.REL_PATH} sha256: {sha}" in lines
    assert "reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df" in lines


def code_commit(root):
    """The commit line alone; the digest is given, so root needs none of the hashed files."""
    return provenance(qr_v2.REL_PATH, root=root, digest="not read")[0]


def git_in(root: Path, *args) -> str:
    """git's stdout in root. The user's global and system git config are replaced by an empty
    file, so none of their hooks, templates, signing or identity reach it; nor do GIT_DIR and
    friends."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c",
                           "user.email=t@example.invalid", "-C", str(root), *args],
                          capture_output=True, text=True, env=env, check=True).stdout.strip()


def make_repo(root: Path) -> str:
    """A one-commit repository at root holding src/f and the three root files the source hash
    reads; returns its HEAD."""
    (root / "src").mkdir()
    (root / "src" / "f").write_text("1")
    for name in base.ROOT_FILES:
        (root / name).write_text(name)
    for args in (["init", "-q"], ["add", "src", *base.ROOT_FILES], ["commit", "-qm", "c"]):
        git_in(root, *args)
    return git_in(root, "rev-parse", "HEAD")


def test_make_repo_runs_no_hook_from_the_users_git_config(tmp_path, monkeypatch):
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "pre-commit").write_text("#!/bin/sh\necho 'the user hook ran' >&2\nexit 1\n")
    (hooks / "pre-commit").chmod(0o755)
    (tmp_path / "gitconfig").write_text(f"[core]\n\thooksPath = {hooks.as_posix()}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    (tmp_path / "r").mkdir()
    assert re.fullmatch("[0-9a-f]{40}", make_repo(tmp_path / "r"))


def tree_hash(root: Path) -> str:
    """The source hash of root's tree, by DESIGN.md's recipe: the *.py files under
    src/tolerance_map and the three root files."""
    paths = sorted([p.relative_to(root).as_posix() for p in (root / "src" / "tolerance_map").rglob(
        "*.py")] + list(base.ROOT_FILES))
    lines = "".join(f"{hashlib.sha256((root / p).read_bytes()).hexdigest()}  {p}\n" for p in paths)
    return hashlib.sha256(lines.encode()).hexdigest()


@needs_checkout
def test_provenance_hashes_the_tree_whose_commit_it_names(repo):
    root, _ = repo
    (root / "src" / "tolerance_map").mkdir()
    (root / "src" / "tolerance_map" / "a.py").write_text("x = 1\n")
    assert f"source hash: {tree_hash(root)}" in provenance(qr_v2.REL_PATH, root=root)
    assert tree_hash(root) != base.source_hash()


@needs_checkout
def test_a_map_computes_the_source_hash_once_for_header_and_csv(tmp_path, monkeypatch):
    calls = iter(range(1, 100))
    for module in (base, tolerance_map.__main__):
        monkeypatch.setattr(module, "source_hash", lambda *a, **k: f"hash-{next(calls)}")
    tolerance_map.__main__.main(["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes",
                                 "8", "--seeds", "1", "--defects", "tau_scale", "--out",
                                 str(tmp_path)])
    md = (tmp_path / "qr_v2" / "map.md").read_text()
    [row] = csv.DictReader(open(tmp_path / "qr_v2" / "map.csv"))
    assert "- source hash: hash-1\n" in md and row["source_hash"] == "hash-1", (md, row)


@needs_checkout
def test_provenance_drops_every_git_variable(repo, monkeypatch):
    """GIT_OBJECT_DIRECTORY pointing nowhere makes git see no repository at all."""
    root, head = repo
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(root / "nowhere"))
    assert code_commit(root) == f"code commit: {head}"


@needs_checkout
def test_a_repository_with_no_commit_is_unknown_with_gits_message(tmp_path, monkeypatch):
    monkeypatch.setenv("TOLERANCE_MAP_CODE_COMMIT", "abc1234")
    git_in(tmp_path, "init", "-q")
    assert code_commit(tmp_path) == ("code commit: unknown (fatal: ambiguous argument 'HEAD': "
                                     "unknown revision or path not in the working tree.)")


@needs_checkout
def test_a_repository_git_refuses_is_unknown_with_gits_message(repo):
    root, _ = repo
    git_in(root, "config", "core.repositoryformatversion", "99")
    assert code_commit(root) == ("code commit: unknown (fatal: Expected git repo version <= 1, "
                                 "found 99)")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A one-commit repository holding src/f, and its HEAD."""
    monkeypatch.delenv("TOLERANCE_MAP_CODE_COMMIT", raising=False)
    return tmp_path, make_repo(tmp_path)


@needs_checkout
def test_provenance_ignores_git_variables_naming_another_repository(repo, tmp_path_factory,
                                                                    monkeypatch):
    """As inside another repository's hook: GIT_DIR and friends point elsewhere."""
    root, head = repo
    other = tmp_path_factory.mktemp("other")
    make_repo(other)
    (other / "src" / "f").write_text("other is dirty")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    assert code_commit(root) == f"code commit: {head}"


@needs_checkout
def test_provenance_says_state_unknown_when_git_status_fails(repo):
    root, head = repo
    (root / ".git" / "index").write_bytes(b"not an index")
    assert code_commit(root) == f"code commit: {head} (state unknown: git status failed)"


def test_source_hash_is_over_the_running_files_and_the_three_root_files(tmp_path):
    pkg = tmp_path / "src" / "tolerance_map"
    files = {"src/tolerance_map/a.py": b"1", "src/tolerance_map/adapters/b.py": b"2",
             "pins.toml": b"p", "pyproject.toml": b"q", "uv.lock": b"u"}
    untracked = {"README.md": b"not code", "src/tolerance_map/.DS_Store": b"finder",
                 "src/tolerance_map/adapters/notes.txt": b"not *.py"}
    for rel, data in (files | untracked).items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "a.pyc").write_bytes(b"compiled")
    lines = "".join(f"{hashlib.sha256(files[p]).hexdigest()}  {p}\n" for p in sorted(files))
    want = hashlib.sha256(lines.encode()).hexdigest()
    assert base.source_hash(tmp_path, pkg) == want
    (pkg / "__pycache__" / "a.pyc").write_bytes(b"recompiled")
    assert base.source_hash(tmp_path, pkg) == want
    (pkg / "a.py").write_bytes(b"3")
    assert base.source_hash(tmp_path, pkg) != want


def test_source_hash_command_prints_the_hash_of_this_tree(capsys):
    tolerance_map.__main__.main(["source-hash"])
    assert capsys.readouterr().out == f"{base.source_hash()}\n"


@needs_checkout
def test_provenance_lines_carry_the_source_hash():
    assert f"source hash: {base.source_hash()}" in provenance(qr_v2.REL_PATH)


@needs_checkout
def test_provenance_is_dirty_only_when_code_changes(repo):
    root, head = repo
    assert code_commit(root) == f"code commit: {head}"
    (root / "results").mkdir()
    (root / "results" / "map.md").write_text("the tool's own output")
    assert code_commit(root) == f"code commit: {head}"
    (root / "src" / "f").write_text("2")
    assert code_commit(root) == f"code commit: {head} dirty"


@needs_checkout
def test_provenance_ignores_an_enclosing_repository(repo):
    root, _ = repo
    (root / "inner").mkdir()
    assert code_commit(root / "inner") == "code commit: not a git checkout"


@needs_checkout
def test_provenance_without_a_git_binary(repo, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert code_commit(repo[0]) == "code commit: not a git checkout"


@needs_checkout
def test_provenance_outside_git_takes_the_commit_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("TOLERANCE_MAP_CODE_COMMIT", raising=False)
    assert code_commit(tmp_path) == "code commit: not a git checkout"
    for declared in ("abc1234", "0123456789abcdefABCDEF0123456789abcdef01"):
        monkeypatch.setenv("TOLERANCE_MAP_CODE_COMMIT", declared)
        assert code_commit(tmp_path) == f"code commit: {declared} (from TOLERANCE_MAP_CODE_COMMIT)"


@needs_checkout
@pytest.mark.parametrize("declared", ["abc123", "a" * 41, "v1.0", "abc1234\nsource hash: x", "g" * 7])
def test_a_declared_commit_that_is_not_a_commit_id_is_not_printed(declared, tmp_path, monkeypatch):
    monkeypatch.setenv("TOLERANCE_MAP_CODE_COMMIT", declared)
    assert code_commit(tmp_path) == ("code commit: not a git checkout; TOLERANCE_MAP_CODE_COMMIT "
                                     "is set but is not a commit id (7 to 40 hex characters)")


@needs_checkout
def test_provenance_reports_the_pin_of_the_file_that_ran(monkeypatch, fresh_loader):
    """The checker file changes on disk after it was loaded: the header gives the enforced pin."""
    load_pinned(qr_v2.REL_PATH)
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"changed after the run\n")
    pin = "56db6700958f3f0108790a65f6e26a0e37f8494c0b96ecd016f711a31adb57d5"
    assert f"checker {qr_v2.REL_PATH} sha256: {pin}" in provenance(qr_v2.REL_PATH)


@pytest.fixture
def events(monkeypatch):
    """Calls to provenance (each returns a new commit line) and to the work, in order."""
    events = []

    def sampled(rel_path, **kwargs):
        events.append("provenance")
        return [f"code commit: sampled-{len(events)}"]

    for module in (tolerance_map.__main__, tolerance_map.replay):
        monkeypatch.setattr(module, "provenance", sampled)
    return events


def test_map_samples_provenance_before_any_work(tmp_path, events, no_work):
    tolerance_map.__main__.main(["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8",
                                 "--seeds", "1", "--out", str(tmp_path / "out")])
    assert events == ["provenance", "work"]
    assert "code commit: sampled-1" in (tmp_path / "out" / "qr_v2" / "map.md").read_text()


@pytest.fixture
def no_work(tmp_path, monkeypatch, events):
    """map and replay with the work stubbed out; returns a sweep.csv of one row."""
    monkeypatch.setattr(tolerance_map.__main__, "map_rows",
                        lambda *args: events.append("work") or [])
    monkeypatch.setattr(tolerance_map.replay, "replay_row", lambda row, control: events.append(
        "work") or dict(status="replayed", pass_v2_ours=False, factor_scaled_ours=1.0,
                        rel_diff=0.0))
    sweep = tmp_path / "sweep.csv"
    sweep.write_text("target,case,n,batch,cond,seed,pass_v2,factor_scaled\n"
                     "geqrf_bf16in,dense,8,2,0,1,False,1.0\n")
    return sweep


@pytest.mark.parametrize("cmd", [
    ["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8", "--seeds", "1"],
    ["replay", "--target", "geqrf_bf16in"]], ids=["map", "replay"])
def test_out_into_a_non_empty_directory_needs_force(cmd, tmp_path, events, no_work, capsys):
    """`--out results` must not overwrite the committed maps by accident: map checks the
    directory it writes, <out>/<adapter>; replay checks --out."""
    out = tmp_path / "out"
    kept = (out / "qr_v2" if cmd[0] == "map" else out) / "kept.md"
    kept.parent.mkdir(parents=True)
    kept.write_text("committed")
    cmd = cmd + (["--sweep", str(no_work)] if cmd[0] == "replay" else []) + ["--out", str(out)]
    with pytest.raises(SystemExit):
        tolerance_map.__main__.main(cmd)
    assert "--force" in capsys.readouterr().err and events == []
    tolerance_map.__main__.main(cmd + ["--force"])
    assert events == ["provenance", "work"] and kept.read_text() == "committed"


def test_map_into_an_out_holding_another_adapters_map(tmp_path, events, no_work, capsys):
    """A second adapter into the same --out is allowed; the same adapter again is refused."""
    out = tmp_path / "out"
    (out / "cholesky").mkdir(parents=True)
    (out / "cholesky" / "map.md").write_text("another adapter's map")
    cmd = ["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8", "--seeds", "1",
           "--out", str(out)]
    tolerance_map.__main__.main(cmd)
    assert events == ["provenance", "work"] and (out / "qr_v2" / "map.md").is_file()
    with pytest.raises(SystemExit):
        tolerance_map.__main__.main(cmd)
    assert f"{out / 'qr_v2'} is a non-empty directory" in capsys.readouterr().err
    assert events == ["provenance", "work"]


def test_replay_samples_provenance_before_any_work(tmp_path, events, no_work):
    sweep = no_work
    tolerance_map.__main__.main(["replay", "--sweep", str(sweep), "--target", "geqrf_bf16in",
                               "--out", str(tmp_path / "replay")])
    assert events == ["provenance", "work"]
    assert "code commit: sampled-1" in (tmp_path / "replay" / "replay.md").read_text()
