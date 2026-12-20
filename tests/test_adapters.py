"""What every adapter shares: its defects' first rejection, the reference passing, the pinned
loader, and the provenance of results. Each adapter's own specs live in its test file."""
import hashlib
import os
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
from tolerance_map.adapters import cholesky, eigh, qr_v2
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


def test_wrong_sha256_tests_run_without_the_variable():
    """They build their own checkout; nothing they import may skip them."""
    env = {k: v for k, v in os.environ.items() if k != "TOLERANCE_MAP_REFKERNELS"}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          __file__, "-k", "test_refuses_checker_with_wrong_sha256"],
                         env=env, capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert "3 passed" in run.stdout, run.stdout


@pytest.fixture
def checkout(tmp_path, monkeypatch, fresh_loader):
    """A checkout holding the pinned qr_v2 checker next to a task.py that must never run."""
    dst = tmp_path / qr_v2.REL_PATH
    dst.parent.mkdir(parents=True)
    dst.write_bytes((Path(os.environ["TOLERANCE_MAP_REFKERNELS"]) / qr_v2.REL_PATH).read_bytes())
    (dst.parent / "task.py").write_text("raise RuntimeError('unhashed task.py ran')\n")
    monkeypatch.setenv("TOLERANCE_MAP_REFKERNELS", str(tmp_path))
    return tmp_path


@needs_checkout
def test_unhashed_task_py_is_not_executed(checkout):
    path_before = list(sys.path)
    module = load_pinned(qr_v2.REL_PATH)
    assert isinstance(module.input_t, TypeVar) and isinstance(module.output_t, TypeVar)
    assert sys.path == path_before


@needs_checkout
def test_existing_task_module_is_neither_used_nor_changed(checkout, monkeypatch):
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
def test_provenance_names_commit_checker_hash_and_pin(adapter):
    lines = provenance(adapter.REL_PATH)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).parent).stdout.strip()
    sha = hashlib.sha256(
        (Path(os.environ["TOLERANCE_MAP_REFKERNELS"]) / adapter.REL_PATH).read_bytes()).hexdigest()
    assert lines[0].startswith(f"code commit: {head}")
    assert f"checker {adapter.REL_PATH} sha256: {sha}" in lines
    assert "reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df" in lines


def code_commit(root):
    return provenance(qr_v2.REL_PATH, root=root)[0]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A one-commit repository holding src/f, and its HEAD."""
    monkeypatch.delenv("TOLERANCE_MAP_CODE_COMMIT", raising=False)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "f").write_text("1")
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "src"], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    return tmp_path, head.stdout.strip()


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
    monkeypatch.setenv("TOLERANCE_MAP_CODE_COMMIT", "abc123")
    assert code_commit(tmp_path) == "code commit: abc123 (from TOLERANCE_MAP_CODE_COMMIT)"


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

    def sampled(rel_path):
        events.append("provenance")
        return [f"code commit: sampled-{len(events)}"]

    for module in (tolerance_map.__main__, tolerance_map.replay):
        monkeypatch.setattr(module, "provenance", sampled)
    return events


def test_map_samples_provenance_before_any_work(tmp_path, monkeypatch, events):
    monkeypatch.setattr(tolerance_map.__main__, "map_rows",
                        lambda *args: events.append("work") or ([], 0))
    tolerance_map.__main__.main(["map", "--adapter", "qr_v2", "--cases", "dense", "--sizes", "8",
                               "--seeds", "1", "--out", str(tmp_path)])
    assert events == ["provenance", "work"]
    assert "code commit: sampled-1" in (tmp_path / "qr_v2" / "map.md").read_text()


def test_replay_samples_provenance_before_any_work(tmp_path, monkeypatch, events):
    monkeypatch.setattr(tolerance_map.replay, "replay_row", lambda row, control: events.append(
        "work") or dict(status="replayed", pass_v2_ours=False, factor_scaled_ours=1.0,
                        rel_diff=0.0))
    sweep = tmp_path / "sweep.csv"
    sweep.write_text("target,case,n,batch,cond,seed,pass_v2,factor_scaled\n"
                     "geqrf_bf16in,dense,8,2,0,1,False,1.0\n")
    tolerance_map.__main__.main(["replay", "--sweep", str(sweep), "--target", "geqrf_bf16in",
                               "--out", str(tmp_path / "replay")])
    assert events == ["provenance", "work"]
    assert "code commit: sampled-1" in (tmp_path / "replay" / "replay.md").read_text()
