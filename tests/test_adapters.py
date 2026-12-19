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
from checker_map.adapters import cholesky, eigh, qr_v2
from checker_map.adapters.base import load_pinned, provenance
from checker_map.defects import DEFECTS, PRECISION_DIAL
from checker_map.search import measure

ADAPTERS = {"qr_v2": (qr_v2, test_qr), "cholesky": (cholesky, test_cholesky),
            "eigh": (eigh, test_eigh)}


@pytest.fixture
def fresh_loader():
    load_pinned.cache_clear()
    yield
    load_pinned.cache_clear()


@pytest.mark.parametrize("adapter, name", [(a, d) for a in ADAPTERS for d in DEFECTS[a]])
def test_first_rejection_is_the_named_test(adapter, name):
    module, tests = ADAPTERS[adapter]
    d = DEFECTS[adapter][name]
    r = measure(module, d, tests.SPEC, PRECISION_DIAL)
    assert r.status == "threshold", r
    assert r.reason.split(":")[0] == d.expects[0], r.reason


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
    monkeypatch.setenv("CHECKER_MAP_REFKERNELS", str(tmp_path))
    with pytest.raises(RuntimeError, match="refusing"):
        module.organizers()


@pytest.fixture
def checkout(tmp_path, monkeypatch, fresh_loader):
    """A checkout holding the pinned qr_v2 checker next to a task.py that must never run."""
    dst = tmp_path / qr_v2.REL_PATH
    dst.parent.mkdir(parents=True)
    dst.write_bytes((Path(os.environ["CHECKER_MAP_REFKERNELS"]) / qr_v2.REL_PATH).read_bytes())
    (dst.parent / "task.py").write_text("raise RuntimeError('unhashed task.py ran')\n")
    monkeypatch.setenv("CHECKER_MAP_REFKERNELS", str(tmp_path))
    return tmp_path


def test_unhashed_task_py_is_not_executed(checkout):
    path_before = list(sys.path)
    module = qr_v2.organizers()
    assert isinstance(module.input_t, TypeVar) and isinstance(module.output_t, TypeVar)
    assert sys.path == path_before


def test_existing_task_module_is_neither_used_nor_changed(checkout, monkeypatch):
    planted = types.ModuleType("task")
    planted.input_t = planted.output_t = "planted"
    monkeypatch.setitem(sys.modules, "task", planted)
    module = qr_v2.organizers()
    assert sys.modules["task"] is planted
    assert module.input_t != "planted" and module.output_t != "planted"


def test_two_adapters_load_in_one_process_and_each_checks_with_its_own_module(fresh_loader):
    task_before = sys.modules.get("task")
    q, c = qr_v2.organizers(), cholesky.organizers()
    assert q is not c
    assert q.__file__.endswith(qr_v2.REL_PATH) and c.__file__.endswith(cholesky.REL_PATH)
    assert q.check_implementation.__globals__ is vars(q)
    assert c.check_implementation.__globals__ is vars(c)
    for adapter in (qr_v2, cholesky):
        a = adapter.generate(dict(batch=2, n=8, cond=0, seed=1, case="dense"))
        assert adapter.check(a, adapter.reference(a))[0]
    assert sys.modules.get("task") is task_before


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
    assert hasattr(qr_v2.organizers(), "check_implementation")


@pytest.mark.parametrize("adapter", [qr_v2, cholesky])
def test_provenance_names_commit_checker_hash_and_pin(adapter):
    lines = provenance(adapter.REL_PATH)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).parent).stdout.strip()
    sha = hashlib.sha256(
        (Path(os.environ["CHECKER_MAP_REFKERNELS"]) / adapter.REL_PATH).read_bytes()).hexdigest()
    assert lines[0].startswith(f"code commit: {head}")
    assert f"checker {adapter.REL_PATH} sha256: {sha}" in lines
    assert "reference-kernels commit (pinned): 5b8c7e99bf1fb04d20f23cd30e6da324330c33df" in lines


def test_provenance_outside_git_and_on_a_dirty_tree(tmp_path):
    assert "code commit: not a git checkout" in provenance(qr_v2.REL_PATH, root=tmp_path)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "f").write_text("1")
    subprocess.run([*git, "add", "f"], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert f"code commit: {head}" in provenance(qr_v2.REL_PATH, root=tmp_path)
    (tmp_path / "f").write_text("2")
    assert f"code commit: {head} dirty" in provenance(qr_v2.REL_PATH, root=tmp_path)
