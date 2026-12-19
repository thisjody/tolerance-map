"""The pinned loader and the provenance of results, shared by every adapter."""
import os
import sys
import types
from pathlib import Path
from typing import TypeVar

import pytest

from checker_map.adapters import cholesky, qr_v2
from checker_map.adapters.base import load_pinned


@pytest.fixture
def fresh_loader():
    load_pinned.cache_clear()
    yield
    load_pinned.cache_clear()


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
