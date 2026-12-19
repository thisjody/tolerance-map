"""The adapter protocol: one checker, wrapped as three functions; and the pinned loader."""
import hashlib
import os
import sys
import tomllib
import types
from functools import cache
from pathlib import Path
from typing import Any, Protocol, TypeVar

PINS = Path(__file__).resolve().parents[3] / "pins.toml"


class Adapter(Protocol):
    name: str

    def generate(self, spec: dict) -> Any:
        """Build the checker's input for one test spec."""

    def reference(self, inp: Any) -> Any:
        """A correct output for `inp`; it must pass `check`."""

    def check(self, inp: Any, out: Any) -> tuple[bool, str]:
        """The checker's verdict and message, unchanged."""


@cache
def load_pinned(rel_path: str) -> types.ModuleType:
    """Import an organizers' checker file after verifying its sha256 against pins.toml."""
    root = os.environ.get("CHECKER_MAP_REFKERNELS")
    if not root:
        raise RuntimeError("set CHECKER_MAP_REFKERNELS to a reference-kernels checkout")
    path = Path(root) / rel_path
    source = path.read_bytes()
    pinned = tomllib.loads(PINS.read_text())["reference_kernels"]["sha256"][rel_path]
    got = hashlib.sha256(source).hexdigest()
    if got != pinned:
        raise RuntimeError(f"refusing {path}: sha256 {got} != pinned {pinned}")
    module = types.ModuleType(path.parent.name + "_reference")
    module.__file__ = str(path)
    # The file does `from task import input_t, output_t` (type annotations only). The checkout's
    # task.py is not hashed, so it never runs: a stub stands in for this exec, then whatever
    # sys.modules["task"] was is put back. sys.path is not touched.
    stub = types.ModuleType("task")
    stub.input_t, stub.output_t = TypeVar("input_t"), TypeVar("output_t")
    had_task, saved = "task" in sys.modules, sys.modules.get("task")
    sys.modules["task"] = stub
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)  # the bytes just hashed
    finally:
        if had_task:
            sys.modules["task"] = saved
        else:
            del sys.modules["task"]
    return module
