"""The adapter protocol: one checker, wrapped as three functions; and the pinned loader."""
import hashlib
import os
import sys
import tomllib
import types
from functools import cache
from pathlib import Path
from typing import Any, Protocol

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
    # The file does `from task import ...`; its directory is importable for this exec only.
    had_task = "task" in sys.modules
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)  # the bytes just hashed
    finally:
        sys.path.remove(str(path.parent))
        if not had_task:
            sys.modules.pop("task", None)
    return module
