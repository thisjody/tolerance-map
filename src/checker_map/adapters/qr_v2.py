"""GPU MODE qr_v2: the organizers' generator and checker, loaded from a pinned checkout."""
import hashlib
import os
import sys
import tomllib
import types
from functools import cache
from pathlib import Path

import torch

name = "qr_v2"
REL_PATH = "problems/linalg/qr_v2/reference.py"
PINS = Path(__file__).resolve().parents[3] / "pins.toml"
CASES = ("dense", "upper", "diagonal", "rankdef", "nearrank", "clustered", "band",
         "nearcollinear", "rowscale", "mixed")
FACTOR_MSG = "R - Q.T @ A is too large"
ORTH_MSG = "Q is not orthogonal enough"


@cache
def organizers() -> types.ModuleType:
    """Import the checker file after verifying its sha256 against pins.toml."""
    root = os.environ.get("CHECKER_MAP_REFKERNELS")
    if not root:
        raise RuntimeError("set CHECKER_MAP_REFKERNELS to a reference-kernels checkout")
    path = Path(root) / REL_PATH
    source = path.read_bytes()
    pinned = tomllib.loads(PINS.read_text())["reference_kernels"]["sha256"][REL_PATH]
    got = hashlib.sha256(source).hexdigest()
    if got != pinned:
        raise RuntimeError(f"refusing {path}: sha256 {got} != pinned {pinned}")
    module = types.ModuleType("qr_v2_reference")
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


def generate(spec: dict) -> torch.Tensor:
    return organizers().generate_input(**spec)


def reference(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h, tau = torch.geqrf(a.double())
    return h.float(), tau.float()


def check(a: torch.Tensor, out) -> tuple[bool, str]:
    return organizers().check_implementation(a, out)
