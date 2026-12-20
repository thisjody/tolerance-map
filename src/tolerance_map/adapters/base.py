"""The pinned loader. An adapter is a module with `name`, `generate(spec) -> input`,
`reference(input) -> output` and `check(input, output) -> (ok, message)`; `bind` supplies the
organizers' generate and check."""
import hashlib
import os
import subprocess
import sys
import tomllib
import types
from functools import cache
from pathlib import Path
from typing import TypeVar

REPO = Path(__file__).resolve().parents[3]
PINS = REPO / "pins.toml"


def bind(rel_path: str):
    """(generate, check) from the organizers' checker file, loaded and hash-checked on first use."""
    def generate(spec: dict):
        return load_pinned(rel_path).generate_input(**spec)

    def check(inp, out) -> tuple[bool, str]:
        return load_pinned(rel_path).check_implementation(inp, out)
    return generate, check


PKG = Path(__file__).resolve().parents[1]
ROOT_FILES = ("pins.toml", "pyproject.toml", "uv.lock")


def source_hash(root: Path = REPO, pkg: Path = PKG) -> str:
    """sha256 of the lines "<sha256 of the bytes>  <path relative to root>\\n", sorted by path,
    over the files of the package that is running (`pkg`, __pycache__ left out) and root's
    pins.toml, pyproject.toml and uv.lock. Measured, not declared: a checkout of the commit a
    header names must give the same value (`python -m tolerance_map source-hash`)."""
    files = [p for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    paths = sorted([p.relative_to(root).as_posix() for p in files] + list(ROOT_FILES))
    lines = "".join(f"{hashlib.sha256((root / p).read_bytes()).hexdigest()}  {p}\n"
                    for p in paths)
    return hashlib.sha256(lines.encode()).hexdigest()


def provenance(rel_path: str, root: Path = REPO) -> list[str]:
    """What produced a result: this code's commit, the source hash of the files running, the
    sha256 load_pinned enforced on the checker file, the pinned commit. Call it before any
    work: the commit is sampled here.

    The commit is "dirty" only when the code differs from it (src/, pins.toml, pyproject.toml,
    uv.lock), not the tool's own results/; if git status fails, its state is reported unknown.
    git runs without GIT_DIR, GIT_WORK_TREE and GIT_INDEX_FILE (set inside another
    repository's hook, they would name that repository). `root` counts as a checkout only when
    it is the top of its own repository; otherwise (or with no git binary)
    TOLERANCE_MAP_CODE_COMMIT is reported if set, as in a container built without .git."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              env=env)
    commit = None
    try:
        top = git("rev-parse", "--show-toplevel")
        if not top.returncode and Path(top.stdout.strip()).resolve() == root.resolve():
            head = git("rev-parse", "HEAD")
            if not head.returncode:
                status = git("status", "--porcelain", "--", "src", *ROOT_FILES)
                commit = head.stdout.strip() + (" (state unknown: git status failed)"
                                                if status.returncode else
                                                " dirty" if status.stdout else "")
    except OSError:  # no git binary
        pass
    if commit is None:
        declared = os.environ.get("TOLERANCE_MAP_CODE_COMMIT")
        commit = (f"{declared} (from TOLERANCE_MAP_CODE_COMMIT)" if declared
                  else "not a git checkout")
    module = load_pinned(rel_path)
    return [f"code commit: {commit}", f"source hash: {source_hash()}",
            f"checker {rel_path} sha256: {module.__sha256__}",
            "reference-kernels commit (pinned): "
            + tomllib.loads(PINS.read_text())["reference_kernels"]["commit"]]


@cache
def load_pinned(rel_path: str) -> types.ModuleType:
    """Import an organizers' checker file after verifying its sha256 against pins.toml."""
    root = os.environ.get("TOLERANCE_MAP_REFKERNELS")
    if not root:
        raise RuntimeError("set TOLERANCE_MAP_REFKERNELS to a reference-kernels checkout")
    path = Path(root) / rel_path
    if not path.is_file():
        raise RuntimeError(f"TOLERANCE_MAP_REFKERNELS={root} has no {rel_path}: point it at a "
                           "reference-kernels checkout at the commit in pins.toml")
    source = path.read_bytes()
    pinned = tomllib.loads(PINS.read_text())["reference_kernels"]["sha256"][rel_path]
    got = hashlib.sha256(source).hexdigest()
    if got != pinned:
        raise RuntimeError(f"refusing {path}: sha256 {got} != pinned {pinned}")
    module = types.ModuleType(path.parent.name + "_reference")
    module.__file__, module.__sha256__ = str(path), pinned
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
