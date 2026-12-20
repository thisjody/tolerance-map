"""The pinned loader. An adapter is a module with `name`, `generate(spec) -> input`,
`reference(input) -> output` and `check(input, output) -> (ok, message)`; `bind` supplies the
organizers' generate and check."""
import hashlib
import os
import re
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
    over the *.py files of the package that is running (`pkg`) and root's pins.toml,
    pyproject.toml and uv.lock: nothing else (.DS_Store, notes, __pycache__). Measured, not
    declared: a checkout of the commit a header names must give the same value
    (`python -m tolerance_map source-hash`); .gitattributes keeps these files LF."""
    paths = sorted([p.relative_to(root).as_posix() for p in pkg.rglob("*.py")] + list(ROOT_FILES))
    lines = "".join(f"{hashlib.sha256((root / p).read_bytes()).hexdigest()}  {p}\n"
                    for p in paths)
    return hashlib.sha256(lines.encode()).hexdigest()


def provenance(rel_path: str, root: Path = REPO, digest: str | None = None) -> list[str]:
    """What produced a result: the commit of the tree at `root`, its source hash (`digest`,
    computed here from root's src/tolerance_map unless the caller already computed it for this
    tree), the sha256 load_pinned enforced on the checker file, the pinned commit. Call it
    before any work: the commit is sampled here.

    The commit is "dirty" only when the code differs from it (src/, pins.toml, pyproject.toml,
    uv.lock), not the tool's own results/; if git status fails, its state is reported unknown.
    git runs with no GIT_* variable (set inside another repository's hook, GIT_DIR and friends
    would name that repository). `root` counts as a checkout only when it is the top of its
    own repository. A repository with no commit, or one git refuses to read, is "unknown" with
    git's message. Not a checkout (or no git binary): TOLERANCE_MAP_CODE_COMMIT is reported if
    it is 7 to 40 hex characters, as in a container built without .git."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              env=env)

    def message(result) -> str:
        return (result.stderr.strip().splitlines() or ["no message"])[0]
    commit = None
    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode:
            if "not a git repository" not in top.stderr:
                commit = f"unknown ({message(top)})"
        elif Path(top.stdout.strip()).resolve() == root.resolve():  # not an enclosing one
            head = git("rev-parse", "HEAD")
            if head.returncode:
                commit = f"unknown ({message(head)})"
            else:
                status = git("status", "--porcelain", "--", "src", *ROOT_FILES)
                commit = head.stdout.strip() + (" (state unknown: git status failed)"
                                                if status.returncode else
                                                " dirty" if status.stdout else "")
    except OSError:  # no git binary
        pass
    if commit is None:
        declared = os.environ.get("TOLERANCE_MAP_CODE_COMMIT")
        commit = ("not a git checkout" if not declared
                  else f"{declared} (from TOLERANCE_MAP_CODE_COMMIT)"
                  if re.fullmatch("[0-9a-fA-F]{7,40}", declared)
                  else "not a git checkout; TOLERANCE_MAP_CODE_COMMIT is set but is not a "
                  "commit id (7 to 40 hex characters)")
    module = load_pinned(rel_path)
    digest = digest or source_hash(root, root / "src" / "tolerance_map")
    return [f"code commit: {commit}", f"source hash: {digest}",
            f"checker {rel_path} sha256: {module.__sha256__}",
            "reference-kernels commit (pinned): "
            + tomllib.loads(PINS.read_text())["reference_kernels"]["commit"]]


class CheckoutMissing(RuntimeError):
    """TOLERANCE_MAP_REFKERNELS is unset, or names no checker file. A file whose sha256
    differs from the pin is a plain RuntimeError: it must never pass for a missing checkout."""


@cache
def load_pinned(rel_path: str) -> types.ModuleType:
    """Import an organizers' checker file after verifying its sha256 against pins.toml."""
    root = os.environ.get("TOLERANCE_MAP_REFKERNELS")
    if not root:
        raise CheckoutMissing("set TOLERANCE_MAP_REFKERNELS to a reference-kernels checkout")
    path = Path(root) / rel_path
    if not path.is_file():
        raise CheckoutMissing(f"TOLERANCE_MAP_REFKERNELS={root} has no {rel_path}: point it at "
                              "a reference-kernels checkout at the commit in pins.toml")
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
