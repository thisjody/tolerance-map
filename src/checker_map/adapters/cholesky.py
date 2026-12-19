"""GPU MODE cholesky_py: the organizers' generator and checker, loaded from a pinned checkout.

The output is L, lower triangular with a positive diagonal. The checker's tests, in order:
||triu(L, 1)||_1 <= 8 n eps32 ||A||_1 (TRI_MSG), diag(L) > 0 (DIAG_MSG), and
||L L^T - A||_1 <= 20 n eps32 ||A||_1 (RECON_MSG), the last computed in float32.
The same directory's validation.py is not wrapped: it judges factors of its own training
matrices (natural-gradient Fisher matrices, CUDA only), not the output for these inputs.
"""
import torch

from checker_map.adapters.base import load_pinned

name = "cholesky"
REL_PATH = "problems/linalg/cholesky_py/reference.py"
CASES = ("dense", "diagonal", "spectrum", "lowrank", "rowscale", "tridiagonal")
TRI_MSG = "output is not lower triangular enough"
DIAG_MSG = "output diagonal must be strictly positive"
RECON_MSG = "L @ L.T does not reconstruct A"


def organizers():
    return load_pinned(REL_PATH)


def generate(spec: dict) -> torch.Tensor:
    return organizers().generate_input(**spec)


def reference(a: torch.Tensor) -> torch.Tensor:
    """float64 factor cast to float32; on a non-SPD input (input_precision at few bits) the
    failed factor is returned, as the organizers' ref_kernel does, and the checker judges it."""
    return torch.linalg.cholesky_ex(a.double()).L.float()


def check(a: torch.Tensor, out) -> tuple[bool, str]:
    return organizers().check_implementation(a, out)
