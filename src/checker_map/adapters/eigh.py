"""GPU MODE eigh_py: the organizers' generator and checker, loaded from a pinned checkout.

The output is (Q, L): eigenvectors as columns, eigenvalues ascending. The checker's tests, in
order, with rtol(f) = f n eps32 and every norm the matrix 1-norm, computed in float64:
diff(L) >= -100 n eps32 max(|L|max, 1) (SORT_MSG), ||A Q - Q diag(L)|| <= rtol(200) ||A||
(EIGEN_MSG), ||Q^T Q - I|| <= rtol(100), max over the batch (ORTH_MSG), and
||Q diag(L) Q^T - A|| <= rtol(400) ||A|| (RECON_MSG).
"""
from functools import partial

import torch

from checker_map.adapters.base import bind, load_pinned

name = "eigh"
REL_PATH = "problems/linalg/eigh_py/reference.py"
CASES = ("dense", "spectrum", "psd", "rankdef", "nearrank", "repeated", "clustered", "diagonal",
         "band", "rowscale", "mixed")
SORT_MSG = "eigenvalues must be sorted in ascending order"
EIGEN_MSG = "A @ Q - Q @ diag(L) is too large"
ORTH_MSG = "Q is not orthogonal enough"
RECON_MSG = "Q @ diag(L) @ Q.T reconstruction is too large"
generate, check = bind(REL_PATH)
organizers = partial(load_pinned, REL_PATH)


def reference(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, q = torch.linalg.eigh(a.double())
    return q.float(), w.float()
