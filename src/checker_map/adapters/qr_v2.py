"""GPU MODE qr_v2: the organizers' generator and checker, loaded from a pinned checkout."""
import torch

from checker_map.adapters.base import load_pinned

name = "qr_v2"
REL_PATH = "problems/linalg/qr_v2/reference.py"
CASES = ("dense", "upper", "diagonal", "rankdef", "nearrank", "clustered", "band",
         "nearcollinear", "rowscale", "mixed")
FACTOR_MSG = "R - Q.T @ A is too large"
ORTH_MSG = "Q is not orthogonal enough"


def organizers():
    return load_pinned(REL_PATH)


def generate(spec: dict) -> torch.Tensor:
    return organizers().generate_input(**spec)


def reference(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h, tau = torch.geqrf(a.double())
    return h.float(), tau.float()


def check(a: torch.Tensor, out) -> tuple[bool, str]:
    return organizers().check_implementation(a, out)
