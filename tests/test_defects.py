"""Defects and the k-bit rounding, independent of any checker."""
import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from checker_map.defects import EIGH_DEFECTS


class SameDevice(TorchFunctionMode):
    """Refuse any op whose tensor arguments sit on different devices, as CUDA does for most."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        devices = {x.device for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)}
        if len(devices) > 1:
            raise RuntimeError(f"{func.__name__} mixes devices {devices}")
        return func(*args, **(kwargs or {}))


DEVICES = ["cpu", "meta", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA device"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["vector_tilt", "order_swap"])
def test_index_tensors_live_on_the_output_device(name, device):
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(3, 16, generator=gen).sort().values
    q = torch.linalg.qr(torch.randn(3, 16, 16, generator=gen)).Q
    want = EIGH_DEFECTS[name].apply(None, (q, w), 0.3, 1)
    with SameDevice():
        got = EIGH_DEFECTS[name].apply(None, (q.to(device), w.to(device)), 0.3, 1)
    assert all(g.device.type == device for g in got)
    if device != "meta":
        assert all(torch.equal(g.cpu(), x) for g, x in zip(got, want))
