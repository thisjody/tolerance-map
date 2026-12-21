"""The map's grouping of grid points by input, and its ratio, without a checkout."""
import math
import types

import pytest
import torch

from tolerance_map.adapters import eigh, fake, qr_v2
from tolerance_map.defects import Defect
from tolerance_map.predict import predict
from tolerance_map.report import input_digest, map_rows


def run(adapter, seeds) -> list[dict]:
    return map_rows(adapter, [fake.SHIFT], ["dense"], [8], [1], [0], seeds, log=lambda s: None)


def a_list_of_tensors(spec) -> list:
    """Long enough that repr abbreviates it; the seed sets an interior entry repr leaves out."""
    x = torch.zeros(4096)
    x[2048] = spec["seed"]
    return [x]


@pytest.mark.parametrize("generate", [fake.Fake(1e-3).generate, a_list_of_tensors],
                         ids=["None", "list"])
def test_an_input_that_is_not_tensors_is_never_a_repeat(generate):
    """The fake adapter's None input, and a list (not a tuple) of tensors: one row per grid
    point, never one row for two of them."""
    f = fake.Fake(1e-3)
    adapter = types.SimpleNamespace(name=f.name, generate=generate, reference=f.reference,
                                    check=f.check)
    rows = run(adapter, [1, 2, 3])
    assert [(r["seed"], r["same_input_as"]) for r in rows] == [(1, ""), (2, ""), (3, "")], rows


MSG = qr_v2.FACTOR_MSG  # the test qr_v2's r_noise model describes; it covers dense at cond 0


@pytest.mark.parametrize("check, apply, case, status, compared", [
    (lambda out: out < 1e-3, None, "dense", "threshold", "model"),
    (lambda out: out < 1e-3, None, "band", "threshold", ""),
    (lambda out: (out < 1e-3, "another test: x"), None, "dense", "threshold", "other_test"),
    (lambda out: True, None, "dense", "always-pass", "no_threshold"),
    (lambda out: out == 0, None, "dense", "always-fail", "no_threshold"),
    (lambda out: out < 1e-3 or 0.1 <= out < 10, None, "dense", "non-monotone", "no_threshold"),
    (lambda out: True, lambda inp, out, t, seed: out, "dense", "no-effect", "no_threshold"),
    (lambda out: False, None, "dense", "reference-rejected", "no_threshold"),
    (lambda out: False, None, "band", "reference-rejected", ""),
])
def test_compared_with_says_what_happened(check, apply, case, status, compared):
    def verdict(inp, out):
        v = check(out)
        return v if isinstance(v, tuple) else (v, f"{MSG}: x")
    adapter = types.SimpleNamespace(name="qr_v2", generate=lambda spec: None,
                                    reference=lambda inp: 0.0, check=verdict)
    defect = Defect("r_noise", "continuous", (MSG,), apply or fake.SHIFT.apply)
    [row] = map_rows(adapter, [defect], [case], [8], [1], [0], [1], log=lambda s: None)
    assert (row["status"], row["compared_with"]) == (status, compared), row
    assert (row["ratio"] is not None) == (compared == "model"), row


@pytest.mark.parametrize("adapter, name, msg, bound", [("qr_v2", "r_noise", MSG, False),
                                                        ("eigh", "order_swap", eigh.SORT_MSG, True)])
def test_the_ratio_is_its_stated_formula(adapter, name, msg, bound):
    """ratio = sqrt(accepted * rejected) / predicted; against a lower bound, rejected / predicted."""
    stub = types.SimpleNamespace(name=adapter, generate=lambda spec: None, reference=lambda inp: 0.0,
                                 check=lambda inp, out: (out < 3e-4, f"{msg}: x"))
    defect = Defect(name, "continuous", (msg,), fake.SHIFT.apply)
    [row] = map_rows(stub, [defect], ["dense"], [32], [1], [0], [1], log=lambda s: None)
    a, r, p = row["accepted"], row["rejected"], predict(adapter, name, 32)
    assert row["compared_with"] == "model" and a < r, row
    assert row["ratio"] == (r if bound else math.sqrt(a * r)) / p, row


def test_digest_is_none_for_anything_but_a_tensor_or_a_tuple_of_tensors():
    x = torch.ones(3)
    assert input_digest(x) and input_digest((x, x))
    assert [input_digest(v) for v in (None, [x], (x, 1), 1.0, "x")] == [None] * 5


def test_digest_sees_dtype_and_shape():
    x = torch.arange(6, dtype=torch.float32)
    assert input_digest(x.view(torch.int32)) != input_digest(x)  # same bytes, other dtype
    assert input_digest(x.view(2, 3)) != input_digest(x.view(3, 2)) != input_digest(x)


def test_a_non_contiguous_view_digests_as_its_contiguous_copy():
    x = torch.arange(12.0).view(3, 4)
    assert not x.mT.is_contiguous()
    assert input_digest(x.mT) == input_digest(x.mT.contiguous()) != input_digest(x)


def test_a_tuple_digests_by_part_and_in_order():
    a, b = torch.zeros(2, 2), torch.ones(2, 2)
    assert input_digest((a, b)) != input_digest((b, a))
    assert input_digest((a, b)) not in (input_digest(a), input_digest(b))


def test_one_interior_entry_changes_the_digest():
    x = torch.zeros(64, 64)
    y = x.clone()
    y[31, 32] = 2.0**-30
    assert input_digest(x) != input_digest(y)
