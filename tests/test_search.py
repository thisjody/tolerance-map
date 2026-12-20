"""Rows a and c: the search against fake checkers with a planted threshold."""
import math

import pytest
import torch
from hypothesis import given, settings, strategies as st

from tolerance_map.adapters import fake
from tolerance_map.defects import PRECISION_DIAL, Defect
from tolerance_map.search import CEILING, FLOOR, RESOLUTION, identical, measure

STEP = 2.0**RESOLUTION  # one bisection step, as a ratio


@pytest.mark.parametrize("threshold", [1e-7, 3.3e-5, 1e-2, 0.5, 1e3, 6e4])
def test_planted_threshold_within_one_step(threshold):
    r = measure(fake.Fake(threshold), fake.SHIFT, {})
    assert r.status == "threshold"
    assert r.accepted < threshold <= r.rejected
    assert r.rejected / r.accepted <= STEP * (1 + 1e-12)
    assert r.reason.startswith("error")


def test_discrete_scan_brackets_planted_threshold():
    shift = Defect("shift", "discrete", ("error",), fake.SHIFT.apply)
    r = measure(fake.Fake(3e-3), shift, {}, PRECISION_DIAL)
    assert (r.status, r.accepted, r.rejected) == ("threshold", 2.0**-9, 2.0**-8)


@pytest.mark.parametrize("kind", ["continuous", "discrete"])
@pytest.mark.parametrize("make, status", [(fake.always_pass, "always-pass"),
                                          (fake.always_fail, "always-fail"),
                                          (fake.non_monotone, "non-monotone")])
def test_degenerate_checkers_reported_by_name(make, status, kind):
    shift = Defect("shift", kind, ("error",), fake.SHIFT.apply)
    r = measure(make(), shift, {}, PRECISION_DIAL)
    assert r.status == status
    assert r.accepted is None and r.rejected is None


@pytest.mark.parametrize("kind", ["continuous", "discrete"])
@pytest.mark.parametrize("make", [fake.always_pass, lambda: fake.Fake(1.0)])
def test_defect_that_changes_nothing_is_no_effect(make, kind):
    noop = Defect("noop", kind, ("error",), lambda inp, out, t, seed: out)
    assert measure(make(), noop, {}, PRECISION_DIAL).status == "no-effect"


def test_no_effect_is_judged_at_the_top_of_the_dial():
    """A discrete defect that changes nothing at small t but does at large t is "always-pass"."""
    late = Defect("late", "discrete", ("error",),
                  lambda inp, out, t, seed: out + (t if t > 1e-3 else 0.0))
    assert measure(fake.always_pass(), late, {}, PRECISION_DIAL).status == "always-pass"


def test_identical_compares_bits_not_values():
    zeros, nan = torch.zeros(3), torch.full((2,), math.nan)
    assert not identical(zeros, -zeros)
    assert identical(nan, nan.clone())


def test_discrete_defect_without_a_dial_is_refused():
    shift = Defect("shift", "discrete", ("error",), fake.SHIFT.apply)
    with pytest.raises(ValueError, match="dial"):
        measure(fake.Fake(1.0), shift, {})


def test_rejected_reference_is_not_searched():
    r = measure(fake.Fake(threshold=0.0), fake.SHIFT, {})  # rejects even the exact answer
    assert r.status == "reference-rejected" and r.evals == 1


# 12 orders of magnitude inside (FLOOR, CEILING]
LOG10_LO, LOG10_HI = -7.2, 4.8
assert FLOOR < 10**LOG10_LO and 10**LOG10_HI <= CEILING and LOG10_HI - LOG10_LO == 12


@settings(max_examples=300, deadline=None)
@given(st.floats(LOG10_LO, LOG10_HI))
def test_property_accepted_below_threshold_at_or_below_rejected(log10_threshold):
    threshold = 10**log10_threshold
    r = measure(fake.Fake(threshold), fake.SHIFT, {})
    assert r.status == "threshold"
    assert r.accepted < threshold <= r.rejected
    assert math.log2(r.rejected / r.accepted) <= RESOLUTION + 1e-9
