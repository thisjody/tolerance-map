import math

import pytest


@pytest.fixture
def near_prediction():
    """Whether a measured bracket agrees with a predicted threshold p: on a continuous dial its
    geometric middle is within 2x of p; a discrete dial steps by 2x, so there p must lie within
    one step of the bracket [accepted, rejected]. Returns the measured / predicted ratio."""
    def check(defect, r, p) -> float:
        assert r.status == "threshold", r
        mid = math.sqrt(r.accepted * r.rejected)
        if defect.kind == "discrete":
            assert r.accepted / 2 <= p <= 2 * r.rejected, (r, p)
        else:
            assert 0.5 <= mid / p <= 2, (r, p)
        return mid / p
    return check
