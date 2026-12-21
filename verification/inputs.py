"""Which map rows are the same input.

The maps in results/ were run over a plain grid of matrix family x conditioning setting x seed. The
organizers' generators map several grid points to the same matrices, and such rows give identical
results. Every published summary counts each distinct input once. Four kinds of repeat:

1. The conditioning setting `cond` is clamped or ignored for most families (Cholesky's dense family
   uses max(cond, 2); its tridiagonal family ignores cond). `effective_cond`, read from `_apply_case`
   and `generate_input` in the pinned reference.py files.
2. Two families that are the same computation: eigh's `rowscale` is its `dense` family scaled with
   max(cond, 4), from the same base draw.
3. Families that draw nothing from the random generator, so the seed does not change the matrices:
   the `diagonal` family of Cholesky and of eigh. (The map measures such an input once, under one
   seed's label, so the noise perturbations draw that seed's noise signs only.)
4. A `mixed` batch of one matrix is a single family's matrix. `MIXED_OF_ONE` lists the runs where it
   was the dense one. This kind is identified from identical results across every perturbation, not
   by re-running the generator.

`distinct` returns one row per (perturbation, distinct input) and the groups whose rows do NOT agree,
which must be empty. At batch 2 or more a `mixed` batch shares single matrices with other families'
batches; those batches are different inputs and are kept apart.
"""

_QR = {"diagonal": lambda c: max(c, 2), "clustered": lambda c: 0, "rowscale": lambda c: max(c, 4)}
_CHOLESKY = {"dense": lambda c: max(c, 2), "diagonal": lambda c: max(c, 1), "spectrum": lambda c: max(c, 1),
             "lowrank": lambda c: max(c, 3), "rowscale": lambda c: max(c, 2), "tridiagonal": lambda c: 0}
_EIGH = {"spectrum": lambda c: max(c, 1), "psd": lambda c: max(c, 1), "rankdef": lambda c: max(c, 1),
         "nearrank": lambda c: max(c, 1), "diagonal": lambda c: max(c, 1), "repeated": lambda c: 0,
         "clustered": lambda c: 0, "band": lambda c: 0, "rowscale": lambda c: max(c, 4)}
_RULES = {"qr_v2": _QR, "cholesky": _CHOLESKY, "eigh": _EIGH}


# (adapter, n, seed) of the batch-1 `mixed` runs whose one matrix is the dense family's.
MIXED_OF_ONE = {("qr_v2", "2048", "101"), ("qr_v2", "2048", "202"), ("eigh", "1024", "101")}
SEEDLESS = {("cholesky", "diagonal"), ("eigh", "diagonal")}


def effective_cond(adapter: str, case: str, cond: int) -> int:
    return _RULES[adapter].get(case, lambda c: c)(cond)


def input_key(r: dict) -> tuple:
    """The same tuple for two rows exactly when they are the same matrices."""
    adapter, case, seed = r["adapter"], r["case"], r["seed"]
    cond = effective_cond(adapter, case, int(r["cond"]))
    if (adapter, case) == ("eigh", "rowscale"):
        case = "dense"
    if case == "mixed" and r["batch"] == "1" and (adapter, r["n"], seed) in MIXED_OF_ONE:
        case = "dense"
    if (adapter, case) in SEEDLESS:
        seed = ""
    return adapter, case, r["n"], seed, r["batch"], cond


def distinct(rows: list[dict]) -> tuple[list[dict], list[tuple]]:
    """One row per (defect, distinct input), and the groups whose rows disagree. Of a group, the row
    kept is the first by its key: a row with a ratio before one without, then the smallest cond,
    then the smallest seed as text."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["defect"], *input_key(r)), []).append(r)
    same = ("status", "accepted", "rejected", "rejected_by", "evals")  # not the message: it names a matrix
    bad = [k for k, v in groups.items() if len({tuple(r[c] for c in same) for r in v}) > 1]
    return [min(v, key=lambda r: (not r["ratio"], int(r["cond"]), r["seed"])) for v in groups.values()], bad
