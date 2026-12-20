"""Which map rows are the same input.

The organizers' generators clamp or ignore the conditioning setting `cond` for most matrix families
(for example Cholesky's dense family uses max(cond, 2), and its tridiagonal family ignores cond). Two
rows that differ only in a cond the generator maps to the same value are the same matrices, drawn from
the same seed, and give bit-identical results. The maps in results/ were run over a plain grid of cond
values, so they contain such repeats. Every published summary counts each distinct input once.

`effective_cond` is read from the pinned reference.py files (qr_v2, cholesky_py, eigh_py: `_apply_case`
and `generate_input`). The `mixed` families pass cond through to their member families and are kept
distinct. `distinct` also returns the groups whose repeated rows do NOT agree, which must be empty.
"""

_QR = {"diagonal": lambda c: max(c, 2), "clustered": lambda c: 0, "rowscale": lambda c: max(c, 4)}
_CHOLESKY = {"dense": lambda c: max(c, 2), "diagonal": lambda c: max(c, 1), "spectrum": lambda c: max(c, 1),
             "lowrank": lambda c: max(c, 3), "rowscale": lambda c: max(c, 2), "tridiagonal": lambda c: 0}
_EIGH = {"spectrum": lambda c: max(c, 1), "psd": lambda c: max(c, 1), "rankdef": lambda c: max(c, 1),
         "nearrank": lambda c: max(c, 1), "diagonal": lambda c: max(c, 1), "repeated": lambda c: 0,
         "clustered": lambda c: 0, "band": lambda c: 0, "rowscale": lambda c: max(c, 4)}
_RULES = {"qr_v2": _QR, "cholesky": _CHOLESKY, "eigh": _EIGH}


def effective_cond(adapter: str, case: str, cond: int) -> int:
    return _RULES[adapter].get(case, lambda c: c)(cond)


def distinct(rows: list[dict]) -> tuple[list[dict], list[tuple]]:
    """One row per (defect, distinct input), keeping the smallest cond; and the disagreeing groups."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r["adapter"], r["defect"], r["case"], r["n"], r["seed"], r["batch"],
               effective_cond(r["adapter"], r["case"], int(r["cond"])))
        groups.setdefault(key, []).append(r)
    bad = [k for k, v in groups.items()
           if len({(r["status"], r["accepted"], r["rejected"], r["rejected_by"]) for r in v}) > 1]
    return [min(v, key=lambda r: int(r["cond"])) for v in groups.values()], bad
