import argparse
import importlib
from pathlib import Path

import torch

from tolerance_map.adapters.base import load_pinned, provenance, source_hash
from tolerance_map.defects import DEFECTS
from tolerance_map.replay import CONTROLS, environment, replay
from tolerance_map.report import map_rows, write_map


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="tolerance_map")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("map", help="measure acceptance thresholds")
    m.add_argument("--adapter", choices=list(DEFECTS), required=True)
    m.add_argument("--cases", nargs="+", required=True)
    m.add_argument("--sizes", nargs="+", type=int, required=True)
    m.add_argument("--batch", nargs="+", type=int, default=[4],
                   help="one batch for all sizes, or one per size")
    m.add_argument("--conds", nargs="+", type=int, default=[0])
    m.add_argument("--seeds", nargs="+", type=int, required=True)
    m.add_argument("--defects", nargs="+", help="default: all of the adapter's defects")
    r = sub.add_parser("replay", help="re-run the audit's recorded evaluations of a control")
    r.add_argument("--sweep", type=Path, required=True)
    r.add_argument("--target", choices=list(CONTROLS), required=True)
    r.add_argument("--sizes", nargs="+", type=int, help="only rows with these n")
    for s in (m, r):
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--force", action="store_true",
                       help="write even if the directory written (map: <out>/<adapter>; "
                       "replay: --out) is non-empty")
    sub.add_parser("source-hash", help="print the source hash the result headers carry")
    a = p.parse_args(argv)

    if a.cmd == "source-hash":
        print(source_hash())
        return
    if a.cmd == "map":
        for opt in ("cases", "sizes", "conds", "seeds", "defects"):
            values = getattr(a, opt) or []
            keys = [v.lower() for v in values] if opt == "cases" else values  # as generators read it
            if len(set(keys)) < len(keys):
                p.error(f"--{opt} repeats a value: {values}")
    out = a.out / a.adapter if a.cmd == "map" else a.out  # the directory written
    if out.is_dir() and any(out.iterdir()) and not a.force:
        p.error(f"{out} is a non-empty directory; pass --force to write into it")
    if a.cmd == "replay":
        replay(a.sweep, a.target, a.out, a.sizes)
        return
    batches = a.batch * len(a.sizes) if len(a.batch) == 1 else a.batch
    if len(batches) != len(a.sizes):
        p.error("--batch takes one value or one per size")
    defects = DEFECTS[a.adapter]
    if not set(a.defects or ()) <= set(defects):
        p.error(f"--defects for {a.adapter}: choose from {list(defects)}")
    adapter = importlib.import_module(f"tolerance_map.adapters.{a.adapter}")
    # The adapter's cases, and the LAPACK-style ones eigh's generator also takes (read from the
    # checker, so loaded only when a case is not the adapter's own).
    if not {c.lower() for c in a.cases} <= set(adapter.CASES):
        known = {*adapter.CASES, *getattr(load_pinned(adapter.REL_PATH), "_LAPACK_CASE_TYPES", ())}
        for case in a.cases:
            if case.lower() not in known:
                p.error(f"--cases for {a.adapter}: unknown case {case}; choose from {sorted(known)}")
    digest = source_hash()  # once, for the header and every row; before the work
    sampled = provenance(adapter.REL_PATH, digest=digest)
    rows = map_rows(adapter, [defects[d] for d in a.defects or defects], a.cases, a.sizes,
                    batches, a.conds, a.seeds)
    header = "\n".join([f"# {a.adapter} acceptance map", "",
                        f"- torch {torch.__version__}, threads {torch.get_num_threads()}",
                        *[f"- {e}" for e in environment()[1:] + sampled],
                        f"- sizes {a.sizes}, batch {batches}, "
                        f"cases {len(a.cases)} ({', '.join(a.cases)}), "
                        f"cond {a.conds}, seeds {a.seeds}"])
    write_map([dict(r, source_hash=digest) for r in rows], out, header)


if __name__ == "__main__":
    main()
