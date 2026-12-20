import argparse
import importlib
from pathlib import Path

import torch

from tolerance_map.adapters.base import provenance, source_hash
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
                       help="write into --out even if it is a non-empty directory")
    sub.add_parser("source-hash", help="print the source hash the result headers carry")
    a = p.parse_args(argv)

    if a.cmd == "source-hash":
        print(source_hash())
        return
    if a.out.is_dir() and any(a.out.iterdir()) and not a.force:
        p.error(f"--out {a.out} is a non-empty directory; pass --force to write into it")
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
    sampled, digest = provenance(adapter.REL_PATH), source_hash()  # before the work
    rows, repeats = map_rows(adapter, [defects[d] for d in a.defects or defects], a.cases,
                             a.sizes, batches, a.conds, a.seeds)
    grid = len(a.sizes) * len(a.cases) * len(a.conds) * len(a.seeds)
    header = "\n".join([f"# {a.adapter} acceptance map", "",
                        f"- torch {torch.__version__}, threads {torch.get_num_threads()}",
                        *[f"- {e}" for e in environment()[1:] + sampled],
                        f"- sizes {a.sizes}, batch {batches}, cases {len(a.cases)}, "
                        f"cond {a.conds}, seeds {a.seeds}",
                        f"- {repeats} of {grid} grid points dropped as repeats: the generated "
                        "input was bit-identical to an earlier grid point's (sha256 of the "
                        "tensors); each row is a distinct input"])
    write_map([dict(r, source_hash=digest) for r in rows], a.out / a.adapter, header)


if __name__ == "__main__":
    main()
