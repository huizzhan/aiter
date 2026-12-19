"""Dump or compare one full benchmark case, including TP1. Run via launch.py."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dump", "check"))
    parser.add_argument("--tp", type=int, required=True, choices=(1, 4, 8))
    parser.add_argument("--pack", required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "check" and args.out is None:
        parser.error("check requires --out")

    import torch
    import ref_outputs as ref

    case = f"tp{args.tp}_{args.pack}"
    got = ref.run_case(args.tp, ref.CASES[args.pack])
    if args.action == "dump":
        with args.ref.open("xb") as f:
            torch.save({k: x.cpu() for k, x in got.items()}, f)
        return

    baseline = torch.load(args.ref, map_location="cpu", weights_only=True)
    if set(got) != set(ref.NAMES) or got.keys() != baseline.keys():
        raise ValueError("Expected the output and all seven gradients")
    rows = []
    for name, x in got.items():
        y = baseline[name].to(x.device)
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"{case}/{name}: incompatible shape or dtype")
        delta = x.float() - y.float()
        bad = delta.abs() > 0.02 + 0.02 * y.float().abs()
        finite = int((~torch.isfinite(x)).sum())
        ref_bad = int((~torch.isfinite(y)).sum())
        row = dict(
            case=case, tensor=name, numel=x.numel(), equal=torch.equal(x, y),
            n_out_tol=int(bad.sum()), nonfinite=finite, ref_nonfinite=ref_bad,
            max_abs=None, rel_l2=None,
        )
        if not (finite or ref_bad):
            row["max_abs"] = float(delta.abs().max())
            row["rel_l2"] = float(delta.norm() / y.float().norm().clamp_min(1e-12))
        rows.append(row)
        print("CHECK", json.dumps(row, allow_nan=False))
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False))
    if any(r["n_out_tol"] or r["nonfinite"] or r["ref_nonfinite"] for r in rows):
        raise SystemExit(f"{case}: numerical check failed; see {args.out}")


if __name__ == "__main__":
    main()
