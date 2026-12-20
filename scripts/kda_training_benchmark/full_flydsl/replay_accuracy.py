"""Dump or check one step of a TP8 replay schedule, call by call. Run via launch.py.

Uses the replay's inputs (seed 1234, same generation order) and its autograd function.
Per (micro-batch, layer): output and the gradients of q, k, v, g and beta. After each
micro-batch's backward: every layer's accumulated A_log and dt_bias gradient (shared by
the micro-batches, never summed across layers). ``check`` compares element-wise with
``abs(delta) > 0.02 + 0.02 * abs(base)`` and non-finite values on either side.
Inputs are random and the schedules are proxies or synthetic bounds, not captured
training data.
"""

import argparse
import json
from pathlib import Path

import torch

import kda_step_replay as rp

CALL = ("o", "dq", "dk", "dv", "dg", "dbeta")
PARAM = ("dA_log", "ddt_bias")


def compare(tag, name, x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError(f"{tag}/{name}: incompatible shape or dtype")
    delta = x.float() - y.float()
    bad = delta.abs() > 0.02 + 0.02 * y.float().abs()
    nonfinite, ref_nonfinite = int((~torch.isfinite(x)).sum()), int((~torch.isfinite(y)).sum())
    row = dict(item=tag, tensor=name, numel=x.numel(), equal=torch.equal(x, y),
               n_out_tol=int(bad.sum()), nonfinite=nonfinite, ref_nonfinite=ref_nonfinite,
               max_abs=None, rel_l2=None)
    if not (nonfinite or ref_nonfinite):
        row["max_abs"] = float(delta.abs().max())
        row["rel_l2"] = float(delta.norm() / y.float().norm().clamp_min(1e-12))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("dump", "check"))
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True, help="dump directory")
    p.add_argument("--out", type=Path)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    if args.action == "check" and args.out is None:
        p.error("check requires --out")
    if args.action == "dump":
        args.ref.mkdir(parents=True, exist_ok=False)

    sched = json.loads(args.schedule.read_text())
    mbs = [rp.parse_item(x) for x in sched["microbatches"]]
    H, L, M = 96 // 8, args.layers, len(mbs)
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(args.seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=dev, dtype=torch.float32)

    params = []
    for _ in range(L):
        params.append((rand(H).requires_grad_(), rand(H * rp.D).requires_grad_()))
    inputs = []
    for _, lens in mbs:
        T = sum(lens)
        row = []
        for _ in range(L):
            q, k, v, g, do = [rand(1, T, H, rp.D).bfloat16() for _ in range(5)]
            beta = rand(1, T, H).sigmoid()
            row.append(([t.requires_grad_() for t in (q, k, v, g, beta)], do))
        inputs.append(row)

    rows = []

    def emit(tag, tensors):
        path = args.ref / f"{tag}.pt"
        if args.action == "dump":
            with path.open("xb") as f:
                torch.save({k: x.detach().cpu() for k, x in tensors.items()}, f)
            return
        base = torch.load(path, map_location="cpu", weights_only=True)
        if base.keys() != tensors.keys():
            raise ValueError(f"{tag}: tensor set differs from the dump")
        for name, x in tensors.items():
            row = compare(tag, name, x.detach(), base[name].to(dev))
            row["schedule"] = sched.get("name")
            rows.append(row)
            print("CHECK", json.dumps(row, allow_nan=False), flush=True)

    order = []
    for m, (_, lens) in enumerate(mbs):
        cu = torch.tensor((0, *lens), dtype=torch.int64).cumsum(0).to(dev)
        kw = dict(chunk_size=64, cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
                  use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=False,
                  safe_gate=True, lower_bound=-5.0)
        outs, grads = [], []
        for layer in range(L):
            meta = rp.Meta()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            meta.fwd_ev, meta.bwd_ev = ev[:2], ev[2:]
            meta.order, meta.tag, meta.kw = order, (m, layer), kw
            (q, k, v, g, beta), do = inputs[m][layer]
            a, b = params[layer]
            outs.append(rp.KDAFunction.apply(q, k, v, g, beta, a, b, meta))
            grads.append(do)
        torch.autograd.backward(outs, grads)
        for layer in range(L):
            leaves, _ = inputs[m][layer]
            emit(f"mb{m}_layer{layer}", dict(zip(CALL, [outs[layer]] + [t.grad for t in leaves])))
            for t in leaves:
                t.grad = None
        del outs
        for layer, (a, b) in enumerate(params):
            emit(f"mb{m}_layer{layer}_accum", dict(zip(PARAM, (a.grad, b.grad))))
    expect = [(m, layer) for m in range(M) for layer in reversed(range(L))]
    if order != expect:
        raise SystemExit(f"backward order differs from reverse layer order: {order}")
    if args.action == "dump":
        return
    args.out.write_text(json.dumps(rows, indent=1, allow_nan=False))
    n = M * L
    calls = sum(1 for r in rows if not r["item"].endswith("_accum"))
    print(f"SUMMARY {sched.get('name')} calls={n} tensors={calls} accum_tensors={len(rows) - calls} "
          f"out_tol={sum(r['n_out_tol'] for r in rows)} "
          f"nonfinite={sum(r['nonfinite'] + r['ref_nonfinite'] for r in rows)} "
          f"worst_rel_l2={max((r['rel_l2'] or 0) for r in rows):.6g}", flush=True)
    if any(r["n_out_tol"] or r["nonfinite"] or r["ref_nonfinite"] for r in rows):
        raise SystemExit(f"{sched.get('name')}: numerical check failed; see {args.out}")


if __name__ == "__main__":
    main()
