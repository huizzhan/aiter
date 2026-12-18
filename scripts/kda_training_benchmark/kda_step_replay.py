"""Single-GPU replay of one rank's KDA work in a training step (TP8 rank 0 by default).

Per micro-batch: forward of L KDA layers (each layer keeps its save_fwd=1
intermediates), then backward of the same L layers in reverse order; M micro-batches
per step (gradient accumulation, PP1). Every (micro-batch, layer) has its own random
inputs; A_log / dt_bias are per-layer parameters shared by the micro-batches, so their
gradients accumulate as in training.

CUDA events on the current stream wrap the KDA custom autograd function's forward
and backward bodies; per step the 48 forward and 48 backward event spans are summed,
then averaged over steps. Nothing synchronizes inside a step: the only host waits are
the ones the library itself does (cu_seqlens read-backs) and one synchronize after
each step to read the events. The FlyDSL backward's side stream (fwd_h) is joined on
the current stream before the backward returns (``stream.wait_event(join)`` in
``chunk_kda_bwd_flydsl_full``), so the backward end event covers it; ``--profile``
writes a local trace of an extra step.

Schedule (``--schedule``): JSON
  {"name": ..., "microbatches": [ITEM, ...]}
ITEM is a built-in pack name ("pack80"), a list of segment lengths, or
{"cu_padded": [0, ..., T]} (the training's padded cumulative offsets, as dumped).
Each micro-batch gets a fresh device cu_seqlens tensor per step (as a data loader
delivers one per micro-batch), shared by its L layers' forward and backward
(``--cu-reuse step`` instead reuses one tensor per micro-batch across steps, as a
microbenchmark with one fixed cu tensor does).
"""
import argparse
import hashlib
import inspect
import json
import statistics
import time
from pathlib import Path

import torch
import triton
from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
    chunk_delta_attn_fwd as kda_fwd,
)
from aiter.ops.flydsl.kda_chunk_bwd import chunk_kda_bwd_flydsl as kda_bwd

D = 128
SCALE = D ** -0.5
PACKS = {
    "pack80": (20864, 4992, 6912),
    "pack83": (6288, 7840, 8864, 9776),
    "pack94": (32512, 256),
    "pack100": (18800, 13840, 128),
}


def parse_item(item):
    if isinstance(item, str):
        return item, list(PACKS[item])
    if isinstance(item, dict) and "cu_padded" in item:
        cu = [int(x) for x in item["cu_padded"]]
        if cu[0] != 0 or any(b < a for a, b in zip(cu, cu[1:])):
            raise ValueError(f"cu_padded must start at 0 and be nondecreasing: {cu[:8]}...")
        return item.get("name", f"cu{len(cu) - 1}"), [b - a for a, b in zip(cu, cu[1:])]
    if isinstance(item, dict) and "lengths" in item:
        return item.get("name", f"len{len(item['lengths'])}"), [int(x) for x in item["lengths"]]
    return f"len{len(item)}", [int(x) for x in item]


class Meta:
    """Per-call state handed to the autograd function (events, call log)."""

    def __init__(self):
        self.fwd_ev = None
        self.bwd_ev = None
        self.order = None
        self.tag = None
        self.kw = None


class KDAFunction(torch.autograd.Function):
    """save_fwd=1 KDA layer: Triton forward keeps its intermediates, FlyDSL backward reuses them."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, a_log, dt_bias, meta):
        kw = meta.kw
        meta.fwd_ev[0].record()
        o, _, gc, aqk, akk, w, u, qg, kg = kda_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=SCALE,
            initial_state=None, output_final_state=False,
            disable_recompute=True, A_log=a_log, dt_bias=dt_bias, **kw)
        o = o.to(q.dtype)
        meta.fwd_ev[1].record()
        ctx.save_for_backward(q, k, v, g, beta, a_log, dt_bias, gc, w, u, qg, kg, aqk, akk)
        ctx.meta = meta
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, beta, a_log, dt_bias, gc, w, u, qg, kg, aqk, akk = ctx.saved_tensors
        meta = ctx.meta
        meta.bwd_ev[0].record()
        dq, dk, dv, dg, db, da, ddt = kda_bwd(
            do, q, k, v, g, beta, SCALE,
            fwd_intermediates=(None, None, beta, gc, w, u, qg, kg, aqk, akk),
            A_log=a_log, dt_bias=dt_bias, **meta.kw)
        da = da.reshape_as(a_log).to(a_log.dtype)
        ddt = ddt.reshape_as(dt_bias).to(dt_bias.dtype)
        meta.bwd_ev[1].record()
        meta.order.append(meta.tag)
        return dq, dk, dv, dg, db, da, ddt, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--schedule", required=True)
    p.add_argument("--tp", type=int, default=8, choices=(1, 4, 8))
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--steps", type=int, default=10, help="measured steps per round")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--cu-reuse", choices=("microbatch", "step"), default="microbatch",
                   help="microbatch: fresh cu tensor per micro-batch and step (default); "
                        "step: one cu tensor per micro-batch for the whole run")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True, help="result JSON")
    p.add_argument("--profile", help="export a chrome trace of one extra step to this path")
    p.add_argument("--mem-headroom-gib", type=float, default=16.0)
    args = p.parse_args()

    sched = json.loads(Path(args.schedule).read_text())
    mbs = [parse_item(x) for x in sched["microbatches"]]
    H, L, M = 96 // args.tp, args.layers, len(mbs)
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip, triton.__version__)
    for fn in (kda_fwd, kda_bwd):
        path = Path(inspect.getfile(fn))
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    print(f"SCHEDULE {sched.get('name')} tp={args.tp} H={H} layers={L} microbatches={M}: "
          + " ".join(n for n, _ in mbs), flush=True)

    Ts = [sum(x) for _, x in mbs]
    # Memory guard: inputs + do (5 x bf16 [T,H,D]) + beta for every (mb, layer), plus the
    # intermediates of the L live layers (~6 bf16-equivalents of [T,H,D] each, gc fp32) and
    # one backward's scratch (~8 fp32 [T,H,D]); refuse when the device lacks the headroom.
    unit = max(Ts) * H * D * 2
    need = M * L * 5.2 * unit + L * 7 * unit + 16 * unit
    free, total = torch.cuda.mem_get_info()
    print(f"MEM estimate {need / 2**30:.1f} GiB, free {free / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
    if need + args.mem_headroom_gib * 2**30 > free:
        raise SystemExit("not enough free device memory for this schedule")

    rng = torch.Generator(device=dev).manual_seed(args.seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=dev, dtype=torch.float32)

    params = []
    for _ in range(L):
        a = rand(H).requires_grad_()
        b = rand(H * D).requires_grad_()
        params.append((a, b))
    inputs = []
    for m in range(M):
        T = Ts[m]
        row = []
        for _ in range(L):
            q, k, v, g, do = [rand(1, T, H, D).bfloat16() for _ in range(5)]
            beta = rand(1, T, H).sigmoid()
            leaves = [t.requires_grad_() for t in (q, k, v, g, beta)]
            row.append((leaves, do))
        inputs.append(row)
    # Pinned + non_blocking: the per-micro-batch upload itself adds no host wait.
    cu_host = [torch.tensor((0, *x), dtype=torch.int64).cumsum(0).pin_memory() for _, x in mbs]
    cu_fixed = [c.to(dev) for c in cu_host]
    torch.cuda.synchronize()

    metas = [[Meta() for _ in range(L)] for _ in range(M)]

    def run_step(events):
        order = []
        for m in range(M):
            cu = cu_fixed[m] if args.cu_reuse == "step" else cu_host[m].to(dev, non_blocking=True)
            kw = dict(chunk_size=64, cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
                      use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=False,
                      safe_gate=True, lower_bound=-5.0)
            outs, grads = [], []
            for layer in range(L):
                meta = metas[m][layer]
                meta.fwd_ev, meta.bwd_ev = events[m][layer]
                meta.order, meta.tag, meta.kw = order, (m, layer), kw
                (q, k, v, g, beta), do = inputs[m][layer]
                a, b = params[layer]
                outs.append(KDAFunction.apply(q, k, v, g, beta, a, b, meta))
                grads.append(do)
            torch.autograd.backward(outs, grads)
            del outs
            for (leaves, _) in inputs[m]:
                for t in leaves:
                    t.grad = None
        for a, b in params:
            a.grad = None
            b.grad = None
        return order

    def new_events():
        ev = [[([torch.cuda.Event(enable_timing=True) for _ in range(2)],
                [torch.cuda.Event(enable_timing=True) for _ in range(2)])
               for _ in range(L)] for _ in range(M)]
        for row in ev:
            for f, b in row:
                for e in f + b:
                    e.record()
        return ev

    t0 = time.time()
    for _ in range(args.warmup_steps):
        order = run_step(new_events())
        torch.cuda.synchronize()
    print(f"WARMUP {args.warmup_steps} steps {time.time() - t0:.1f}s", flush=True)
    expect = [(m, layer) for m in range(M) for layer in reversed(range(L))]
    if args.warmup_steps and order != expect:
        raise SystemExit(f"backward order differs from reverse layer order: {order}")

    rounds = []
    calls = []
    for r in range(1, args.rounds + 1):
        steps = []
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for s in range(args.steps):
            ev = new_events()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            start.record()
            run_step(ev)
            end.record()
            w1 = time.perf_counter()
            torch.cuda.synchronize()
            fwd = [[ev[m][layer][0][0].elapsed_time(ev[m][layer][0][1]) for layer in range(L)] for m in range(M)]
            bwd = [[ev[m][layer][1][0].elapsed_time(ev[m][layer][1][1]) for layer in range(L)] for m in range(M)]
            steps.append(dict(fwd_ms=sum(map(sum, fwd)), bwd_ms=sum(map(sum, bwd)),
                              gpu_span_ms=start.elapsed_time(end), host_enqueue_ms=(w1 - w0) * 1e3))
            for m in range(M):
                for layer in range(L):
                    calls.append(dict(round=r, step=s, mb=m, pack=mbs[m][0], layer=layer,
                                      fwd_ms=fwd[m][layer], bwd_ms=bwd[m][layer]))
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        row = dict(round=r, steps=args.steps, peak_extra_GiB=peak)
        for key in ("fwd_ms", "bwd_ms", "gpu_span_ms", "host_enqueue_ms"):
            vals = [x[key] for x in steps]
            row[key + "_mean"] = statistics.mean(vals)
            row[key + "_p50"] = statistics.median(vals)
            row[key + "_min"], row[key + "_max"] = min(vals), max(vals)
        row["total_ms_mean"] = row["fwd_ms_mean"] + row["bwd_ms_mean"]
        rounds.append(row)
        print("ROUND", json.dumps(row), flush=True)

    def med(key):
        return statistics.median(x[key] for x in rounds)

    n = M * L
    summary = dict(fwd_ms_step=med("fwd_ms_mean"), bwd_ms_step=med("bwd_ms_mean"))
    summary["total_ms_step"] = summary["fwd_ms_step"] + summary["bwd_ms_step"]
    summary.update(fwd_ms_call=summary["fwd_ms_step"] / n, bwd_ms_call=summary["bwd_ms_step"] / n,
                   gpu_span_ms_step=med("gpu_span_ms_mean"), host_enqueue_ms_step=med("host_enqueue_ms_mean"),
                   peak_extra_GiB=max(x["peak_extra_GiB"] for x in rounds))
    # Per-call breakdown: by pack and by layer position (first layer of a micro-batch
    # carries the cu_seqlens read-back of a new tensor).
    def group(key):
        out = {}
        for c in calls:
            out.setdefault(c[key], {"fwd": [], "bwd": []})
            out[c[key]]["fwd"].append(c["fwd_ms"])
            out[c[key]]["bwd"].append(c["bwd_ms"])
        return {str(k): dict(n=len(v["fwd"]), fwd_ms_mean=statistics.mean(v["fwd"]),
                             fwd_ms_p50=statistics.median(v["fwd"]),
                             bwd_ms_mean=statistics.mean(v["bwd"]),
                             bwd_ms_p50=statistics.median(v["bwd"])) for k, v in out.items()}

    result = dict(schedule=sched.get("name"), microbatches=[n for n, _ in mbs],
                  lengths=[x for _, x in mbs], tp=args.tp, H=H, layers=L, cu_reuse=args.cu_reuse,
                  warmup_steps=args.warmup_steps, steps=args.steps, rounds=rounds,
                  summary=summary, by_pack=group("pack"), by_layer=group("layer"))
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("SUMMARY", json.dumps(summary))
    with open(Path(args.out).with_suffix(".calls.jsonl"), "w") as f:
        for c in calls:
            f.write(json.dumps(c) + "\n")

    if args.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run_step(new_events())
            torch.cuda.synchronize()
        prof.export_chrome_trace(args.profile)
        print("TRACE", args.profile)


if __name__ == "__main__":
    main()
