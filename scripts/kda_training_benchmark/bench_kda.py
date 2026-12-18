import argparse
import hashlib
import inspect
import json
import math
import statistics
from pathlib import Path

import torch
import triton
from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
    chunk_delta_attn_fwd as fwd,
)
from aiter.ops.flydsl.kda_chunk_bwd import chunk_kda_bwd_flydsl as bwd

parser = argparse.ArgumentParser()
parser.add_argument("--tp", type=int, choices=(1, 4, 8), nargs="+", default=[1, 4, 8])
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()
T, D = 32768, 128
SCALE = D ** -0.5
CASES = {
    "pack80": (20864, 4992, 6912),
    "pack83": (6288, 7840, 8864, 9776),
    "pack94": (32512, 256),
    "pack100": (18800, 13840, 128),
}
NAMES = ("o", "dq", "dk", "dv", "dg_raw", "dbeta", "dA_log", "ddt_bias")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip, triton.__version__)
for fn, required in ((fwd, "disable_recompute"), (bwd, "fwd_intermediates")):
    if required not in inspect.signature(fn).parameters:
        raise RuntimeError(f"Incompatible AITER: {fn.__name__} requires {required}")
    path = Path(inspect.getfile(fn))
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def bench(tp, name, lengths):
    assert sum(lengths) == T
    H = 96 // tp
    tag = f"tp{tp}_{name}"
    print("CASE", tag, H, lengths)
    rng = torch.Generator(device="cuda").manual_seed(77)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cuda", dtype=torch.float32)

    q, k, v, g, do = [rand(1, T, H, D).bfloat16() for _ in range(5)]
    beta = rand(1, T, H).sigmoid()
    a_log, dt = rand(H), rand(H * D)
    cu = torch.tensor((0, *lengths), device="cuda", dtype=torch.int64).cumsum(0)
    kw = dict(chunk_size=64, cu_seqlens=cu, A_log=a_log, dt_bias=dt,
              use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
              use_beta_sigmoid_in_kernel=False, safe_gate=True, lower_bound=-5.0)

    def pair(save, events=None):
        if events:
            events[0].record()
        o, _, gc, aqk, akk, w, u, qg, kg = fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=SCALE,
            initial_state=None, output_final_state=False,
            disable_recompute=save, **kw)
        o = o.to(q.dtype)
        if not save:
            del gc, aqk, akk, w, u, qg, kg
            saved = None
        else:
            saved = (None, None, beta, gc, w, u, qg, kg, aqk, akk)
            assert all(t is not None for t in saved[3:])
        if events:
            events[1].record()
        dq, dk, dv, dg, db, da, ddt = bwd(
            do, q, k, v, g, beta, SCALE, fwd_intermediates=saved, **kw)
        da = da.reshape_as(a_log).to(a_log.dtype)
        ddt = ddt.reshape_as(dt).to(dt.dtype)
        if events:
            events[2].record()
        return o, dq, dk, dv, dg, db, da, ddt

    ref, got = pair(False), pair(True)
    for label, x, y in zip(NAMES, ref, got):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.isfinite(x).all() and torch.isfinite(y).all(), label
        delta = y.float() - x.float()
        rel = delta.norm() / x.float().norm().clamp_min(1e-12)
        print(tag, label, "equal", torch.equal(x, y),
              "max_abs", delta.abs().max().item(), "rel_L2", rel.item())
    del ref, got, x, y, delta, rel

    for _ in range(10):
        pair(True)
    for run in range(1, 4):
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                  for _ in range(100)]
        for group in events:
            for e in group:
                e.record()  # create HIP events before timing
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for group in events:
            pair(True, group)
        torch.cuda.synchronize()
        extra = (torch.cuda.max_memory_allocated() - before) / 2**20
        row = dict(tp=tp, H=H, pack=name, run=run, peak_extra_MiB=extra)
        for label, i, j in (("fwd", 0, 1), ("bwd", 1, 2), ("pair", 0, 2)):
            ms = sorted(e[i].elapsed_time(e[j]) for e in events)
            row[label + "_p50_ms"] = statistics.median(ms)
            row[label + "_p95_ms"] = ms[math.ceil(0.95 * len(ms)) - 1]
        print("RESULT", json.dumps(row))
    if args.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                pair(True)
            torch.cuda.synchronize()
        prof.export_chrome_trace(tag + ".json")


for tp in args.tp:
    for case, lengths in CASES.items():
        bench(tp, case, lengths)
