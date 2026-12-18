"""Keep / compare the save_fwd=1 output and seven gradients of the benchmark cases.

Inputs are generated exactly as in bench_kda.py (same generator, seed and order),
so the same tree gives the same tensors bit for bit.

  python3 -u ref_outputs.py dump  --ref DIR [--tp 8 4 1]
  python3 -u ref_outputs.py check --ref DIR [--tp 8 4 1] [--out result.json]

dump stores per case: a fingerprint per tensor (sha256 of the raw bytes, fp64 sum,
non-finite count), a strided sample (every 97th element) and, for TP4 / TP8, the
full tensors (TP1 full tensors are ~6 GiB per case and are not kept).
check recomputes the case and reports, per tensor: bit equality (sha256 or full
tensor), max abs diff and relative L2 (full tensors, else on the sample), and
non-finite counts.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
import triton
from aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd import (
    chunk_delta_attn_fwd as fwd,
)
from aiter.ops.flydsl.kda_chunk_bwd import chunk_kda_bwd_flydsl as bwd

T, D = 32768, 128
SCALE = D ** -0.5
CASES = {
    "pack80": (20864, 4992, 6912),
    "pack83": (6288, 7840, 8864, 9776),
    "pack94": (32512, 256),
    "pack100": (18800, 13840, 128),
}
NAMES = ("o", "dq", "dk", "dv", "dg_raw", "dbeta", "dA_log", "ddt_bias")
STRIDE = 97
FULL_TP = (4, 8)


def run_case(tp, lengths):
    H = 96 // tp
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
    with torch.no_grad():
        o, _, gc, aqk, akk, w, u, qg, kg = fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=SCALE,
            initial_state=None, output_final_state=False,
            disable_recompute=True, **kw)
        o = o.to(q.dtype)
        saved = (None, None, beta, gc, w, u, qg, kg, aqk, akk)
        dq, dk, dv, dg, db, da, ddt = bwd(
            do, q, k, v, g, beta, SCALE, fwd_intermediates=saved, **kw)
        da = da.reshape_as(a_log).to(a_log.dtype)
        ddt = ddt.reshape_as(dt).to(dt.dtype)
    torch.cuda.synchronize()
    return dict(zip(NAMES, (o, dq, dk, dv, dg, db, da, ddt)))


def fingerprint(x):
    flat = x.detach().contiguous().view(-1)
    raw = flat.view(torch.uint8) if flat.dtype != torch.uint8 else flat
    return dict(
        shape=list(x.shape), dtype=str(x.dtype).replace("torch.", ""),
        sha256=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest(),
        sum=float(flat.double().sum()), nonfinite=int((~torch.isfinite(flat)).sum()),
    )


def sample(x):
    return x.detach().contiguous().view(-1)[::STRIDE].cpu().clone()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("dump", "check"))
    p.add_argument("--ref", required=True)
    p.add_argument("--tp", type=int, nargs="+", default=[8, 4, 1])
    p.add_argument("--out")
    args = p.parse_args()
    ref = Path(args.ref)
    ref.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(0), torch.__version__, torch.version.hip, triton.__version__)
    for fn in (fwd, bwd):
        path = Path(inspect.getfile(fn))
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    report = []
    for tp in args.tp:
        for name, lengths in CASES.items():
            tag = f"tp{tp}_{name}"
            got = run_case(tp, lengths)
            if args.mode == "dump":
                meta = {k: fingerprint(v) for k, v in got.items()}
                torch.save({k: sample(v) for k, v in got.items()}, ref / f"{tag}.sample.pt")
                if tp in FULL_TP:
                    torch.save({k: v.cpu() for k, v in got.items()}, ref / f"{tag}.full.pt")
                (ref / f"{tag}.json").write_text(json.dumps(meta, indent=1))
                print("DUMP", tag, " ".join(f"{k}:{m['sha256'][:12]}" for k, m in meta.items()), flush=True)
            else:
                meta = json.loads((ref / f"{tag}.json").read_text())
                full_path = ref / f"{tag}.full.pt"
                full = torch.load(full_path) if full_path.exists() else None
                samp = torch.load(ref / f"{tag}.sample.pt")
                for k, x in got.items():
                    fp = fingerprint(x)
                    if full is not None:
                        r = full[k].to(x.device)
                        basis = "full"
                    else:
                        r, x = samp[k].to(x.device), sample(x).to(x.device)
                        basis = f"sample/{STRIDE}"
                    d = x.float() - r.float()
                    row = dict(case=tag, tensor=k, bit_equal=fp["sha256"] == meta[k]["sha256"],
                               max_abs=float(d.abs().max()),
                               rel_l2=float(d.norm() / r.float().norm().clamp_min(1e-12)),
                               nonfinite=fp["nonfinite"], ref_nonfinite=meta[k]["nonfinite"],
                               basis=basis)
                    report.append(row)
                    print("CHECK", json.dumps(row), flush=True)
                del full, samp
            del got
            torch.cuda.empty_cache()
    if args.mode == "check":
        n_eq = sum(r["bit_equal"] for r in report)
        n_bad = sum(r["nonfinite"] > 0 for r in report)
        print(f"SUMMARY bit_equal {n_eq}/{len(report)} nonfinite_tensors {n_bad} "
              f"max_abs {max(r['max_abs'] for r in report):.3e} "
              f"max_rel_l2 {max(r['rel_l2'] for r in report):.3e}")
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
