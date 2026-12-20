"""Run one unchanged benchmark entry point on the original or full FlyDSL path."""

import argparse
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "bench": HERE.parent / "bench_kda.py",
    "replay": HERE.parent / "kda_step_replay.py",
    "accuracy": HERE / "accuracy.py",
    "replay_accuracy": HERE / "replay_accuracy.py",
}


def adapt(fly_fwd, fly_bwd):
    # The replay has several live layers and backward runs in reverse order.
    # Match on saved tensor storage, not Python object identity or call order.
    pending = {}
    stats = {"saved": 0, "reused_state": 0}

    def key(gc, w, u):
        return gc.data_ptr(), w.data_ptr(), u.data_ptr()

    def forward(*args, disable_recompute=False, safe_gate=False, **kwargs):
        if safe_gate != (kwargs.get("lower_bound") is not None):
            raise ValueError("FlyDSL selects safe_gate via lower_bound")
        out = fly_fwd(
            *args, **kwargs, device_tables=True, return_intermediates=True,
            return_state=disable_recompute,
        )
        o, final, inter = out[:3]
        qn, kn, bn, gc, w, u, qg, kg, aqk, akk = inter
        if disable_recompute:
            ident = key(gc, w, u)
            if ident in pending:
                raise RuntimeError("Duplicate live KDA intermediates")
            pending[ident] = (qn, kn, bn, out[3])
            stats["saved"] += 1
        return o, final, gc, aqk, akk, w, u, qg, kg

    def backward(*args, fwd_intermediates=None, **kwargs):
        state = None
        if fwd_intermediates is not None:
            _, _, _, gc, w, u, qg, kg, aqk, akk = fwd_intermediates
            saved = pending.pop(key(gc, w, u), None)
            if saved is None:
                raise RuntimeError("Missing matching FlyDSL forward")
            qn, kn, bn, state = saved
            fwd_intermediates = (qn, kn, bn, gc, w, u, qg, kg, aqk, akk)
            stats["reused_state"] += int(state is not None)
        return fly_bwd(
            *args, **kwargs, device_tables=True,
            fwd_intermediates=fwd_intermediates, fwd_state=state,
        )

    return forward, backward, pending, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("base", "flydsl"))
    parser.add_argument("entry", choices=SCRIPTS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ["AITER_FDA_ENABLE"] = "0"
    sys.path.insert(0, str(HERE.parent))
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose exactly one ROCm GPU")
    import aiter

    root = os.environ.get("AITER_META_DIR")
    if root and Path(aiter.__file__).resolve().parent != Path(root).resolve() / "aiter":
        raise RuntimeError("Imported AITER does not match the requested source tree")
    print("AITER", aiter.__file__, "mode", args.mode)
    if args.mode == "flydsl":
        import aiter.ops.flydsl.kda_chunk_bwd as bwd
        import aiter.ops.triton._triton_kernels.kimi_delta_attn.chunk_fwd as fwd
        from aiter.ops.flydsl.kda_chunk_fwd import chunk_kda_fwd_flydsl

        # Install before the benchmark (or ref_outputs) binds its imports.
        forward, backward, pending, stats = adapt(chunk_kda_fwd_flydsl, bwd.chunk_kda_bwd_flydsl)
        fwd.chunk_delta_attn_fwd = forward
        bwd.chunk_kda_bwd_flydsl = backward
    script = str(SCRIPTS[args.entry])
    sys.argv = [script, *args.args]
    runpy.run_path(script, run_name="__main__")
    if args.mode == "flydsl":
        if pending or not stats["saved"]:
            raise RuntimeError("Expected paired FlyDSL forwards and backwards")
        print("FLYDSL", stats)


if __name__ == "__main__":
    main()
