"""Alternate base, optional previous FlyDSL, and current FlyDSL on one GPU."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))
from summarize_suite import PACKS

MODES = ("base", "flydsl")
PROXY = "tp8_proxy_4packs_x2"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BENCH.parents[1])
    p.add_argument("--previous", type=Path, help="Also run the pre-segmentation FlyDSL tree")
    p.add_argument("--flydsl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="List jobs without running benchmarks")
    p.add_argument("--resume", action="store_true",
                   help="Reuse --out: skip jobs with a .done marker, rerun interrupted ones")
    p.add_argument("--only", help="Comma-separated units to run (implies --resume): acc:tp8_pack80, "
                   "racc:tp8_all_pack80, bench:tp8, replay:tp8_all_pack80")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--accuracy-only", action="store_true")
    scope.add_argument("--mixed-only", action="store_true", help="Full accuracy, then only TP8 mixed replay")
    args = p.parse_args()
    only = set(args.only.split(",")) if args.only else None
    args.resume = args.resume or bool(only)

    def wanted(unit):
        return only is None or unit in only

    roots = {"base": args.base.resolve()}
    if args.previous:
        roots["previous"] = args.previous.resolve()
    roots["flydsl"] = args.flydsl.resolve()
    modes = list(roots)
    out = args.out.resolve()
    if args.reps < 1:
        p.error("--reps must be positive")
    schedules = sorted((BENCH / "schedules").glob("tp8_*.json"))
    if len(schedules) != 7 or PROXY not in {s.stem for s in schedules}:
        p.error("Expected seven TP8 schedules")
    timed = [s for s in schedules if s.stem == PROXY] if args.mixed_only else schedules
    if not args.dry_run:
        for mode, root in roots.items():
            ops = root / "aiter/ops/flydsl"
            required = ["kda_chunk_bwd.py"]
            if mode != "base":
                required += ["kda_chunk_fwd.py", "kernels/kda_chunk_delta_h.py"]
            for filename in required:
                if not (ops / filename).is_file():
                    p.error(f"Missing {mode} source: {ops / filename}")
        if len(set(roots.values())) != len(roots):
            p.error("Use distinct source trees")
        out.mkdir(parents=True, exist_ok=args.resume)

    def done(directory, name):
        return (directory / f"{name}.done").is_file()

    def job(mode, directory, name, entry, *params):
        backend = "base" if mode == "base" else "flydsl"
        command = [sys.executable, "-u", str(HERE / "launch.py"), backend, entry, *map(str, params)]
        print(directory.relative_to(out), *command[3:], flush=True)
        if args.dry_run or done(directory, name):
            return
        root = roots[mode]
        cache = out / "cache" / mode
        env = os.environ.copy()
        for var in ("AITER_KDA_FWD_AFFINE", "AITER_KDA_SAVE_FWD_STATE", "AITER_KDA_FLYDSL_PROFILE",
                    "AITER_KDA_FLYDSL_CHECK", "AITER_CONFIG_KDA_CHUNK_BWD",
                    "AITER_CONFIG_KDA_CHUNK_FWD_FLYDSL"):
            env.pop(var, None)
        env.update(
            PYTHONPATH=os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")])),
            AITER_META_DIR=str(root), CK_DIR=str(root / "3rdparty/composable_kernel"),
            GPU_ARCHS="gfx950",
        )
        for var, subdir in (("AITER_JIT_DIR", "jit"), ("FLYDSL_RUNTIME_CACHE_DIR", "flydsl"),
                            ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
            (cache / subdir).mkdir(parents=True, exist_ok=True)
            env[var] = str(cache / subdir)
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / f"{name}.log"
        if args.resume and log.exists():
            log.rename(directory / f"{name}.log.retry{len(list(directory.glob(name + '.log.retry*'))) + 1}")
        start = time.time()
        with log.open("x") as f:
            try:
                subprocess.run(command, cwd=directory, env=env, stdout=f,
                               stderr=subprocess.STDOUT, check=True, timeout=2400)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise SystemExit(f"Job failed: {log} ({exc})") from exc
        (directory / f"{name}.done").write_text(json.dumps({"start": start, "end": time.time()}))

    # One full reference at a time, in out/scratch; nothing outside it is deleted.
    acc = out / "accuracy"

    def reference(name, dump_dir, checks, ref_name, entry, *params):
        """Dump the base reference, run the candidate checks, then drop the reference."""
        if not args.dry_run and all(done(d, name) for _, d in checks):
            return
        scratch = out / "scratch" / name
        if not args.dry_run:
            shutil.rmtree(scratch, ignore_errors=True)
            scratch.mkdir(parents=True)
            (dump_dir / f"{name}_dump.done").unlink(missing_ok=True)
        ref = scratch / ref_name
        job("base", dump_dir, name + "_dump", entry, "dump", *params, "--ref", ref)
        for mode, dest in checks:
            job(mode, dest, name, entry, "check", *params, "--ref", ref,
                "--out", dest / f"{name}.json")
        if not args.dry_run:
            shutil.rmtree(scratch)

    for tp in (8, 4, 1):
        for pack in PACKS:
            name = f"tp{tp}_{pack}"
            if not wanted(f"acc:{name}"):
                continue
            checks = [(m, acc if m == "flydsl" else acc / m) for m in modes[1:]]
            reference(name, acc, checks, f"{name}.pt", "accuracy", "--tp", tp, "--pack", pack)
    # Every TP8 schedule, one replay step call by call (~24 GiB per base dump, one at a time).
    for schedule in schedules:
        name = schedule.stem
        if not wanted(f"racc:{name}"):
            continue
        checks = [(m, acc / "replay" if m == "flydsl" else acc / m / "replay") for m in modes[1:]]
        reference(name, acc / "replay", checks, name, "replay_accuracy", "--schedule", schedule)
    if args.accuracy_only:
        return

    bench_tps = () if args.mixed_only else (8, 4, 1)
    for tp in bench_tps:
        if not wanted(f"bench:tp{tp}"):
            continue
        for rep in range(1, args.reps + 1):
            for mode in modes:
                directory = out / mode / f"r{rep}"
                extra = ["--profile"] if args.profile else []
                job(mode, directory, f"opbench_tp{tp}", "bench", "--tp", tp, *extra)
    for schedule in timed:
        if not wanted(f"replay:{schedule.stem}"):
            continue
        for rep in range(1, args.reps + 1):
            for mode in modes:
                directory = out / mode / f"r{rep}" / "replay"
                extra = []
                if args.profile and rep == 1 and schedule.stem == PROXY:
                    extra = ["--profile", directory / f"{PROXY}.trace.json"]
                job(mode, directory, schedule.stem, "replay", "--schedule", schedule,
                    "--out", directory / schedule.name, *extra)
    if not args.dry_run and only is None:
        (out / "complete.json").write_text(json.dumps({
            "modes": modes, "mixed_only": args.mixed_only,
            "reps": args.reps, "schedules": [s.stem for s in timed],
            "replay_accuracy": [s.stem for s in schedules],
        }))


if __name__ == "__main__":
    main()
