"""Run serial base/FlyDSL pairs in fresh processes on one visible GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))
from summarize_suite import PACKS

MODES = ("base", "flydsl")
PROXY = "tp8_proxy_4packs_x2"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BENCH.parents[1])
    p.add_argument("--flydsl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="List jobs without imports or writes")
    p.add_argument("--accuracy-only", action="store_true")
    args = p.parse_args()
    roots = {"base": args.base.resolve(), "flydsl": args.flydsl.resolve()}
    out = args.out.resolve()
    if args.reps < 1:
        p.error("--reps must be positive")
    schedules = sorted((BENCH / "schedules").glob("tp8_*.json"))
    if len(schedules) != 7:
        p.error("Expected seven TP8 schedules")
    if not args.dry_run:
        for mode, root in roots.items():
            ops = root / "aiter/ops/flydsl"
            required = ["kda_chunk_bwd.py"]
            if mode == "flydsl":
                required += ["kda_chunk_fwd.py", "kernels/kda_chunk_delta_h.py"]
            for filename in required:
                if not (ops / filename).is_file():
                    p.error(f"Missing {mode} source: {ops / filename}")
        if roots["base"] == roots["flydsl"]:
            p.error("Use distinct source trees")
        out.mkdir(parents=True, exist_ok=False)

    def job(mode, directory, name, entry, *params):
        command = [sys.executable, "-u", str(HERE / "launch.py"), mode, entry, *map(str, params)]
        print(directory.relative_to(out), *command[3:], flush=True)
        if args.dry_run:
            return
        root = roots[mode]
        cache = out / "cache" / mode
        env = os.environ.copy()
        for var in ("AITER_KDA_SAVE_FWD_STATE", "AITER_KDA_FLYDSL_PROFILE",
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
        with log.open("x") as f:
            try:
                subprocess.run(command, cwd=directory, env=env, stdout=f,
                               stderr=subprocess.STDOUT, check=True, timeout=2400)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise SystemExit(f"Job failed: {log} ({exc})") from exc

    # One full reference at a time. Never delete files outside the private scratch directory.
    acc = out / "accuracy"
    for tp in (8, 4, 1):
        for pack in PACKS:
            name = f"tp{tp}_{pack}"
            scratch = None if args.dry_run else tempfile.TemporaryDirectory(dir=out)
            try:
                ref = (Path(scratch.name) if scratch else out) / f"{name}.pt"
                params = ("--tp", tp, "--pack", pack, "--ref", ref)
                job("base", acc, name + "_dump", "accuracy", "dump", *params)
                job("flydsl", acc, name, "accuracy", "check", *params, "--out", acc / f"{name}.json")
            finally:
                if scratch:
                    scratch.cleanup()
    if args.accuracy_only:
        return

    for tp in (8, 4, 1):
        for rep in range(1, args.reps + 1):
            for mode in MODES:
                directory = out / mode / f"r{rep}"
                extra = ["--profile"] if args.profile and rep == 1 else []
                job(mode, directory, f"opbench_tp{tp}", "bench", "--tp", tp, *extra)
    for schedule in schedules:
        for rep in range(1, args.reps + 1):
            for mode in MODES:
                directory = out / mode / f"r{rep}" / "replay"
                extra = []
                if args.profile and rep == 1 and schedule.stem == PROXY:
                    extra = ["--profile", directory / f"{PROXY}.trace.json"]
                job(mode, directory, schedule.stem, "replay", "--schedule", schedule,
                    "--out", directory / schedule.name, *extra)
    if not args.dry_run:
        (out / "complete.json").write_text(json.dumps({
            "reps": args.reps, "schedules": [s.stem for s in schedules],
        }))


if __name__ == "__main__":
    main()
