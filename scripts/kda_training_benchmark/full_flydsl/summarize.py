"""Report paired timings and full-tensor errors for compare.py."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from compare import BENCH, MODES, PACKS, PROXY


def timings(label, rows, metrics):
    values = {mode: {k: median(r[k] for r in runs) for k in metrics} for mode, runs in rows.items()}
    ratios = {}
    for k in metrics:
        a, b = values["base"][k], values["flydsl"][k]
        if a > 0:
            ratios[k] = b / a
        columns = " ".join(f"{mode} {v[k]:.4f}" for mode, v in values.items())
        print(f"{label} {k}: {columns} flydsl/base {ratios.get(k, 'n/a')}")
        if k == "total_ms_step":
            for mode, runs in rows.items():
                print(f"  {mode} ms/step:", " ".join(f"{r[k]:.2f}" for r in runs))
    return ratios


def accuracy(directory, mode):
    cases = {f"tp{tp}_{pack}" for tp in (8, 4, 1) for pack in PACKS}
    tensors = {"o", "dq", "dk", "dv", "dg_raw", "dbeta", "dA_log", "ddt_bias"}
    worst = 0.0
    for name in sorted(cases):
        case = directory / f"{name}.json"
        if not case.is_file():
            raise SystemExit(f"Missing accuracy report: {case}")
        rows = json.loads(case.read_text())
        bad = [r["tensor"] for r in rows if r["n_out_tol"] or r["nonfinite"] or r["ref_nonfinite"]]
        print(mode, name, "equal", sum(r["equal"] for r in rows), "/", len(rows), "failed", bad)
        if (bad or len(rows) != len(tensors) or {r["tensor"] for r in rows} != tensors
                or any(r["case"] != name for r in rows)):
            raise SystemExit(f"Failed or incomplete accuracy: {case}")
        worst = max(worst, *(r["rel_l2"] for r in rows))
    print(f"{mode}: 96/96 finite and within tolerance, max relative L2 {worst:.6g}")
    replay_accuracy(directory / "replay", mode)


def replay_accuracy(directory, mode):
    names = sorted(s.stem for s in (BENCH / "schedules").glob("tp8_*.json"))
    call = {"o", "dq", "dk", "dv", "dg", "dbeta"}
    worst, n_call, n_accum = 0.0, 0, 0
    for name in names:
        report = directory / f"{name}.json"
        if not report.is_file():
            raise SystemExit(f"Missing replay accuracy report: {report}")
        rows = json.loads(report.read_text())
        items = {}
        for r in rows:
            items.setdefault(r["item"], set()).add(r["tensor"])
        accum = {k for k in items if k.endswith("_accum")}
        param = {k for k in items if k.endswith("_param")}
        calls = items.keys() - accum - param
        bad = [(r["item"], r["tensor"]) for r in rows
               if r["n_out_tol"] or r["nonfinite"] or r["ref_nonfinite"]]
        if (bad or len(calls) != 48 or len(param) != 48 or len(accum) != 48
                or any(items[k] != call for k in calls)
                or any(items[k] != {"dA_log", "ddt_bias"} for k in accum | param)):
            raise SystemExit(f"Failed or incomplete replay accuracy: {report} {bad[:4]}")
        print(mode, name, "equal", sum(r["equal"] for r in rows), "/", len(rows), "failed []")
        n_call += len(calls)
        n_accum += len(accum)
        worst = max(worst, *(r["rel_l2"] for r in rows))
    print(f"{mode}: {len(names)} replays, {n_call} calls (output, five input gradients and the "
          f"call's own A_log and dt_bias gradients) and "
          f"{n_accum} per-layer accumulated parameter gradients within tolerance, "
          f"max relative L2 {worst:.6g}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    marker = out / "complete.json"
    done = json.loads(marker.read_text()) if marker.exists() else {}
    modes = done.get("modes", MODES)
    if "previous" in modes or (out / "accuracy/previous").exists():
        accuracy(out / "accuracy/previous", "previous")
    accuracy(out / "accuracy", "flydsl")
    if not marker.exists():
        print("Accuracy only: no complete timing run")
        return
    expected = [PROXY] if done.get("mixed_only") else sorted(
        s.stem for s in (BENCH / "schedules").glob("tp8_*.json")
    )
    if done["reps"] < 1 or sorted(done["schedules"]) != expected:
        p.error("Incomplete schedule list or invalid repetition count")
    if tuple(modes) not in (MODES, ("base", "previous", "flydsl")):
        p.error("Unexpected comparison order")
    runs = {mode: [out / mode / f"r{i}" for i in range(1, done["reps"] + 1)] for mode in modes}
    metrics = ("pair_p50_ms", "pair_p95_ms", "fwd_p50_ms", "bwd_p50_ms", "peak_extra_MiB")
    ratios = []
    bench_tps = () if done.get("mixed_only") else (8, 4, 1)
    for tp in bench_tps:
        packs = {pack: {mode: [] for mode in modes} for pack in PACKS}
        for mode in modes:
            for directory in runs[mode]:
                log = directory / f"opbench_tp{tp}.log"
                rows = [json.loads(s[7:]) for s in log.read_text().splitlines() if s.startswith("RESULT ")]
                if len(rows) != 12 or any(r["tp"] != tp for r in rows):
                    raise ValueError(f"Invalid opbench: {log}")
                for pack in PACKS:
                    group = [r for r in rows if r["pack"] == pack]
                    if sorted(r["run"] for r in group) != [1, 2, 3]:
                        raise ValueError(f"Missing or duplicate runs: {log}, {pack}")
                    packs[pack][mode].extend(group)
        for pack, by_mode in packs.items():
            ratios.append(timings(f"tp{tp}_{pack}", by_mode, metrics))
    for k in metrics:
        if ratios and all(k in r for r in ratios):
            print(f"Equal-weight FlyDSL/base {k}: {mean(r[k] for r in ratios):.4f}")
    for name in done["schedules"]:
        by_mode = {
            mode: [json.loads((d / "replay" / f"{name}.json").read_text())["summary"] for d in runs[mode]]
            for mode in modes
        }
        timings(name, by_mode, ("total_ms_step", "fwd_ms_step", "bwd_ms_step", "peak_extra_GiB"))


if __name__ == "__main__":
    main()
