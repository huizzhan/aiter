"""Report paired timings and full-tensor errors for compare.py."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from compare import MODES, PACKS


def timings(label, rows, metrics):
    values = {mode: {k: median(r[k] for r in rows[mode]) for k in metrics} for mode in MODES}
    ratios = {}
    for k in metrics:
        a, b = values["base"][k], values["flydsl"][k]
        if a > 0:
            ratios[k] = b / a
        print(f"{label} {k}: base {a:.4f} flydsl {b:.4f} ratio {ratios.get(k, 'n/a')}")
    return ratios


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    cases = sorted((out / "accuracy").glob("tp*.json"))
    if not cases:
        p.error("No accuracy reports")
    for case in cases:
        rows = json.loads(case.read_text())
        bad = [r["tensor"] for r in rows if r["n_out_tol"] or r["nonfinite"] or r["ref_nonfinite"]]
        print(case.stem, "equal", sum(r["equal"] for r in rows), "/", len(rows), "failed", bad)
        if bad or len(rows) != 8:
            raise SystemExit(f"Failed or incomplete accuracy: {case}")
    if len(cases) != 12:
        p.error("Expected 12 accuracy reports")
    if not (out / "complete.json").exists():
        print("Accuracy only: no complete timing run")
        return
    done = json.loads((out / "complete.json").read_text())
    runs = {mode: [out / mode / f"r{i}" for i in range(1, done["reps"] + 1)] for mode in MODES}
    metrics = ("pair_p50_ms", "pair_p95_ms", "fwd_p50_ms", "bwd_p50_ms", "peak_extra_MiB")
    ratios = []
    for tp in (8, 4, 1):
        packs = {pack: {mode: [] for mode in MODES} for pack in PACKS}
        for mode in MODES:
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
        if all(k in r for r in ratios):
            print(f"Equal-weight FlyDSL/base {k}: {mean(r[k] for r in ratios):.4f}")
    for name in done["schedules"]:
        by_mode = {
            mode: [json.loads((d / "replay" / f"{name}.json").read_text())["summary"] for d in runs[mode]]
            for mode in MODES
        }
        timings(name, by_mode, ("total_ms_step", "fwd_ms_step", "bwd_ms_step", "peak_extra_GiB"))


if __name__ == "__main__":
    main()
