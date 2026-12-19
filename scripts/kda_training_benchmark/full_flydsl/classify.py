"""Classify torch.profiler GPU events and correlate them with replay KDA calls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def kernel_names(root):
    names = set()
    for path in (root / "aiter/ops/flydsl").rglob("*.py"):
        names.update(re.findall(r"""@[\w.]+\.kernel\(\s*name\s*=\s*["'](\w+)["']""",
                                path.read_text(encoding="utf-8")))
    if not names:
        raise ValueError(f"No FlyDSL kernel declarations found under {root}")
    return tuple(sorted(names))


def classify(events, prefixes):
    launches = {}
    intervals = defaultdict(list)
    gpu = []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        corr = (e.get("args") or {}).get("correlation")
        if cat in ("cuda_runtime", "cuda_driver", "hip_runtime") and corr is not None:
            launches[corr] = (e["tid"], e["ts"])
        elif cat in ("cpu_op", "user_annotation") and "KDAFunction" in e["name"]:
            intervals[e["tid"]].append((e["ts"], e["ts"] + e["dur"]))
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset", "gpu_op"):
            gpu.append((e, corr))
    if not gpu:
        raise ValueError("No GPU events in trace")
    counts, times, totals = Counter(), Counter(), Counter()
    for e, corr in gpu:
        name = e["name"]
        if e["cat"] in ("gpu_memcpy", "gpu_memset") or name.startswith(("Memcpy", "Memset")):
            kind = "copy_fill"
        elif "flydsl" in name.lower() or name.startswith(prefixes):
            kind = "flydsl"
        else:
            kind = "other"
        where = "unknown"
        if corr in launches and intervals:
            tid, ts = launches[corr]
            inside = any(a <= ts <= b for a, b in intervals.get(tid, ()))
            where = "inside_KDAFunction" if inside else "outside_KDAFunction"
        key = kind, where, name
        counts[key] += 1
        totals[kind] += 1
        times[key] += e.get("dur", 0)
    rows = [dict(kind=k, where=w, name=n, count=counts[k, w, n], us=duration)
            for (k, w, n), duration in times.most_common()]
    return dict(totals=dict(totals), kernels=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("traces", type=Path, nargs="+")
    args = p.parse_args()
    prefixes = kernel_names(args.tree)
    report = {}
    for trace in args.traces:
        data = json.loads(trace.read_text())
        events = data["traceEvents"] if isinstance(data, dict) else data
        result = classify(events, prefixes)
        report[str(trace)] = result
        print(trace, result["totals"])
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
