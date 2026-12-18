"""Summarize a run_suite.sh result directory (and optionally compare with a base one).

  python3 summarize_suite.py RESULT_DIR [--base BASE_DIR] [--json out.json]

Op bench: per pack, each quantile is the median of the
three runs; the tier value is the equal-weight mean over the four packs; peak memory
is the tier's maximum. Replay: step means from kda_step_replay.py result files.
"""
import argparse
import glob
import json
import os
import re
import statistics

PACKS = ("pack80", "pack83", "pack94", "pack100")
KEYS = ("fwd_p50_ms", "fwd_p95_ms", "bwd_p50_ms", "bwd_p95_ms", "pair_p50_ms", "pair_p95_ms")


def opbench(res):
    rows = []
    for f in glob.glob(os.path.join(res, "opbench_tp*.log")):
        for line in open(f):
            if line.startswith("RESULT "):
                rows.append(json.loads(line[7:]))
    out = {}
    for tp in (1, 4, 8):
        per = {}
        for p in PACKS:
            rs = [r for r in rows if r["tp"] == tp and r["pack"] == p]
            if not rs:
                continue
            per[p] = {k: statistics.median(r[k] for r in rs) for k in KEYS}
            per[p]["peak_GiB"] = max(r["peak_extra_MiB"] for r in rs) / 1024
            per[p]["runs"] = len(rs)
        if len(per) == 4:
            tier = {k: statistics.mean(per[p][k] for p in PACKS) for k in KEYS}
            tier["peak_GiB"] = max(per[p]["peak_GiB"] for p in PACKS)
            out[tp] = dict(tier=tier, packs=per)
    return out


def save_equal(res):
    eq, n, worst = 0, 0, 0.0
    for f in glob.glob(os.path.join(res, "opbench_tp*.log")):
        for line in open(f):
            m = re.match(r"tp\d+_pack\d+ (\S+) equal (\w+) max_abs (\S+)", line)
            if m:
                n += 1
                eq += m.group(2) == "True"
                worst = max(worst, float(m.group(3)))
    return dict(equal=eq, total=n, max_abs=worst)


def replay(res):
    out = {}
    for f in sorted(glob.glob(os.path.join(res, "replay", "*.json"))):
        if f.endswith(".trace.json"):
            continue
        d = json.load(open(f))
        name = os.path.basename(f)[:-5]
        out[name] = dict(summary=d["summary"], by_pack=d["by_pack"],
                         by_layer=d["by_layer"], rounds=d["rounds"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("--base")
    ap.add_argument("--json")
    a = ap.parse_args()
    ob, rp = opbench(a.res), replay(a.res)
    base_ob = opbench(a.base) if a.base else None
    base_rp = replay(a.base) if a.base else None
    print("save=0/1 equality:", save_equal(a.res))
    print("\n== op bench (ms; per quantile median of 3 runs, mean of 4 packs)")
    for tp, d in sorted(ob.items()):
        t = d["tier"]
        line = (f"TP{tp}: fwd {t['fwd_p50_ms']:.3f} bwd {t['bwd_p50_ms']:.3f} pair {t['pair_p50_ms']:.3f} "
                f"/ p95 {t['pair_p95_ms']:.3f}  peak {t['peak_GiB']:.2f} GiB")
        if base_ob and tp in base_ob:
            b = base_ob[tp]["tier"]
            line += (f"  | vs base pair {100 * (t['pair_p50_ms'] / b['pair_p50_ms'] - 1):+.1f}% "
                     f"fwd {100 * (t['fwd_p50_ms'] / b['fwd_p50_ms'] - 1):+.1f}% "
                     f"bwd {100 * (t['bwd_p50_ms'] / b['bwd_p50_ms'] - 1):+.1f}% "
                     f"p95 {100 * (t['pair_p95_ms'] / b['pair_p95_ms'] - 1):+.1f}% "
                     f"peak {t['peak_GiB'] - base_ob[tp]['tier']['peak_GiB']:+.2f} GiB")
        print(line)
        for p, r in d["packs"].items():
            extra = ""
            if base_ob and tp in base_ob:
                b = base_ob[tp]["packs"][p]
                extra = (f"  base pair {b['pair_p50_ms']:.3f} ({100 * (r['pair_p50_ms'] / b['pair_p50_ms'] - 1):+.1f}%) "
                         f"p95 {b['pair_p95_ms']:.3f} ({100 * (r['pair_p95_ms'] / b['pair_p95_ms'] - 1):+.1f}%)")
            print(f"   {p:8s} fwd {r['fwd_p50_ms']:.3f} bwd {r['bwd_p50_ms']:.3f} pair {r['pair_p50_ms']:.3f} "
                  f"p95 {r['pair_p95_ms']:.3f} peak {r['peak_GiB']:.2f}{extra}")
    print("\n== TP8 step replay (ms per step = 48 fwd + 48 bwd calls)")
    for name, d in rp.items():
        s = d["summary"]
        line = (f"{name:32s} fwd {s['fwd_ms_step']:.2f} bwd {s['bwd_ms_step']:.2f} total {s['total_ms_step']:.2f} "
                f"(per call {s['fwd_ms_call']:.3f}+{s['bwd_ms_call']:.3f}) span {s['gpu_span_ms_step']:.1f} "
                f"enqueue {s['host_enqueue_ms_step']:.1f} peak {s['peak_extra_GiB']:.1f} GiB")
        if base_rp and name in base_rp:
            b = base_rp[name]["summary"]
            line += (f" | vs base fwd {100 * (s['fwd_ms_step'] / b['fwd_ms_step'] - 1):+.1f}% "
                     f"bwd {100 * (s['bwd_ms_step'] / b['bwd_ms_step'] - 1):+.1f}% "
                     f"total {100 * (s['total_ms_step'] / b['total_ms_step'] - 1):+.1f}%")
        print(line)
        lay = d["by_layer"]
        print("     by layer fwd p50: " + " ".join(f"{k}:{v['fwd_ms_p50']:.3f}" for k, v in sorted(lay.items()))
              + " | bwd p50: " + " ".join(f"{k}:{v['bwd_ms_p50']:.3f}" for k, v in sorted(lay.items())))
        if len(d["by_pack"]) > 1:
            print("     by pack: " + " ".join(f"{k}:{v['fwd_ms_mean']:.3f}+{v['bwd_ms_mean']:.3f}" for k, v in d["by_pack"].items()))
    if a.json:
        json.dump(dict(opbench=ob, replay=rp, save_equal=save_equal(a.res)), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
