# Single-GPU KDA: original vs full FlyDSL

Use the [original benchmark environment](../README.md) (gfx950, FlyDSL 0.5.5).
The benchmark branch contains the scripts, **not** the two new implementations.
Its AITER source is the document baseline `a0c36368019dca69628f1d86680be9453be94b72`
(Triton forward, FlyDSL backward). Keep that checkout unchanged.

## Prepare the second source tree

From the benchmark checkout root, use a fresh sibling worktree at the exact
forward revision and overlay only the backward PR's AITER additions. The two
revisions have different parents; switching from one to the other loses the
first implementation. Fetch the pinned commits, not moving branch tips.

```bash
set -euo pipefail
fwd=da7a85c727be67b59b6c9ce6fe8d7d15ec4f74af
bwd=d6a4135fcb5dbe318bdc5e2190c40c03744759f0
fly="$PWD/../aiter-kda-full"
git fetch --no-tags https://github.com/ROCm/aiter.git "$fwd" "$bwd"
git worktree add --detach "$fly" "$fwd"
git diff --binary 6d432d9671ce0b21621d650f81f600ad8d7782f2 "$bwd" -- aiter/ |
    git -C "$fly" apply -
git -C "$fly" submodule update --init --recursive
```

This includes backward configuration tables, varlen helpers and delta-H.
Use the same ROCm environment and initialized submodules for both trees.
Do not install either checkout over the other.

## Compare

```bash
ff="$PWD/scripts/kda_training_benchmark/full_flydsl"
out="$HOME/kda-comparison"  # must not already exist
python3 "$ff/compare.py" --flydsl "$fly" --out "$out" --profile --dry-run
# Only on a reserved, idle GPU; the driver inherits visibility, it does not reserve a card.
export HIP_VISIBLE_DEVICES=0
python3 -u "$ff/compare.py" --flydsl "$fly" --out "$out" --profile
python3 "$ff/summarize.py" "$out"
python3 "$ff/classify.py" --tree "$fly" --out "$out/kernels.json" \
    "$out"/flydsl/r1/tp*.json "$out"/flydsl/r1/replay/*.trace.json
```

`--dry-run` needs only Python and lists the jobs without starting them.
`--accuracy-only` runs just the first phase. For each TP and pack, compare
the full output and seven gradients using the original seed and `ref_outputs.run_case`.
Keep one temporary reference at a time (allow at least 6 GiB for TP1).
Shape/dtype mismatch, non-finite values on either side or any element with
`abs(delta) > 0.02 + 0.02 * abs(base)` stop the run. Inspect `accuracy/*.json`
for counts, maximum absolute error and relative L2. Use a new output directory
for a new run. Logs and traces are local and may contain machine metadata.

The timing phase alternates base then FlyDSL per TP and per TP8 schedule
(`--reps 2` by default), with separate processes and caches per source tree.
`launch.py` adapts the unchanged benchmark and replay imports in-process.
The saved path passes normalized q/k, activated beta and the other seven
intermediates, enables device tables, and reuses `(h, v_new)` when returned.
The `save=0` sanity call still recomputes; only saved pairs are timed.
Check the `FLYDSL` counters in each candidate log.

The summary takes medians over all opbench runs per pack and over replay
repetitions per schedule. The overall ratio averages the 12 per-case
FlyDSL/base ratios equally; smaller times are better. Replay sums the 48
forward and 48 backward spans, not whole-model time. `--profile` adds
first-repetition traces for all packs and the TP8 proxy. Classification
uses kernel name prefixes and `flydsl` markers, not an implementation proof.
Copy/fill and other events are listed separately with counts and summed
microseconds (overlap included). Replay launch correlations indicate whether
an event came from `KDAFunction`; missing attribution is `unknown`.
