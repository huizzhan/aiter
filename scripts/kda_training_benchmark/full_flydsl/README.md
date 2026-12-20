# Single-GPU KDA: original vs full FlyDSL

## MI350X mixed replay

On one AMD Instinct MI350X, the segmented FlyDSL path reduced KDA time from
**248.47 to 170.33 ms/step** (31.45% less time, 1.46x speedup). The previous
FlyDSL path took 188.81 ms/step. Peak extra allocation increased from 6.57
to 9.50 GiB versus the original, unchanged versus previous FlyDSL.

| Implementation | Three repetitions (ms/step) | Forward | Backward | Total (ms/step) |
|---|---|---:|---:|---:|
| Base: Triton + FlyDSL `a0c36368` | 247.29, 248.47, 248.65 | 94.58 | 153.89 | 248.47 |
| Previous: `da7a85c7` + `d6a4135f` | 188.74, 188.94, 188.81 | 68.26 | 120.60 | 188.81 |
| Segmented: `c57dbae8` + `d6a4135f` | 170.05, 170.33, 170.93 | 49.89 | 120.43 | 170.33 |

The [mixed schedule](../schedules/tp8_proxy_4packs_x2.json) is still a proxy:
packs 80, 83, 94 and 100 repeated twice, not captured training inputs.
The [older MI355X result](../README.md) used the same schedule but a different
device and run. These are single-rank KDA event times, not wall time or
end-to-end training speedups.

- TP8 means 12 local heads, not eight devices. Each of eight microbatches
  uses 32,768 tokens, six layers, fresh cumulative lengths per step and
  microbatch, and backward in reverse layer order. Replay seed: 1234.
- Run base, previous, segmented on the same card in that order, three times.
  Each process warms up for two steps, then measures three rounds of ten
  steps. Sum 48 forward and 48 backward event spans separately per step.
  Take the median of the three round means for each direction, then add
  those unrounded values. Across processes take the median of each column
  independently; displayed forward and backward need not add to total.
  Extra memory is the median of the three process peaks (maximum over
  inner rounds per process).
- Accuracy is a separate full-tensor comparison against the base saved path,
  seed 77. Both FlyDSL versions passed all 96 checks each (TP1/4/8, four
  packs, output and seven gradients): zero out-of-tolerance elements, zero
  non-finite values on either side, worst relative L2 0.003717. The tensors
  were not bit-identical to base.

## Prepare source trees

Use gfx950 with FlyDSL 0.5.5, PyTorch `2.10.0+rocm7.2.4.git3d3aa833`,
HIP `7.2.53211` and Triton `3.9.0` for this comparison.
The benchmark branch contains the scripts, **not** the two new implementations.
Its AITER source is the document baseline `a0c36368019dca69628f1d86680be9453be94b72`
(Triton forward, FlyDSL backward). Keep that checkout unchanged.

From the benchmark checkout root, use fresh sibling worktrees at the exact
forward revisions and overlay only the backward PR's AITER additions. The two
revisions have different parents; switching from one to the other loses the
first implementation. Fetch the pinned commits, not moving branch tips.

```bash
set -euo pipefail
fwd=c57dbae8b684154fa57f198a789e33a364812a08
old=da7a85c727be67b59b6c9ce6fe8d7d15ec4f74af
bwd=d6a4135fcb5dbe318bdc5e2190c40c03744759f0
fly="$PWD/../aiter-kda-full"
previous="$PWD/../aiter-kda-previous"
git fetch --no-tags https://github.com/ROCm/aiter.git "$fwd" "$old" "$bwd"
git submodule update --init --recursive
prepare() {
    git worktree add --detach "$1" "$2"
    git diff --binary 6d432d9671ce0b21621d650f81f600ad8d7782f2 "$bwd" -- aiter/ |
        git -C "$1" apply -
    git -C "$1" submodule update --init --recursive
}
prepare "$previous" "$old"
prepare "$fly" "$fwd"
```

This includes backward configuration tables, varlen helpers and delta-H.
Use the same ROCm environment for all trees without installing over one another.

## Compare

```bash
ff="$PWD/scripts/kda_training_benchmark/full_flydsl"
out="$HOME/kda-comparison"  # must not already exist
opts=(--previous "$previous" --flydsl "$fly" --out "$out" --profile --mixed-only --reps 3)
python3 "$ff/compare.py" "${opts[@]}" --dry-run
# Only on a reserved, idle GPU; the driver inherits visibility, it does not reserve a card.
export HIP_VISIBLE_DEVICES=0
python3 -u "$ff/compare.py" "${opts[@]}"
python3 "$ff/summarize.py" "$out"
python3 "$ff/classify.py" --tree "$fly" --out "$out/kernels.json" \
    "$out"/flydsl/r1/replay/*.trace.json
```

`--dry-run` needs only Python and lists the jobs without starting them.
`--resume` reuses `--out`, skips jobs with a `.done` marker and reruns
interrupted ones (their old log is kept as `.log.retryN`). `--only` runs
selected units into the same `--out`, one GPU each, for example
`acc:tp1_pack94`, `racc:tp8_synth_single32k`, `bench:tp4` or
`replay:tp8_proxy_4packs_x2`; a final `--resume` run without `--only`
writes `complete.json` once every unit is done.
Replace `--mixed-only` with `--accuracy-only` for just the first phase.
Remove `--mixed-only` to include opbench and all seven replay schedules.
Omit `--previous` and its value for a two-way comparison. For each TP and pack, compare
the full output and seven gradients using the original seed and `ref_outputs.run_case`.
Keep one temporary reference at a time (allow at least 6 GiB for TP1).
The accuracy phase then replays one step of each of the seven TP8 schedules
call by call (`replay_accuracy.py`, replay seed 1234): for every microbatch
and layer it compares the output, the q, k, v, g and beta gradients and that
call's own `A_log` and `dt_bias` gradients, and after every microbatch each
layer's accumulated `A_log` and `dt_bias` gradients, layer by layer in
microbatch order. A check refuses a reference dumped from another schedule,
seed or layer count. Each base dump takes about
24 GiB; one is kept at a time. These inputs are random and the schedules are
proxies or synthetic bounds, not captured training data.
Shape/dtype mismatch, non-finite values on either side or any element with
`abs(delta) > 0.02 + 0.02 * abs(base)` stop the run. Inspect `accuracy/*.json`
for counts, maximum absolute error and relative L2. Use a new output directory
for a new run. Logs and traces are local and may contain machine metadata.

The timing phase alternates the selected implementations per TP and per
TP8 schedule (`--reps 3` by default), with separate processes and caches per
source tree. The driver clears `AITER_KDA_FWD_AFFINE` so the new forward uses
its default segmentation policy rather than forcing a route.
`launch.py` adapts the unchanged benchmark and replay imports in-process.
The saved path passes normalized q/k, activated beta and the other seven
intermediates, enables device tables, and reuses `(h, v_new)` when returned.
The `save=0` sanity call still recomputes; only saved pairs are timed.
Check the `FLYDSL` counters in each candidate log.

For opbench, the summary takes medians over all runs per pack, including
the extra memory peaks. The overall ratio averages the 12 per-case
FlyDSL/base ratios equally; smaller times are better. `--profile` adds
extra untimed calls for each opbench run and the first mixed replay
repetition per tree. Classification
uses kernel name prefixes and `flydsl` markers, not an implementation proof.
Copy/fill and other events are listed separately with counts and summed
microseconds (overlap included). Replay launch correlations indicate whether
an event came from `KDAFunction`; missing attribution is `unknown`.
