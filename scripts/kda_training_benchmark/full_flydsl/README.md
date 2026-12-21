# Single-GPU KDA: original vs full FlyDSL

## MI350X mixed replay

On one AMD Instinct MI350X, the FlyDSL path reduced KDA time from
**294.93 to 145.79 ms/step** (50.57% less time, 2.02x speedup). The previous
FlyDSL pair `aaf46b59` + `abc7a464` took 146.79 ms/step in the same run;
the repetitions of the two pairs overlap, so this schedule shows no clear gain
over previous. Peak extra allocation increased from 6.57 to 9.50 GiB versus
the original, unchanged versus previous FlyDSL.

| Implementation | Three repetitions (ms/step) | Forward | Backward | Total (ms/step) |
|---|---|---:|---:|---:|
| Base: Triton + FlyDSL `a0c36368` | 250.85, 294.93, 297.80 | 122.28 | 172.65 | 294.93 |
| Previous: `aaf46b59` + `abc7a464` | 147.25, 144.60, 146.79 | 43.35 | 103.44 | 146.79 |
| FlyDSL: `44b056c6` + `abc7a464` | 146.28, 145.61, 145.79 | 41.45 | 104.34 | 145.79 |

Measured 2026-12-22 on a02-1 with FlyDSL 0.6.0 in one TP8 comparison (TP8
opbench and all seven TP8 replay schedules); TP8 accuracy passed in a
separate run. TP1 and TP4 were not rerun for this pair. All repetitions are
kept, including base's slow first one. The same run also timed all-Triton
(Triton forward and backward, 321.45 ms/step). FlashKDA: N/A. Its forward
expects the pre-sigmoid beta; in the one profiled round its switch fell back
to Triton (same kernels and counts as all-Triton), and the other runs record
only the switch, so no native FlashKDA result is reported.

The [mixed schedule](../schedules/tp8_proxy_4packs_x2.json) is still a proxy:
packs 80, 83, 94 and 100 repeated twice, not captured training inputs.
The [older MI355X result](../README.md) used the same schedule but a different
device and run. These are single-rank KDA event times, not wall time or
end-to-end training speedups.

- TP8 means 12 local heads, not eight devices. Each of eight microbatches
  uses 32,768 tokens, six layers, fresh cumulative lengths per step and
  microbatch, and backward in reverse layer order. Replay seed: 1234.
- Run base, previous, FlyDSL on the same card in that order, three times
  (here with the all-Triton arms between previous and FlyDSL).
  Each process warms up for two steps, then measures three rounds of ten
  steps. Sum 48 forward and 48 backward event spans separately per step.
  Take the median of the three round means for each direction, then add
  those unrounded values. Across processes take the median of each column
  independently; displayed forward and backward need not add to total.
  Extra memory is the median of the three process peaks (maximum over
  inner rounds per process).
- Accuracy is a separate full-tensor comparison against the base saved path.
  `44b056c6` + `abc7a464` passed the four TP8 single-call checks (four packs,
  output and seven gradients, seed 77; worst relative L2 0.00139) and all
  seven TP8 replays call by call: 336 calls (output, five input gradients,
  the call's own `A_log` and `dt_bias` gradients) and 336 per-layer
  accumulated parameter gradients, worst relative L2 0.00184. Zero
  out-of-tolerance elements, zero non-finite values on either side. The
  earlier pair `d3b6da95` + `04c4a30f` passed the same checks at TP1/4/8
  (96 single-call checks) in its own run.
  `c57dbae8` passes the
  single-call checks but not the replays: each layer's `dt_bias` gradient
  accumulated over its microbatches had 1 element out of tolerance in
  `tp8_all_pack100` and 3 in `tp8_all_pack83`. The tensors were not
  bit-identical to base.

## Prepare source trees

Use gfx950 with FlyDSL 0.6.0, PyTorch `2.10.0+rocm7.2.4.git3d3aa833`,
HIP `7.2.53211` and Triton `3.9.0` for this comparison.
The benchmark branch contains the scripts, **not** the two new implementations.
Its AITER source is the document baseline `a0c36368019dca69628f1d86680be9453be94b72`
(Triton forward, FlyDSL backward). Keep that checkout unchanged.

From the benchmark checkout root, use fresh sibling worktrees at the exact
forward revision and overlay only the backward PR's AITER additions. Keep one
worktree per revision pair so neither replaces the other. Fetch the pinned
commits, not moving branch tips. The pins are forward `44b056c6` and backward
`abc7a464`; `previous` is the pair before them, `aaf46b59` and `abc7a464`.
The results above were measured at these pins.

```bash
set -euo pipefail
fwd=44b056c6a8e6925efb8011ca10807cf4a325a06a
bwd=abc7a464b2aca32ec434b87d43e705e00f2148a2
old_fwd=aaf46b5938b8d6f543aa0ae55892de5df46446fe
old_bwd=abc7a464b2aca32ec434b87d43e705e00f2148a2
main=1e956e707f8f4578360b8a5f286ffeb16202c8c1  # main as merged into the backward PR
fly="$PWD/../aiter-kda-full"
previous="$PWD/../aiter-kda-previous"
git fetch --no-tags https://github.com/ROCm/aiter.git \
    "$fwd" "$bwd" "$old_fwd" "$old_bwd" "$main"
git submodule update --init --recursive
prepare() {  # worktree, forward revision, backward revision
    git worktree add --detach "$1" "$2"
    git diff --binary "$main" "$3" -- aiter/ | git -C "$1" apply -
    git -C "$1" submodule update --init --recursive
}
prepare "$previous" "$old_fwd" "$old_bwd"
prepare "$fly" "$fwd" "$bwd"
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
