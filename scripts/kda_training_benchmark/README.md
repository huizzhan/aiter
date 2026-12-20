# Kimi K3 KDA training benchmark (one GPU)

This measures the Triton forward and FlyDSL backward of Kimi Delta Attention
using random inputs. TP1, TP4 and TP8 describe **local head counts** (96, 24,
12), not the number of GPUs to launch. The TP8 replay models KDA calls on one
rank only. It does not measure communication, other layers or end-to-end training.

**Latest [MI350X mixed replay](full_flydsl/README.md): 247.58 → 182.79 ms/step**
on the same device (original vs FlyDSL forward `7ab19b1d` with backward
`d6a4135f`). The earlier 170.33 ms/step forward `c57dbae8` fails the
per-layer accumulated gradient check. The MI355X proxy below is a separate historical run;
do not use its 223.84 ms/step as the denominator for this comparison.

## Environment and reproduction

The baseline uses the unmodified [ROCm/aiter source tree](https://github.com/ROCm/aiter/tree/a0c36368019dca69628f1d86680be9453be94b72)
on one idle AMD Instinct MI355X (`gfx950`). Software versions: PyTorch
`2.10.0+rocm7.2.4.git3d3aa833`, HIP `7.2.53211`, Triton `3.8.0`, FlyDSL `0.5.5`.
Use a Linux ROCm development environment with the matching PyTorch and Triton
builds, Bash and GNU `timeout`. Start in the root of this checkout:

```bash
git submodule update --init --recursive
python3 -m pip install -r requirements.txt
export HIP_VISIBLE_DEVICES=0  # select one idle device
bench=scripts/kda_training_benchmark
out="$HOME/kda-runs"
bash "$bench/run_suite.sh" base "$out/base"
python3 "$bench/summarize_suite.py" "$out/base" --json "$out/base/summary.json"
```

The runner puts the checkout first on `PYTHONPATH`, isolates caches by result
directory and uses the default KDA tuning tables. Use a new result directory
for each run. Repeating the same command resumes completed stages via `.done`
markers. Keep output outside the checkout: reference tensors alone take several
GiB, and logs and profiler traces can contain local metadata. TP8 replay checks
for roughly 31 GiB of allocations plus 16 GiB of free headroom before starting.

To skip the reference dump, pass `"opbench replay"` as the third argument.
To repeat the full suite and compare to the first run:

```bash
KDA_REF_DIR="$out/base/ref" bash "$bench/run_suite.sh" check "$out/repeat"
python3 "$bench/summarize_suite.py" "$out/repeat" --base "$out/base"
```

`ref/check.json` reports full-tensor SHA-256 equality, non-finite counts and
errors against the saved outputs. Errors use full tensors for TP4/TP8 and
every 97th element for TP1. Inspect the report for differences; the check
does not treat numerical mismatches as process failures.

## Single-GPU baseline

[bench_kda.py](bench_kda.py) uses 32,768 tokens, head dimension 128, chunk
size 64 and seed 77. For each pack it checks the output and seven gradients
with and without saved intermediates: **96/96** finite and equal, max absolute
difference 0. Timings use saved intermediates. After ten warmups, each of
three runs measures 100 forward/backward pairs with GPU events. Each quantile
is the median across runs, then the equal-weight mean over the four packs.
Peak extra memory is the maximum. Pair quantiles are measured directly.

| TP | FWD P50 (ms) | BWD P50 (ms) | Pair P50 (ms) | Pair P95 (ms) | Peak extra (GiB) |
|---|---:|---:|---:|---:|---:|
| 1 | 8.916 | 16.492 | 25.408 | 25.576 | 22.58 |
| 4 | 2.658 | 4.968 | 7.627 | 7.666 | 5.65 |
| 8 | 1.686 | 2.859 | 4.546 | 4.630 | 2.82 |

[kda_step_replay.py](kda_step_replay.py) uses seed 1234 and eight microbatches
per step. Each runs six independent forward calls retaining intermediates,
then backward in reverse order, accumulating shared parameter gradients.
The [proxy schedule](schedules/tp8_proxy_4packs_x2.json) repeats packs 80, 83,
94 and 100 twice; it is not an observed training sequence. By default each
microbatch gets a fresh `cu_seqlens` per step, shared across layers.
`--cu-reuse step` reuses these tensors across steps.

After two warmup steps, the replay sums current-stream event intervals for
48 forward and 48 backward calls separately per step. Each column takes
the median of three ten-step means; total adds the two unrounded medians.
These are KDA times, not elapsed wall-clock times. Profiling uses extra calls
outside the measured samples.

| TP8 schedule | FWD (ms/step) | BWD (ms/step) | Total (ms/step) |
|---|---:|---:|---:|
| Proxy | 83.14 | 140.70 | 223.84 |
| Proxy, reuse across steps | 82.56 | 137.03 | 219.59 |
| All pack80 | 83.03 | 138.93 | 221.96 |
| All pack83 | 64.83 | 118.74 | 183.57 |
| All pack94 | 102.19 | 171.34 | 273.54 |
| All pack100 | 79.71 | 134.75 | 214.46 |
| Synthetic 1 × 32768 | 102.58 | 169.62 | 272.20 |
| Synthetic 16 × 2048 | 57.20 | 92.24 | 149.44 |
