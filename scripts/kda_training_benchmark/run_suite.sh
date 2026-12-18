#!/usr/bin/env bash
# One process per benchmark, one visible GPU. Reuse a result directory only to resume.
set -euo pipefail

if (( $# < 2 || $# > 3 )) || [[ -z $2 ]]; then
    echo "Usage: $0 base|check RESULT_DIR [\"ref opbench replay\"]" >&2
    exit 2
fi
mode=$1
[[ $mode == base || $mode == check ]] || { echo "Expected base or check" >&2; exit 2; }
read -r -a parts <<< "${3:-ref opbench replay}"
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
mkdir -p -- "$2"
res=$(cd -- "$2" && pwd -P)
mkdir -p "$res"/{opbench,replay,ref,cache/{jit,flydsl,triton,xdg}}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export GPU_ARCHS=gfx950 AITER_META_DIR="$root" CK_DIR="$root/3rdparty/composable_kernel"
export AITER_JIT_DIR="$res/cache/jit" FLYDSL_RUNTIME_CACHE_DIR="$res/cache/flydsl"
export TRITON_CACHE_DIR="$res/cache/triton" XDG_CACHE_HOME="$res/cache/xdg"
unset AITER_KDA_FLYDSL_PROFILE AITER_KDA_FLYDSL_CHECK AITER_CONFIG_KDA_CHUNK_BWD

cd "$res"
python3 - <<'PY'
import torch
if not torch.version.hip or torch.cuda.device_count() != 1:
    raise SystemExit("Expose exactly one ROCm GPU, for example with HIP_VISIBLE_DEVICES=0")
import aiter, flydsl, triton
print("torch", torch.__version__, "HIP", torch.version.hip,
      "triton", triton.__version__, "flydsl", flydsl.__version__)
PY

step() {
    local name=$1 seconds=$2
    shift 2
    if [[ -f "$res/$name.done" ]]; then
        echo "Skip $name (done)"
        return
    fi
    echo "Run $name"
    if ! timeout -k 20 "$seconds" "$@" >"$res/$name.log" 2>&1; then
        echo "Failed: see $res/$name.log" >&2
        exit 1
    fi
    touch "$res/$name.done"
}

for part in "${parts[@]}"; do
    case "$part" in
        ref)
            if [[ $mode == base ]]; then
                step ref_dump 1500 python3 "$here/ref_outputs.py" dump --ref "$res/ref"
            else
                step ref_check 1500 python3 "$here/ref_outputs.py" check \
                    --ref "${KDA_REF_DIR:?Set KDA_REF_DIR to the absolute path of the base ref directory}" \
                    --out "$res/ref/check.json"
            fi
            ;;
        opbench)
            for tp in 8 4 1; do
                (cd opbench && step "opbench_tp$tp" 1800 python3 "$here/bench_kda.py" --profile --tp "$tp")
            done
            ;;
        replay)
            proxy=tp8_proxy_4packs_x2
            for s in "$proxy" tp8_all_pack{80,83,94,100} tp8_synth_single32k tp8_synth_16x2048; do
                extra=()
                if [[ $s == "$proxy" ]]; then
                    extra=(--profile "$res/replay/$s.trace.json")
                fi
                step "replay_$s" 1200 python3 "$here/kda_step_replay.py" \
                    --schedule "$here/schedules/$s.json" --out "$res/replay/$s.json" "${extra[@]}"
            done
            step replay_tp8_proxy_cureuse 1200 python3 "$here/kda_step_replay.py" \
                --schedule "$here/schedules/$proxy.json" --cu-reuse step \
                --out "$res/replay/$proxy.cureuse.json"
            ;;
        *) echo "Unknown suite part: $part" >&2; exit 2 ;;
    esac
done
