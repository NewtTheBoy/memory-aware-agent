#!/usr/bin/env bash
set -euo pipefail

ROOT="$PWD"
OUT="$ROOT/results/phase2_lifecycle_ablation_v2"
SERVER_PID=""

if [[ -e "$OUT" ]]; then
    echo "Output directory already exists: $OUT"
    exit 1
fi

if pgrep -x llama-server >/dev/null; then
    echo "Stop the existing llama-server first."
    exit 1
fi

mkdir -p "$OUT"

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_case() {
    local config="$1"
    local rep="$2"
    local dir="$OUT/$config/rep$rep"
    local flags=()
    local cache=8192

    case "$config" in
        BPinned)
            cache=0
            flags+=(--slot-affinity)
            ;;
        BPinnedErase)
            cache=0
            flags+=(--slot-affinity --erase-on-completion)
            ;;
        Eprime)
            ;;
        EprimePinned)
            flags+=(--slot-affinity)
            ;;
        Edoubleprime)
            flags+=(--slot-affinity --erase-on-completion)
            ;;
        *)
            echo "Unknown config: $config"
            exit 1
            ;;
    esac

    mkdir -p "$dir/states"

    echo
    echo "=== $config / Repeat $rep ==="

    "$ROOT/llama.cpp/build/bin/llama-server" \
        -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
        -ngl 99 \
        -c 98304 \
        -np 16 \
        --kv-unified \
        --kv-unified-per-slot 8192 \
        --cache-type-k f16 \
        --cache-type-v f16 \
        --cache-ram "$cache" \
        --no-cache-idle-slots \
        --cache-prompt \
        --no-context-shift \
        --slot-save-path "$dir/states/" \
        --metrics --slots --verbose \
        --host 127.0.0.1 --port 8080 \
        > "$dir/server.log" 2>&1 &

    SERVER_PID=$!
    ready=0

    for ((i=0; i<120; i++)); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server exited. Check $dir/server.log"
            exit 1
        fi

        if curl -fsS http://127.0.0.1:8080/health \
            >/dev/null 2>&1; then
            ready=1
            break
        fi

        sleep 1
    done

    if [[ "$ready" -ne 1 ]]; then
        echo "Server startup timed out."
        exit 1
    fi

    timeout 1800 python \
        coding_agent_feasibility/phase2_rq1_scheduler.py \
        --agents 32 \
        --active-limits 16 \
        --slots 16 \
        --pool 98304 \
        --inflight 16 \
        --lengths 4096 4608 5120 \
        --predict 64 \
        --tool-delay 1 \
        --seed 42 \
        --sample-interval 0.1 \
        --repeats 1 \
        --stream \
        --host-cache-mib "$cache" \
        --server-pid "$SERVER_PID" \
        --server-log "$dir/server.log" \
        --out "$dir/workload" \
        "${flags[@]}" \
        2>&1 | tee "$dir/client.log"

    cleanup
    sleep 5
}

run_case BPinned       1
run_case EprimePinned  4
run_case BPinnedErase  1
run_case Edoubleprime  4

run_case Edoubleprime  5
run_case BPinnedErase  2
run_case EprimePinned  5
run_case BPinned       2

run_case BPinnedErase  3
run_case BPinned       3

echo "All supplementary ablation trials finished."
