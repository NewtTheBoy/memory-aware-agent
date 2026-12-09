import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path.cwd()
URL = "http://127.0.0.1:8080"

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--only", nargs="+")
p.add_argument("--timeout", type=int, default=1800)
a = p.parse_args()

OUT = a.out.resolve()
OUT.mkdir(parents=True, exist_ok=False)

CONFIGS = [
    ("P0-S", 1, 0),
    ("P1-S", 1, 3072),
    ("P2-S", 1, 4096),
    ("P0-M", 12, 0),
    ("P1-M", 12, 3072),
    ("P2-M", 12, 4096),
]

def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

def snapshot(path):
    result = subprocess.check_output([
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv"
    ], text=True)
    path.write_text(result)

def wait_server(proc):
    start = time.monotonic()

    while time.monotonic() - start < 120:
        if proc.poll() is not None:
            raise RuntimeError("Server exited during startup")

        try:
            r = requests.get(URL + "/health", timeout=2)
            if r.status_code == 200:
                return time.monotonic() - start
        except requests.RequestException:
            pass

        time.sleep(0.25)

    raise TimeoutError("Server startup timeout")

def wait_consumer(proc, log):
    start = time.monotonic()

    while time.monotonic() - start < 120:
        if proc.poll() is not None:
            raise RuntimeError("Memory consumer exited")

        for line in log.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            if event.get("event") == "ready":
                return event

        time.sleep(0.2)

    raise TimeoutError("Memory consumer startup timeout")

def run_case(name, agents, external_mib):
    folder = OUT / name
    folder.mkdir()

    states = folder / "states"
    states.mkdir()

    server_log = folder / "server.log"
    consumer_log = folder / "consumer.jsonl"

    server = None
    consumer = None
    client = None

    meta = {
        "config": name,
        "agents": agents,
        "external_mib": external_mib,
        "pool": 65536,
        "status": "failed"
    }

    print(f"\n=== {name} ===", flush=True)

    try:
        with (
            server_log.open("w") as sf,
            consumer_log.open("w") as cf,
            (folder / "client.log").open("w") as lf
        ):
            snapshot(folder / "gpu_before_server.csv")

            server = subprocess.Popen([
                str(ROOT / "llama.cpp/build/bin/llama-server"),
                "-hf", "Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
                "-ngl", "99",
                "-c", "65536",
                "-np", "16",
                "--kv-unified",
                "--kv-unified-per-slot", "8192",
                "--cache-type-k", "f16",
                "--cache-type-v", "f16",
                "--cache-ram", "0",
                "--no-cache-idle-slots",
                "--cache-prompt",
                "--no-context-shift",
                "--slot-save-path", str(states) + "/",
                "--metrics",
                "--slots",
                "--verbose",
                "--host", "127.0.0.1",
                "--port", "8080"
            ], stdout=sf, stderr=subprocess.STDOUT)

            meta["startup_s"] = wait_server(server)

            # Fixed warmup before external allocation.
            r = requests.post(URL + "/completion", json={
                "prompt": "Explain what a key-value cache is.",
                "id_slot": 0,
                "n_predict": 32,
                "temperature": 0,
                "stream": False
            }, timeout=120)
            r.raise_for_status()

            r = requests.post(
                URL + "/slots/0?action=erase",
                json={}, timeout=120
            )
            r.raise_for_status()

            snapshot(folder / "gpu_after_warmup.csv")

            if external_mib:
                consumer = subprocess.Popen([
                    sys.executable,
                    str(ROOT / "coding_agent_feasibility/dynamic/"
                        "memory_consumer_probe.py"),
                    "--mib", str(external_mib),
                    "--interval", "1"
                ], stdout=cf, stderr=subprocess.STDOUT)

                meta["consumer_ready"] = wait_consumer(
                    consumer, consumer_log
                )

            # Identical settling period across all conditions.
            time.sleep(2)

            snapshot(folder / "gpu_before_workload.csv")

            cmd = [
                sys.executable,
                str(ROOT / "coding_agent_feasibility/"
                    "phase2_rq1_instrumented.py"),
                "--url", URL,
                "--repo", str(ROOT / "coding-repos/click"),
                "--agents", str(agents),
                "--active-limits", str(agents),
                "--lengths", "4096", "4608", "5120",
                "--pool", "65536",
                "--slots", "16",
                "--inflight", "16",
                "--predict", "64",
                "--tool-delay", "1",
                "--seed", "42",
                "--sample-interval", "0.1",
                "--repeats", "1",
                "--stream",
                "--server-pid", str(server.pid),
                "--server-log", str(server_log),
                "--host-cache-mib", "0",
                "--out", str(folder / "workload")
            ]

            meta["workload_start_wall"] = time.time()
            client = subprocess.Popen(
                cmd, stdout=lf, stderr=subprocess.STDOUT
            )

            start = time.monotonic()

            while client.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError("Server exited during workload")

                if consumer is not None and consumer.poll() is not None:
                    raise RuntimeError("Consumer exited during workload")

                if time.monotonic() - start > a.timeout:
                    raise TimeoutError("Workload timeout")

                time.sleep(0.25)

            meta["workload_end_wall"] = time.time()

            if client.returncode != 0:
                raise RuntimeError("Client failed; inspect client.log")

            if not (folder / "workload/summary.csv").exists():
                raise RuntimeError("Missing workload summary")

            snapshot(folder / "gpu_after_workload.csv")
            meta["status"] = "ok"

    except Exception as e:
        meta["error"] = str(e)
        print(f"FAILED: {e}", flush=True)

    finally:
        stop(client)
        stop(consumer)
        stop(server)

        (folder / "status.json").write_text(
            json.dumps(meta, indent=2)
        )

        print(name, meta["status"], flush=True)
        time.sleep(5)

for config in CONFIGS:
    if not a.only or config[0] in a.only:
        run_case(*config)

print("\nBenchmark finished:", OUT)
