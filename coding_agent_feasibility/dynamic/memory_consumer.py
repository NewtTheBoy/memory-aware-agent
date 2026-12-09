import argparse
import subprocess
import time
import torch

p = argparse.ArgumentParser()
p.add_argument("--mib", type=int, default=3072)
p.add_argument("--hold", type=int, default=20)
a = p.parse_args()

def gpu_status():
    subprocess.run([
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv"
    ], check=True)

print("=== Before Allocation ===", flush=True)
gpu_status()

try:
    start = time.perf_counter()

    tensor = torch.empty(
        a.mib * 1024**2,
        dtype=torch.uint8,
        device="cuda"
    )
    tensor.fill_(1)
    torch.cuda.synchronize()

    print("Allocation: SUCCESS", flush=True)
    print(f"Allocated: {a.mib} MiB", flush=True)
    print(f"Elapsed: {time.perf_counter()-start:.3f}s",
          flush=True)

    print("=== After Allocation ===", flush=True)
    gpu_status()

    print(f"Holding memory for {a.hold}s", flush=True)
    time.sleep(a.hold)

    del tensor
    torch.cuda.empty_cache()

except torch.cuda.OutOfMemoryError as e:
    print("Allocation: FAILED (CUDA OOM)", flush=True)
    print(e)
    raise SystemExit(1)

print("=== After Release ===", flush=True)
gpu_status()
