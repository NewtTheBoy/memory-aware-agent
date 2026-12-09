import argparse
import json
import time
import torch

p = argparse.ArgumentParser()
p.add_argument("--mib", type=int, required=True)
p.add_argument("--interval", type=float, default=1.0)
a = p.parse_args()

def emit(event, **kwargs):
    print(json.dumps({
        "event": event,
        "wall_time": time.time(),
        **kwargs
    }), flush=True)

try:
    start = time.perf_counter()

    tensor = torch.empty(
        a.mib * 1024**2,
        dtype=torch.uint8,
        device="cuda"
    )

    tensor.fill_(1)
    torch.cuda.synchronize()

    emit(
        "ready",
        allocated_mib=a.mib,
        allocation_s=time.perf_counter() - start
    )

    while True:
        time.sleep(a.interval)

        start = time.perf_counter()

        # In-place read and write, without a second large allocation.
        tensor.add_(1)
        torch.cuda.synchronize()

        emit(
            "access",
            access_ms=(time.perf_counter() - start) * 1000
        )

except torch.cuda.OutOfMemoryError as e:
    emit("oom", error=str(e))
    raise SystemExit(1)
