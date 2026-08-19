"""Fail fast when a Slurm GPU allocation is unavailable or contaminated."""

from __future__ import annotations

import argparse
import json
from typing import Any


def inspect_cuda_allocation(
    *,
    minimum_devices: int = 2,
    maximum_initial_used_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Initialize every visible GPU and reject inaccessible or busy devices."""

    import torch

    count = int(torch.cuda.device_count())
    if count < minimum_devices:
        raise RuntimeError(
            f"CUDA preflight requires at least {minimum_devices} visible GPUs; found {count}"
        )
    devices: list[dict[str, Any]] = []
    for index in range(count):
        try:
            torch.cuda.set_device(index)
            probe = torch.empty(1, device=f"cuda:{index}")
            del probe
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            torch.cuda.synchronize(index)
        except Exception as error:
            raise RuntimeError(
                f"CUDA preflight could not initialize visible GPU {index}; "
                "the allocated device may be busy, unhealthy, or outside the job cgroup: "
                f"{type(error).__name__}: {error}"
            ) from error
        used_bytes = int(total_bytes - free_bytes)
        devices.append(
            {
                "visible_index": index,
                "name": torch.cuda.get_device_name(index),
                "total_bytes": int(total_bytes),
                "free_bytes": int(free_bytes),
                "used_bytes": used_bytes,
            }
        )
        if used_bytes > maximum_initial_used_bytes:
            raise RuntimeError(
                f"CUDA preflight found {used_bytes / 1024**3:.2f} GiB already used "
                f"on visible GPU {index}; maximum allowed before calibration is "
                f"{maximum_initial_used_bytes / 1024**3:.2f} GiB"
            )
    return {"status": "ready", "device_count": count, "devices": devices}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-devices", type=int, default=2)
    parser.add_argument(
        "--maximum-initial-used-gib",
        type=float,
        default=2.0,
    )
    args = parser.parse_args()
    result = inspect_cuda_allocation(
        minimum_devices=args.minimum_devices,
        maximum_initial_used_bytes=int(args.maximum_initial_used_gib * 1024**3),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
