#!/usr/bin/env python
"""Step 0 for ROICaT, run with oll_roicat_env's python on a GPU node: can the
environment import roicat and torch, see a GPU, and find the ROInet weights?
Exits non-zero if anything is missing. Writes nothing.

  sbatch tracking/slurm/roicat_smoke.sbatch
"""
import os
import sys
from pathlib import Path

ok = True


def check(name, fn):
    global ok
    try:
        msg = fn()
        print(f"[ok]   {name}: {msg}")
    except Exception as e:
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def _roicat():
    import inspect
    import roicat
    sig = inspect.signature(roicat.util.set_random_seed)
    if "seed" not in sig.parameters:
        raise RuntimeError(f"roicat.util.set_random_seed{sig} takes no seed (oll_roicat.py --seed needs it)")
    seed = roicat.util.set_random_seed(seed=0, deterministic=False)
    return f"{roicat.__version__}; set_random_seed{sig} -> {seed}"


def _torch():
    import torch
    cuda = torch.cuda.is_available()
    dev = torch.cuda.get_device_name(0) if cuda else "none"
    if not cuda:
        raise RuntimeError(f"torch {torch.__version__}: CUDA not available")
    import time
    # Real work on the GPU: the same matrix products timed on GPU and CPU
    a = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    gpu_s = (time.time() - t0) / 20
    c = a.cpu()
    t0 = time.time()
    _ = c @ c
    cpu_s = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2 ** 20
    del b
    return (f"torch {torch.__version__}, CUDA {torch.version.cuda}, {dev}; 4096^2 matmul GPU {1e3 * gpu_s:.1f} ms "
            f"({2 * 4096 ** 3 / gpu_s / 1e12:.1f} TFLOP/s) vs CPU {1e3 * cpu_s:.0f} ms -> {cpu_s / gpu_s:.0f}x; "
            f"peak GPU memory {mem:.0f} MiB")


def _weights():
    d = Path(os.environ.get("ROICAT_MODEL_DIR", Path.home() / ".roicat" / "models"))
    files = sorted(p.name for p in d.iterdir()) if d.exists() else []
    if not files:
        raise FileNotFoundError(f"no files in {d}")
    return f"{d}: {files}"


def _deps():
    import numpy, scipy, sklearn  # noqa: F401
    out = [f"numpy {numpy.__version__}", f"scipy {scipy.__version__}"]
    try:
        import kornia
        out.append(f"kornia {kornia.__version__}")
    except ImportError:
        out.append("kornia missing (needed by DISK_LightGlue)")
    return ", ".join(out)


check("python", lambda: sys.version.split()[0] + " " + sys.executable)
check("roicat", _roicat)
check("torch/GPU", _torch)
check("ROInet weights", _weights)
check("dependencies", _deps)
print("SMOKE TEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
