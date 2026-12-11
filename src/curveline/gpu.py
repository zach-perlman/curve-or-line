"""One shared GPU: what nvidia-smi says about it, and the memory budget a job spec declares (JobSpec.gpu_gb).

Units are GiB, as nvidia-smi (MiB / 1024) and torch report them; an H200 shows about 140 GiB.
Nothing here initialises CUDA in the calling process (nvidia-smi only), so a process that only drives vLLM, or a CPU
stage, holds no GPU memory of its own.

How a declared budget is used (src/curveline/lanes.py starts jobs side by side):
- run.py puts spec.gpu_gb into the environment (ENV_GPU_GB), where sample.run_vllm reads it: vLLM's
  gpu_memory_utilization is gpu_gb / the card's total, so a vLLM job takes exactly what it declared.
- Under the lanes runner (ENV_ENFORCE=1) run.py also caps the job's torch allocator at gpu_gb - CONTEXT_GB, so a job
  that outgrows its declaration fails with its own out-of-memory error instead of pushing a neighbour out.
- Every torch job runs with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (alloc_env: run.py, the lanes runner's
  GPU jobs, explore kernels; a value already set is kept): batches of changing shapes (lengths, halved retries) then
  grow segments in place instead of fragmenting the cache into blocks no later batch fits. The per-process cap above
  is the allocator's own limit, which applies to expandable segments too (the day-1 memory probe checks that it still
  raises at the cap). vLLM gets the variable removed (vllm_env): it manages its own pool, and its sleep-mode allocator
  refuses expandable segments.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

MAX_GB = 141.0  # one H200: the most any job may declare
CONTEXT_GB = 1.0  # CUDA context and other memory a torch process holds outside its allocator
ENV_GPU_GB = "CURVELINE_GPU_GB"  # the running job's declared budget (set by run.py)
ENV_ENFORCE = "CURVELINE_ENFORCE_GPU_GB"  # "1": cap the job's torch allocator at its budget (set by lanes.py)
VLLM_DEFAULT = 0.85  # vLLM's share of the card when the job declares no budget (it then runs alone)
ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"
EXPANDABLE = "expandable_segments:True"


@dataclass(frozen=True)
class Card:
    name: str
    total_gb: float
    free_gb: float
    used_gb: float


def query() -> Card | None:
    """The first GPU as nvidia-smi reports it, or None when there is no GPU or no nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        return None
    name, total, free, used = (s.strip() for s in lines[0].split(","))
    return Card(name, float(total) / 1024, float(free) / 1024, float(used) / 1024)


def declared_gb() -> float | None:
    """The running job's declared budget (ENV_GPU_GB), or None."""
    raw = os.environ.get(ENV_GPU_GB, "").strip()
    return float(raw) if raw else None


def vllm_utilization(card: Card | None = None) -> float:
    """vLLM's gpu_memory_utilization (a share of the card's total memory) for the running job: its declared gpu_gb over
    the card's total, else VLLM_DEFAULT. vLLM refuses to start unless that much is free, so a vLLM job never takes
    more than it declared."""
    gb = declared_gb()
    if gb is None or gb <= 0:
        return VLLM_DEFAULT
    card = card if card is not None else query()
    total = card.total_gb if card is not None else MAX_GB
    return round(min(0.95, gb / total), 3)


def room_gb() -> float | None:
    """GiB this process may still allocate under its declared budget (gpu_gb - CONTEXT_GB - what torch holds now), or
    None when the job declares none. Size batches from this, not from torch.cuda.mem_get_info(), which sees the whole
    card: memory a neighbour has declared but not yet allocated looks free there."""
    gb = declared_gb()
    if gb is None or gb <= 0:
        return None
    import torch

    held = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_initialized() else 0.0
    return max(0.0, gb - CONTEXT_GB - held)


def cap_torch_memory(gpu_gb: float, total_gb: float | None = None) -> float | None:
    """Cap this process's torch allocator at gpu_gb - CONTEXT_GB of the card, applied when CUDA first initialises (a
    process that never touches CUDA holds nothing). Returns the fraction, or None when torch has no lazy-init hook."""
    import torch

    lazy = getattr(torch.cuda, "_lazy_call", None)
    if lazy is None:
        return None
    if total_gb is None:
        card = query()
        total_gb = card.total_gb if card is not None else MAX_GB
    fraction = min(1.0, max(0.01, (gpu_gb - CONTEXT_GB) / total_gb))
    lazy(lambda: torch.cuda.set_per_process_memory_fraction(fraction, 0))
    return fraction


def alloc_env(env: dict[str, str]) -> dict[str, str]:
    """env with PYTORCH_CUDA_ALLOC_CONF set to expandable segments unless it holds a value already (module docstring).
    Read when CUDA first initialises, so set it before that (a child's environment, or os.environ early)."""
    return env if env.get(ALLOC_CONF) else {**env, ALLOC_CONF: EXPANDABLE}


def vllm_env(env: dict[str, str]) -> dict[str, str]:
    """env for a vLLM process: without PYTORCH_CUDA_ALLOC_CONF (module docstring)."""
    return {k: v for k, v in env.items() if k != ALLOC_CONF}
