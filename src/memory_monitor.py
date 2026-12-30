"""Continuous CPU, system RAM, swap, and GPU VRAM telemetry for Drama 3 inference."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, asdict
import psutil


@dataclass
class MemorySnapshot:
    timestamp: float
    label: str
    cpu_percent: float
    ram_total_mib: float
    ram_used_mib: float
    ram_available_mib: float
    swap_used_mib: float
    proc_rss_mib: float
    gpu_allocated_mib: float
    gpu_reserved_mib: float
    gpu_max_allocated_mib: float
    gpu_free_mib: float
    gpu_total_mib: float


class MemoryMonitor:
    """Tracks host RAM, swap, CPU, and PyTorch CUDA VRAM with an OOM safety guard."""

    def __init__(self, min_available_ram_mib: float = 800.0) -> None:
        self.process = psutil.Process(os.getpid())
        self.min_available_ram_mib = min_available_ram_mib
        self.snapshots: list[MemorySnapshot] = []
        # Prime cpu_percent
        psutil.cpu_percent(interval=None)

    def sample(self, label: str = "") -> MemorySnapshot:
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        rss_mib = self.process.memory_info().rss / (1024 ** 2)
        ram_avail_mib = vm.available / (1024 ** 2)

        gpu_alloc = gpu_res = gpu_max = gpu_free = gpu_total = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                gpu_alloc = torch.cuda.memory_allocated(0) / (1024 ** 2)
                gpu_res = torch.cuda.memory_reserved(0) / (1024 ** 2)
                gpu_max = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                free_b, total_b = torch.cuda.mem_get_info(0)
                gpu_free = free_b / (1024 ** 2)
                gpu_total = total_b / (1024 ** 2)
        except Exception:
            pass

        snap = MemorySnapshot(
            timestamp=time.time(),
            label=label,
            cpu_percent=psutil.cpu_percent(interval=None),
            ram_total_mib=vm.total / (1024 ** 2),
            ram_used_mib=vm.used / (1024 ** 2),
            ram_available_mib=ram_avail_mib,
            swap_used_mib=sw.used / (1024 ** 2),
            proc_rss_mib=rss_mib,
            gpu_allocated_mib=gpu_alloc,
            gpu_reserved_mib=gpu_res,
            gpu_max_allocated_mib=gpu_max,
            gpu_free_mib=gpu_free,
            gpu_total_mib=gpu_total,
        )
        self.snapshots.append(snap)
        return snap

    def check_safety(self, label: str = "") -> MemorySnapshot:
        snap = self.sample(label)
        if snap.ram_available_mib < self.min_available_ram_mib:
            raise MemoryError(
                f"RAM safety threshold breached at {label!r}: "
                f"available={snap.ram_available_mib:.1f} MiB < "
                f"{self.min_available_ram_mib:.1f} MiB"
            )
        return snap

    def summary(self) -> dict[str, float]:
        if not self.snapshots:
            return {}
        return {
            "peak_gpu_allocated_mib": max(s.gpu_allocated_mib for s in self.snapshots),
            "peak_gpu_reserved_mib": max(s.gpu_reserved_mib for s in self.snapshots),
            "peak_gpu_max_allocated_mib": max(s.gpu_max_allocated_mib for s in self.snapshots),
            "peak_proc_rss_mib": max(s.proc_rss_mib for s in self.snapshots),
            "min_ram_available_mib": min(s.ram_available_mib for s in self.snapshots),
            "peak_swap_used_mib": max(s.swap_used_mib for s in self.snapshots),
            "avg_cpu_percent": sum(s.cpu_percent for s in self.snapshots) / len(self.snapshots),
        }

    def to_dicts(self) -> list[dict]:
        return [asdict(s) for s in self.snapshots]
