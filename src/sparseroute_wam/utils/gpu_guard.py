"""Hard per-process CUDA memory budget enforcement."""

from __future__ import annotations

from dataclasses import dataclass

import torch


GIB = 1024 ** 3


@dataclass
class GPUMemoryGuard:
    cap_gib: float = 50.0
    warning_gib: float = 48.0
    device: int = 0

    def configure(self) -> None:
        if not torch.cuda.is_available():
            return
        total = torch.cuda.get_device_properties(self.device).total_memory
        fraction = min((self.cap_gib * GIB) / total, 1.0)
        torch.cuda.set_per_process_memory_fraction(fraction, self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def check(self, label: str) -> dict[str, float | str]:
        if not torch.cuda.is_available():
            return {"label": label, "allocated_gib": 0.0, "reserved_gib": 0.0, "peak_gib": 0.0}
        allocated = torch.cuda.memory_allocated(self.device) / GIB
        reserved = torch.cuda.memory_reserved(self.device) / GIB
        peak = torch.cuda.max_memory_allocated(self.device) / GIB
        if max(allocated, reserved, peak) >= self.cap_gib:
            raise RuntimeError(
                f"GPU memory cap exceeded at {label}: allocated={allocated:.2f}GiB "
                f"reserved={reserved:.2f}GiB peak={peak:.2f}GiB cap={self.cap_gib:.2f}GiB"
            )
        status = "warning" if max(allocated, reserved, peak) >= self.warning_gib else "ok"
        return {
            "label": label,
            "status": status,
            "allocated_gib": allocated,
            "reserved_gib": reserved,
            "peak_gib": peak,
        }

