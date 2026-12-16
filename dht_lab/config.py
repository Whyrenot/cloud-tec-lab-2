from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    student: str
    variant: int
    algorithm: str
    nodes: int
    failure_percent: float
    requests: int
    id_bits: int = 16
    replication: int = 4
    duration_s: float = 900.0
    stable_warmup_s: float = 60.0
    churn_warmup_s: float = 300.0
    stabilization_interval_s: float = 5.0
    mean_lifetime_s: float = 420.0
    mean_repair_s: float = 30.0
    mass_rejoin_delay_s: float = 120.0
    lookup_timeout_s: float = 8.0
    failed_message_timeout_s: float = 0.05
    min_link_delay_s: float = 0.002
    max_link_delay_s: float = 0.008
    bin_width_s: float = 5.0
    recovery_window_s: float = 120.0
    recovery_sustained_bins: int = 3

    @classmethod
    def load(cls, path: str | Path) -> "SimulationConfig":
        with Path(path).open(encoding="utf-8") as handle:
            return cls(**json.load(handle))

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    @property
    def space_size(self) -> int:
        return 1 << self.id_bits

    @property
    def mass_failure_count(self) -> int:
        return round(self.nodes * self.failure_percent / 100.0)

    @property
    def bin_count(self) -> int:
        return round(self.duration_s / self.bin_width_s)
