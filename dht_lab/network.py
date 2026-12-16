from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, field

from .config import SimulationConfig


@dataclass
class OverlayNode:
    index: int
    identifier: int
    active: bool = True
    successors: list[int] = field(default_factory=list)
    fingers: list[int] = field(default_factory=list)

    def state_size(self, algorithm: str) -> int:
        size = len(set(self.successors))
        if algorithm == "chord":
            size += len(set(self.fingers))
        return size


class ChordRing:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.space_size = config.space_size
        self.active_ids: list[int] = []
        self.active_set: set[int] = set()
        self.nodes: dict[int, OverlayNode] = {}
        used: set[int] = set()
        for index in range(config.nodes):
            digest = hashlib.sha1(f"chord-node-{index}".encode("ascii")).digest()
            identifier = int.from_bytes(digest[:8], "big") % self.space_size
            while identifier in used:
                identifier = (identifier + 1) % self.space_size
            used.add(identifier)
            node = OverlayNode(index=index, identifier=identifier)
            self.nodes[identifier] = node
            self.active_ids.append(identifier)
            self.active_set.add(identifier)
        self.active_ids.sort()
        self.refresh_all("chord")
        self.refresh_all("ping_pong")

    @property
    def active_count(self) -> int:
        return len(self.active_ids)

    def _at(self, position: int) -> int:
        return self.active_ids[position % len(self.active_ids)]

    def successor(self, identifier: int) -> int:
        return self._at(bisect_left(self.active_ids, identifier))

    def successors_after(self, identifier: int, count: int) -> list[int]:
        position = bisect_right(self.active_ids, identifier)
        return [self._at(position + offset) for offset in range(min(count, len(self.active_ids) - 1))]

    def owners(self, key: int) -> list[int]:
        position = bisect_left(self.active_ids, key)
        return [self._at(position + offset) for offset in range(min(self.config.replication, len(self.active_ids)))]

    def next_active(self, identifier: int, excluded: set[int]) -> int | None:
        position = bisect_right(self.active_ids, identifier)
        for offset in range(len(self.active_ids)):
            candidate = self._at(position + offset)
            if candidate != identifier and candidate not in excluded:
                return candidate
        return None

    def refresh_node(self, identifier: int, algorithm: str) -> None:
        node = self.nodes[identifier]
        node.successors = self.successors_after(identifier, self.config.replication)
        if algorithm == "chord":
            node.fingers = [
                self.successor((identifier + (1 << power)) % self.space_size)
                for power in range(self.config.id_bits)
            ]

    def refresh_all(self, algorithm: str) -> int:
        for identifier in self.active_ids:
            self.refresh_node(identifier, algorithm)
        if algorithm == "chord":
            per_node = self.config.id_bits + self.config.replication
        else:
            per_node = self.config.replication
        return self.active_count * per_node

    def join(self, identifier: int, algorithm: str) -> int:
        if identifier in self.active_set:
            return 0
        insort(self.active_ids, identifier)
        self.active_set.add(identifier)
        self.nodes[identifier].active = True
        self.refresh_node(identifier, algorithm)
        if algorithm == "chord":
            return 2 * self.config.id_bits + self.config.replication
        return 2 * self.config.replication

    def leave(self, identifier: int) -> bool:
        if identifier not in self.active_set:
            return False
        self.active_set.remove(identifier)
        position = bisect_left(self.active_ids, identifier)
        self.active_ids.pop(position)
        self.nodes[identifier].active = False
        return True

    def state_sample(self, algorithm: str) -> list[int]:
        return [self.nodes[identifier].state_size(algorithm) for identifier in self.active_ids]
