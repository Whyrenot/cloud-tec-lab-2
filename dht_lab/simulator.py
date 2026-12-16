from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .network import ChordRing


@dataclass
class QueryTrace:
    times: list[float]
    keys: list[int]
    source_positions: list[int]


@dataclass
class SimulationResult:
    scenario: str
    algorithm: str
    seed: int
    lookups: list[tuple]
    run_metrics: dict
    timeseries: list[tuple]


class Simulator:
    def __init__(self, scenario: str, algorithm: str, seed: int, config: SimulationConfig, requests: int | None = None):
        if scenario not in {"stable", "churn", "mass_failure"}:
            raise ValueError(f"Unknown scenario: {scenario}")
        if algorithm not in {"chord", "ping_pong"}:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        self.scenario = scenario
        self.algorithm = algorithm
        self.seed = seed
        self.config = config
        self.requests = requests or config.requests
        self.ring = ChordRing(config)
        self.churn_rng = random.Random(seed + 101)
        self.mass_rng = random.Random(seed + 202)
        self.delay_rng = random.Random(seed + 303)
        self.warmup = config.churn_warmup_s if scenario == "churn" else config.stable_warmup_s
        self.end_time = self.warmup + config.duration_s
        self.trace = self._make_trace(seed + 404)
        self.shock_time = self.warmup + config.duration_s / 2.0
        self.has_churn = scenario == "churn"
        self.has_mass_failure = scenario in {"churn", "mass_failure"}
        self.events: list[tuple] = []
        self.sequence = 0
        self.bins = config.bin_count
        self.bin_total = np.zeros(self.bins, dtype=np.int64)
        self.bin_success = np.zeros(self.bins, dtype=np.int64)
        self.bin_hops = np.zeros(self.bins, dtype=np.int64)
        self.bin_messages = np.zeros(self.bins, dtype=np.int64)
        self.bin_maintenance = np.zeros(self.bins, dtype=np.int64)
        self.bin_latency = np.zeros(self.bins, dtype=np.float64)
        self.bin_node_seconds = np.zeros(self.bins, dtype=np.float64)
        self.total_node_seconds = 0.0
        self.total_maintenance = 0
        self.state_values: list[int] = []
        self.last_time = 0.0

    def _make_trace(self, seed: int) -> QueryTrace:
        rng = random.Random(seed)
        times = sorted(self.warmup + rng.random() * self.config.duration_s for _ in range(self.requests))
        keys = [rng.getrandbits(self.config.id_bits) for _ in range(self.requests)]
        positions = [rng.randrange(self.config.nodes) for _ in range(self.requests)]
        return QueryTrace(times=times, keys=keys, source_positions=positions)

    def _schedule(self, time: float, priority: int, kind: str, value: int | None = None) -> None:
        self.sequence += 1
        heapq.heappush(self.events, (time, priority, self.sequence, kind, value))

    def _prepare_events(self) -> None:
        if self.has_churn:
            for identifier in self.ring.active_ids:
                self._schedule(self.churn_rng.expovariate(1.0 / self.config.mean_lifetime_s), 0, "down", identifier)
        if self.has_mass_failure:
            self._schedule(self.shock_time, 0, "mass", None)
        for query_id, time in enumerate(self.trace.times):
            self._schedule(time, 1, "query", query_id)
        time = self.config.stabilization_interval_s
        while time <= self.end_time:
            self._schedule(time, 3, "stabilize", None)
            time += self.config.stabilization_interval_s
        time = 60.0
        while time <= self.end_time:
            self._schedule(time, 2, "sample", None)
            time += 60.0

    def _integrate(self, start: float, end: float) -> None:
        left = max(start, self.warmup)
        right = min(end, self.end_time)
        if right <= left:
            return
        active = self.ring.active_count
        while left < right:
            relative = left - self.warmup
            index = min(int(relative / self.config.bin_width_s), self.bins - 1)
            boundary = self.warmup + (index + 1) * self.config.bin_width_s
            segment_end = min(right, boundary)
            duration = segment_end - left
            self.bin_node_seconds[index] += active * duration
            self.total_node_seconds += active * duration
            left = segment_end

    def _record_maintenance(self, time: float, count: int) -> None:
        if count <= 0 or not (self.warmup <= time < self.end_time):
            return
        index = min(int((time - self.warmup) / self.config.bin_width_s), self.bins - 1)
        self.bin_maintenance[index] += count
        self.total_maintenance += count

    def _delay(self) -> float:
        return self.delay_rng.uniform(self.config.min_link_delay_s, self.config.max_link_delay_s)

    def _lookup(self, source: int, key: int) -> tuple[bool, int, float, int]:
        owners_list = self.ring.owners(key)
        owners = set(owners_list)
        target = owners_list[0]
        current = source
        visited = {current}
        failed: set[int] = set()
        hops = 0
        messages = 0
        latency = 0.0

        while True:
            if current in owners:
                messages += 1
                latency += self._delay()
                return latency <= self.config.lookup_timeout_s, hops, latency, messages
            if latency > self.config.lookup_timeout_s or len(visited) >= self.ring.active_count + 1:
                return False, hops, latency, messages

            candidate: int | None = None
            node = self.ring.nodes[current]
            if self.algorithm == "chord":
                target_distance = (target - current) % self.config.space_size
                choices: list[tuple[int, int]] = []
                for option in set(node.fingers + node.successors):
                    if option == current or option in visited or option in failed:
                        continue
                    distance = (option - current) % self.config.space_size
                    if 0 < distance <= target_distance:
                        choices.append((distance, option))
                if choices:
                    candidate = max(choices)[1]
            if candidate is None:
                for option in node.successors:
                    if option != current and option not in visited and option not in failed:
                        candidate = option
                        break
            if candidate is None:
                candidate = self.ring.next_active(current, visited | failed)
            if candidate is None:
                return False, hops, latency, messages

            messages += 1
            if candidate not in self.ring.active_set:
                failed.add(candidate)
                latency += self.config.failed_message_timeout_s
            else:
                hops += 1
                latency += self._delay()
                current = candidate
                visited.add(current)

    def _record_query(self, query_id: int, time: float) -> tuple:
        source = self.ring.active_ids[self.trace.source_positions[query_id] % self.ring.active_count]
        key = self.trace.keys[query_id]
        success, hops, latency, messages = self._lookup(source, key)
        index = min(int((time - self.warmup) / self.config.bin_width_s), self.bins - 1)
        self.bin_total[index] += 1
        if success:
            self.bin_success[index] += 1
            self.bin_hops[index] += hops
            self.bin_messages[index] += messages
            self.bin_latency[index] += latency
        return (
            self.scenario,
            self.algorithm,
            self.seed,
            query_id,
            time - self.warmup,
            key,
            source,
            int(success),
            hops,
            latency * 1000.0,
            messages,
        )

    def _recovery_time(self) -> tuple[float | None, bool, float, float]:
        if not self.has_mass_failure:
            return None, False, math.nan, math.nan
        rates = np.divide(
            self.bin_success,
            self.bin_total,
            out=np.zeros(self.bins, dtype=np.float64),
            where=self.bin_total > 0,
        )
        shock_relative = self.shock_time - self.warmup
        shock_index = int(shock_relative / self.config.bin_width_s)
        pre_bins = int(self.config.recovery_window_s / self.config.bin_width_s)
        baseline = float(np.mean(rates[max(0, shock_index - pre_bins):shock_index]))
        threshold = 0.95 * baseline
        sustained = self.config.recovery_sustained_bins
        for index in range(shock_index, self.bins - sustained + 1):
            window = rates[index:index + sustained]
            counts = self.bin_total[index:index + sustained]
            if np.all(counts > 0) and np.all(window >= threshold):
                return max(0.0, index * self.config.bin_width_s - shock_relative), False, baseline, threshold
        return None, True, baseline, threshold

    def _distribution(self, values: np.ndarray, prefix: str, metrics: dict) -> None:
        if values.size:
            metrics[f"{prefix}_mean"] = float(np.mean(values))
            metrics[f"{prefix}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            metrics[f"{prefix}_median"] = float(np.median(values))
            metrics[f"{prefix}_p95"] = float(np.percentile(values, 95))
        else:
            metrics[f"{prefix}_mean"] = math.nan
            metrics[f"{prefix}_std"] = math.nan
            metrics[f"{prefix}_median"] = math.nan
            metrics[f"{prefix}_p95"] = math.nan

    def _run_metrics(self, lookups: list[tuple]) -> dict:
        successful = [row for row in lookups if row[7]]
        hops = np.asarray([row[8] for row in successful], dtype=np.float64)
        latencies = np.asarray([row[9] for row in successful], dtype=np.float64)
        messages = np.asarray([row[10] for row in successful], dtype=np.float64)
        recovery, censored, baseline, threshold = self._recovery_time()
        metrics = {
            "scenario": self.scenario,
            "algorithm": self.algorithm,
            "seed": self.seed,
            "requests": len(lookups),
            "successful": len(successful),
            "success_rate_percent": 100.0 * len(successful) / len(lookups),
            "maintenance_messages": self.total_maintenance,
            "active_node_seconds": self.total_node_seconds,
            "maintenance_per_node_s": self.total_maintenance / self.total_node_seconds,
            "state_size_mean": float(np.mean(self.state_values)) if self.state_values else math.nan,
            "state_size_std": float(np.std(self.state_values, ddof=1)) if len(self.state_values) > 1 else 0.0,
            "recovery_time_s": recovery,
            "recovery_censored": censored,
            "pre_shock_success_percent": 100.0 * baseline,
            "recovery_threshold_percent": 100.0 * threshold,
            "mean_active_nodes": self.total_node_seconds / self.config.duration_s,
        }
        self._distribution(hops, "hops", metrics)
        self._distribution(latencies, "latency_ms", metrics)
        self._distribution(messages, "messages", metrics)
        return metrics

    def run(self) -> SimulationResult:
        self._prepare_events()
        lookups: list[tuple] = []
        while self.events:
            time, _, _, kind, value = heapq.heappop(self.events)
            if time > self.end_time:
                break
            self._integrate(self.last_time, time)
            self.last_time = time

            if kind == "down":
                if self.ring.leave(value):
                    repair = self.churn_rng.expovariate(1.0 / self.config.mean_repair_s)
                    self._schedule(time + repair, 0, "rejoin", value)
            elif kind == "rejoin":
                joined = self.ring.join(value, self.algorithm)
                if joined:
                    self._record_maintenance(time, joined)
                    if self.has_churn:
                        lifetime = self.churn_rng.expovariate(1.0 / self.config.mean_lifetime_s)
                        self._schedule(time + lifetime, 0, "down", value)
            elif kind == "mass":
                victims = self.mass_rng.sample(self.ring.active_ids, self.config.mass_failure_count)
                for identifier in victims:
                    self.ring.leave(identifier)
                    self._schedule(time + self.config.mass_rejoin_delay_s, 0, "rejoin", identifier)
            elif kind == "stabilize":
                messages = self.ring.refresh_all(self.algorithm)
                self._record_maintenance(time, messages)
            elif kind == "sample":
                if self.warmup <= time < self.end_time:
                    self.state_values.extend(self.ring.state_sample(self.algorithm))
            elif kind == "query":
                lookups.append(self._record_query(value, time))

        self._integrate(self.last_time, self.end_time)
        run_metrics = self._run_metrics(lookups)
        timeseries = []
        for index in range(self.bins):
            timeseries.append((
                self.scenario,
                self.algorithm,
                self.seed,
                index,
                index * self.config.bin_width_s,
                int(self.bin_total[index]),
                int(self.bin_success[index]),
                int(self.bin_hops[index]),
                float(self.bin_latency[index] * 1000.0),
                int(self.bin_messages[index]),
                int(self.bin_maintenance[index]),
                float(self.bin_node_seconds[index]),
            ))
        return SimulationResult(
            scenario=self.scenario,
            algorithm=self.algorithm,
            seed=self.seed,
            lookups=lookups,
            run_metrics=run_metrics,
            timeseries=timeseries,
        )
