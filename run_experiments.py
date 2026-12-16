from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from dht_lab.config import SimulationConfig
from dht_lab.simulator import Simulator

LOOKUP_COLUMNS = [
    "scenario", "algorithm", "seed", "query_id", "time_s", "key", "source",
    "success", "hops", "latency_ms", "messages",
]
RUN_COLUMNS = [
    "scenario", "algorithm", "seed", "requests", "successful", "success_rate_percent",
    "hops_mean", "hops_std", "hops_median", "hops_p95",
    "latency_ms_mean", "latency_ms_std", "latency_ms_median", "latency_ms_p95",
    "messages_mean", "messages_std", "messages_median", "messages_p95",
    "state_size_mean", "state_size_std", "maintenance_messages", "active_node_seconds",
    "maintenance_per_node_s", "recovery_time_s", "recovery_censored",
    "pre_shock_success_percent", "recovery_threshold_percent", "mean_active_nodes",
]
TIMESERIES_COLUMNS = [
    "scenario", "algorithm", "seed", "bin", "time_s", "total", "successful",
    "hops_sum", "latency_ms_sum", "messages_sum", "maintenance_messages", "node_seconds",
]
SCENARIOS = ["stable", "churn", "mass_failure"]
ALGORITHMS = ["chord", "ping_pong"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Запуск экспериментов Chord и ping-pong")
    parser.add_argument("--config", default="configs/variant_61.json")
    parser.add_argument("--seeds", type=int, default=3, help="Число независимых повторов")
    parser.add_argument("--requests", type=int, default=None, help="Переопределить число запросов для проверки")
    parser.add_argument("--output", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seeds < 1:
        raise ValueError("--seeds must be positive")
    config = SimulationConfig.load(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config.save(output / "config_used.json")
    metadata = {
        "base_seed": 61061,
        "seed_step": 1000,
        "repetitions": args.seeds,
        "requests_per_run": args.requests or config.requests,
        "scenarios": SCENARIOS,
        "algorithms": ALGORITHMS,
    }
    with (output / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    run_rows = []
    started = time.perf_counter()
    with (output / "lookups.csv").open("w", newline="", encoding="utf-8") as lookup_file, \
            (output / "timeseries_raw.csv").open("w", newline="", encoding="utf-8") as series_file:
        lookup_writer = csv.writer(lookup_file)
        series_writer = csv.writer(series_file)
        lookup_writer.writerow(LOOKUP_COLUMNS)
        series_writer.writerow(TIMESERIES_COLUMNS)
        for repetition in range(args.seeds):
            base_seed = 61061 + repetition * 1000
            for scenario_index, scenario in enumerate(SCENARIOS):
                for algorithm in ALGORITHMS:
                    seed = base_seed + scenario_index * 10
                    run_started = time.perf_counter()
                    result = Simulator(scenario, algorithm, seed, config, args.requests).run()
                    lookup_writer.writerows(result.lookups)
                    series_writer.writerows(result.timeseries)
                    run_rows.append(result.run_metrics)
                    metrics = result.run_metrics
                    elapsed = time.perf_counter() - run_started
                    print(
                        f"[{len(run_rows):02d}/{args.seeds * 6}] {scenario:12s} {algorithm:9s} "
                        f"seed={seed} success={metrics['success_rate_percent']:.3f}% "
                        f"hops={metrics['hops_mean']:.2f} time={elapsed:.1f}s",
                        flush=True,
                    )

    with (output / "run_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS)
        writer.writeheader()
        writer.writerows(run_rows)
    print(f"Готово: {len(run_rows)} запусков, {time.perf_counter() - started:.1f}s. Результаты: {output}")


if __name__ == "__main__":
    main()
