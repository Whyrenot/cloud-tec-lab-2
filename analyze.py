from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIO_NAMES = {
    "stable": "Стабильная сеть",
    "churn": "Churn + массовый отказ",
    "mass_failure": "Массовый отказ",
}
ALGORITHM_NAMES = {"chord": "Chord", "ping_pong": "ping-pong"}
COLORS = {"chord": "#2166ac", "ping_pong": "#b2182b"}
SCENARIOS = list(SCENARIO_NAMES)
ALGORITHMS = list(ALGORITHM_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Анализ и визуализация результатов")
    parser.add_argument("--results", default="results")
    return parser.parse_args()


def distribution(values: pd.Series, prefix: str) -> dict:
    return {
        f"{prefix}_mean": values.mean(),
        f"{prefix}_std": values.std(),
        f"{prefix}_median": values.median(),
        f"{prefix}_p95": values.quantile(0.95),
    }


def build_summary(lookups: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in SCENARIOS:
        for algorithm in ALGORITHMS:
            group = lookups[(lookups.scenario == scenario) & (lookups.algorithm == algorithm)]
            successful = group[group.success == 1]
            run_group = runs[(runs.scenario == scenario) & (runs.algorithm == algorithm)]
            row = {
                "scenario": scenario,
                "algorithm": algorithm,
                "requests": int(len(group)),
                "successful": int(len(successful)),
                "success_rate_percent": 100.0 * len(successful) / len(group),
                "state_size_mean": run_group.state_size_mean.mean(),
                "state_size_std": run_group.state_size_std.mean(),
                "maintenance_per_node_s": run_group.maintenance_per_node_s.mean(),
                "maintenance_std_across_runs": run_group.maintenance_per_node_s.std(),
                "recovery_time_s": run_group.recovery_time_s.mean(),
                "recovery_censored_runs": int(run_group.recovery_censored.sum()),
                "mean_active_nodes": run_group.mean_active_nodes.mean(),
            }
            row.update(distribution(successful.hops, "hops"))
            row.update(distribution(successful.latency_ms, "latency_ms"))
            row.update(distribution(successful.messages, "messages"))
            rows.append(row)
    columns = [
        "scenario", "algorithm", "requests", "successful", "success_rate_percent",
        "hops_mean", "hops_std", "hops_median", "hops_p95",
        "latency_ms_mean", "latency_ms_std", "latency_ms_median", "latency_ms_p95",
        "messages_mean", "messages_std", "messages_median", "messages_p95",
        "state_size_mean", "state_size_std", "maintenance_per_node_s",
        "maintenance_std_across_runs", "recovery_time_s", "recovery_censored_runs",
        "mean_active_nodes",
    ]
    return pd.DataFrame(rows)[columns]


def build_timeseries(raw: pd.DataFrame, bin_width: float, repetitions: int) -> pd.DataFrame:
    sums = raw.groupby(["scenario", "algorithm", "bin", "time_s"], as_index=False).sum(numeric_only=True)
    sums["success_rate_percent"] = 100.0 * sums.successful / sums.total
    sums["hops_mean"] = sums.hops_sum / sums.successful.replace(0, np.nan)
    sums["latency_ms_mean"] = sums.latency_ms_sum / sums.successful.replace(0, np.nan)
    sums["messages_mean"] = sums.messages_sum / sums.successful.replace(0, np.nan)
    sums["maintenance_per_node_s"] = sums.maintenance_messages / sums.node_seconds
    sums["active_nodes"] = sums.node_seconds / (bin_width * repetitions)
    return sums


def annotate_bars(axis: plt.Axes, bars, fmt: str = "{:.2f}") -> None:
    for bar in bars:
        value = bar.get_height()
        if np.isfinite(value):
            axis.annotate(
                fmt.format(value),
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )


def comparison_bars(summary: pd.DataFrame, scenario: str, metrics: list[tuple], filename: Path, title: str) -> None:
    rows = summary[summary.scenario == scenario].set_index("algorithm")
    columns = 2
    rows_count = int(np.ceil(len(metrics) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(11, 3.5 * rows_count))
    axes = np.asarray(axes).reshape(-1)
    x = np.arange(2)
    width = 0.36
    for axis, (column, label, scale, fmt) in zip(axes, metrics):
        for index, algorithm in enumerate(ALGORITHMS):
            value = rows.loc[algorithm, column] * scale
            bar = axis.bar(index * 0 + x[index] * width, value, width=width, color=COLORS[algorithm], label=ALGORITHM_NAMES[algorithm])
            annotate_bars(axis, bar, fmt)
        axis.set_title(label)
        axis.set_xticks([0, width], [ALGORITHM_NAMES[a] for a in ALGORITHMS])
        axis.grid(axis="y", alpha=0.25)
        axis.margins(y=0.16)
        if column == "recovery_time_s" and rows[column].fillna(0).max() == 0:
            axis.set_ylim(0, 1)
    for axis in axes[len(metrics):]:
        axis.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_hop_distributions(lookups: pd.DataFrame, filename: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(61)
    for axis, algorithm in zip(axes, ALGORITHMS):
        data = []
        for scenario in SCENARIOS:
            values = lookups[
                (lookups.scenario == scenario)
                & (lookups.algorithm == algorithm)
                & (lookups.success == 1)
            ].hops.to_numpy()
            if len(values) > 7000:
                values = rng.choice(values, 7000, replace=False)
            data.append(values)
        axis.boxplot(data, tick_labels=[SCENARIO_NAMES[s] for s in SCENARIOS], showfliers=False, whis=(5, 95))
        axis.set_title(ALGORITHM_NAMES[algorithm])
        axis.set_ylabel("Hop Count, успешные пересылки")
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=12)
    fig.suptitle("Распределение числа хопов; усы показывают 5–95 процентили")
    fig.tight_layout()
    fig.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(series: pd.DataFrame, scenario: str, filename: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    metrics = [
        ("success_rate_percent", "Success Rate, %", False),
        ("hops_mean", "Средний Hop Count", True),
        ("latency_ms_mean", "Lookup Latency, мс", True),
        ("messages_mean", "Messages per Lookup", True),
        ("maintenance_per_node_s", "Maintenance, сообщ./узел/с", False),
        ("active_nodes", "Активные узлы", False),
    ]
    for axis, (column, label, logarithmic) in zip(axes.reshape(-1), metrics):
        for algorithm in ALGORITHMS:
            group = series[(series.scenario == scenario) & (series.algorithm == algorithm)]
            axis.plot(group.time_s / 60.0, group[column], color=COLORS[algorithm], linewidth=1.5, label=ALGORITHM_NAMES[algorithm])
        axis.axvline(7.5, color="black", linestyle="--", linewidth=1, label="отказ 7%")
        axis.axvline(9.5, color="gray", linestyle=":", linewidth=1, label="возврат узлов")
        axis.set_title(label)
        axis.set_xlabel("Время измерений, мин")
        axis.grid(alpha=0.25)
        if logarithmic:
            axis.set_yscale("log")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"Динамика метрик: {SCENARIO_NAMES[scenario]}", fontsize=14)
    fig.tight_layout()
    fig.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def validate(lookups: pd.DataFrame, runs: pd.DataFrame, results: Path, metadata: dict) -> dict:
    expected_runs = metadata["repetitions"] * 6
    expected_requests = metadata["repetitions"] * metadata["requests_per_run"]
    per_pair = lookups.groupby(["scenario", "algorithm"]).size()
    stable_success = lookups[(lookups.scenario == "stable") & (lookups.success == 1)]
    message_invariant = bool(np.all(stable_success.messages.to_numpy() == stable_success.hops.to_numpy() + 1))
    symmetry_errors = []
    for (scenario, seed), group in runs.groupby(["scenario", "seed"]):
        values = group.active_node_seconds.to_numpy()
        if len(values) == 2:
            symmetry_errors.append(abs(values[0] - values[1]))
    checks = {
        "run_count_matches_metadata": len(runs) == expected_runs,
        "request_counts_match_metadata": bool(np.all(per_pair.to_numpy() == expected_requests)),
        "stable_message_invariant": message_invariant,
        "same_churn_timeline_for_algorithms": bool(max(symmetry_errors, default=0.0) < 1e-5),
        "all_queries_have_finite_latency": bool(np.isfinite(lookups.latency_ms).all()),
        "hop_count_nonnegative": bool((lookups.hops >= 0).all()),
        "messages_positive": bool((lookups.messages > 0).all()),
    }
    payload = {"checks": checks, "all_passed": all(checks.values())}
    with (results / "validation.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if not payload["all_passed"]:
        raise RuntimeError(f"Validation failed: {checks}")
    return payload


def main() -> None:
    args = parse_args()
    results = Path(args.results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    lookups = pd.read_csv(results / "lookups.csv")
    runs = pd.read_csv(results / "run_metrics.csv")
    raw_series = pd.read_csv(results / "timeseries_raw.csv")
    with (results / "run_metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    with (results / "config_used.json").open(encoding="utf-8") as handle:
        config = json.load(handle)

    summary = build_summary(lookups, runs)
    summary.to_csv(results / "summary.csv", index=False)
    series = build_timeseries(raw_series, config["bin_width_s"], metadata["repetitions"])
    series.to_csv(results / "timeseries.csv", index=False)

    comparison_bars(
        summary,
        "stable",
        [
            ("hops_mean", "Hop Count", 1, "{:.2f}"),
            ("latency_ms_mean", "Lookup Latency, мс", 1, "{:.1f}"),
            ("state_size_mean", "State Size, записей", 1, "{:.2f}"),
            ("messages_mean", "Messages per Lookup", 1, "{:.2f}"),
        ],
        figures / "stable_overview.png",
        "Эксперимент 1. Стабильная сеть",
    )
    dynamic_metrics = [
        ("hops_mean", "Hop Count", 1, "{:.2f}"),
        ("latency_ms_mean", "Lookup Latency, мс", 1, "{:.1f}"),
        ("messages_mean", "Messages per Lookup", 1, "{:.2f}"),
        ("success_rate_percent", "Success Rate, %", 1, "{:.3f}"),
        ("maintenance_per_node_s", "Maintenance, сообщ./узел/с", 1, "{:.3f}"),
        ("recovery_time_s", "Recovery Time, с", 1, "{:.1f}"),
    ]
    comparison_bars(summary, "churn", dynamic_metrics, figures / "churn_overview.png", "Эксперимент 2. Churn и массовый отказ")
    comparison_bars(summary, "mass_failure", dynamic_metrics, figures / "mass_failure_overview.png", "Эксперимент 3. Массовый отказ в середине")
    plot_hop_distributions(lookups, figures / "hop_distributions.png")
    plot_timeseries(series, "churn", figures / "churn_timeseries.png")
    plot_timeseries(series, "mass_failure", figures / "mass_failure_timeseries.png")
    validation = validate(lookups, runs, results, metadata)
    print(f"Анализ завершён. Проверки: {validation['checks']}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
