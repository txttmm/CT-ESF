from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from src.stream.online_continual import PROFILE_FIELDS


ResultRow = Dict[str, object]
KEY_FIELDS = (
	"dataset",
	"seed",
	"online_mode",
	"keep_prob",
	"metric_view",
	"baseline_mode",
)


def read_seed_rows(path: str | Path) -> List[ResultRow]:
	path = Path(path)
	if not path.exists():
		return []
	with path.open("r", newline="", encoding="utf-8") as handle:
		return [row for row in csv.DictReader(handle) if row.get("row_type") == "seed"]


def completed_keys(rows: Iterable[ResultRow]) -> set[tuple[str, ...]]:
	return {tuple(str(row.get(field, "")) for field in KEY_FIELDS) for row in rows}


def atomic_write_rows(path: str | Path, rows: Sequence[ResultRow]) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames: List[str] = []
	for row in rows:
		for key in row:
			if key not in fieldnames:
				fieldnames.append(key)
	temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
	with temporary.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
		writer.writeheader()
		writer.writerows(rows)
		handle.flush()
		os.fsync(handle.fileno())
	os.replace(temporary, path)


def aggregate_rows(seed_rows: Sequence[ResultRow]) -> List[ResultRow]:
	groups: Dict[tuple[str, ...], List[ResultRow]] = defaultdict(list)
	group_fields = ("dataset", "online_mode", "keep_prob", "metric_view", "baseline_mode")
	for row in seed_rows:
		groups[tuple(str(row.get(field, "")) for field in group_fields)].append(row)
	metric_fields = (
		"mse",
		"mae",
		"mse_degradation_ratio",
		"mae_degradation_ratio",
		"mse_degradation_pct",
		"mae_degradation_pct",
		"baseline_gate_mean",
		"prediction_delta_abs_mean",
		"candidate_base_abs_mean",
		"realized_keep_prob",
		"prediction_steps",
		"feedback_steps",
		"fast_updates",
		"slow_updates",
		"online_seconds",
		"cuda_peak_memory_bytes",
		*PROFILE_FIELDS,
	)
	output: List[ResultRow] = []
	for key, rows in groups.items():
		for statistic, reducer in (("mean", np.mean), ("std", np.std)):
			row: ResultRow = {"row_type": statistic, "seed": ""}
			row.update(dict(zip(group_fields, key)))
			row["protocol"] = rows[0].get("protocol", "")
			row["config_hash"] = rows[0].get("config_hash", "")
			row["event_memory_enabled"] = rows[0].get("event_memory_enabled", 1)
			row["memory_context_mode"] = rows[0].get("memory_context_mode", "last_state")
			row["memory_backend"] = rows[0].get("memory_backend", "mamba2")
			row["baseline_mode"] = rows[0].get("baseline_mode", "adaptive")
			row["model_variant"] = rows[0].get("model_variant", "eventflow_memory_mamba2")
			row["tokenizer_branch_mode"] = rows[0].get("tokenizer_branch_mode", "")
			row["tokenizer_hidden_dim"] = rows[0].get("tokenizer_hidden_dim", "")
			row["slow_priority_sampling"] = rows[0].get("slow_priority_sampling", "")
			row["slow_recent_fraction"] = rows[0].get("slow_recent_fraction", "")
			row["slow_recent_pool_multiplier"] = rows[0].get("slow_recent_pool_multiplier", "")
			row["slow_priority_age_alpha"] = rows[0].get("slow_priority_age_alpha", "")
			row["slow_priority_metric"] = rows[0].get("slow_priority_metric", "")
			row["slow_burnin_events"] = rows[0].get("slow_burnin_events", "")
			for field in metric_fields:
				values = [float(item[field]) for item in rows if item.get(field, "") not in {"", None}]
				row[field] = float(reducer(values)) if values else ""
			for field in rows[0]:
				if field.endswith("_json") or field == "feature_names":
					row[field] = ""
			output.append(row)
	return output


def add_degradation(rows: List[ResultRow]) -> None:
	baselines = {}
	for row in rows:
		if float(row["keep_prob"]) == 0.8:
			key = (
				row["dataset"],
				row["seed"],
				row["online_mode"],
				row["metric_view"],
				row.get("baseline_mode", "adaptive"),
			)
			baselines[key] = (float(row["mse"]), float(row["mae"]))
	for row in rows:
		key = (
			row["dataset"],
			row["seed"],
			row["online_mode"],
			row["metric_view"],
			row.get("baseline_mode", "adaptive"),
		)
		if key not in baselines:
			continue
		base_mse, base_mae = baselines[key]
		mse_ratio = float(row["mse"]) / max(base_mse, 1e-12)
		mae_ratio = float(row["mae"]) / max(base_mae, 1e-12)
		row["mse_degradation_ratio"] = mse_ratio
		row["mae_degradation_ratio"] = mae_ratio
		row["mse_degradation_pct"] = 100.0 * (mse_ratio - 1.0)
		row["mae_degradation_pct"] = 100.0 * (mae_ratio - 1.0)


def write_plots(csv_path: str | Path, seed_rows: Sequence[ResultRow]) -> None:
	try:
		import matplotlib.pyplot as plt
	except ImportError:
		return
	path = Path(csv_path)
	for view in ("native", "paired_anchor"):
		for metric in ("mse", "mae"):
			figure, axis = plt.subplots(figsize=(7.2, 4.5))
			groups: Dict[str, Dict[float, List[float]]] = defaultdict(lambda: defaultdict(list))
			for row in seed_rows:
				if row["metric_view"] != view:
					continue
				groups[str(row["online_mode"])][float(row["keep_prob"])].append(float(row[metric]))
			for online_mode, values_by_keep in sorted(groups.items()):
				x_values = sorted(values_by_keep, reverse=True)
				means = [float(np.mean(values_by_keep[value])) for value in x_values]
				stds = [float(np.std(values_by_keep[value])) for value in x_values]
				axis.plot(x_values, means, marker="o", label=online_mode)
				axis.fill_between(
					x_values,
					np.asarray(means) - np.asarray(stds),
					np.asarray(means) + np.asarray(stds),
					alpha=0.15,
				)
			axis.set_xlabel("keep probability")
			axis.set_ylabel(f"normalized {metric.upper()}")
			axis.set_title(f"{view} {metric.upper()}")
			axis.grid(True, alpha=0.25)
			axis.legend(fontsize=8)
			figure.tight_layout()
			base = path.with_name(f"{path.stem}_{view}_{metric}")
			figure.savefig(base.with_suffix(".png"), dpi=180)
			figure.savefig(base.with_suffix(".pdf"))
			plt.close(figure)


def json_dumps(value) -> str:
	return json.dumps(value, separators=(",", ":"))
