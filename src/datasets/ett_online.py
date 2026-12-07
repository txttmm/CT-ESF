from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .splits import make_temporal_splits


ETT_INTERVAL_HOURS = {
	"ETTh1": 1.0,
	"ETTh2": 1.0,
	"ETTm1": 0.25,
	"ETTm2": 0.25,
}


def _dataset_name(path: Path, dataset_name: Optional[str]) -> str:
	name = dataset_name or path.stem
	if name not in ETT_INTERVAL_HOURS:
		raise ValueError(f"unsupported ETT dataset '{name}'")
	return name


def _sampling_scores(length: int, seed: int) -> torch.Tensor:
	if length <= 0:
		raise ValueError("sampling length must be positive")
	generator = torch.Generator().manual_seed(int(seed))
	scores = torch.rand(length, generator=generator, dtype=torch.float64)
	scores[0] = 0.0
	return scores


@dataclass(frozen=True)
class ETTOnlineSplit:
	name: str
	start: int
	end: int
	values: torch.Tensor
	times: torch.Tensor
	scores: torch.Tensor
	split_start_time: float

	def retained_mask(self, keep_prob: float) -> torch.Tensor:
		if not 0.0 < keep_prob <= 1.0:
			raise ValueError("keep_prob must be in (0, 1]")
		mask = self.scores < float(keep_prob)
		mask[0] = True
		return mask

	def retained_indices(self, keep_prob: float) -> torch.Tensor:
		return torch.where(self.retained_mask(keep_prob))[0]


class ETTOnlineWindowDataset(Dataset):
	"""Variable-history EventFlow windows built from one globally thinned split."""

	def __init__(
		self,
		split: ETTOnlineSplit,
		keep_prob: float,
		history_span_hours: float = 96.0,
		pred_len: int = 24,
		interval_hours: float = 1.0,
	) -> None:
		if history_span_hours <= 0.0:
			raise ValueError("history_span_hours must be positive")
		if pred_len <= 0:
			raise ValueError("pred_len must be positive")
		if interval_hours <= 0.0:
			raise ValueError("interval_hours must be positive")
		self.split = split
		self.keep_prob = float(keep_prob)
		self.history_span_hours = float(history_span_hours)
		self.pred_len = int(pred_len)
		self.interval_hours = float(interval_hours)
		self.prediction_span_hours = float(self.pred_len) * self.interval_hours
		self.retained_mask = split.retained_mask(keep_prob)
		retained = torch.where(self.retained_mask)[0]
		self.anchor_indices = retained[retained < len(split.times) - 1]
		if self.anchor_indices.numel() == 0:
			raise ValueError(f"split '{split.name}' has no retained anchor with a future query")

	def __len__(self) -> int:
		return int(self.anchor_indices.numel())

	def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
		anchor_index = int(self.anchor_indices[index].item())
		anchor_time = self.split.times[anchor_index]
		start_time = anchor_time - self.history_span_hours
		candidate = torch.arange(anchor_index + 1)
		history_indices = candidate[
			self.retained_mask[: anchor_index + 1]
			& (self.split.times[: anchor_index + 1] >= start_time)
		]
		if history_indices.numel() == 0:
			raise RuntimeError("retained anchor was not included in its causal history")

		target_end = min(anchor_index + 1 + self.pred_len, len(self.split.times))
		target_indices = torch.arange(anchor_index + 1, target_end)
		times = self.split.times[history_indices]
		dt = torch.zeros_like(times)
		if times.numel() > 1:
			dt[1:] = times[1:] - times[:-1]
		age = dt.unsqueeze(-1).expand(-1, self.split.values.shape[-1])
		target_times = self.split.times[target_indices]
		target_age = (target_times - anchor_time).unsqueeze(-1).expand(
			-1,
			self.split.values.shape[-1],
		)
		window_span = self.history_span_hours + self.prediction_span_hours
		reference_x_mark = ((times - start_time) / window_span).unsqueeze(-1)
		reference_y_mark = ((target_times - start_time) / window_span).unsqueeze(-1)
		return {
			"x": self.split.values[history_indices],
			"mask": torch.ones_like(self.split.values[history_indices]),
			"dt": dt,
			"times": times,
			"local_times": (times - self.split.split_start_time) / 24.0,
			"global_times": times / 24.0,
			"reference_x_mark": reference_x_mark,
			"age_since_observed": age,
			"history_length": torch.tensor(history_indices.numel(), dtype=torch.long),
			"anchor_index": torch.tensor(anchor_index, dtype=torch.long),
			"last_observed_time": anchor_time,
			"target": self.split.values[target_indices],
			"target_mask": torch.ones_like(self.split.values[target_indices]),
			"target_times": target_times,
			"target_local_times": (target_times - self.split.split_start_time) / 24.0,
			"target_global_times": target_times / 24.0,
			"reference_y_mark": reference_y_mark,
			"target_age_since_observed": target_age,
			"target_retained_mask": self.retained_mask[target_indices],
		}


def collate_ett_online(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
	if not batch:
		raise ValueError("batch must not be empty")
	batch_size = len(batch)
	input_dim = batch[0]["x"].shape[-1]
	max_history = max(int(item["history_length"].item()) for item in batch)
	max_query = max(int(item["target"].shape[0]) for item in batch)
	if max_query <= 0:
		raise ValueError("each batch item must contain a future query")
	dtype = batch[0]["x"].dtype

	output = {
		"x": torch.zeros(batch_size, max_history, input_dim, dtype=dtype),
		"mask": torch.zeros(batch_size, max_history, input_dim, dtype=dtype),
		"dt": torch.zeros(batch_size, max_history, dtype=dtype),
		"times": torch.zeros(batch_size, max_history, dtype=dtype),
		"local_times": torch.zeros(batch_size, max_history, dtype=dtype),
		"global_times": torch.zeros(batch_size, max_history, dtype=dtype),
		"reference_x_mark": torch.zeros(batch_size, max_history, 1, dtype=dtype),
		"age_since_observed": torch.zeros(batch_size, max_history, input_dim, dtype=dtype),
		"history_length": torch.zeros(batch_size, dtype=torch.long),
		"anchor_index": torch.zeros(batch_size, dtype=torch.long),
		"last_observed_time": torch.zeros(batch_size, dtype=dtype),
		"target": torch.zeros(batch_size, max_query, input_dim, dtype=dtype),
		"target_mask": torch.zeros(batch_size, max_query, input_dim, dtype=dtype),
		"target_valid_mask": torch.zeros(batch_size, max_query, dtype=dtype),
		"target_times": torch.zeros(batch_size, max_query, dtype=dtype),
		"target_local_times": torch.zeros(batch_size, max_query, dtype=dtype),
		"target_global_times": torch.zeros(batch_size, max_query, dtype=dtype),
		"reference_y_mark": torch.zeros(batch_size, max_query, 1, dtype=dtype),
		"target_age_since_observed": torch.zeros(batch_size, max_query, input_dim, dtype=dtype),
		"target_retained_mask": torch.zeros(batch_size, max_query, dtype=dtype),
	}
	for row, item in enumerate(batch):
		history_length = int(item["history_length"].item())
		query_length = int(item["target"].shape[0])
		for key in ("x", "mask", "age_since_observed"):
			output[key][row, :history_length] = item[key]
		for key in ("dt", "times", "local_times", "global_times"):
			output[key][row, :history_length] = item[key]
		output["reference_x_mark"][row, :history_length] = item["reference_x_mark"]
		for key in ("target", "target_mask", "target_age_since_observed"):
			output[key][row, :query_length] = item[key]
		for key in ("target_times", "target_local_times", "target_global_times"):
			output[key][row, :query_length] = item[key]
		output["reference_y_mark"][row, :query_length] = item["reference_y_mark"]
		output["target_retained_mask"][row, :query_length] = item["target_retained_mask"].to(dtype)
		output["target_valid_mask"][row, :query_length] = 1.0
		output["history_length"][row] = history_length
		output["anchor_index"][row] = item["anchor_index"]
		output["last_observed_time"][row] = item["last_observed_time"]
	return output


class ETTOnlineProtocol:
	"""Train-normalized ETT splits and deterministic nested event sampling plans."""

	def __init__(
		self,
		csv_path: str | Path,
		dataset_name: Optional[str] = None,
		train_ratio: float = 0.2,
		val_ratio: float = 0.05,
		seed: int = 2024,
		max_rows: Optional[int] = None,
		dtype: torch.dtype = torch.float32,
	) -> None:
		path = Path(csv_path)
		if not path.exists():
			raise FileNotFoundError(f"ETT CSV not found: {path}")
		self.csv_path = path
		self.dataset_name = _dataset_name(path, dataset_name)
		frame = pd.read_csv(path)
		if max_rows is not None:
			if max_rows <= 0:
				raise ValueError("max_rows must be positive")
			frame = frame.iloc[:max_rows].copy()
		if "date" not in frame.columns:
			raise ValueError("ETT CSV must contain a date column")
		parsed = pd.to_datetime(frame["date"], errors="raise")
		if parsed.isna().any():
			raise ValueError("ETT date column contains invalid timestamps")
		hours = (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
		diffs = np.diff(hours)
		if np.any(diffs <= 0.0):
			raise ValueError("ETT timestamps must be strictly increasing")
		expected = ETT_INTERVAL_HOURS[self.dataset_name]
		if diffs.size and not np.allclose(diffs, expected, rtol=0.0, atol=1e-6):
			raise ValueError(
				f"{self.dataset_name} timestamps must have interval {expected} hours"
			)
		feature_names = [column for column in frame.columns if column != "date"]
		if not feature_names:
			raise ValueError("ETT CSV has no feature columns")
		try:
			raw_values = frame[feature_names].to_numpy(dtype=np.float64)
		except (TypeError, ValueError) as error:
			raise ValueError("all ETT feature columns must be numeric") from error
		if not np.isfinite(raw_values).all():
			raise ValueError("ETT features must not contain NaN or Inf")

		splits = make_temporal_splits(len(frame), train_ratio=train_ratio, val_ratio=val_ratio)
		train_start, train_end = splits["train"]
		train_values = raw_values[train_start:train_end]
		mean = train_values.mean(axis=0)
		std = train_values.std(axis=0)
		std = np.where(np.isfinite(std) & (std > 0.0), std, 1.0)
		mean = np.where(np.isfinite(mean), mean, 0.0)
		standardized = (raw_values - mean) / std

		self.feature_names = feature_names
		self.input_dim = len(feature_names)
		self.mean = torch.tensor(mean, dtype=dtype)
		self.std = torch.tensor(std, dtype=dtype)
		self.times = torch.tensor(hours, dtype=dtype)
		self.values = torch.tensor(standardized, dtype=dtype)
		self.split_ranges = splits
		self.expected_interval_hours = expected
		self.data_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
		self.splits: Dict[str, ETTOnlineSplit] = {}
		seed_offsets = {"train": 101, "val": 211, "test": 307}
		for name, (start, end) in splits.items():
			self.splits[name] = ETTOnlineSplit(
				name=name,
				start=start,
				end=end,
				values=self.values[start:end],
				times=self.times[start:end],
				scores=_sampling_scores(end - start, int(seed) + seed_offsets[name]),
				split_start_time=float(self.times[start].item()),
			)

	def split(self, name: str) -> ETTOnlineSplit:
		if name not in self.splits:
			raise ValueError("split must be train, val, or test")
		return self.splits[name]

	def make_dataset(
		self,
		split: str,
		keep_prob: float,
		history_span_hours: float,
		pred_len: int,
	) -> ETTOnlineWindowDataset:
		return ETTOnlineWindowDataset(
			split=self.split(split),
			keep_prob=keep_prob,
			history_span_hours=history_span_hours,
			pred_len=pred_len,
			interval_hours=self.expected_interval_hours,
		)

	def realized_keep_prob(self, split: str, keep_prob: float) -> float:
		mask = self.split(split).retained_mask(keep_prob)
		return float(mask.to(torch.float64).mean().item())

	def retained_event_times(self, split: str, keep_prob: float) -> torch.Tensor:
		data = self.split(split)
		return data.times[data.retained_mask(keep_prob)]


def validate_keep_probs(keep_probs: Iterable[float]) -> tuple[float, ...]:
	values = tuple(float(value) for value in keep_probs)
	if not values:
		raise ValueError("keep_probs must not be empty")
	if any(not 0.0 < value <= 1.0 for value in values):
		raise ValueError("all keep_probs must be in (0, 1]")
	return values
