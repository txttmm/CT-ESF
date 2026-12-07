from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .human_activity_raw import HUMAN_ACTIVITY_TAG_IDS, HumanActivityRecord, read_human_activity_records


HUMAN_ACTIVITY_ONLINE_PROTOCOL = "human_activity_online_record_order_4_2_19_v3"
HUMAN_ACTIVITY_SPLIT_RULE = "under_cali_two_stage_record_order"
HUMAN_ACTIVITY_STREAM_CLOCK_PROTOCOL = "split_cumulative_record_clock_1ms_gap_v1"
HUMAN_ACTIVITY_QUERY_PROTOCOL = "explicit_query_only_anchor_v1"
HUMAN_ACTIVITY_REFERENCE_TIME_PROTOCOL = "human_activity_fixed_window_reference_time_v1"
HUMAN_ACTIVITY_GRAFITI_QUERY_MASK_PROTOCOL = "human_activity_query_valid_padding_mask_v1"
HUMAN_ACTIVITY_TPATCH_PATCH_PROTOCOL = "human_activity_physical_patch_300ms_train_capacity_v1"
HUMAN_ACTIVITY_REFERENCE_HISTORY_MS = 3000.0
HUMAN_ACTIVITY_REFERENCE_PREDICTION_MS = 300.0
HUMAN_ACTIVITY_REFERENCE_WINDOW_MS = 3300.0
HUMAN_ACTIVITY_TPATCH_PATCH_WIDTH_MS = 300.0
HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT = 10
HUMAN_ACTIVITY_SEEN_RATIO = 0.25
HUMAN_ACTIVITY_TRAIN_WITHIN_SEEN_RATIO = 0.8
HUMAN_ACTIVITY_NOMINAL_SPLIT_RATIOS = {"train": 0.2, "val": 0.05, "test": 0.75}
HUMAN_ACTIVITY_EXPECTED_RECORD_IDS: Sequence[str] = tuple(
	f"{subject}{record_index:02d}"
	for subject in "ABCDE"
	for record_index in range(1, 6)
)
HUMAN_ACTIVITY_ONLINE_FEATURE_NAMES: Sequence[str] = tuple(
	f"sensor{sensor_index + 1}_{axis}"
	for sensor_index in range(len(HUMAN_ACTIVITY_TAG_IDS))
	for axis in ("x", "y", "z")
)


def _subject_id(record_id: str) -> str:
	if not record_id:
		raise ValueError("record_id must not be empty")
	return record_id[0]


def _split_record_ids(record_ids: Sequence[str]) -> tuple[List[str], List[str], List[str]]:
	ordered_ids = list(record_ids)
	expected_ids = list(HUMAN_ACTIVITY_EXPECTED_RECORD_IDS)
	if len(ordered_ids) != len(expected_ids):
		raise ValueError(
			f"HumanActivity online protocol requires 25 canonical records, found {len(ordered_ids)}"
		)
	if ordered_ids != expected_ids:
		raise ValueError(
			"HumanActivity records must follow canonical record order A01-A05, B01-B05, C01-C05, D01-D05, E01-E05"
		)
	seen_count = int(len(ordered_ids) * HUMAN_ACTIVITY_SEEN_RATIO)
	train_count = int(seen_count * HUMAN_ACTIVITY_TRAIN_WITHIN_SEEN_RATIO)
	train_ids = ordered_ids[:train_count]
	val_ids = ordered_ids[train_count:seen_count]
	test_ids = ordered_ids[seen_count:]
	if (len(train_ids), len(val_ids), len(test_ids)) != (4, 2, 19):
		raise RuntimeError("HumanActivity Under-Cali record-order split must produce 4/2/19 records")
	return train_ids, val_ids, test_ids


def _normalization_stats(records: Dict[str, HumanActivityRecord], train_ids: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
	input_dim = len(HUMAN_ACTIVITY_ONLINE_FEATURE_NAMES)
	sums = torch.zeros(input_dim, dtype=torch.float64)
	counts = torch.zeros(input_dim, dtype=torch.float64)
	for record_id in train_ids:
		record = records[record_id]
		mask = record.masks.to(torch.float64)
		values = record.values.to(torch.float64)
		sums += (values * mask).sum(dim=0)
		counts += mask.sum(dim=0)
	mean = sums / counts.clamp_min(1.0)
	var_sums = torch.zeros(input_dim, dtype=torch.float64)
	for record_id in train_ids:
		record = records[record_id]
		mask = record.masks.to(torch.float64)
		values = record.values.to(torch.float64)
		var_sums += ((values - mean) ** 2 * mask).sum(dim=0)
	std = torch.sqrt(var_sums / counts.clamp_min(1.0))
	std = torch.where((std > 1e-6) & torch.isfinite(std), std, torch.ones_like(std))
	return mean.to(torch.float32), std.to(torch.float32)


def _normalize_records(records: Dict[str, HumanActivityRecord], mean: torch.Tensor, std: torch.Tensor) -> Dict[str, HumanActivityRecord]:
	normalized: Dict[str, HumanActivityRecord] = {}
	for record_id, record in records.items():
		mask = record.masks.bool()
		values = (record.values - mean) / std
		values = torch.where(mask, values, torch.zeros_like(values))
		normalized[record_id] = HumanActivityRecord(
			record_id=record.record_id,
			times=record.times.float(),
			values=values.float(),
			masks=mask,
		)
	return normalized


def _history_variable_age(times: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	mask_bool = mask.bool()
	input_dim = mask.shape[-1]
	last_observed_time = torch.zeros(input_dim, dtype=times.dtype, device=times.device)
	seen = torch.zeros(input_dim, dtype=torch.bool, device=times.device)
	ages = []
	for index in range(times.shape[0]):
		current_time = times[index]
		age = torch.where(seen, current_time - last_observed_time, current_time)
		ages.append(torch.nan_to_num(age, nan=0.0, posinf=1e9, neginf=0.0).clamp_min(0.0))
		observed = mask_bool[index]
		last_observed_time = torch.where(observed, current_time, last_observed_time)
		seen = seen | observed
	return torch.stack(ages, dim=0), last_observed_time, seen


def _target_variable_age(target_times: torch.Tensor, last_observed_time: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
	age = target_times.unsqueeze(-1) - last_observed_time.unsqueeze(0)
	default_age = target_times.unsqueeze(-1).expand_as(age)
	age = torch.where(seen.unsqueeze(0), age, default_age)
	return torch.nan_to_num(age, nan=0.0, posinf=1e9, neginf=0.0).clamp_min(0.0)


def _reference_time_marks(
	times: torch.Tensor,
	anchor_time_ms: float,
) -> torch.Tensor:
	window_start = float(anchor_time_ms) - HUMAN_ACTIVITY_REFERENCE_HISTORY_MS
	return ((times.float() - window_start) / HUMAN_ACTIVITY_REFERENCE_WINDOW_MS).unsqueeze(-1)


def _tpatch_patch_index(time_ms: float, anchor_time_ms: float) -> int:
	window_start = float(anchor_time_ms) - HUMAN_ACTIVITY_REFERENCE_HISTORY_MS
	relative_time = float(time_ms) - window_start
	tolerance = 1e-5
	if relative_time < -tolerance or relative_time > HUMAN_ACTIVITY_REFERENCE_HISTORY_MS + tolerance:
		raise ValueError(
			f"HumanActivity history timestamp {float(time_ms):.12g}ms is outside the "
			f"fixed [{window_start:.12g}, {float(anchor_time_ms):.12g}]ms tPatch window"
		)
	if relative_time >= HUMAN_ACTIVITY_REFERENCE_HISTORY_MS - tolerance:
		return HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT - 1
	patch_index = int(math.floor(max(relative_time, 0.0) / HUMAN_ACTIVITY_TPATCH_PATCH_WIDTH_MS))
	if patch_index < 0 or patch_index >= HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT:
		raise ValueError(f"invalid HumanActivity tPatch patch index {patch_index}")
	return patch_index


def _tpatch_max_event_capacity(samples: Sequence[Dict[str, object]]) -> int:
	maximum = 0
	for sample in samples:
		times = sample["times"]
		if not isinstance(times, torch.Tensor) or times.dim() != 1:
			raise TypeError("HumanActivity sample times must be a one-dimensional tensor")
		counts = [0] * HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT
		anchor_time_ms = float(sample["anchor_time_ms"])
		for value in times.tolist():
			if float(value) < anchor_time_ms - HUMAN_ACTIVITY_REFERENCE_HISTORY_MS:
				continue
			counts[_tpatch_patch_index(float(value), anchor_time_ms)] += 1
		maximum = max(maximum, max(counts, default=0))
	if maximum <= 0:
		raise ValueError("HumanActivity train split produced no tPatch timestamp rows")
	return maximum


def _validate_tpatch_event_capacity(
	samples: Sequence[Dict[str, object]],
	capacity: int,
	split: str,
) -> None:
	for sample in samples:
		counts = [0] * HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT
		anchor_time_ms = float(sample["anchor_time_ms"])
		times = sample["times"]
		if not isinstance(times, torch.Tensor):
			raise TypeError("HumanActivity sample times must be a tensor")
		for value in times.tolist():
			if float(value) < anchor_time_ms - HUMAN_ACTIVITY_REFERENCE_HISTORY_MS:
				continue
			patch_index = _tpatch_patch_index(float(value), anchor_time_ms)
			counts[patch_index] += 1
			if counts[patch_index] > int(capacity):
				raise ValueError(
					f"HumanActivity {split} sample {sample['anchor_id']} has {counts[patch_index]} "
					f"timestamp rows in 300ms patch {patch_index}, exceeding train-only capacity {int(capacity)}"
				)


def _build_record_samples(
	record: HumanActivityRecord,
	stream_offset_ms: float,
	history_window_ms: Optional[float],
	pred_window_ms: float,
	anchor_stride_ms: float,
	min_history_events: int,
	time_scale_ms: float,
	sample_id_start: int,
) -> List[Dict[str, object]]:
	if pred_window_ms <= 0.0 or anchor_stride_ms <= 0.0:
		raise ValueError("pred_window_ms and anchor_stride_ms must be positive")
	if min_history_events <= 0:
		raise ValueError("min_history_events must be positive")
	if record.times.numel() == 0:
		return []
	t_min = float(record.times.min().item())
	t_max = float(record.times.max().item())
	samples: List[Dict[str, object]] = []
	sample_id = sample_id_start
	anchor = t_min
	while anchor < t_max:
		if history_window_ms is None:
			history_mask = record.times <= anchor
		else:
			history_mask = (record.times <= anchor) & (record.times >= anchor - float(history_window_ms))
		target_mask_time = (record.times > anchor) & (record.times <= anchor + pred_window_ms)
		history_indices = torch.where(history_mask)[0]
		target_indices = torch.where(target_mask_time)[0]
		if int(history_indices.numel()) >= min_history_events and int(target_indices.numel()) > 0:
			target_observed = record.masks[target_indices]
			if bool(target_observed.any().item()):
				times = record.times[history_indices].float()
				target_times = record.times[target_indices].float()
				history_age, last_time, seen = _history_variable_age(times, record.masks[history_indices])
				target_age = _target_variable_age(target_times, last_time, seen)
				if times.numel() <= 1:
					dt = torch.zeros_like(times)
				else:
					dt = torch.cat([torch.zeros(1, dtype=times.dtype), (times[1:] - times[:-1]).clamp_min(0.0)])
				samples.append(
					{
						"sample_ID": torch.tensor(float(sample_id), dtype=record.values.dtype),
						"record_id": record.record_id,
						"subject_id": _subject_id(record.record_id),
						"anchor_time_ms": float(anchor),
						"anchor_stream_time": float(stream_offset_ms + anchor),
						"anchor_id": f"{record.record_id}-anchor-{float(anchor):.12g}",
						"x": record.values[history_indices].float(),
						"mask": record.masks[history_indices].float(),
						"x_mask": record.masks[history_indices].float(),
						"times": times,
						"dt": dt,
						"x_mark": (times / float(time_scale_ms)).unsqueeze(-1),
						"reference_x_mark": _reference_time_marks(times, anchor),
						"local_times": times / float(time_scale_ms),
						"global_times": times / float(time_scale_ms),
						"age_since_observed": history_age.float(),
						"target": record.values[target_indices].float(),
						"y": record.values[target_indices].float(),
						"target_mask": target_observed.float(),
						"y_mask": target_observed.float(),
						"target_times": target_times,
						"target_stream_times": target_times + float(stream_offset_ms),
						"label_available_stream_time": torch.tensor(
							float(stream_offset_ms + target_times[-1].item()),
							dtype=record.values.dtype,
						),
						"y_mark": (target_times / float(time_scale_ms)).unsqueeze(-1),
						"reference_y_mark": _reference_time_marks(target_times, anchor),
						"target_local_times": target_times / float(time_scale_ms),
						"target_global_times": target_times / float(time_scale_ms),
						"target_age_since_observed": target_age.float(),
						"target_retained_mask": torch.ones(target_times.shape[0], dtype=record.values.dtype),
						"last_observed_time": torch.tensor(float(anchor), dtype=record.values.dtype),
					}
				)
				sample_id += 1
		anchor += float(anchor_stride_ms)
	return samples


def _build_samples(
	records: Dict[str, HumanActivityRecord],
	record_ids: Sequence[str],
	stream_offsets: Dict[str, float],
	history_window_ms: Optional[float],
	pred_window_ms: float,
	anchor_stride_ms: float,
	min_history_events: int,
	time_scale_ms: float,
) -> List[Dict[str, object]]:
	samples: List[Dict[str, object]] = []
	for record_id in record_ids:
		samples.extend(
			_build_record_samples(
				record=records[record_id],
				stream_offset_ms=float(stream_offsets[record_id]),
				history_window_ms=history_window_ms,
				pred_window_ms=pred_window_ms,
				anchor_stride_ms=anchor_stride_ms,
				min_history_events=min_history_events,
				time_scale_ms=time_scale_ms,
				sample_id_start=len(samples),
			)
		)
	return samples


def _record_stream_offsets(
	records: Dict[str, HumanActivityRecord],
	record_ids: Sequence[str],
) -> Dict[str, float]:
	offsets: Dict[str, float] = {}
	next_stream_start: Optional[float] = None
	for record_index, record_id in enumerate(record_ids):
		record = records[record_id]
		if record.times.numel() == 0:
			raise ValueError(f"HumanActivity record {record_id} contains no observations")
		record_start = float(record.times.min().item())
		record_end = float(record.times.max().item())
		if record_index == 0:
			offset = 0.0
		else:
			if next_stream_start is None:
				raise RuntimeError("HumanActivity stream clock was not initialized")
			offset = next_stream_start - record_start
		offsets[record_id] = offset
		next_stream_start = offset + record_end + 1.0
	return offsets


@dataclass
class HumanActivityOnlineProtocol:
	records: Dict[str, HumanActivityRecord]
	samples: Dict[str, List[Dict[str, object]]]
	train_ids: List[str]
	val_ids: List[str]
	test_ids: List[str]
	stream_offsets: Dict[str, Dict[str, float]]
	history_window_ms: Optional[float]
	pred_window_ms: float
	anchor_stride_ms: float
	min_history_events: int
	time_scale_ms: float
	mean: torch.Tensor
	std: torch.Tensor
	seq_len_max_irr: int
	pred_len_max_irr: int
	tpatch_event_capacity: int
	split_rule: str
	nominal_split_ratios: Dict[str, float]
	actual_split_ratios: Dict[str, float]
	protocol: str = HUMAN_ACTIVITY_ONLINE_PROTOCOL
	reference_time_protocol: str = HUMAN_ACTIVITY_REFERENCE_TIME_PROTOCOL
	grafiti_query_mask_protocol: str = HUMAN_ACTIVITY_GRAFITI_QUERY_MASK_PROTOCOL
	tpatch_patch_protocol: str = HUMAN_ACTIVITY_TPATCH_PATCH_PROTOCOL
	tpatch_patch_width_ms: float = HUMAN_ACTIVITY_TPATCH_PATCH_WIDTH_MS
	tpatch_history_patch_count: int = HUMAN_ACTIVITY_TPATCH_HISTORY_PATCH_COUNT
	dataset_name: str = "HumanActivity"
	feature_names: Sequence[str] = HUMAN_ACTIVITY_ONLINE_FEATURE_NAMES

	@property
	def input_dim(self) -> int:
		return len(self.feature_names)

	def split_ids(self, split: str) -> List[str]:
		if split == "train":
			return self.train_ids
		if split == "val":
			return self.val_ids
		if split == "test":
			return self.test_ids
		raise ValueError("split must be one of: train, val, test")

	def make_dataset(self, split: str) -> "HumanActivityOnlineRollingDataset":
		return HumanActivityOnlineRollingDataset(protocol=self, split=split)

	def make_collate_fn(self) -> Callable[[List[Dict[str, object]]], Dict[str, object]]:
		return lambda batch: collate_human_activity_online(
			batch=batch,
			seq_len_max_irr=self.seq_len_max_irr,
			pred_len_max_irr=self.pred_len_max_irr,
			time_scale_ms=self.time_scale_ms,
		)

	def validate_tpatch_event_capacity(self) -> None:
		_validate_tpatch_event_capacity(self.samples["val"], self.tpatch_event_capacity, "val")
		_validate_tpatch_event_capacity(self.samples["test"], self.tpatch_event_capacity, "test")

	def evaluation_manifest(self, split: str) -> List[Dict[str, object]]:
		if split not in {"train", "val", "test"}:
			raise ValueError("split must be one of: train, val, test")
		manifest: List[Dict[str, object]] = []
		for sample in self.samples[split]:
			target_mask = sample["target_mask"]
			target_stream_times = sample["target_stream_times"]
			manifest.append(
				{
					"record_id": str(sample["record_id"]),
					"anchor_id": str(sample["anchor_id"]),
					"anchor_stream_time": float(sample["anchor_stream_time"]),
					"target_times": [float(value) for value in target_stream_times.tolist()],
					"target_valid_length": int(target_stream_times.shape[0]),
					"target_observed_mask_count": int(target_mask.sum().item()),
				}
			)
		return manifest


class HumanActivityOnlineRollingDataset(Dataset):
	def __init__(self, protocol: HumanActivityOnlineProtocol, split: str) -> None:
		if split not in {"train", "val", "test"}:
			raise ValueError("split must be one of: train, val, test")
		self.protocol = protocol
		self.split = split
		self.samples = protocol.samples[split]

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, index: int) -> Dict[str, object]:
		return self.samples[index]


def _pad_1d(values: Sequence[torch.Tensor], max_len: int, dtype: torch.dtype) -> torch.Tensor:
	padded_values = list(values) + [torch.zeros(max_len, dtype=dtype)]
	return pad_sequence(padded_values, batch_first=True)[:-1]


def _pad_2d(values: Sequence[torch.Tensor], max_len: int, input_dim: int, dtype: torch.dtype) -> torch.Tensor:
	padded_values = list(values) + [torch.zeros(max_len, input_dim, dtype=dtype)]
	return pad_sequence(padded_values, batch_first=True)[:-1]


def collate_human_activity_online(
	batch: List[Dict[str, object]],
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	time_scale_ms: float = 3000.0,
) -> Dict[str, object]:
	if not batch:
		raise ValueError("batch must not be empty")
	if seq_len_max_irr <= 0 or pred_len_max_irr <= 0:
		raise ValueError("max irregular lengths must be positive")
	input_dim = int(batch[0]["x"].shape[-1])  # type: ignore[index, union-attr]
	dtype = batch[0]["x"].dtype  # type: ignore[index, union-attr]
	x = _pad_2d([sample["x"] for sample in batch], seq_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	mask = _pad_2d([sample["mask"] for sample in batch], seq_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	times = _pad_1d([sample["times"] for sample in batch], seq_len_max_irr, dtype).float()  # type: ignore[list-item]
	dt = _pad_1d([sample["dt"] for sample in batch], seq_len_max_irr, dtype).float()  # type: ignore[list-item]
	age = _pad_2d([sample["age_since_observed"] for sample in batch], seq_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	target = _pad_2d([sample["target"] for sample in batch], pred_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	target_mask = _pad_2d([sample["target_mask"] for sample in batch], pred_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	target_times = _pad_1d([sample["target_times"] for sample in batch], pred_len_max_irr, dtype).float()  # type: ignore[list-item]
	target_stream_times = _pad_1d([sample["target_stream_times"] for sample in batch], pred_len_max_irr, dtype).float()  # type: ignore[list-item]
	target_age = _pad_2d([sample["target_age_since_observed"] for sample in batch], pred_len_max_irr, input_dim, dtype).float()  # type: ignore[list-item]
	target_retained = _pad_1d([sample["target_retained_mask"] for sample in batch], pred_len_max_irr, dtype).float()  # type: ignore[list-item]
	history_length = torch.tensor([sample["x"].shape[0] for sample in batch], dtype=torch.long)  # type: ignore[index, union-attr]
	target_length = torch.tensor([sample["target"].shape[0] for sample in batch], dtype=torch.long)  # type: ignore[index, union-attr]
	target_valid = torch.arange(pred_len_max_irr).unsqueeze(0) < target_length.unsqueeze(1)
	last_observed_time = torch.stack([sample["last_observed_time"] for sample in batch]).float()  # type: ignore[list-item]
	sample_ids = torch.stack([sample["sample_ID"] for sample in batch]).float()  # type: ignore[list-item]
	x_mark = (times / float(time_scale_ms)).unsqueeze(-1)
	y_mark = (target_times / float(time_scale_ms)).unsqueeze(-1)
	reference_x_mark = _pad_2d(
		[sample["reference_x_mark"] for sample in batch], seq_len_max_irr, 1, dtype  # type: ignore[list-item]
	).float()
	reference_y_mark = _pad_2d(
		[sample["reference_y_mark"] for sample in batch], pred_len_max_irr, 1, dtype  # type: ignore[list-item]
	).float()
	return {
		"x": torch.nan_to_num(x).float(),
		"x_mask": mask,
		"mask": mask,
		"dt": torch.nan_to_num(dt).float(),
		"times": torch.nan_to_num(times).float(),
		"x_mark": torch.nan_to_num(x_mark).float(),
		"reference_x_mark": torch.nan_to_num(reference_x_mark).float(),
		"local_times": torch.nan_to_num(times / float(time_scale_ms)).float(),
		"global_times": torch.nan_to_num(times / float(time_scale_ms)).float(),
		"age_since_observed": torch.nan_to_num(age).float(),
		"history_length": history_length,
		"last_observed_time": last_observed_time,
		"stream_time": torch.tensor([float(sample["anchor_stream_time"]) for sample in batch], dtype=torch.float32),
		"label_available_stream_time": torch.stack([sample["label_available_stream_time"] for sample in batch]).float(),  # type: ignore[list-item]
		"target": torch.nan_to_num(target).float(),
		"y": torch.nan_to_num(target).float(),
		"target_mask": target_mask,
		"y_mask": target_mask,
		"target_times": torch.nan_to_num(target_times).float(),
		"target_stream_times": torch.nan_to_num(target_stream_times).float(),
		"y_mark": torch.nan_to_num(y_mark).float(),
		"reference_y_mark": torch.nan_to_num(reference_y_mark).float(),
		"target_local_times": torch.nan_to_num(target_times / float(time_scale_ms)).float(),
		"target_global_times": torch.nan_to_num(target_times / float(time_scale_ms)).float(),
		"target_age_since_observed": torch.nan_to_num(target_age).float(),
		"target_valid_mask": target_valid.float(),
		"target_retained_mask": target_retained,
		"target_length": target_length,
		"sample_ID": sample_ids,
		"anchor_time_ms": torch.tensor([float(sample["anchor_time_ms"]) for sample in batch], dtype=torch.float32),
		"record_id": [str(sample["record_id"]) for sample in batch],
		"subject_id": [str(sample["subject_id"]) for sample in batch],
		"anchor_id": [str(sample["anchor_id"]) for sample in batch],
	}


def load_human_activity_online_protocol(
	raw_path: str | Path,
	history_window_ms: Optional[float] = 3000.0,
	pred_window_ms: float = 300.0,
	anchor_stride_ms: float = 4000.0,
	min_history_events: int = 1,
	time_scale_ms: float = 3000.0,
	dtype: torch.dtype = torch.float32,
) -> HumanActivityOnlineProtocol:
	if history_window_ms is not None and history_window_ms <= 0.0:
		raise ValueError("history_window_ms must be positive or None")
	if pred_window_ms <= 0.0 or anchor_stride_ms <= 0.0 or time_scale_ms <= 0.0:
		raise ValueError("pred_window_ms, anchor_stride_ms, and time_scale_ms must be positive")
	record_list = read_human_activity_records(raw_path=raw_path, dtype=dtype)
	raw_records = {record.record_id: record for record in record_list}
	if len(raw_records) != len(record_list):
		raise ValueError("HumanActivity record ids must be unique")
	record_ids = [record.record_id for record in record_list]
	train_ids, val_ids, test_ids = _split_record_ids(record_ids)
	mean, std = _normalization_stats(raw_records, train_ids)
	records = _normalize_records(raw_records, mean, std)
	stream_offsets = {
		"train": _record_stream_offsets(records, train_ids),
		"val": _record_stream_offsets(records, val_ids),
		"test": _record_stream_offsets(records, test_ids),
	}
	samples = {
		"train": _build_samples(records, train_ids, stream_offsets["train"], history_window_ms, pred_window_ms, anchor_stride_ms, min_history_events, time_scale_ms),
		"val": _build_samples(records, val_ids, stream_offsets["val"], history_window_ms, pred_window_ms, anchor_stride_ms, min_history_events, time_scale_ms),
		"test": _build_samples(records, test_ids, stream_offsets["test"], history_window_ms, pred_window_ms, anchor_stride_ms, min_history_events, time_scale_ms),
	}
	all_samples = samples["train"] + samples["val"] + samples["test"]
	if not all_samples:
		raise ValueError("HumanActivity online protocol produced no rolling samples")
	seq_len_max_irr = max(int(sample["x"].shape[0]) for sample in all_samples)
	pred_len_max_irr = max(int(sample["target"].shape[0]) for sample in all_samples)
	tpatch_event_capacity = _tpatch_max_event_capacity(samples["train"])
	total_records = len(record_ids)
	return HumanActivityOnlineProtocol(
		records=records,
		samples=samples,
		train_ids=train_ids,
		val_ids=val_ids,
		test_ids=test_ids,
		stream_offsets=stream_offsets,
		history_window_ms=history_window_ms,
		pred_window_ms=float(pred_window_ms),
		anchor_stride_ms=float(anchor_stride_ms),
		min_history_events=int(min_history_events),
		time_scale_ms=float(time_scale_ms),
		mean=mean,
		std=std,
		seq_len_max_irr=int(seq_len_max_irr),
		pred_len_max_irr=int(pred_len_max_irr),
		tpatch_event_capacity=int(tpatch_event_capacity),
		split_rule=HUMAN_ACTIVITY_SPLIT_RULE,
		nominal_split_ratios=dict(HUMAN_ACTIVITY_NOMINAL_SPLIT_RATIOS),
		actual_split_ratios={
			"train": len(train_ids) / total_records,
			"val": len(val_ids) / total_records,
			"test": len(test_ids) / total_records,
		},
	)
