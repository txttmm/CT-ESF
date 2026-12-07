from __future__ import annotations

import csv
import io
import math
import tarfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


PHYSIONET_P12_SET_FILES: Mapping[str, str] = {
	"A": "set-a.tar.gz",
	"B": "set-b.tar.gz",
	"C": "set-c.tar.gz",
}

PHYSIONET_P12_GENERAL_DESCRIPTORS = {
	"Age",
	"Gender",
	"Height",
	"ICUType",
	"Weight",
}

PHYSIONET_P12_VARIABLES: Sequence[str] = (
	"pH",
	"PaCO2",
	"PaO2",
	"FiO2",
	"MechVent",
	"DiasABP",
	"HR",
	"MAP",
	"SysABP",
	"Temp",
	"GCS",
	"Urine",
	"HCT",
	"BUN",
	"Creatinine",
	"Glucose",
	"HCO3",
	"Mg",
	"Platelets",
	"K",
	"Na",
	"WBC",
	"NIDiasABP",
	"NIMAP",
	"NISysABP",
	"RespRate",
	"ALP",
	"ALT",
	"AST",
	"Bilirubin",
	"SaO2",
	"Lactate",
	"Albumin",
	"TroponinT",
	"Cholesterol",
	"TroponinI",
)


def _parse_hour_minute(value: str) -> tuple[int, int]:
	try:
		hour_text, minute_text = value.split(":", maxsplit=1)
		return int(hour_text), int(minute_text)
	except ValueError as exc:
		raise ValueError(f"invalid PhysioNet time value: {value!r}") from exc


def _empty_bucket() -> Dict[str, float]:
	return {name: math.nan for name in PHYSIONET_P12_VARIABLES}


def _empty_counts() -> Dict[str, int]:
	return {name: 0 for name in PHYSIONET_P12_VARIABLES}


def _average_bucket(bucket: Mapping[str, float], counts: Mapping[str, int]) -> Dict[str, float]:
	averaged: Dict[str, float] = {}
	for name in PHYSIONET_P12_VARIABLES:
		count = counts[name]
		averaged[name] = bucket[name] / count if count > 0 else math.nan
	return averaged


def _read_physionet_record(handle: io.BufferedIOBase) -> tuple[int, pd.DataFrame]:
	"""Read one PhysioNet record with deterministic hourly mean aggregation."""

	text = io.TextIOWrapper(handle, encoding="utf-8")
	reader = csv.reader(text)
	try:
		next(reader)
	except StopIteration as exc:
		raise ValueError("empty PhysioNet record") from exc

	record_id: Optional[int] = None
	current_hour: Optional[int] = None
	seen_measurement = False
	bucket = _empty_bucket()
	counts = _empty_counts()
	rows: List[Dict[str, float]] = []
	row_times: List[int] = []

	for row in reader:
		if len(row) != 3:
			continue
		time_value, parameter, value_text = (part.strip() for part in row)
		hour, minute = _parse_hour_minute(time_value)
		time_minutes = hour * 60 + minute

		if parameter == "RecordID":
			record_id = int(float(value_text))
			continue
		if parameter in PHYSIONET_P12_GENERAL_DESCRIPTORS and time_minutes == 0:
			continue

		try:
			value = float(value_text)
		except ValueError:
			continue
		if parameter not in bucket:
			continue

		hour_bucket = time_minutes // 60
		if current_hour == hour_bucket or not seen_measurement:
			if not seen_measurement:
				current_hour = hour_bucket
			if math.isnan(bucket[parameter]):
				bucket[parameter] = 0.0
			bucket[parameter] += value
			counts[parameter] += 1
			seen_measurement = True
			continue

		if current_hour is not None:
			rows.append(_average_bucket(bucket, counts))
			row_times.append(int(current_hour))
		current_hour = hour_bucket
		bucket = _empty_bucket()
		counts = _empty_counts()
		bucket[parameter] = value
		counts[parameter] = 1
		seen_measurement = True

	if seen_measurement and current_hour is not None:
		rows.append(_average_bucket(bucket, counts))
		row_times.append(int(current_hour))

	if record_id is None:
		raise ValueError("RecordID not found in PhysioNet record")

	frame = pd.DataFrame(
		rows,
		index=pd.Index(row_times, name="Time"),
		columns=list(PHYSIONET_P12_VARIABLES),
		dtype="float32",
	)
	return record_id, frame


def _iter_tar_records(path: Path) -> Iterable[tuple[int, pd.DataFrame]]:
	with tarfile.open(path, mode="r:gz") as archive:
		for member in archive.getmembers():
			if not member.isfile():
				continue
			extracted = archive.extractfile(member)
			if extracted is None:
				continue
			with extracted:
				yield _read_physionet_record(extracted)


def _load_raw_physionet_frame(raw_root: Path) -> pd.DataFrame:
	frames: List[pd.DataFrame] = []
	for split_key in ("A", "B", "C"):
		path = raw_root / PHYSIONET_P12_SET_FILES[split_key]
		if not path.exists():
			raise FileNotFoundError(f"PhysioNet P12 archive not found: {path}")
		for record_id, frame in _iter_tar_records(path):
			if frame.empty:
				continue
			frame = frame.copy()
			frame.index = pd.MultiIndex.from_arrays(
				[
					np.full(len(frame), record_id, dtype=np.int64),
					frame.index.to_numpy(dtype=np.float32),
				],
				names=("RecordID", "Time"),
			)
			frames.append(frame)

	if not frames:
		raise ValueError(f"no PhysioNet P12 records were loaded from {raw_root}")
	return pd.concat(frames, axis=0).astype("float32")


def _standardize_values_train_only(values: pd.DataFrame, train_ids: Sequence[int]) -> pd.DataFrame:
	record_ids = values.index.get_level_values("RecordID")
	train_mask = record_ids.isin(train_ids)
	if not train_mask.any():
		raise ValueError("train split has no rows for normalization")
	train_array = values.loc[train_mask].to_numpy(dtype=np.float64, copy=True)
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", category=RuntimeWarning)
		mean = np.nanmean(train_array, axis=0)
		std = np.nanstd(train_array, axis=0)
	mean = np.where(np.isfinite(mean), mean, 0.0)
	std = np.where(np.isfinite(std) & (std > 0.0), std, 1.0)
	array = values.to_numpy(dtype=np.float64, copy=True)
	with np.errstate(divide="ignore", invalid="ignore"):
		standardized = (array - mean) / std
	frame = pd.DataFrame(
		standardized.astype("float32"),
		index=values.index,
		columns=values.columns,
	)
	frame = frame.where((frame > -5.0) & (frame < 5.0))
	train_frame = frame.loc[train_mask]
	return frame.loc[:, ~train_frame.isna().all(axis=0)].copy()


def _ordered_unique_ints(values: Sequence[int] | np.ndarray) -> List[int]:
	return [int(value) for value in pd.unique(np.asarray(values, dtype=np.int64))]


def _ordered_split(
	ids: Sequence[int],
	train_ratio: float,
	val_ratio: float,
) -> tuple[List[int], List[int], List[int]]:
	if not 0.0 < train_ratio < 1.0 or not 0.0 <= val_ratio < 1.0:
		raise ValueError("split ratios are invalid")
	if train_ratio + val_ratio >= 1.0:
		raise ValueError("train_ratio + val_ratio must be < 1")
	train_count = int(len(ids) * train_ratio)
	val_count = int(len(ids) * val_ratio)
	if train_count <= 0:
		raise ValueError("split would leave an empty train partition")
	if train_count + val_count >= len(ids):
		raise ValueError("split would leave an empty test partition")
	return (
		list(ids[:train_count]),
		list(ids[train_count:train_count + val_count]),
		list(ids[train_count + val_count:]),
	)


def _build_tensors(frame: pd.DataFrame, dtype: torch.dtype) -> Dict[int, tuple[torch.Tensor, torch.Tensor]]:
	tensors: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
	ids = _ordered_unique_ints(frame.index.get_level_values("RecordID").to_numpy())
	for record_id in ids:
		group = frame.xs(record_id, level="RecordID", drop_level=False)
		times = group.index.get_level_values("Time").to_numpy(dtype=np.float32)
		if times.size > 1 and np.any(np.diff(times) < 0.0):
			raise ValueError(f"PhysioNet times must be monotonic non-decreasing for record {record_id}")
		values = group.to_numpy(dtype=np.float32, copy=True)
		tensors[record_id] = (
			torch.tensor(times, dtype=dtype),
			torch.tensor(values, dtype=dtype),
		)
	return tensors


@dataclass
class PhysionetP12EventFlowProtocol:
	tensors: Dict[int, tuple[torch.Tensor, torch.Tensor]]
	feature_names: List[str]
	train_ids: List[int]
	val_ids: List[int]
	test_ids: List[int]
	pred_len: int
	seq_len: int
	seq_len_max_irr: int
	pred_len_max_irr: int

	@property
	def input_dim(self) -> int:
		return len(self.feature_names)

	def split_ids(self, split: str) -> List[int]:
		if split == "train":
			return self.train_ids
		if split == "val":
			return self.val_ids
		if split == "test":
			return self.test_ids
		if split == "test_all":
			return self.train_ids + self.val_ids + self.test_ids
		raise ValueError("split must be one of: train, val, test, test_all")

	def get_dataset(self, split: str) -> "PhysionetP12EventFlowDataset":
		return PhysionetP12EventFlowDataset(protocol=self, split=split)

	def make_collate_fn(self) -> Callable[[List[Dict[str, torch.Tensor]]], Dict[str, torch.Tensor]]:
		return lambda batch: collate_physionet_p12_eventflow(
			batch=batch,
			seq_len_max_irr=self.seq_len_max_irr,
			pred_len_max_irr=self.pred_len_max_irr,
		)


class PhysionetP12EventFlowDataset(Dataset):
	"""PhysioNet 2012 EventFlow forecasting samples."""

	def __init__(self, protocol: PhysionetP12EventFlowProtocol, split: str = "train") -> None:
		self.protocol = protocol
		self.split = split
		self.ids = []
		for record_id in protocol.split_ids(split):
			times, _ = protocol.tensors[record_id]
			first_target = int((times < protocol.seq_len).sum().item())
			if first_target > 0 and first_target < times.shape[0]:
				self.ids.append(record_id)

	def __len__(self) -> int:
		return len(self.ids)

	@property
	def input_dim(self) -> int:
		return self.protocol.input_dim

	def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
		record_id = self.ids[index]
		times, values = self.protocol.tensors[record_id]
		observed = times < self.protocol.seq_len
		first_target = int(observed.sum().item())
		target_end = min(first_target + self.protocol.pred_len, times.shape[0])
		return {
			"x_mark": times[:first_target],
			"x": values[:first_target],
			"y_mark": times[first_target:target_end],
			"y": values[first_target:target_end],
			"sample_ID": torch.tensor(float(record_id), dtype=values.dtype),
		}


def _history_variable_age(
	times: torch.Tensor,
	mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	if times.dim() != 2:
		raise ValueError("times must have shape [B, T]")
	if mask.dim() != 3 or mask.shape[:2] != times.shape:
		raise ValueError("mask must have shape [B, T, D]")
	mask_bool = mask > 0
	batch_size, _, input_dim = mask.shape
	last_observed_time = torch.zeros(
		batch_size,
		input_dim,
		device=times.device,
		dtype=times.dtype,
	)
	seen = torch.zeros(
		batch_size,
		input_dim,
		device=times.device,
		dtype=torch.bool,
	)
	ages = []
	for index in range(times.shape[1]):
		current_time = times[:, index].unsqueeze(-1)
		age = torch.where(seen, current_time - last_observed_time, current_time)
		ages.append(torch.nan_to_num(age, nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0))
		observed = mask_bool[:, index]
		last_observed_time = torch.where(observed, current_time, last_observed_time)
		seen = seen | observed
	return torch.stack(ages, dim=1), last_observed_time, seen


def _target_variable_age(
	target_times: torch.Tensor,
	last_observed_time: torch.Tensor,
	seen: torch.Tensor,
) -> torch.Tensor:
	if target_times.dim() != 2:
		raise ValueError("target_times must have shape [B, T]")
	age = target_times.unsqueeze(-1) - last_observed_time.unsqueeze(1)
	default_age = target_times.unsqueeze(-1).expand_as(age)
	age = torch.where(seen.unsqueeze(1), age, default_age)
	return torch.nan_to_num(age, nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)


def collate_physionet_p12_eventflow(
	batch: List[Dict[str, torch.Tensor]],
	seq_len_max_irr: int,
	pred_len_max_irr: int,
) -> Dict[str, torch.Tensor]:
	if not batch:
		raise ValueError("batch must not be empty")
	if seq_len_max_irr <= 0 or pred_len_max_irr <= 0:
		raise ValueError("max irregular lengths must be positive")

	xs = [sample["x"] for sample in batch]
	ys = [sample["y"] for sample in batch]
	x_marks = [sample["x_mark"] for sample in batch]
	y_marks = [sample["y_mark"] for sample in batch]
	x_masks = [sample["x"].isfinite() for sample in batch]
	y_masks = [sample["y"].isfinite() for sample in batch]
	x_time_masks = [torch.ones_like(sample["x_mark"], dtype=torch.bool) for sample in batch]
	y_time_masks = [torch.ones_like(sample["y_mark"], dtype=torch.bool) for sample in batch]
	sample_ids = torch.stack([sample["sample_ID"] for sample in batch]).float()

	input_dim = xs[0].shape[-1]
	dtype = xs[0].dtype
	device = xs[0].device
	xs.append(torch.zeros(seq_len_max_irr, input_dim, dtype=dtype, device=device))
	x_marks.append(torch.zeros(seq_len_max_irr, dtype=dtype, device=device))
	x_masks.append(torch.zeros(seq_len_max_irr, input_dim, dtype=torch.bool, device=device))
	x_time_masks.append(torch.zeros(seq_len_max_irr, dtype=torch.bool, device=device))
	ys.append(torch.zeros(pred_len_max_irr, input_dim, dtype=dtype, device=device))
	y_marks.append(torch.zeros(pred_len_max_irr, dtype=dtype, device=device))
	y_masks.append(torch.zeros(pred_len_max_irr, input_dim, dtype=torch.bool, device=device))
	y_time_masks.append(torch.zeros(pred_len_max_irr, dtype=torch.bool, device=device))

	xs_padded = pad_sequence(xs, batch_first=True, padding_value=float("nan"))[:-1]
	x_marks_padded = pad_sequence(x_marks, batch_first=True, padding_value=float("nan"))[:-1]
	x_masks_padded = pad_sequence(x_masks, batch_first=True)[:-1]
	x_time_masks_padded = pad_sequence(x_time_masks, batch_first=True)[:-1]
	ys_padded = pad_sequence(ys, batch_first=True, padding_value=float("nan"))[:-1]
	y_marks_padded = pad_sequence(y_marks, batch_first=True, padding_value=float("nan"))[:-1]
	y_masks_padded = pad_sequence(y_masks, batch_first=True)[:-1]
	y_time_masks_padded = pad_sequence(y_time_masks, batch_first=True)[:-1]

	x_masks_float = x_masks_padded.float()
	x_marks_fixed = torch.nan_to_num(x_marks_padded, nan=0.0).float()
	y_marks_fixed = torch.nan_to_num(y_marks_padded, nan=0.0).float()
	age_since_observed, last_variable_time, variable_seen = _history_variable_age(
		times=x_marks_fixed,
		mask=x_masks_float.float(),
	)
	target_age_since_observed = _target_variable_age(
		target_times=y_marks_fixed,
		last_observed_time=last_variable_time,
		seen=variable_seen,
	)
	history_length = x_time_masks_padded.sum(dim=1).long()
	target_length = y_time_masks_padded.sum(dim=1).long()
	last_indices = history_length.clamp_min(1) - 1
	last_observed_time = x_marks_fixed[
		torch.arange(x_marks_fixed.shape[0], device=x_marks_fixed.device),
		last_indices,
	]
	last_observed_time = torch.where(
		history_length > 0,
		last_observed_time,
		torch.zeros_like(last_observed_time),
	)

	return {
		"x": torch.nan_to_num(xs_padded).float(),
		"x_mark": x_marks_fixed.unsqueeze(-1),
		"x_mask": x_masks_float.float(),
		"mask": x_masks_float.float(),
		"times": x_marks_fixed,
		"local_times": x_marks_fixed / 48.0,
		"global_times": x_marks_fixed / 48.0,
		"age_since_observed": age_since_observed.float(),
		"y": torch.nan_to_num(ys_padded).float(),
		"y_mark": y_marks_fixed.unsqueeze(-1),
		"y_mask": y_masks_padded.float(),
		"target": torch.nan_to_num(ys_padded).float(),
		"target_mask": y_masks_padded.float(),
		"target_times": y_marks_fixed,
		"target_local_times": y_marks_fixed / 48.0,
		"target_global_times": y_marks_fixed / 48.0,
		"target_valid_mask": y_time_masks_padded.float(),
		"target_age_since_observed": target_age_since_observed.float(),
		"history_length": history_length,
		"target_length": target_length,
		"last_observed_time": last_observed_time,
		"sample_ID": sample_ids,
	}


def load_physionet_p12_eventflow_protocol(
	raw_root: str | Path,
	seq_len: int = 36,
	pred_len: int = 3,
	expected_feature_dim: Optional[int] = None,
	train_ratio: float = 0.81,
	val_ratio: float = 0.09,
	dtype: torch.dtype = torch.float32,
) -> PhysionetP12EventFlowProtocol:
	if seq_len <= 0:
		raise ValueError("seq_len must be positive")
	if pred_len <= 0:
		raise ValueError("pred_len must be positive")
	if seq_len + pred_len > 96:
		raise ValueError("seq_len + pred_len must be <= 96 for P12")

	raw_frame = _load_raw_physionet_frame(Path(raw_root))
	ids = _ordered_unique_ints(raw_frame.index.get_level_values("RecordID").to_numpy())
	train_ids, val_ids, test_ids = _ordered_split(ids, train_ratio=train_ratio, val_ratio=val_ratio)
	value_frame = _standardize_values_train_only(raw_frame, train_ids=train_ids)
	feature_names = list(value_frame.columns)
	if expected_feature_dim is not None and len(feature_names) != expected_feature_dim:
		raise ValueError(
			f"P12 expected {expected_feature_dim} features after preprocessing, "
			f"but found {len(feature_names)}: {feature_names}"
		)

	tensors = _build_tensors(value_frame, dtype=dtype)

	seq_len_max_irr = 1
	pred_len_max_irr = 1
	for record_id in ids:
		times, _ = tensors[record_id]
		first_target = int((times < seq_len).sum().item())
		target_len = max(0, min(pred_len, times.shape[0] - first_target))
		seq_len_max_irr = max(seq_len_max_irr, first_target)
		pred_len_max_irr = max(pred_len_max_irr, target_len)

	return PhysionetP12EventFlowProtocol(
		tensors=tensors,
		feature_names=feature_names,
		train_ids=train_ids,
		val_ids=val_ids,
		test_ids=test_ids,
		pred_len=pred_len,
		seq_len=seq_len,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
	)
