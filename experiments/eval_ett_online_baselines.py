from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import os
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eventflow_apn_common import (
	_build_eventflow_model,
	_set_seed,
	_to_device,
	evaluate_eventflow,
	masked_metric_sums,
	masked_mse_loss,
	train_eventflow,
)
from experiments.eventflow_online_reporting_common import append_csv_row, write_csv_rows
from experiments.irregular_online_baseline_common import IrregularReferenceSpec, UNDER_CALI_UPDATE_PROTOCOL
from experiments.eval_ett_online_continual_eventflow import (
	MetricAccumulator as EventFlowMetricAccumulator,
	_iter_test_events,
	_online_config,
	_resolve_slow_burnin_events,
	_slow_replay_update,
)
from experiments.odestream_ett_baseline import (
	ODESTREAM_ADAPTER_PROTOCOL,
	ODESTREAM_HIDDEN_DIM,
	ODESTREAM_INPUT_DIM,
	ODESTREAM_LATENT_DIM,
	ODESTREAM_METHOD,
	ODESTREAM_OFFICIAL_COMMIT,
	ODESTREAM_TIL_LAYERS,
	ODEStreamOnlineAdapter,
	ODEStreamSourceAdapter,
	evaluate_odestream_source,
	evaluate_odestream_stream,
	odestream_hyperparams,
	state_dict_fingerprint,
	train_odestream_source,
	validate_odestream_checkpoint,
)
from src.datasets import ETTOnlineProtocol, collate_ett_online, validate_keep_probs
from src.stream import EventFlowOnlineRunner, OnlineContinualLearner


PROTOCOL = "ett_irregular_online_baselines_v1"
BASE_EVENTFLOW_PROTOCOL = "ett_eventflow_online_continual_v1"
IRREGULAR_ADAPTER_PROTOCOL = "retained_events_padding_v1"
UNDER_CALI_ADAPTER_PROTOCOL = "under_cali_irregular_source_calibration_v1"
IRREGULAR_SOURCE_SELECTION_PROTOCOL = "best_lr_candidate_state_v1"
UNDER_CALI_STREAM_CLOCK_PROTOCOL = "all_retained_events_query_then_feedback_v1"
ETTH_REFERENCE_TIME_PROTOCOL = "etth_rolling_window_reference_time_v1"
ETTH_REFERENCE_TIME_MODE = "rolling_window_local_0_1"
ETTH_GRAFITI_QUERY_MASK_PROTOCOL = "etth_query_valid_padding_mask_v1"
ETTH_TPATCH_PATCH_PROTOCOL = "etth_physical_patch_6h_capacity7_v1"
ETTH_REFERENCE_DATASETS = frozenset({"ETTh1", "ETTh2"})
ETTH_REFERENCE_SOURCE_METHODS = frozenset({"APN", "GraFITi", "tPatchGNN"})
ETTH_REFERENCE_HISTORY_HOURS = 96.0
ETTH_REFERENCE_PREDICTION_HOURS = 24.0
ETTH_TPATCH_PATCH_WIDTH_HOURS = 6.0
ETTH_TPATCH_HISTORY_PATCH_COUNT = 16
ETTH_TPATCH_EVENT_CAPACITY = 7
METHOD_ORDER = (
	"GRU_D",
	"CRU",
	"GraFITi",
	"tPatchGNN",
	"APN",
	"UnderCali-GRU_D",
	"UnderCali-GraFITi",
	"UnderCali-tPatchGNN",
	"ODEStream-online",
	"EventFlow",
)
IRREGULAR_METHODS = ("GRU_D", "CRU", "GraFITi", "tPatchGNN", "APN")
UNDER_CALI_IRREGULAR_METHODS = ("UnderCali-GRU_D", "UnderCali-GraFITi", "UnderCali-tPatchGNN")
DEFAULT_SAVE_RESULTS = "outputs/tables/ett_irregular_online_baselines_v1.csv"
DEFAULT_CHECKPOINT_DIR = "outputs/checkpoints/ett_irregular_online_baselines_v1"
DEFAULT_OFFLINE_LRS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
DEFAULT_ONLINE_LRS = (1e-5, 3e-5, 1e-4)
DEFAULT_UNDER_CALI_LRS = (1e-5, 3e-5, 1e-4, 1e-3)
APN_ROOT = REPO_ROOT / "refercode" / "APN"
UNDER_CALI_ROOT = REPO_ROOT / "refercode" / "Under-Cali"

CSV_FIELDNAMES = [
	"row_type",
	"method",
	"backbone",
	"dataset",
	"seed",
	"offline_lr",
	"online_lr",
	"uncertainty_lr",
	"keep_prob",
	"online_mode",
	"is_best",
	"val_mse",
	"val_mae",
	"test_mse",
	"test_mae",
	"num_eval",
	"epochs_trained",
	"best_val_mse",
	"batch_size",
	"history_span_hours",
	"seq_len_grid",
	"pred_len",
	"train_keep_prob",
	"requested_keep_prob",
	"realized_keep_prob",
	"slow_burnin_events",
	"protocol",
	"base_eventflow_protocol",
	"adapter_protocol",
	"normalization",
	"feature_names",
	"input_dim",
	"adapter_input_dim",
	"parameter_count",
	"trainable_parameter_count",
	"model_hyperparams",
	"source_checkpoint",
	"checkpoint_path",
	"teacher_method",
	"student_method",
	"calibrator_type",
	"adapt_inner_steps",
	"uses_dense_grid_adapter",
	"uses_retained_events",
	"update_label_mask",
	"ue_offline_trained",
	"under_cali_update_protocol",
	"stream_clock_protocol",
	"reference_adapter",
	"error_message",
]

_APN_MODEL_CACHE: Dict[str, type[nn.Module]] = {}
_UNDER_CALI_CLASS_CACHE: Optional[Dict[str, type[nn.Module]]] = None


def _json_dumps(value: object) -> str:
	return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _lr_key(value: float | str | None) -> str:
	if value in {"", None}:
		return ""
	return f"{float(value):.12g}"


def _count_parameters(model: nn.Module) -> tuple[int, int]:
	total = sum(parameter.numel() for parameter in model.parameters())
	trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
	return int(total), int(trainable)


def _parse_float_list(text: str) -> List[float]:
	values: List[float] = []
	for part in text.split(","):
		part = part.strip()
		if not part:
			continue
		value = float(part)
		if value <= 0.0:
			raise ValueError("learning rates and probabilities must be positive")
		values.append(value)
	if not values:
		raise ValueError("at least one value is required")
	return values


def _parse_keep_probs(text: str) -> tuple[float, ...]:
	return validate_keep_probs(float(value) for value in text.split(",") if value.strip())


def _resolve_methods(model_name: str, skip_eventflow: bool = False) -> List[str]:
	if model_name == "all":
		methods = list(METHOD_ORDER)
	else:
		methods = [part.strip() for part in model_name.split(",") if part.strip()]
		if not methods:
			raise ValueError("model_name must not be empty")
	unknown = [method for method in methods if method not in METHOD_ORDER]
	if unknown:
		raise ValueError(f"model_name must be one of all,{','.join(METHOD_ORDER)}; got {','.join(unknown)}")
	if skip_eventflow:
		methods = [method for method in methods if method != "EventFlow"]
	return methods


def _reference_source_method(method: str) -> str:
	return method.replace("UnderCali-", "")


def _reference_adapter_protocol(method: str) -> str:
	source_method = _reference_source_method(method)
	if source_method == "APN":
		return "etth_apn_rolling_local_time_v1"
	if source_method == "GraFITi":
		return "etth_grafiti_rolling_local_query_valid_v1"
	if source_method == "tPatchGNN":
		return "etth_tpatch_rolling_local_physical_patch6h_v1"
	return ""


def _result_adapter_protocol(method: str, backbone: str = "") -> str:
	reference_protocol = _reference_adapter_protocol(method or backbone)
	if method in UNDER_CALI_IRREGULAR_METHODS and reference_protocol:
		return f"{UNDER_CALI_ADAPTER_PROTOCOL}+{reference_protocol}"
	if reference_protocol:
		return reference_protocol
	if method in UNDER_CALI_IRREGULAR_METHODS:
		return UNDER_CALI_ADAPTER_PROTOCOL
	if backbone in IRREGULAR_METHODS:
		return IRREGULAR_ADAPTER_PROTOCOL
	return ""


def _reference_checkpoint_metadata_for_dataset(dataset: str, method: str) -> Dict[str, object]:
	source_method = _reference_source_method(method)
	if dataset not in ETTH_REFERENCE_DATASETS or source_method not in ETTH_REFERENCE_SOURCE_METHODS:
		return {}
	metadata: Dict[str, object] = {
		"reference_adapter_protocol": _reference_adapter_protocol(method),
		"reference_time_protocol": ETTH_REFERENCE_TIME_PROTOCOL,
		"reference_time_mode": ETTH_REFERENCE_TIME_MODE,
		"reference_anchor_time_key": "last_observed_time",
		"reference_history_span_hours": ETTH_REFERENCE_HISTORY_HOURS,
		"reference_prediction_span_hours": ETTH_REFERENCE_PREDICTION_HOURS,
		"reference_window_span_hours": ETTH_REFERENCE_HISTORY_HOURS + ETTH_REFERENCE_PREDICTION_HOURS,
		"reference_interval_hours": 1.0,
		"reference_history_endpoint_policy": "inclusive_window_start_and_anchor_v1",
		"reference_query_tail_policy": "retain_short_query_fixed_denominator_v1",
		"normalization": "train_split_zscore",
	}
	if source_method == "GraFITi":
		metadata.update(
			{
				"grafiti_query_mask_protocol": ETTH_GRAFITI_QUERY_MASK_PROTOCOL,
				"use_query_schedule_mask": True,
			}
		)
	if source_method == "tPatchGNN":
		metadata.update(
			{
				"tpatch_patch_protocol": ETTH_TPATCH_PATCH_PROTOCOL,
				"tpatch_physical_patch_width_hours": ETTH_TPATCH_PATCH_WIDTH_HOURS,
				"tpatch_history_patch_count": ETTH_TPATCH_HISTORY_PATCH_COUNT,
				"tpatch_event_capacity": ETTH_TPATCH_EVENT_CAPACITY,
				"tpatch_packed_seq_len": ETTH_TPATCH_HISTORY_PATCH_COUNT * ETTH_TPATCH_EVENT_CAPACITY,
				"tpatch_history_order_protocol": "physical_time_ascending_v1",
				"tpatch_legacy_event_count_patch_count": 17,
			}
		)
	return metadata


def _reference_checkpoint_metadata(protocol: ETTOnlineProtocol, method: str) -> Dict[str, object]:
	return _reference_checkpoint_metadata_for_dataset(protocol.dataset_name, method)


def _reference_data_protocol_metadata(
	protocol: ETTOnlineProtocol,
	method: str,
	train_keep_prob: float,
) -> Dict[str, object]:
	if not _reference_checkpoint_metadata(protocol, method):
		return {}
	return {
		"dataset": protocol.dataset_name,
		"data_sha256": str(protocol.data_sha256),
		"split_ranges": {
			name: [int(bounds[0]), int(bounds[1])]
			for name, bounds in sorted(protocol.split_ranges.items())
		},
		"expected_interval_hours": float(protocol.expected_interval_hours),
		"feature_names": list(protocol.feature_names),
		"input_dim": int(protocol.input_dim),
		"train_keep_prob": float(train_keep_prob),
		"normalization": "train_split_zscore",
	}


def _reference_adapter_spec(
	protocol: ETTOnlineProtocol,
	method: str,
) -> Optional[IrregularReferenceSpec]:
	metadata = _reference_checkpoint_metadata(protocol, method)
	if not metadata:
		return None
	if not math.isclose(float(protocol.expected_interval_hours), 1.0, rel_tol=0.0, abs_tol=1e-8):
		raise ValueError("ETTh reference adapters require a 1-hour timestamp interval")
	source_method = _reference_source_method(method)
	return IrregularReferenceSpec(
		protocol_id=ETTH_REFERENCE_TIME_PROTOCOL,
		reference_time_mode=ETTH_REFERENCE_TIME_MODE,
		history_span=ETTH_REFERENCE_HISTORY_HOURS,
		prediction_span=ETTH_REFERENCE_PREDICTION_HOURS,
		tpatch_physical_patch_width=ETTH_TPATCH_PATCH_WIDTH_HOURS,
		tpatch_history_patch_count=ETTH_TPATCH_HISTORY_PATCH_COUNT,
		tpatch_event_capacity=ETTH_TPATCH_EVENT_CAPACITY,
		use_query_schedule_mask=source_method == "GraFITi",
		reference_anchor_time_key="last_observed_time",
	)


def _validate_reference_windows(
	methods: Sequence[str],
	dataset: str,
	history_span_hours: float,
	pred_len: int,
) -> None:
	reference_methods = [
		method
		for method in methods
		if dataset in ETTH_REFERENCE_DATASETS
		and _reference_source_method(method) in ETTH_REFERENCE_SOURCE_METHODS
	]
	if not reference_methods:
		return
	if not math.isclose(
		float(history_span_hours), ETTH_REFERENCE_HISTORY_HOURS, rel_tol=0.0, abs_tol=1e-8
	):
		raise ValueError(
			"ETTh APN/GraFITi/tPatchGNN reference adapters require --history-span-hours 96"
		)
	if int(pred_len) != 24:
		raise ValueError("ETTh APN/GraFITi/tPatchGNN reference adapters require --pred-len 24")


def _dataset_alias(dataset: str) -> str:
	if dataset == "ETTh1":
		return "ETTh2"
	if dataset == "ETTm2":
		return "ETTm1"
	return dataset


def _seq_len_grid(history_span_hours: float, interval_hours: float) -> int:
	if history_span_hours <= 0.0 or interval_hours <= 0.0:
		raise ValueError("history span and interval must be positive")
	return int(math.floor(float(history_span_hours) / float(interval_hours) + 1e-9)) + 1


def _make_loader(
	dataset,
	batch_size: int,
	shuffle: bool,
	seed: int,
	num_workers: int,
	drop_last: bool = False,
) -> DataLoader:
	generator = torch.Generator().manual_seed(seed)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		drop_last=drop_last,
		num_workers=num_workers,
		generator=generator,
		collate_fn=collate_ett_online,
		pin_memory=torch.cuda.is_available(),
	)


def _checkpoint_dir(args: argparse.Namespace) -> Path:
	return Path(args.checkpoint_dir)


def _checkpoint_path(args: argparse.Namespace, method: str, seed: int, suffix: str = "best") -> Path:
	filename = f"{method}_seed{seed}_{suffix}.pt"
	return _checkpoint_dir(args) / filename


def _save_checkpoint(path: Path, payload: Dict[str, object]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(payload, path)


def _load_checkpoint(path: Path, device: torch.device) -> Dict[str, object]:
	if not path.exists():
		raise FileNotFoundError(f"checkpoint not found: {path}")
	payload = torch.load(path, map_location=device)
	if not isinstance(payload, dict):
		raise TypeError(f"checkpoint must contain a dict: {path}")
	return payload


def _validate_reference_checkpoint_payload(
	payload: Dict[str, object],
	path: Path,
	protocol: ETTOnlineProtocol,
	method: str,
	train_keep_prob: Optional[float] = None,
) -> None:
	expected = _reference_checkpoint_metadata(protocol, method)
	if not expected:
		return
	found = payload.get("reference_adapter")
	if found != expected:
		raise ValueError(
			f"{path} reference_adapter={found!r} is incompatible with expected {expected!r}"
		)
	if train_keep_prob is not None:
		expected_data_protocol = _reference_data_protocol_metadata(protocol, method, train_keep_prob)
		found_data_protocol = payload.get("reference_data_protocol")
		if found_data_protocol != expected_data_protocol:
			raise ValueError(
				f"{path} reference_data_protocol={found_data_protocol!r} is incompatible with "
				f"expected {expected_data_protocol!r}"
			)


def _load_irregular_source_checkpoint(
	path: Path,
	device: torch.device,
	*,
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	offline_lr: float,
	selection_val_mse: float,
	train_keep_prob: float,
) -> Dict[str, object]:
	payload = _load_checkpoint(path, device=device)
	if payload.get("method") != method:
		raise ValueError(f"{path} method={payload.get('method')!r} is incompatible with expected {method!r}")
	if payload.get("dataset") != protocol.dataset_name:
		raise ValueError(
			f"{path} dataset={payload.get('dataset')!r} is incompatible with expected {protocol.dataset_name!r}"
		)
	try:
		checkpoint_seed = int(payload.get("seed", -1))
	except (TypeError, ValueError) as error:
		raise ValueError(f"{path} has invalid seed={payload.get('seed')!r}") from error
	if checkpoint_seed != int(seed):
		raise ValueError(f"{path} seed={checkpoint_seed} is incompatible with expected {seed}")
	if _lr_key(payload.get("offline_lr")) != _lr_key(offline_lr):
		raise ValueError(
			f"{path} offline_lr={payload.get('offline_lr')!r} is incompatible with expected {_lr_key(offline_lr)}"
		)
	if payload.get("protocol") != PROTOCOL:
		raise ValueError(f"{path} protocol={payload.get('protocol')!r} is incompatible with expected {PROTOCOL!r}")
	if payload.get("source_selection_protocol") != IRREGULAR_SOURCE_SELECTION_PROTOCOL:
		raise ValueError(
			f"{path} source_selection_protocol={payload.get('source_selection_protocol')!r} "
			f"is incompatible with expected {IRREGULAR_SOURCE_SELECTION_PROTOCOL!r}"
		)
	_validate_reference_checkpoint_payload(
		payload,
		path,
		protocol,
		method,
		train_keep_prob=train_keep_prob,
	)
	try:
		checkpoint_val_mse = float(payload["selection_val_mse"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"{path} missing valid selection_val_mse") from error
	if not math.isclose(checkpoint_val_mse, float(selection_val_mse), rel_tol=1e-9, abs_tol=1e-12):
		raise ValueError(
			f"{path} selection_val_mse={checkpoint_val_mse} is incompatible with expected {selection_val_mse}"
		)
	if not isinstance(payload.get("state_dict"), dict):
		raise TypeError(f"{path} missing state_dict")
	return payload


def _load_reusable_irregular_source_checkpoint(
	path: Path,
	device: torch.device,
	*,
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	allowed_learning_rates: Sequence[float],
	train_keep_prob: float,
) -> Dict[str, object]:
	payload = _load_checkpoint(path, device=device)
	try:
		offline_lr = float(payload["offline_lr"])
		selection_val_mse = float(payload["selection_val_mse"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"{path} is missing reusable source-selection metadata") from error
	if not math.isfinite(offline_lr) or not math.isfinite(selection_val_mse):
		raise ValueError(f"{path} contains non-finite source-selection metadata")
	allowed_lr_keys = {_lr_key(learning_rate) for learning_rate in allowed_learning_rates}
	if _lr_key(offline_lr) not in allowed_lr_keys:
		raise ValueError(
			f"{path} offline_lr={offline_lr} is outside the current candidate set "
			f"{sorted(allowed_lr_keys)}"
		)
	return _load_irregular_source_checkpoint(
		path,
		device=device,
		method=method,
		protocol=protocol,
		seed=seed,
		offline_lr=offline_lr,
		selection_val_mse=selection_val_mse,
		train_keep_prob=train_keep_prob,
	)


def _load_reusable_under_cali_ue_checkpoint(
	path: Path,
	device: torch.device,
	*,
	method: str,
	source_method: str,
	seed: int,
	args: argparse.Namespace,
	protocol: ETTOnlineProtocol,
	source_state: Dict[str, torch.Tensor],
) -> Dict[str, object]:
	payload = _load_checkpoint(path, device=device)
	if payload.get("method") != method:
		raise ValueError(f"{path} method={payload.get('method')!r} is incompatible with expected {method!r}")
	try:
		checkpoint_seed = int(payload.get("seed", -1))
	except (TypeError, ValueError) as error:
		raise ValueError(f"{path} has invalid seed={payload.get('seed')!r}") from error
	if checkpoint_seed != int(seed):
		raise ValueError(f"{path} seed={checkpoint_seed} is incompatible with expected {seed}")
	if payload.get("protocol") != PROTOCOL:
		raise ValueError(f"{path} protocol={payload.get('protocol')!r} is incompatible with expected {PROTOCOL!r}")
	reference_metadata = _reference_checkpoint_metadata(protocol, method)
	if reference_metadata:
		if payload.get("dataset") != protocol.dataset_name:
			raise ValueError(
				f"{path} dataset={payload.get('dataset')!r} is incompatible with expected {protocol.dataset_name!r}"
			)
		_validate_reference_checkpoint_payload(
			payload,
			path,
			protocol,
			method,
			train_keep_prob=args.train_keep_prob,
		)
		expected_source_fingerprint = state_dict_fingerprint(source_state)
		if payload.get("source_state_fingerprint") != expected_source_fingerprint:
			raise ValueError(
				f"{path} source_state_fingerprint is incompatible with the selected {source_method} source"
			)
	state_dict = payload.get("state_dict")
	if not isinstance(state_dict, dict):
		raise TypeError(f"{path} missing state_dict")
	hyperparams = payload.get("hyperparams")
	if not isinstance(hyperparams, dict):
		raise TypeError(f"{path} missing hyperparams")
	if hyperparams.get("source") != source_method:
		raise ValueError(
			f"{path} source={hyperparams.get('source')!r} is incompatible with expected {source_method!r}"
		)
	try:
		checkpoint_lr = float(hyperparams["uncertainty_lr"])
		checkpoint_hidden_dim = int(hyperparams["uncertainty_hidden_dim"])
		best_val_mse = float(payload["best_val_mse"])
		seq_len_grid = int(payload["seq_len_grid"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"{path} is missing reusable uncertainty-estimator metadata") from error
	if _lr_key(checkpoint_lr) != _lr_key(args.uncertainty_lr):
		raise ValueError(
			f"{path} uncertainty_lr={checkpoint_lr} is incompatible with expected {_lr_key(args.uncertainty_lr)}"
		)
	if checkpoint_hidden_dim != int(args.uncertainty_hidden_dim):
		raise ValueError(
			f"{path} uncertainty_hidden_dim={checkpoint_hidden_dim} is incompatible with expected "
			f"{args.uncertainty_hidden_dim}"
		)
	if not math.isfinite(best_val_mse):
		raise ValueError(f"{path} contains non-finite best_val_mse={best_val_mse}")
	if seq_len_grid <= 0:
		raise ValueError(f"{path} has invalid seq_len_grid={seq_len_grid}")
	return payload


def _read_rows(path: Path) -> List[Dict[str, str]]:
	if not path.exists():
		return []
	with path.open("r", newline="", encoding="utf-8") as handle:
		return list(csv.DictReader(handle))


def _validate_under_cali_resume_rows(
	rows: Sequence[Dict[str, object]],
	methods: Sequence[str],
) -> None:
	selected = set(methods).intersection(UNDER_CALI_IRREGULAR_METHODS)
	if not selected:
		return
	online_row_types = {"online_lr_candidate", "online_best", "test_result"}
	for row in rows:
		if row.get("method") not in selected or row.get("row_type") not in online_row_types:
			continue
		if str(row.get("error_message", "")).strip():
			continue
		if (
			row.get("under_cali_update_protocol") != UNDER_CALI_UPDATE_PROTOCOL
			or row.get("stream_clock_protocol") != UNDER_CALI_STREAM_CLOCK_PROTOCOL
		):
			raise ValueError(
				"existing Under-Cali online rows use a legacy or unknown update protocol; "
				"use a new result CSV for prediction_route_delayed_feedback_v1"
			)


def _parse_reference_adapter_metadata(value: object) -> Dict[str, object]:
	if isinstance(value, dict):
		return dict(value)
	if value is None or value == "":
		return {}
	try:
		parsed = json.loads(str(value))
	except json.JSONDecodeError as error:
		raise ValueError("existing row has invalid reference_adapter metadata") from error
	if not isinstance(parsed, dict):
		raise ValueError("existing row reference_adapter metadata must be an object")
	return parsed


def _validate_reference_resume_rows(
	rows: Sequence[Dict[str, object]],
	methods: Sequence[str],
	dataset: str,
) -> None:
	selected: set[str] = set()
	if dataset in ETTH_REFERENCE_DATASETS:
		for method in methods:
			source_method = _reference_source_method(method)
			if source_method not in ETTH_REFERENCE_SOURCE_METHODS:
				continue
			selected.add(method)
			selected.add(source_method)
	if not selected:
		return
	for row in rows:
		method = str(row.get("method", ""))
		if method not in selected or str(row.get("dataset", dataset)) != dataset:
			continue
		if str(row.get("error_message", "")).strip():
			continue
		expected = _reference_checkpoint_metadata_for_dataset(dataset, method)
		found = _parse_reference_adapter_metadata(row.get("reference_adapter"))
		expected_adapter_protocol = _result_adapter_protocol(method, _reference_source_method(method))
		if found != expected or str(row.get("adapter_protocol", "")) != expected_adapter_protocol:
			raise ValueError(
				"existing ETTh reference rows use a legacy or incompatible adapter; use a new result CSV"
			)


def _write_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
	write_csv_rows(path, rows, CSV_FIELDNAMES)


def _append_row(path: Path, row: Dict[str, object]) -> None:
	append_csv_row(path, row, CSV_FIELDNAMES)


def _success_row_exists(
	rows: Iterable[Dict[str, str]],
	row_type: str,
	method: str,
	seed: int,
	offline_lr: float | str | None = "",
	online_lr: float | str | None = "",
	keep_prob: float | str | None = "",
	online_mode: str = "",
) -> bool:
	for row in rows:
		if row.get("row_type") != row_type or row.get("method") != method:
			continue
		if row.get("error_message"):
			continue
		try:
			if int(row.get("seed", -1)) != int(seed):
				continue
		except (TypeError, ValueError):
			continue
		if _lr_key(offline_lr) and _lr_key(row.get("offline_lr")) != _lr_key(offline_lr):
			continue
		if _lr_key(online_lr) and _lr_key(row.get("online_lr")) != _lr_key(online_lr):
			continue
		if keep_prob not in {"", None} and str(row.get("keep_prob", "")) != str(keep_prob):
			continue
		if online_mode and row.get("online_mode") != online_mode:
			continue
		return True
	return False


def _candidate_rows(rows: Iterable[Dict[str, object]], row_type: str, method: str, seed: int) -> List[Dict[str, object]]:
	output = []
	for index, row in enumerate(rows):
		if row.get("row_type") != row_type or row.get("method") != method:
			continue
		try:
			if int(row.get("seed", -1)) != int(seed):
				continue
			val_mse = float(row["val_mse"])
		except (TypeError, ValueError, KeyError):
			continue
		if not math.isfinite(val_mse):
			continue
		item = dict(row)
		item["_candidate_index"] = index
		output.append(item)
	return output


def _select_best_lr(rows: Iterable[Dict[str, object]], row_type: str, method: str, seed: int, lr_field: str) -> Optional[float]:
	candidates = _candidate_rows(rows, row_type=row_type, method=method, seed=seed)
	if not candidates:
		return None
	best = min(
		candidates,
		key=lambda row: (
			float(row["val_mse"]),
			float(row[lr_field]),
			int(row.get("_candidate_index", 0)),
		),
	)
	return float(best[lr_field])


def _metadata_row(
	protocol: ETTOnlineProtocol,
	method: str,
	backbone: str,
	seed: int,
	batch_size: int,
	history_span_hours: float,
	seq_len_grid: int,
	pred_len: int,
	train_keep_prob: float,
	model_hyperparams: Dict[str, object],
	adapter_input_dim: int | str,
	parameter_count: int | str = "",
	trainable_parameter_count: int | str = "",
	source_checkpoint: str = "",
	checkpoint_path: str = "",
	teacher_method: str = "",
	student_method: str = "",
	calibrator_type: str = "",
	uncertainty_lr: float | str = "",
	adapt_inner_steps: int | str = "",
	uses_dense_grid_adapter: int | str = 0,
	uses_retained_events: int | str = "",
	update_label_mask: str = "",
	ue_offline_trained: int | str = "",
	slow_burnin_events: int | str = "",
) -> Dict[str, object]:
	if method == ODESTREAM_METHOD:
		adapter_protocol = ODESTREAM_ADAPTER_PROTOCOL
	else:
		adapter_protocol = _result_adapter_protocol(method, backbone)
	return {
		"method": method,
		"backbone": backbone,
		"dataset": protocol.dataset_name,
		"seed": int(seed),
		"batch_size": int(batch_size),
		"history_span_hours": float(history_span_hours),
		"seq_len_grid": int(seq_len_grid),
		"pred_len": int(pred_len),
		"train_keep_prob": float(train_keep_prob),
		"slow_burnin_events": slow_burnin_events,
		"protocol": PROTOCOL,
		"base_eventflow_protocol": BASE_EVENTFLOW_PROTOCOL,
		"adapter_protocol": adapter_protocol,
		"normalization": "train_split_zscore",
		"feature_names": json.dumps(protocol.feature_names),
		"input_dim": int(protocol.input_dim),
		"adapter_input_dim": adapter_input_dim,
		"parameter_count": parameter_count,
		"trainable_parameter_count": trainable_parameter_count,
		"model_hyperparams": _json_dumps(model_hyperparams),
		"source_checkpoint": source_checkpoint,
		"checkpoint_path": checkpoint_path,
		"teacher_method": teacher_method,
		"student_method": student_method,
		"calibrator_type": calibrator_type,
		"uncertainty_lr": _lr_key(uncertainty_lr),
		"adapt_inner_steps": adapt_inner_steps,
		"uses_dense_grid_adapter": uses_dense_grid_adapter,
		"uses_retained_events": uses_retained_events,
		"update_label_mask": update_label_mask,
		"ue_offline_trained": ue_offline_trained,
		"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL if method in UNDER_CALI_IRREGULAR_METHODS else "",
		"stream_clock_protocol": UNDER_CALI_STREAM_CLOCK_PROTOCOL if method in UNDER_CALI_IRREGULAR_METHODS else "",
		"reference_adapter": _json_dumps(_reference_checkpoint_metadata(protocol, method)),
		"error_message": "",
	}

def _install_under_cali_import_stubs() -> None:
	os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
	if "accelerate" not in sys.modules:
		accelerate_module = types.ModuleType("accelerate")

		def load_checkpoint_in_model(*args, **kwargs):
			return None

		accelerate_module.load_checkpoint_in_model = load_checkpoint_in_model
		sys.modules["accelerate"] = accelerate_module
	if "accelerate.utils" not in sys.modules:
		accelerate_utils = types.ModuleType("accelerate.utils")

		class DistributedDataParallelKwargs:
			def __init__(self, *args, **kwargs):
				pass

		class ProjectConfiguration:
			def __init__(self, *args, **kwargs):
				pass

		accelerate_utils.DistributedDataParallelKwargs = DistributedDataParallelKwargs
		accelerate_utils.ProjectConfiguration = ProjectConfiguration
		sys.modules["accelerate.utils"] = accelerate_utils

	data_module = types.ModuleType("data")
	data_provider_module = types.ModuleType("data.data_provider")
	data_factory_module = types.ModuleType("data.data_provider.data_factory")

	def data_provider(*args, **kwargs):
		raise RuntimeError("Under-Cali data_provider is disabled in the unified ETT runner")

	data_factory_module.data_provider = data_provider
	sys.modules["data"] = data_module
	sys.modules["data.data_provider"] = data_provider_module
	sys.modules["data.data_provider.data_factory"] = data_factory_module

	exp_module = types.ModuleType("exp")
	exp_basic_module = types.ModuleType("exp.exp_basic")

	class Exp_Basic:
		def __init__(self, *args, **kwargs):
			pass

	exp_basic_module.Exp_Basic = Exp_Basic
	sys.modules["exp"] = exp_module
	sys.modules["exp.exp_basic"] = exp_basic_module

	utils_module = types.ModuleType("utils")
	tools_module = types.ModuleType("utils.tools")

	class EarlyStopping:
		def __init__(self, *args, **kwargs):
			pass

	def _disabled_tool(*args, **kwargs):
		return None

	tools_module.EarlyStopping = EarlyStopping
	tools_module.test_params_flop = _disabled_tool
	tools_module.test_train_time = _disabled_tool
	tools_module.test_gpu_memory = _disabled_tool
	metrics_module = types.ModuleType("utils.metrics")
	metrics_module.metric = _disabled_tool
	globals_module = types.ModuleType("utils.globals")
	globals_module.logger = logging.getLogger("under_cali_reference")

	class _AcceleratorStub:
		is_main_process = True
		device = torch.device("cpu")

		def backward(self, loss):
			loss.backward()

		def prepare(self, *args):
			return args if len(args) != 1 else args[0]

	globals_module.accelerator = _AcceleratorStub()
	exp_configs_module = types.ModuleType("utils.ExpConfigs")

	class ExpConfigs:
		pass

	exp_configs_module.ExpConfigs = ExpConfigs
	sys.modules["utils"] = utils_module
	sys.modules["utils.tools"] = tools_module
	sys.modules["utils.metrics"] = metrics_module
	sys.modules["utils.globals"] = globals_module
	sys.modules["utils.ExpConfigs"] = exp_configs_module


def import_under_cali_classes() -> Dict[str, type[nn.Module]]:
	global _UNDER_CALI_CLASS_CACHE
	if _UNDER_CALI_CLASS_CACHE is not None:
		return _UNDER_CALI_CLASS_CACHE
	module_path = UNDER_CALI_ROOT / "exp" / "under_cali.py"
	if not module_path.exists():
		raise FileNotFoundError(f"Under-Cali reference file not found: {module_path}")
	_install_under_cali_import_stubs()
	module_name = "_under_cali_reference"
	spec = importlib.util.spec_from_file_location(module_name, module_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"cannot import Under-Cali module from {module_path}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	spec.loader.exec_module(module)
	_UNDER_CALI_CLASS_CACHE = {
		"OfflineUncertaintyEstimator": module.OfflineUncertaintyEstimator,
		"AdaptiveGDC_Calibration": module.AdaptiveGDC_Calibration,
		"Calibration": module.Calibration,
		"GCM": module.GCM,
	}
	return _UNDER_CALI_CLASS_CACHE


def _install_apn_import_stubs() -> None:
	utils_module = sys.modules.get("utils")
	if utils_module is None:
		utils_module = types.ModuleType("utils")
		utils_module.__path__ = []
		sys.modules["utils"] = utils_module

	exp_configs_module = types.ModuleType("utils.ExpConfigs")

	class ExpConfigs:
		pass

	exp_configs_module.ExpConfigs = ExpConfigs
	sys.modules["utils.ExpConfigs"] = exp_configs_module
	setattr(utils_module, "ExpConfigs", exp_configs_module)

	globals_module = types.ModuleType("utils.globals")
	globals_module.logger = logging.getLogger("apn_reference")
	sys.modules["utils.globals"] = globals_module
	setattr(utils_module, "globals", globals_module)


def _import_apn_model_class(method: str) -> type[nn.Module]:
	if method not in IRREGULAR_METHODS:
		raise ValueError(f"unsupported APN reference model: {method}")
	if method in _APN_MODEL_CACHE:
		return _APN_MODEL_CACHE[method]
	if not APN_ROOT.exists():
		raise FileNotFoundError(f"APN reference repository not found: {APN_ROOT}")
	if str(APN_ROOT) not in sys.path:
		sys.path.insert(0, str(APN_ROOT))
	_install_apn_import_stubs()
	module_names = {
		"GRU_D": "models.GRU_D",
		"CRU": "models.CRU",
		"GraFITi": "models.GraFITi",
		"tPatchGNN": "models.tPatchGNN",
		"APN": "models.APN",
	}
	module = importlib.import_module(module_names[method])
	model_class = module.Model
	_APN_MODEL_CACHE[method] = model_class
	return model_class


@contextmanager
def _cpu_safe_tpatch_cuda_init(enabled: bool):
	if not enabled:
		yield
		return
	original_cuda = torch.Tensor.cuda

	def _no_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
		return self

	torch.Tensor.cuda = _no_cuda
	try:
		yield
	finally:
		torch.Tensor.cuda = original_cuda


def _next_multiple(value: int, divisor: int) -> int:
	if divisor <= 0:
		raise ValueError("divisor must be positive")
	return int(math.ceil(value / divisor) * divisor)


def _effective_target_mask(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
	return batch["target_mask"] * batch["target_valid_mask"].unsqueeze(-1)


def _pad_time_history(
	x: torch.Tensor,
	x_mark: torch.Tensor,
	x_mask: torch.Tensor,
	target_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	current_len = x.shape[1]
	if current_len > target_len:
		raise ValueError(f"history length {current_len} exceeds configured target length {target_len}")
	if current_len == target_len:
		return x, x_mark, x_mask
	pad_len = target_len - current_len
	x = torch.cat([x, torch.zeros(x.shape[0], pad_len, x.shape[2], device=x.device, dtype=x.dtype)], dim=1)
	x_mark = torch.cat([x_mark, torch.zeros(x_mark.shape[0], pad_len, 1, device=x_mark.device, dtype=x_mark.dtype)], dim=1)
	x_mask = torch.cat([x_mask, torch.zeros(x_mask.shape[0], pad_len, x_mask.shape[2], device=x_mask.device, dtype=x_mask.dtype)], dim=1)
	return x, x_mark, x_mask


def _time_since_last_observed(times: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
	if times.dim() != 2 or observed_mask.dim() != 3:
		raise ValueError("times must be [B,T] and observed_mask must be [B,T,D]")
	if observed_mask.shape[:2] != times.shape:
		raise ValueError("observed_mask time shape must match times")
	deltas = torch.zeros_like(observed_mask)
	if times.shape[1] <= 1:
		return deltas
	step_dt = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
	for index in range(1, times.shape[1]):
		previous_seen = observed_mask[:, index - 1]
		deltas[:, index] = step_dt[:, index - 1].unsqueeze(-1) + (1.0 - previous_seen) * deltas[:, index - 1]
	return deltas


def _locf_from_history_only(x: torch.Tensor, observed_mask: torch.Tensor, empirical_mean: torch.Tensor) -> torch.Tensor:
	filled = torch.zeros_like(x)
	last_value = empirical_mean
	for index in range(x.shape[1]):
		current_observed = observed_mask[:, index]
		last_value = torch.where(current_observed > 0.0, x[:, index], last_value)
		filled[:, index] = last_value
	return filled


def _irregular_hyperparams(
	method: str,
	input_dim: int,
	seq_len_max_irr: int,
	pred_len: int,
	batch_size: int,
	learning_rate: float,
	tiny: bool = False,
) -> Dict[str, object]:
	d_model = 16 if tiny else 128
	common: Dict[str, object] = {
		"task_name": "short_term_forecast",
		"model_name": method,
		"features": "M",
		"seq_len": int(seq_len_max_irr),
		"label_len": 0,
		"pred_len": int(pred_len),
		"seq_len_max_irr": int(seq_len_max_irr),
		"pred_len_max_irr": int(pred_len),
		"enc_in": int(input_dim),
		"dec_in": int(input_dim),
		"c_out": int(input_dim),
		"batch_size": int(batch_size),
		"learning_rate": float(learning_rate),
		"n_classes": 2,
		"d_model": d_model,
		"n_heads": 2 if tiny else 8,
		"n_layers": 1,
		"dropout": 0.05,
		"patch_len": 4 if tiny else 12,
		"node_dim": 4 if tiny else 10,
		"tpatchgnn_te_dim": 4 if tiny else 10,
		"cru_num_basis": 4 if tiny else 15,
		"cru_bandwidth": 3,
		"cru_ts": 1.0,
		"apn_te_dim": 4 if tiny else 32,
		"apn_npatch": 4 if tiny else 16,
		"apn_patch_size": 4.0 if tiny else 16.0,
		"apn_nlayer": 1 if tiny else 2,
		"apn_attn_heads": 2 if tiny else 8,
	}
	if method == "APN":
		common.update(
			{
				"d_model": 12 if tiny else 24,
				"dropout": 0.1,
				"apn_npatch": 4 if tiny else 20,
				"apn_te_dim": 4 if tiny else 8,
				"apn_nlayer": 1 if tiny else 2,
				"apn_attn_heads": 2 if tiny else 8,
			}
		)
	elif method == "CRU":
		common.update({"d_model": 8 if tiny else 20, "cru_num_basis": 4 if tiny else 20, "cru_bandwidth": 3 if tiny else 10, "cru_ts": 0.2})
	elif method == "GraFITi":
		common.update({"d_model": 16 if tiny else 128, "n_layers": 1 if tiny else 2, "n_heads": 2 if tiny else 4})
	elif method == "tPatchGNN":
		patch_len = 2 if tiny else 6
		common.update(
			{
				"patch_len": patch_len,
				"seq_len": _next_multiple(seq_len_max_irr, patch_len),
				"seq_len_max_irr": _next_multiple(seq_len_max_irr, patch_len),
				"n_heads": 1,
				"tpatchgnn_te_dim": 4 if tiny else 10,
				"node_dim": 4 if tiny else 10,
			}
		)
	elif method == "GRU_D":
		common.update({"seq_len": int(seq_len_max_irr), "seq_len_max_irr": int(seq_len_max_irr)})
	else:
		raise ValueError(f"unsupported irregular method: {method}")
	return common


class IrregularBackboneAdapter(nn.Module):
	def __init__(self, method: str, model: nn.Module, config: SimpleNamespace) -> None:
		super().__init__()
		if method not in IRREGULAR_METHODS:
			raise ValueError(f"unsupported irregular method: {method}")
		self.method = method
		self.model = model
		self.config = config

	def _canonical_inputs(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		x = torch.nan_to_num(batch["x"]).float()
		x_mask = torch.nan_to_num(batch["mask"]).float().clamp(0.0, 1.0)
		y = torch.nan_to_num(batch["target"]).float()
		x_mark = torch.nan_to_num(batch["times"]).float().unsqueeze(-1) / 24.0
		y_mark = torch.nan_to_num(batch["target_times"]).float().unsqueeze(-1) / 24.0
		target_len = int(self.config.seq_len_max_irr)
		x, x_mark, x_mask = _pad_time_history(x, x_mark, x_mask, target_len=target_len)
		true = torch.nan_to_num(batch["target"]).float()
		return x, x_mark, x_mask, y, y_mark, true

	def _pad_future_queries(
		self,
		y: torch.Tensor,
		y_mark: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor, int]:
		query_len = int(y.shape[1])
		target_len = int(getattr(self.config, "pred_len_max_irr", None) or getattr(self.config, "pred_len", query_len))
		if query_len > target_len:
			raise ValueError(f"{self.method} query length {query_len} exceeds configured pred_len {target_len}")
		if query_len == target_len:
			return y, y_mark, query_len
		pad_len = target_len - query_len
		y = torch.cat(
			[
				y,
				torch.zeros(y.shape[0], pad_len, y.shape[2], device=y.device, dtype=y.dtype),
			],
			dim=1,
		)
		y_mark = torch.cat(
			[
				y_mark,
				torch.zeros(y_mark.shape[0], pad_len, y_mark.shape[2], device=y_mark.device, dtype=y_mark.dtype),
			],
			dim=1,
		)
		return y, y_mark, query_len

	def _forward_grud(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y, y_mark, query_len = self._pad_future_queries(y, y_mark)
		y_dummy = torch.zeros_like(y)
		x_padding = torch.zeros_like(y_dummy)
		X = torch.cat([x, x_padding], dim=1)
		observed_mask = torch.cat([x_mask, torch.zeros_like(y_dummy)], dim=1)
		times = torch.cat([x_mark[:, :, 0], y_mark[:, :, 0]], dim=1)
		deltas = _time_since_last_observed(times, observed_mask)
		counts = x_mask.sum(dim=1).clamp_min(1.0)
		empirical_mean = (x * x_mask).sum(dim=1) / counts
		empirical_mean = torch.nan_to_num(empirical_mean, nan=0.0, posinf=0.0, neginf=0.0)
		filled = _locf_from_history_only(X, observed_mask, empirical_mean)
		representation, _ = self.model.backbone(X, observed_mask, deltas, empirical_mean, filled)
		reconstruction = self.model.output_projection(representation)
		target_start = int(x.shape[1])
		return reconstruction[:, target_start : target_start + query_len, :]

	def _forward_reference_model(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y, y_mark, query_len = self._pad_future_queries(y, y_mark)
		y_dummy = torch.zeros_like(y)
		if self.method == "tPatchGNN":
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		elif self.method == "CRU":
			time_observed = x_mask.amax(dim=-1, keepdim=True).expand_as(x_mask)
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=time_observed,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		elif self.method == "GraFITi":
			query_mask = torch.ones_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=query_mask,
				exp_stage="test",
			)
		else:
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		if not isinstance(output, dict) or "pred" not in output:
			raise TypeError(f"{self.method} forward must return a dict containing pred")
		pred = torch.nan_to_num(output["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
		if pred.dim() != 3 or pred.shape[1] < query_len:
			raise ValueError(f"{self.method} pred must have shape [B, >=Q, D]")
		return pred[:, :query_len, :]

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		true = torch.nan_to_num(batch["target"]).float()
		mask = torch.nan_to_num(_effective_target_mask(batch)).float().clamp(0.0, 1.0)
		if self.method == "GRU_D":
			pred = self._forward_grud(batch)
		else:
			pred = self._forward_reference_model(batch)
		pred = torch.nan_to_num(pred.float(), nan=0.0, posinf=0.0, neginf=0.0)
		if pred.shape != true.shape:
			raise ValueError(f"{self.method} pred shape {tuple(pred.shape)} does not match target shape {tuple(true.shape)}")
		return {"pred": pred, "true": true, "mask": mask}


def build_irregular_adapter(
	method: str,
	protocol: ETTOnlineProtocol,
	history_span_hours: float,
	pred_len: int,
	batch_size: int,
	learning_rate: float,
	device: torch.device,
	tiny: bool = False,
) -> tuple[IrregularBackboneAdapter, Dict[str, object]]:
	seq_len_max_irr = _seq_len_grid(history_span_hours, protocol.expected_interval_hours)
	hyperparams = _irregular_hyperparams(
		method=method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=seq_len_max_irr,
		pred_len=pred_len,
		batch_size=batch_size,
		learning_rate=learning_rate,
		tiny=tiny,
	)
	config = SimpleNamespace(**hyperparams)
	model_class = _import_apn_model_class(method)
	with _cpu_safe_tpatch_cuda_init(enabled=method == "tPatchGNN" and device.type == "cpu"):
		model = model_class(config)
	adapter = IrregularBackboneAdapter(method=method, model=model, config=config).to(device=device)
	return adapter, hyperparams


def _per_sample_masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
	residual = (prediction - target) * mask
	numerator = residual.square().sum(dim=(1, 2))
	denominator = mask.sum(dim=(1, 2)).clamp_min(1.0)
	return numerator / denominator


def _compute_source_prediction_error(
	prediction: torch.Tensor,
	target: torch.Tensor,
	target_mask: torch.Tensor,
	target_valid_mask: torch.Tensor,
) -> torch.Tensor:
	effective_mask = torch.nan_to_num(target_mask * target_valid_mask.unsqueeze(-1)).float().clamp(0.0, 1.0)
	return _per_sample_masked_mse(
		torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0),
		torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0),
		effective_mask,
	)


def _pad_tensor_right(value: torch.Tensor, target_len: int) -> torch.Tensor:
	current_len = value.shape[1]
	if current_len > target_len:
		raise ValueError(f"history length {current_len} exceeds configured seq_len {target_len}")
	if current_len == target_len:
		return value.clone()
	pad_shape = list(value.shape)
	pad_shape[1] = target_len - current_len
	padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
	return torch.cat([value, padding], dim=1)


def _adapter_batch_for_under_cali(batch: Dict[str, torch.Tensor], seq_len: int) -> Dict[str, torch.Tensor]:
	if seq_len <= 0:
		raise ValueError("seq_len must be positive")
	history_length = batch["history_length"].long()
	if int(history_length.max().item()) > int(seq_len):
		raise ValueError(f"history_length exceeds configured seq_len {seq_len}")
	output: Dict[str, torch.Tensor] = {}
	for key, value in batch.items():
		if not isinstance(value, torch.Tensor):
			continue
		if key in {"x", "mask", "age_since_observed", "dt", "times", "local_times", "global_times"}:
			output[key] = _pad_tensor_right(value, seq_len)
		else:
			output[key] = value.clone()
	valid = torch.arange(seq_len, device=history_length.device).unsqueeze(0) < history_length.unsqueeze(1)
	for key in ("x", "mask", "age_since_observed"):
		if key in output:
			valid_typed = valid.to(device=output[key].device, dtype=output[key].dtype).unsqueeze(-1)
			output[key] = torch.nan_to_num(output[key]).float() * valid_typed
	for key in ("dt", "times", "local_times", "global_times"):
		if key in output:
			valid_typed = valid.to(device=output[key].device, dtype=output[key].dtype)
			output[key] = torch.nan_to_num(output[key]).float() * valid_typed
	if "mask" in output:
		output["mask"] = output["mask"].clamp(0.0, 1.0)
	return output


class UnderCaliIrregularAdapter(nn.Module):
	def __init__(
		self,
		method: str,
		source: IrregularBackboneAdapter,
		uncertainty_estimator: nn.Module,
		calibration: nn.Module,
		config: SimpleNamespace,
		device: torch.device,
	) -> None:
		super().__init__()
		if method not in UNDER_CALI_IRREGULAR_METHODS:
			raise ValueError(f"unsupported Under-Cali irregular method: {method}")
		self.method = method
		self.backbone = method.replace("UnderCali-", "")
		if self.backbone not in {"GRU_D", "GraFITi", "tPatchGNN"}:
			raise ValueError(f"unsupported Under-Cali source: {self.backbone}")
		self.source = source
		self.uncertainty_estimator = uncertainty_estimator
		self.adaptive_GDC_calibration = calibration
		self.config = config
		self.device = device
		for parameter in self.source.parameters():
			parameter.requires_grad_(False)
		self.source.eval()
		self.reliable_expert_optimizer = torch.optim.Adam(
			self.adaptive_GDC_calibration.expert_reliable.parameters(),
			lr=float(config.adapt_lr),
		)
		self.unreliable_expert_optimizer = torch.optim.Adam(
			self.adaptive_GDC_calibration.expert_unreliable.parameters(),
			lr=float(config.adapt_lr) * 0.5,
		)
		self.ue_optimizer = torch.optim.Adam(
			self.uncertainty_estimator.parameters(),
			lr=float(config.ue_adapt_lr),
		)
		self._trg_ema_alpha = float(getattr(config, "_ema_alpha_trigger", 0.25))
		self._trg_std_k = float(getattr(config, "_std_k_trigger", 0.75))
		self._trg_ema_mean: Optional[float] = None
		self._trg_ema_var: Optional[float] = None
		self.online_updates = 0

	def _prepare_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		return _adapter_batch_for_under_cali(batch, int(self.config.seq_len))

	def _history_valid_mask(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		seq_len = batch["x"].shape[1]
		history_length = batch["history_length"].long().to(device=batch["x"].device)
		valid = torch.arange(seq_len, device=batch["x"].device).unsqueeze(0) < history_length.unsqueeze(1)
		return valid.to(dtype=batch["x"].dtype).unsqueeze(-1)

	def _calibrated_batch(self, batch: Dict[str, torch.Tensor], uncertainty: torch.Tensor) -> Dict[str, torch.Tensor]:
		calibrated_x, _, _ = self.adaptive_GDC_calibration.input_calibration(batch["x"], uncertainty)
		valid = self._history_valid_mask(batch)
		calibrated_x = torch.where(valid > 0.0, calibrated_x, torch.zeros_like(calibrated_x))
		calibrated_batch = dict(batch)
		calibrated_batch["x"] = calibrated_x
		return calibrated_batch

	def _source_output(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		self.source.eval()
		output = self.source(batch)
		if not isinstance(output, dict) or "pred" not in output:
			raise TypeError("Under-Cali source must return a dict containing pred")
		return output

	def _pad_prediction_for_output_calibration(self, prediction: torch.Tensor) -> tuple[torch.Tensor, int]:
		query_len = int(prediction.shape[1])
		padded = _pad_future_tensor(
			torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0),
			int(self.config.pred_len),
		)
		return padded, query_len

	def _calibrate_expert_output(
		self,
		expert: nn.Module,
		prediction: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		padded, query_len = self._pad_prediction_for_output_calibration(prediction)
		calibrated_padded = torch.nan_to_num(
			expert.output_calibration(padded).float(),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		return calibrated_padded[:, :query_len], calibrated_padded

	def _calibrate_adaptive_output(
		self,
		prediction: torch.Tensor,
		uncertainty: torch.Tensor,
	) -> tuple[torch.Tensor, float]:
		padded, query_len = self._pad_prediction_for_output_calibration(prediction)
		calibrated_padded, threshold = self.adaptive_GDC_calibration.output_calibration(padded, uncertainty)
		calibrated_padded = torch.nan_to_num(
			calibrated_padded.float(),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		return calibrated_padded[:, :query_len], threshold

	def _predict_with_uncertainty(self, batch: Dict[str, torch.Tensor]) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
		batch = self._prepare_batch(batch)
		with torch.no_grad():
			reliable_batch = dict(batch)
			reliable_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(batch["x"])
			reliable_x = torch.where(self._history_valid_mask(batch) > 0.0, reliable_x, torch.zeros_like(reliable_x))
			reliable_batch["x"] = reliable_x
			reliable_output = self._source_output(reliable_batch)
			_, reliable_pred_padded = self._calibrate_expert_output(
				self.adaptive_GDC_calibration.expert_reliable,
				reliable_output["pred"],
			)
			uncertainty = self.uncertainty_estimator(batch["x"], reliable_pred_padded)
		calibrated_batch = self._calibrated_batch(batch, uncertainty)
		source_output = self._source_output(calibrated_batch)
		pred, _ = self._calibrate_adaptive_output(source_output["pred"], uncertainty)
		return {"pred": pred, "true": source_output["true"], "mask": source_output["mask"]}, uncertainty.detach()

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		output, _ = self._predict_with_uncertainty(batch)
		return output

	def _should_trigger_adaptation(self, uncertainty_scores: torch.Tensor) -> bool:
		u = uncertainty_scores.detach().cpu().flatten()
		avg = u.mean().item()
		var = u.var(unbiased=False).item()
		if self._trg_ema_mean is None:
			self._trg_ema_mean = avg
			self._trg_ema_var = var
		else:
			alpha = self._trg_ema_alpha
			self._trg_ema_mean = (1 - alpha) * self._trg_ema_mean + alpha * avg
			self._trg_ema_var = (1 - alpha) * float(self._trg_ema_var) + alpha * var
		ema_std = math.sqrt(max(float(self._trg_ema_var), 1e-12))
		threshold = float(self._trg_ema_mean) + self._trg_std_k * ema_std
		return (avg > threshold) or (u.max().item() > threshold)

	def _update_expert(
		self,
		expert: nn.Module,
		optimizer: torch.optim.Optimizer,
		batch: Dict[str, torch.Tensor],
		replay_mask: torch.Tensor,
	) -> Optional[float]:
		if float(replay_mask.sum().item()) <= 0.0:
			return None
		batch = self._prepare_batch(_to_device(batch, self.device))
		replay_mask = replay_mask.to(device=self.device)
		expert.train()
		total = 0.0
		for _ in range(int(self.config.adapt_inner_steps)):
			optimizer.zero_grad(set_to_none=True)
			calibrated_x = expert.input_calibration(batch["x"])
			calibrated_x = torch.where(self._history_valid_mask(batch) > 0.0, calibrated_x, torch.zeros_like(calibrated_x))
			calibrated_batch = dict(batch)
			calibrated_batch["x"] = calibrated_x
			source_output = self._source_output(calibrated_batch)
			calibrated_pred, _ = self._calibrate_expert_output(expert, source_output["pred"])
			loss = masked_mse_loss(calibrated_pred, source_output["true"], replay_mask)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali expert update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(expert.parameters(), max_norm=1.0)
			optimizer.step()
			total += float(loss.detach().cpu().item())
		expert.eval()
		return total / float(self.config.adapt_inner_steps)

	def _update_uncertainty_estimator(self, batch: Dict[str, torch.Tensor], replay_mask: torch.Tensor) -> Optional[float]:
		if float(replay_mask.sum().item()) <= 0.0:
			return None
		batch = self._prepare_batch(_to_device(batch, self.device))
		replay_mask = replay_mask.to(device=self.device)
		total = 0.0
		self.uncertainty_estimator.train()
		for _ in range(int(self.config.adapt_inner_steps)):
			self.ue_optimizer.zero_grad(set_to_none=True)
			with torch.no_grad():
				reliable_batch = dict(batch)
				reliable_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(batch["x"])
				reliable_x = torch.where(self._history_valid_mask(batch) > 0.0, reliable_x, torch.zeros_like(reliable_x))
				reliable_batch["x"] = reliable_x
				source_output = self._source_output(reliable_batch)
				calibrated_pred, calibrated_pred_padded = self._calibrate_expert_output(
					self.adaptive_GDC_calibration.expert_reliable,
					source_output["pred"],
				)
				true_errors = _per_sample_masked_mse(calibrated_pred, source_output["true"], replay_mask)
				denom = (self.uncertainty_estimator.error_max - self.uncertainty_estimator.error_min).clamp_min(1e-8)
				true_errors = ((true_errors - self.uncertainty_estimator.error_min) / denom).clamp(0.0, 1.0)
			estimated = self.uncertainty_estimator(batch["x"].detach(), calibrated_pred_padded.detach())
			loss = torch.nn.functional.l1_loss(estimated, true_errors)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali UE update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.uncertainty_estimator.parameters(), max_norm=1.0)
			self.ue_optimizer.step()
			total += float(loss.detach().cpu().item())
		self.uncertainty_estimator.eval()
		return total / float(self.config.adapt_inner_steps)

	def adapt(self, batch: Dict[str, torch.Tensor], replay_mask: torch.Tensor) -> bool:
		batch = _to_device(batch, self.device)
		replay_mask = replay_mask.to(device=self.device)
		with torch.no_grad():
			_, uncertainty = self._predict_with_uncertainty(batch)
		if not self._should_trigger_adaptation(uncertainty):
			return False
		threshold = self.adaptive_GDC_calibration.get_adaptive_threshold()
		use_reliable = bool((uncertainty < threshold).flatten()[0].item())
		if use_reliable:
			self._update_expert(self.adaptive_GDC_calibration.expert_reliable, self.reliable_expert_optimizer, batch, replay_mask)
			self._update_uncertainty_estimator(batch, replay_mask)
		else:
			self._update_expert(self.adaptive_GDC_calibration.expert_unreliable, self.unreliable_expert_optimizer, batch, replay_mask)
		self.online_updates += 1
		return True


def build_under_cali_irregular_adapter(
	method: str,
	protocol: ETTOnlineProtocol,
	history_span_hours: float,
	pred_len: int,
	device: torch.device,
	source_state: Dict[str, torch.Tensor],
	ue_state: Dict[str, torch.Tensor],
	adapt_lr: float,
	tiny: bool = False,
) -> tuple[UnderCaliIrregularAdapter, Dict[str, object]]:
	if method not in UNDER_CALI_IRREGULAR_METHODS:
		raise ValueError(f"unsupported Under-Cali irregular method: {method}")
	source_method = method.replace("UnderCali-", "")
	source, _ = build_irregular_adapter(
		method=source_method,
		protocol=protocol,
		history_span_hours=history_span_hours,
		pred_len=pred_len,
		batch_size=1,
		learning_rate=adapt_lr,
		device=device,
		tiny=tiny,
	)
	source.load_state_dict({key: value.to(device=device) for key, value in source_state.items()})
	classes = import_under_cali_classes()
	seq_len = int(source.config.seq_len_max_irr)
	config = SimpleNamespace(
		seq_len=seq_len,
		seq_len_max_irr=seq_len,
		pred_len=int(pred_len),
		pred_len_max_irr=int(pred_len),
		enc_in=int(protocol.input_dim),
		cali_hidden_dim=16 if tiny else 64,
		uncertainty_hidden_dim=16 if tiny else 128,
		cali_var_wise=True,
		adapt_lr=float(adapt_lr),
		ue_adapt_lr=float(adapt_lr) * 0.1,
		adapt_inner_steps=5,
		use_multi_gpu=False,
		_ema_alpha_trigger=0.25,
		_std_k_trigger=0.75,
		_ema_alpha_alloc=0.75,
		_std_k_alloc=0.25,
	)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=seq_len,
		pred_len=int(pred_len),
		enc_in=int(protocol.input_dim),
		hidden_dim=int(config.uncertainty_hidden_dim),
	).to(device=device)
	uncertainty_estimator.load_state_dict({key: value.to(device=device) for key, value in ue_state.items()})
	calibration = classes["AdaptiveGDC_Calibration"](
		seq_len=seq_len,
		pred_len=int(pred_len),
		n_var=int(protocol.input_dim),
		configs=config,
		hidden_dim=int(config.cali_hidden_dim),
		var_wise=True,
	).to(device=device)
	adapter = UnderCaliIrregularAdapter(
		method=method,
		source=source,
		uncertainty_estimator=uncertainty_estimator,
		calibration=calibration,
		config=config,
		device=device,
	).to(device=device)
	hyperparams = {
		"source": source_method,
		"calibrator": "Under-Cali AdaptiveGDC",
		"cali_hidden_dim": config.cali_hidden_dim,
		"uncertainty_hidden_dim": config.uncertainty_hidden_dim,
		"cali_var_wise": config.cali_var_wise,
		"adapt_inner_steps": config.adapt_inner_steps,
		"adapt_lr": float(adapt_lr),
		"ue_adapt_lr": float(config.ue_adapt_lr),
	}
	reference_metadata = _reference_checkpoint_metadata(protocol, method)
	if reference_metadata:
		hyperparams["reference_adapter"] = reference_metadata
	return adapter, hyperparams


def evaluate_regular(
	adapter: nn.Module,
	loader: DataLoader,
	device: torch.device,
	description: str = "eval",
	show_progress: bool = True,
) -> Dict[str, float | int]:
	adapter.eval()
	mse_sum = 0.0
	mae_sum = 0.0
	count = 0
	with torch.no_grad():
		for batch in tqdm(loader, desc=description, unit="batch", leave=False, disable=not show_progress):
			batch = _to_device(batch, device)
			output = adapter(batch)
			batch_mse, batch_mae, batch_count = masked_metric_sums(output["pred"], output["true"], output["mask"])
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
	denominator = max(count, 1)
	return {"mse": mse_sum / denominator, "mae": mae_sum / denominator, "num_eval": count}


def train_regular(
	adapter: nn.Module,
	train_loader: DataLoader,
	val_loader: DataLoader,
	device: torch.device,
	epochs: int,
	patience: Optional[int],
	learning_rate: float,
	train_steps: Optional[int],
	show_progress: bool = True,
) -> Dict[str, float | int]:
	if epochs <= 0:
		raise ValueError("epochs must be positive")
	if patience is not None and patience < 0:
		patience = None
	if learning_rate <= 0.0:
		raise ValueError("learning_rate must be positive")
	optimizer = torch.optim.Adam(adapter.parameters(), lr=learning_rate)
	best_state = None
	best_val_mse = float("inf")
	stale_epochs = 0
	updates = 0
	epochs_trained = 0
	total_updates = len(train_loader) * epochs
	if train_steps is not None:
		total_updates = min(total_updates, train_steps)
	progress = tqdm(total=total_updates, desc=f"train {adapter.method}", unit="batch", leave=False, disable=not show_progress)
	try:
		for epoch in range(1, epochs + 1):
			adapter.train()
			for batch in train_loader:
				if train_steps is not None and updates >= train_steps:
					break
				batch = _to_device(batch, device)
				optimizer.zero_grad(set_to_none=True)
				output = adapter(batch)
				if output["mask"].sum().item() <= 0:
					continue
				loss = masked_mse_loss(output["pred"], output["true"], output["mask"])
				if not torch.isfinite(loss):
					raise FloatingPointError(f"{adapter.method} produced non-finite training loss")
				loss.backward()
				for name, parameter in adapter.named_parameters():
					if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
						raise FloatingPointError(f"{adapter.method} produced non-finite gradient in {name}")
				torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
				optimizer.step()
				updates += 1
				progress.update(1)
			epochs_trained = epoch
			val_metrics = evaluate_regular(adapter, val_loader, device, description=f"val {adapter.method}", show_progress=False)
			val_mse = float(val_metrics["mse"])
			if not math.isfinite(val_mse):
				raise FloatingPointError(f"{adapter.method} produced non-finite validation MSE")
			if val_mse < best_val_mse:
				best_val_mse = val_mse
				best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
				stale_epochs = 0
			else:
				stale_epochs += 1
			if patience is not None and stale_epochs >= patience:
				break
			if train_steps is not None and updates >= train_steps:
				break
	finally:
		progress.close()
	if best_state is None:
		raise RuntimeError(f"{adapter.method} did not produce a valid best validation state")
	adapter.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
	return {"epochs_trained": epochs_trained, "updates": updates, "best_val_mse": best_val_mse}


def _pad_future_tensor(value: torch.Tensor, target_len: int) -> torch.Tensor:
	current_len = value.shape[1]
	if current_len > target_len:
		raise ValueError(f"future length {current_len} exceeds configured pred_len {target_len}")
	if current_len == target_len:
		return value.clone()
	pad_shape = list(value.shape)
	pad_shape[1] = target_len - current_len
	padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
	return torch.cat([value, padding], dim=1)


def _collect_under_cali_ue_data(
	source: IrregularBackboneAdapter,
	loader: DataLoader,
	device: torch.device,
	seq_len: int,
	pred_len: int,
	max_batches: Optional[int],
	show_progress: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	source.eval()
	inputs: List[torch.Tensor] = []
	preds: List[torch.Tensor] = []
	errors: List[torch.Tensor] = []
	with torch.no_grad():
		for batch_index, batch in enumerate(tqdm(loader, desc=f"collect {source.method} Under-Cali UE", unit="batch", leave=False, disable=not show_progress)):
			if max_batches is not None and batch_index >= max_batches:
				break
			batch = _to_device(batch, device)
			padded = _adapter_batch_for_under_cali(batch, seq_len)
			output = source(padded)
			pred = torch.nan_to_num(output["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
			inputs.append(padded["x"].detach().cpu())
			preds.append(_pad_future_tensor(pred, pred_len).detach().cpu())
			errors.append(
				_compute_source_prediction_error(
					pred,
					padded["target"],
					padded["target_mask"],
					padded["target_valid_mask"],
				).detach().cpu()
			)
	if not inputs:
		raise RuntimeError("no data collected for Under-Cali uncertainty estimator")
	return torch.cat(inputs, dim=0), torch.cat(preds, dim=0), torch.cat(errors, dim=0)


def train_under_cali_uncertainty_estimator(
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	source_state: Dict[str, torch.Tensor],
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object], int, int, float, int]:
	if method not in UNDER_CALI_IRREGULAR_METHODS:
		raise ValueError(f"unsupported Under-Cali irregular method: {method}")
	source_method = method.replace("UnderCali-", "")
	checkpoint_path = _checkpoint_path(args, method, seed, suffix="ue_best")
	payload: Optional[Dict[str, object]] = None
	if checkpoint_path.exists():
		try:
			payload = _load_reusable_under_cali_ue_checkpoint(
				checkpoint_path,
				device=torch.device("cpu"),
				method=method,
				source_method=source_method,
				seed=seed,
				args=args,
				protocol=protocol,
				source_state=source_state,
			)
		except (TypeError, ValueError):
			payload = None
	if payload is not None:
		state_dict = payload["state_dict"]
		hyperparams = dict(payload["hyperparams"])
		parameter_count = int(payload.get("parameter_count", 0))
		trainable_parameter_count = int(payload.get("trainable_parameter_count", 0))
		best_val_mse = float(payload["best_val_mse"])
		epochs_trained = int(payload.get("epochs_trained", 0))
		if not _success_row_exists(rows, "offline_best", method, seed, online_mode="uncertainty_estimator"):
			row = _metadata_row(
				protocol=protocol,
				method=method,
				backbone=source_method,
				seed=seed,
				batch_size=args.batch_size,
				history_span_hours=args.history_span_hours,
				seq_len_grid=int(payload["seq_len_grid"]),
				pred_len=args.pred_len,
				train_keep_prob=args.train_keep_prob,
				model_hyperparams=hyperparams,
				adapter_input_dim=payload.get("adapter_input_dim", ""),
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				source_checkpoint=str(_checkpoint_path(args, source_method, seed)),
				checkpoint_path=str(checkpoint_path),
				calibrator_type="Under-Cali UE",
				uncertainty_lr=args.uncertainty_lr,
				uses_dense_grid_adapter=0,
				uses_retained_events=1,
				ue_offline_trained=1,
			)
			row.update(
				{
					"row_type": "offline_best",
					"offline_lr": "",
					"online_lr": "",
					"online_mode": "uncertainty_estimator",
					"is_best": 1,
					"val_mse": best_val_mse,
					"val_mae": "",
					"num_eval": payload.get("num_eval", ""),
					"epochs_trained": epochs_trained,
					"best_val_mse": best_val_mse,
				}
			)
			_append_row(path, row)
			rows.append(row)
		return (
			{key: value.detach().cpu().clone() for key, value in state_dict.items()},
			hyperparams,
			parameter_count,
			trainable_parameter_count,
			best_val_mse,
			epochs_trained,
		)
	classes = import_under_cali_classes()
	source, _ = build_irregular_adapter(
		method=source_method,
		protocol=protocol,
		history_span_hours=args.history_span_hours,
		pred_len=args.pred_len,
		batch_size=args.batch_size,
		learning_rate=args.uncertainty_lr,
		device=device,
	)
	source.load_state_dict({key: value.to(device=device) for key, value in source_state.items()})
	for parameter in source.parameters():
		parameter.requires_grad_(False)
	source.eval()
	seq_len = int(source.config.seq_len_max_irr)
	train_dataset = protocol.make_dataset("train", args.train_keep_prob, args.history_span_hours, args.pred_len)
	val_dataset = protocol.make_dataset("val", args.train_keep_prob, args.history_span_hours, args.pred_len)
	train_loader = _make_loader(train_dataset, args.batch_size, True, seed + 607, args.num_workers)
	val_loader = _make_loader(val_dataset, args.batch_size, False, seed + 709, args.num_workers)
	max_batches = args.train_steps if args.train_steps is not None else None
	train_x, train_pred, train_error = _collect_under_cali_ue_data(source, train_loader, device, seq_len, args.pred_len, max_batches, not args.no_progress)
	val_x, val_pred, val_error = _collect_under_cali_ue_data(source, val_loader, device, seq_len, args.pred_len, max_batches, not args.no_progress)
	error_min = train_error.min()
	error_max = train_error.max()
	train_error = ((train_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	val_error = ((val_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=seq_len,
		pred_len=args.pred_len,
		enc_in=protocol.input_dim,
		hidden_dim=args.uncertainty_hidden_dim,
	).to(device=device)
	uncertainty_estimator.error_min.data = error_min.to(device=device)
	uncertainty_estimator.error_max.data = error_max.to(device=device)
	parameter_count, trainable_parameter_count = _count_parameters(uncertainty_estimator)
	optimizer = torch.optim.Adam(uncertainty_estimator.parameters(), lr=args.uncertainty_lr)
	train_tensor_dataset = torch.utils.data.TensorDataset(train_x, train_pred, train_error)
	val_tensor_dataset = torch.utils.data.TensorDataset(val_x, val_pred, val_error)
	train_tensor_loader = DataLoader(train_tensor_dataset, batch_size=args.batch_size, shuffle=True)
	val_tensor_loader = DataLoader(val_tensor_dataset, batch_size=args.batch_size, shuffle=False)
	best_state: Optional[Dict[str, torch.Tensor]] = None
	best_val_loss = float("inf")
	stale_epochs = 0
	epochs = args.uncertainty_epochs if args.uncertainty_epochs is not None else args.epochs
	patience = args.uncertainty_patience if args.uncertainty_patience is not None else args.patience
	epochs_trained = 0
	for epoch in range(1, int(epochs) + 1):
		uncertainty_estimator.train()
		for x_batch, pred_batch, error_batch in train_tensor_loader:
			x_batch = x_batch.to(device=device)
			pred_batch = pred_batch.to(device=device)
			error_batch = error_batch.to(device=device)
			optimizer.zero_grad(set_to_none=True)
			estimated = uncertainty_estimator(x_batch, pred_batch)
			loss = torch.nn.functional.l1_loss(estimated, error_batch)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali UE offline training produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(uncertainty_estimator.parameters(), max_norm=1.0)
			optimizer.step()
		epochs_trained = epoch
		uncertainty_estimator.eval()
		val_loss_sum = 0.0
		val_count = 0
		with torch.no_grad():
			for x_batch, pred_batch, error_batch in val_tensor_loader:
				x_batch = x_batch.to(device=device)
				pred_batch = pred_batch.to(device=device)
				error_batch = error_batch.to(device=device)
				estimated = uncertainty_estimator(x_batch, pred_batch)
				val_loss = torch.nn.functional.l1_loss(estimated, error_batch, reduction="sum")
				val_loss_sum += float(val_loss.detach().cpu().item())
				val_count += int(error_batch.numel())
		val_loss_mean = val_loss_sum / max(val_count, 1)
		if val_loss_mean < best_val_loss:
			best_val_loss = val_loss_mean
			best_state = {key: value.detach().cpu().clone() for key, value in uncertainty_estimator.state_dict().items()}
			stale_epochs = 0
		else:
			stale_epochs += 1
		if patience is not None and patience >= 0 and stale_epochs >= patience:
			break
	if best_state is None:
		raise RuntimeError("Under-Cali UE did not produce a valid best state")
	hyperparams = {
		"source": source_method,
		"uncertainty_lr": args.uncertainty_lr,
		"uncertainty_hidden_dim": args.uncertainty_hidden_dim,
		"uncertainty_epochs": epochs,
		"uncertainty_patience": patience,
		"error_target": "full_grid_masked_mse",
	}
	reference_metadata = _reference_checkpoint_metadata(protocol, method)
	if reference_metadata:
		hyperparams["reference_adapter"] = reference_metadata
	_save_checkpoint(
		checkpoint_path,
		{
			"method": method,
			"dataset": protocol.dataset_name,
			"seed": int(seed),
			"state_dict": best_state,
			"hyperparams": hyperparams,
			"parameter_count": int(parameter_count),
			"trainable_parameter_count": int(trainable_parameter_count),
			"best_val_mse": float(best_val_loss),
			"epochs_trained": int(epochs_trained),
			"num_eval": int(val_error.numel()),
			"seq_len_grid": int(seq_len),
			"adapter_input_dim": "",
			"protocol": PROTOCOL,
			"reference_adapter": reference_metadata,
			"reference_data_protocol": _reference_data_protocol_metadata(
				protocol, method, args.train_keep_prob
			),
			"source_state_fingerprint": state_dict_fingerprint(source_state),
		},
	)
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=source_method,
		seed=seed,
		batch_size=args.batch_size,
		history_span_hours=args.history_span_hours,
		seq_len_grid=seq_len,
		pred_len=args.pred_len,
		train_keep_prob=args.train_keep_prob,
		model_hyperparams=hyperparams,
		adapter_input_dim="",
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=str(_checkpoint_path(args, source_method, seed)),
		checkpoint_path=str(checkpoint_path),
		calibrator_type="Under-Cali UE",
		uncertainty_lr=args.uncertainty_lr,
		uses_dense_grid_adapter=0,
		uses_retained_events=1,
		ue_offline_trained=1,
	)
	row.update(
		{
			"row_type": "offline_best",
			"offline_lr": "",
			"online_lr": "",
			"online_mode": "uncertainty_estimator",
			"is_best": 1,
			"val_mse": float(best_val_loss),
			"val_mae": "",
			"num_eval": int(val_error.numel()),
			"epochs_trained": int(epochs_trained),
			"best_val_mse": float(best_val_loss),
		}
	)
	if not _success_row_exists(rows, "offline_best", method, seed, online_mode="uncertainty_estimator"):
		_append_row(path, row)
		rows.append(row)
	return best_state, hyperparams, parameter_count, trainable_parameter_count, best_val_loss, epochs_trained

def _clone_batch_cpu(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
	return {key: value.detach().cpu().clone() for key, value in batch.items()}


@dataclass
class PendingRegularTarget:
	prediction_id: str
	label_available_time: float
	prediction: torch.Tensor
	true: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	batch: Dict[str, torch.Tensor]


class RegularStreamingEvaluator:
	def __init__(
		self,
		adapter: nn.Module,
		device: torch.device,
		online_lr: Optional[float] = None,
	) -> None:
		self.adapter = adapter
		self.device = device
		self.online_lr = online_lr
		self.optimizer = torch.optim.Adam(adapter.parameters(), lr=online_lr) if online_lr is not None else None
		self.pending: List[PendingRegularTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _record_feedback(self, record: PendingRegularTarget, allow_updates: bool) -> None:
		batch_mse, batch_mae, batch_count = masked_metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += batch_mse
		self.mae_sum += batch_mae
		self.count += batch_count
		self.feedback_steps += 1
		if not allow_updates or self.optimizer is None:
			return
		if record.replay_mask.sum().item() <= 0:
			return
		self.adapter.train()
		batch = _to_device(record.batch, self.device)
		replay_mask = record.replay_mask.to(device=self.device)
		self.optimizer.zero_grad(set_to_none=True)
		output = self.adapter(batch)
		loss = masked_mse_loss(output["pred"], output["true"], replay_mask)
		if not torch.isfinite(loss):
			raise FloatingPointError("Naive online update produced non-finite loss")
		loss.backward()
		for name, parameter in self.adapter.named_parameters():
			if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
				raise FloatingPointError(f"Naive online update produced non-finite gradient in {name}")
		torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=1.0)
		self.optimizer.step()
		self.online_updates += 1

	def _reveal(self, current_time: float, allow_updates: bool) -> None:
		revealed = [item for item in self.pending if item.label_available_time <= current_time]
		self.pending = [item for item in self.pending if item.label_available_time > current_time]
		revealed.sort(key=lambda item: item.label_available_time)
		for item in revealed:
			self._record_feedback(item, allow_updates=allow_updates)

	def process_batch(self, batch: Dict[str, torch.Tensor], prediction_id: str, label_delay_time: float) -> None:
		batch = _to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output = self.adapter(batch)
		target_valid = batch["target_valid_mask"].detach().cpu()
		query_len = int(target_valid.sum(dim=1).max().item())
		if query_len <= 0:
			return
		current_time = float(batch["last_observed_time"][0].detach().cpu().item())
		target_times = batch["target_times"].detach().cpu()
		target_end_time = float(target_times[0, query_len - 1].item())
		metric_mask = output["mask"].detach().cpu()
		retained_query_mask = batch["target_retained_mask"].detach().cpu().unsqueeze(-1)
		replay_mask = metric_mask * retained_query_mask
		self.pending.append(
			PendingRegularTarget(
				prediction_id=prediction_id,
				label_available_time=target_end_time + float(label_delay_time),
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=metric_mask,
				replay_mask=replay_mask,
				batch=_clone_batch_cpu(batch),
			)
		)
		self.prediction_steps += 1
		self._reveal(current_time=current_time, allow_updates=True)

	def flush(self) -> None:
		if not self.pending:
			return
		final_time = max(item.label_available_time for item in self.pending)
		self._reveal(current_time=final_time, allow_updates=False)

	def result(self) -> Dict[str, float | int]:
		denominator = max(self.count, 1)
		return {
			"mse": self.mse_sum / denominator,
			"mae": self.mae_sum / denominator,
			"num_eval": self.count,
			"prediction_steps": self.prediction_steps,
			"feedback_steps": self.feedback_steps,
			"online_updates": self.online_updates,
		}


def evaluate_regular_stream(
	adapter: nn.Module,
	protocol: ETTOnlineProtocol,
	split: str,
	keep_prob: float,
	history_span_hours: float,
	pred_len: int,
	label_delay_time: float,
	device: torch.device,
	online_lr: Optional[float] = None,
	max_timepoints: Optional[int] = None,
	show_progress: bool = True,
) -> Dict[str, float | int]:
	dataset = protocol.make_dataset(split, keep_prob, history_span_hours, pred_len)
	loader = _make_loader(dataset, batch_size=1, shuffle=False, seed=0, num_workers=0)
	evaluator = RegularStreamingEvaluator(adapter=adapter, device=device, online_lr=online_lr)
	for index, batch in enumerate(tqdm(loader, desc=f"{split} stream {adapter.method}", unit="event", leave=False, disable=not show_progress)):
		if max_timepoints is not None and index >= max_timepoints:
			break
		anchor = int(batch["anchor_index"][0].item())
		prediction_id = f"{protocol.dataset_name}-{split}-anchor-{anchor}"
		evaluator.process_batch(batch, prediction_id=prediction_id, label_delay_time=label_delay_time)
	evaluator.flush()
	return evaluator.result()


def evaluate_under_cali_stream(
	adapter: UnderCaliIrregularAdapter,
	protocol: ETTOnlineProtocol,
	split: str,
	keep_prob: float,
	history_span_hours: float,
	pred_len: int,
	label_delay_time: float,
	device: torch.device,
	max_timepoints: Optional[int] = None,
	show_progress: bool = True,
) -> Dict[str, float | int]:
	dataset = protocol.make_dataset(split, keep_prob, history_span_hours, pred_len)
	loader = _make_loader(dataset, batch_size=1, shuffle=False, seed=0, num_workers=0)
	evaluator = UnderCaliStreamingEvaluator(
		adapter=adapter,
		device=device,
		update_protocol=UNDER_CALI_UPDATE_PROTOCOL,
	)
	truncated = False
	last_processed_time: Optional[float] = None
	for index, batch in enumerate(tqdm(loader, desc=f"{split} stream {adapter.method}", unit="event", leave=False, disable=not show_progress)):
		if max_timepoints is not None and index >= max_timepoints:
			truncated = True
			break
		anchor = int(batch["anchor_index"][0].item())
		prediction_id = f"{protocol.dataset_name}-{split}-anchor-{anchor}"
		current_time_tensor = batch.get("stream_time", batch["last_observed_time"])
		current_time = float(current_time_tensor[0].detach().cpu().item())
		evaluator.process_batch(
			batch,
			prediction_id=prediction_id,
			label_delay_time=label_delay_time,
			reveal_feedback=False,
		)
		evaluator.advance_time(current_time)
		last_processed_time = current_time
	if not truncated:
		retained_times = protocol.retained_event_times(split, keep_prob)
		if retained_times.numel() > 0:
			final_retained_time = float(retained_times[-1].detach().cpu().item())
			if last_processed_time is None or final_retained_time > last_processed_time:
				evaluator.advance_time(final_retained_time)
	evaluator.flush()
	return evaluator.result()


def _eventflow_hyperparams(args: argparse.Namespace, learning_rate: float) -> Dict[str, object]:
	return {
		"latent_dim": int(args.latent_dim),
		"token_dim": int(args.token_dim),
		"memory_dim": int(args.memory_dim),
		"observer_hidden_dim": int(args.observer_hidden_dim),
		"tokenizer_hidden_dim": int(args.tokenizer_hidden_dim),
		"head_hidden_dim": int(args.head_hidden_dim),
			"observer_dt_scale": float(args.observer_dt_scale),
			"use_variable_age": bool(args.use_variable_age),
			"observer_mode": str(args.observer_mode),
			"tokenizer_branch_mode": str(args.tokenizer_branch_mode),
			"learning_rate": float(learning_rate),
	}


def build_eventflow_model(args: argparse.Namespace, input_dim: int) -> nn.Module:
	return _build_eventflow_model(
		input_dim=input_dim,
		latent_dim=args.latent_dim,
		token_dim=args.token_dim,
		memory_dim=args.memory_dim,
		observer_hidden_dim=args.observer_hidden_dim,
		tokenizer_hidden_dim=args.tokenizer_hidden_dim,
		head_hidden_dim=args.head_hidden_dim,
		observer_dt_scale=args.observer_dt_scale,
		use_variable_age=args.use_variable_age,
		observer_mode=args.observer_mode,
		tokenizer_branch_mode=args.tokenizer_branch_mode,
	)


def evaluate_eventflow_stream(
	model: nn.Module,
	protocol: ETTOnlineProtocol,
	args: argparse.Namespace,
	keep_prob: float,
	online_mode: str,
	device: torch.device,
) -> Dict[str, float | int]:
	learner = OnlineContinualLearner(
		model=model,
		config=_online_config(args, online_mode),
		device=device,
		slow_update_fn=_slow_replay_update if online_mode == "fast_slow" else None,
		seed=args.seed_start + 701,
	)
	runner = EventFlowOnlineRunner(
		model=model,
		learner=learner,
		device=device,
		online_mode=online_mode,
		slow_bptt_span_hours=args.history_span_hours,
	)
	metrics = EventFlowMetricAccumulator(protocol.input_dim)
	events = _iter_test_events(
		protocol,
		keep_prob,
		args.pred_len,
		args.label_delay_time,
		min(_parse_keep_probs(args.keep_probs)),
		args.max_test_timepoints,
	)
	for event in tqdm(events, desc=f"EventFlow {online_mode} keep={keep_prob}", unit="event", leave=False, disable=args.no_progress):
		result = runner.process_event(event)
		for record in result.feedback:
			metrics.add(record)
	flush = runner.flush_metrics_only()
	for record in flush.feedback:
		metrics.add(record)
	result = metrics.result(protocol.feature_names)
	return {
		"mse": float(result["mse"]),
		"mae": float(result["mae"]),
		"num_eval": int(result["num_eval"]),
		"prediction_steps": runner.prediction_steps,
		"feedback_steps": learner.feedback_step,
		"online_updates": learner.fast_updates + learner.slow_updates,
	}


def _offline_candidate_row(
	protocol: ETTOnlineProtocol,
	method: str,
	backbone: str,
	seed: int,
	offline_lr: float,
	args: argparse.Namespace,
	seq_len_grid: int,
	adapter_input_dim: int | str,
	train_info: Dict[str, float | int],
	val_metrics: Dict[str, float | int],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
) -> Dict[str, object]:
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		batch_size=args.batch_size,
		history_span_hours=args.history_span_hours,
		seq_len_grid=seq_len_grid,
		pred_len=args.pred_len,
		train_keep_prob=args.train_keep_prob,
		model_hyperparams=hyperparams,
		adapter_input_dim=adapter_input_dim,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		slow_burnin_events=_resolve_slow_burnin_events(args),
	)
	row.update(
		{
			"row_type": "offline_lr_candidate",
			"offline_lr": _lr_key(offline_lr),
			"online_lr": "",
			"keep_prob": "",
			"online_mode": "offline_source",
			"is_best": 0,
			"val_mse": float(val_metrics["mse"]),
			"val_mae": float(val_metrics["mae"]),
			"test_mse": "",
			"test_mae": "",
			"num_eval": int(val_metrics["num_eval"]),
			"epochs_trained": int(train_info["epochs_trained"]),
			"best_val_mse": float(train_info["best_val_mse"]),
		}
	)
	return row


def _best_row_from_candidate(candidate: Dict[str, object], row_type: str = "offline_best") -> Dict[str, object]:
	row = dict(candidate)
	row["row_type"] = row_type
	row["is_best"] = 1
	row["error_message"] = ""
	return row


def _test_result_row(
	protocol: ETTOnlineProtocol,
	method: str,
	backbone: str,
	seed: int,
	offline_lr: float | str,
	online_lr: float | str,
	keep_prob: float,
	online_mode: str,
	args: argparse.Namespace,
	seq_len_grid: int,
	adapter_input_dim: int | str,
	metrics: Dict[str, float | int],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
) -> Dict[str, object]:
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		batch_size=args.batch_size,
		history_span_hours=args.history_span_hours,
		seq_len_grid=seq_len_grid,
		pred_len=args.pred_len,
		train_keep_prob=args.train_keep_prob,
		model_hyperparams=hyperparams,
		adapter_input_dim=adapter_input_dim,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		slow_burnin_events=_resolve_slow_burnin_events(args),
	)
	row.update(
		{
			"row_type": "test_result",
			"offline_lr": _lr_key(offline_lr),
			"online_lr": _lr_key(online_lr),
			"keep_prob": keep_prob,
			"online_mode": online_mode,
			"is_best": 1,
			"val_mse": "",
			"val_mae": "",
			"test_mse": float(metrics["mse"]),
			"test_mae": float(metrics["mae"]),
			"num_eval": int(metrics["num_eval"]),
			"epochs_trained": "",
			"best_val_mse": "",
			"requested_keep_prob": keep_prob,
			"realized_keep_prob": protocol.realized_keep_prob("test", keep_prob),
		}
	)
	return row


def _error_row(
	protocol: Optional[ETTOnlineProtocol],
	method: str,
	seed: int,
	args: argparse.Namespace,
	error: Exception,
	offline_lr: float | str = "",
	online_lr: float | str = "",
	row_type: str = "error",
) -> Dict[str, object]:
	input_dim = int(protocol.input_dim) if protocol is not None else ""
	feature_names = json.dumps(protocol.feature_names) if protocol is not None else ""
	backbone = "ODEStream" if method == ODESTREAM_METHOD else method.replace("UnderCali-", "")
	if method == ODESTREAM_METHOD:
		adapter_protocol = ODESTREAM_ADAPTER_PROTOCOL
	else:
		adapter_protocol = _result_adapter_protocol(method, backbone)
	return {
		"row_type": row_type,
		"method": method,
		"backbone": backbone,
		"dataset": args.dataset,
		"seed": int(seed),
		"offline_lr": _lr_key(offline_lr),
		"online_lr": _lr_key(online_lr),
		"keep_prob": "",
		"online_mode": "",
		"is_best": 0,
		"protocol": PROTOCOL,
		"base_eventflow_protocol": BASE_EVENTFLOW_PROTOCOL,
		"adapter_protocol": adapter_protocol,
		"normalization": "train_split_zscore",
		"feature_names": feature_names,
		"input_dim": input_dim,
		"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL if method in UNDER_CALI_IRREGULAR_METHODS else "",
		"stream_clock_protocol": UNDER_CALI_STREAM_CLOCK_PROTOCOL if method in UNDER_CALI_IRREGULAR_METHODS else "",
		"reference_adapter": _json_dumps(
			_reference_checkpoint_metadata_for_dataset(args.dataset, method)
		),
		"error_message": f"{type(error).__name__}: {error}",
	}


def _run_irregular_offline_search(
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[float, Dict[str, torch.Tensor], Dict[str, object], int, int, int, int | str]:
	train_dataset = protocol.make_dataset("train", args.train_keep_prob, args.history_span_hours, args.pred_len)
	val_dataset = protocol.make_dataset("val", args.train_keep_prob, args.history_span_hours, args.pred_len)
	val_loader = _make_loader(val_dataset, args.batch_size, False, seed + 503, args.num_workers)
	best_lr = _select_best_lr(rows, "offline_lr_candidate", method, seed, "offline_lr")
	checkpoint_path = _checkpoint_path(args, method, seed)
	seq_len_grid = _seq_len_grid(args.history_span_hours, protocol.expected_interval_hours)
	if best_lr is None and checkpoint_path.exists():
		try:
			payload = _load_reusable_irregular_source_checkpoint(
				checkpoint_path,
				device=torch.device("cpu"),
				method=method,
				protocol=protocol,
				seed=seed,
				allowed_learning_rates=args.offline_learning_rates,
				train_keep_prob=args.train_keep_prob,
			)
		except (TypeError, ValueError):
			payload = None
		if payload is not None:
			best_lr = float(payload["offline_lr"])
			selection_val_mse = float(payload["selection_val_mse"])
			hyperparams = dict(payload.get("hyperparams", {}))
			candidate = _metadata_row(
				protocol=protocol,
				method=method,
				backbone=method,
				seed=seed,
				batch_size=args.batch_size,
				history_span_hours=args.history_span_hours,
				seq_len_grid=int(payload.get("seq_len_grid", seq_len_grid)),
				pred_len=args.pred_len,
				train_keep_prob=args.train_keep_prob,
				model_hyperparams=hyperparams,
				adapter_input_dim=payload.get("adapter_input_dim", ""),
				parameter_count=int(payload.get("parameter_count", 0)),
				trainable_parameter_count=int(payload.get("trainable_parameter_count", 0)),
				source_checkpoint=str(checkpoint_path),
				checkpoint_path=str(checkpoint_path),
				uses_dense_grid_adapter=0,
				uses_retained_events=1,
			)
			candidate.update(
				{
					"row_type": "offline_lr_candidate",
					"offline_lr": _lr_key(best_lr),
					"online_lr": "",
					"keep_prob": "",
					"online_mode": "offline_source",
					"is_best": 0,
					"val_mse": selection_val_mse,
					"val_mae": payload.get("selection_val_mae", ""),
					"test_mse": "",
					"test_mae": "",
					"num_eval": payload.get("selection_num_eval", ""),
					"epochs_trained": int(payload.get("epochs_trained", 0)),
					"best_val_mse": selection_val_mse,
				}
			)
			_append_row(path, candidate)
			rows.append(candidate)
			best_row = _best_row_from_candidate(candidate)
			_append_row(path, best_row)
			rows.append(best_row)
			state_dict = payload["state_dict"]
			return (
				best_lr,
				{key: value.detach().cpu().clone() for key, value in state_dict.items()},
				hyperparams,
				int(payload.get("parameter_count", 0)),
				int(payload.get("trainable_parameter_count", 0)),
				int(payload.get("seq_len_grid", seq_len_grid)),
				payload.get("adapter_input_dim", ""),
			)
	if best_lr is not None:
		candidate = min(
			[
				row
				for row in _candidate_rows(rows, "offline_lr_candidate", method, seed)
				if _lr_key(row["offline_lr"]) == _lr_key(best_lr)
			],
			key=lambda row: float(row["val_mse"]),
		)
		if not checkpoint_path.exists():
			raise FileNotFoundError(
				f"successful offline candidates exist for {method} seed={seed}, but the selected candidate checkpoint "
				f"is missing: {checkpoint_path}; rerun this method/seed from a clean result file"
			)
		payload = _load_irregular_source_checkpoint(
			checkpoint_path,
			device=torch.device("cpu"),
			method=method,
			protocol=protocol,
			seed=seed,
			offline_lr=best_lr,
			selection_val_mse=float(candidate["val_mse"]),
			train_keep_prob=args.train_keep_prob,
		)
		if _success_row_exists(rows, "offline_best", method, seed, offline_lr=best_lr):
			state_dict = payload["state_dict"]
			return (
				float(payload["offline_lr"]),
				{key: value.detach().cpu().clone() for key, value in state_dict.items()},
				dict(payload.get("hyperparams", {})),
				int(payload.get("parameter_count", 0)),
				int(payload.get("trainable_parameter_count", 0)),
				int(payload.get("seq_len_grid", seq_len_grid)),
				payload.get("adapter_input_dim", ""),
			)
	for learning_rate in args.offline_learning_rates:
		if _success_row_exists(rows, "offline_lr_candidate", method, seed, offline_lr=learning_rate):
			continue
		_set_seed(seed)
		train_loader = _make_loader(train_dataset, args.batch_size, True, seed + 401, args.num_workers)
		try:
			adapter, hyperparams = build_irregular_adapter(
				method=method,
				protocol=protocol,
				history_span_hours=args.history_span_hours,
				pred_len=args.pred_len,
				batch_size=args.batch_size,
				learning_rate=learning_rate,
				device=device,
			)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			train_info = train_regular(
				adapter=adapter,
				train_loader=train_loader,
				val_loader=val_loader,
				device=device,
				epochs=args.epochs,
				patience=args.patience,
				learning_rate=learning_rate,
				train_steps=args.train_steps,
				show_progress=not args.no_progress,
			)
			val_metrics = evaluate_regular(
				adapter,
				val_loader,
				device,
				description=f"val {method}",
				show_progress=not args.no_progress,
			)
		except FloatingPointError as error:
			row = _error_row(protocol, method, seed, args, error, offline_lr=learning_rate)
			row["online_mode"] = "offline_source"
			row["adapter_protocol"] = IRREGULAR_ADAPTER_PROTOCOL
			row["uses_retained_events"] = 1
			row["uses_dense_grid_adapter"] = 0
			_append_row(path, row)
			rows.append(row)
			continue
		row = _offline_candidate_row(
			protocol=protocol,
			method=method,
			backbone=method,
			seed=seed,
			offline_lr=learning_rate,
			args=args,
			seq_len_grid=seq_len_grid,
			adapter_input_dim="",
			train_info=train_info,
			val_metrics=val_metrics,
			hyperparams=hyperparams,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
		)
		row["uses_retained_events"] = 1
		row["uses_dense_grid_adapter"] = 0
		candidate_for_selection = dict(row)
		candidate_for_selection["_candidate_index"] = len(rows)
		selected = min(
			_candidate_rows(rows, "offline_lr_candidate", method, seed) + [candidate_for_selection],
			key=lambda candidate_row: (
				float(candidate_row["val_mse"]),
				float(candidate_row["offline_lr"]),
				int(candidate_row.get("_candidate_index", 0)),
			),
		)
		if selected is candidate_for_selection:
			_save_checkpoint(
				checkpoint_path,
				{
					"method": method,
					"dataset": protocol.dataset_name,
					"seed": int(seed),
					"offline_lr": float(learning_rate),
					"selection_val_mse": float(val_metrics["mse"]),
					"state_dict": {
						key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()
					},
					"hyperparams": hyperparams,
					"parameter_count": int(parameter_count),
					"trainable_parameter_count": int(trainable_parameter_count),
					"seq_len_grid": int(seq_len_grid),
					"adapter_input_dim": "",
					"epochs_trained": int(train_info["epochs_trained"]),
					"candidate_loader_seed": int(seed + 401),
					"source_selection_protocol": IRREGULAR_SOURCE_SELECTION_PROTOCOL,
					"protocol": PROTOCOL,
					"reference_adapter": _reference_checkpoint_metadata(protocol, method),
					"reference_data_protocol": _reference_data_protocol_metadata(
						protocol, method, args.train_keep_prob
					),
				},
			)
		_append_row(path, row)
		rows.append(row)
	best_lr = _select_best_lr(rows, "offline_lr_candidate", method, seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError(f"no successful offline candidates for {method}")
	candidate = min(
		[
			row
			for row in _candidate_rows(rows, "offline_lr_candidate", method, seed)
			if _lr_key(row["offline_lr"]) == _lr_key(best_lr)
		],
		key=lambda row: float(row["val_mse"]),
	)
	payload = _load_irregular_source_checkpoint(
		checkpoint_path,
		device=torch.device("cpu"),
		method=method,
		protocol=protocol,
		seed=seed,
		offline_lr=best_lr,
		selection_val_mse=float(candidate["val_mse"]),
		train_keep_prob=args.train_keep_prob,
	)
	if not _success_row_exists(rows, "offline_best", method, seed, offline_lr=best_lr):
		best_row = _best_row_from_candidate(candidate, "offline_best")
		best_row["source_checkpoint"] = str(checkpoint_path)
		best_row["checkpoint_path"] = str(checkpoint_path)
		_append_row(path, best_row)
		rows.append(best_row)
	state_dict = payload["state_dict"]
	return (
		float(payload["offline_lr"]),
		{key: value.detach().cpu().clone() for key, value in state_dict.items()},
		dict(payload.get("hyperparams", {})),
		int(payload.get("parameter_count", 0)),
		int(payload.get("trainable_parameter_count", 0)),
		int(payload.get("seq_len_grid", seq_len_grid)),
		payload.get("adapter_input_dim", ""),
	)


def _run_irregular_static_tests(
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
	best_lr: float,
	best_state: Dict[str, torch.Tensor],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
	seq_len_grid: int,
	adapter_input_dim: int | str,
) -> None:
	for keep_prob in _parse_keep_probs(args.keep_probs):
		if _success_row_exists(rows, "test_result", method, seed, offline_lr=best_lr, keep_prob=keep_prob, online_mode="static"):
			continue
		_set_seed(seed)
		adapter, _ = build_irregular_adapter(
			method=method,
			protocol=protocol,
			history_span_hours=args.history_span_hours,
			pred_len=args.pred_len,
			batch_size=args.batch_size,
			learning_rate=best_lr,
			device=device,
		)
		adapter.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
		metrics = evaluate_regular_stream(
			adapter=adapter,
			protocol=protocol,
			split="test",
			keep_prob=keep_prob,
			history_span_hours=args.history_span_hours,
			pred_len=args.pred_len,
			label_delay_time=args.label_delay_time,
			device=device,
			online_lr=None,
			max_timepoints=args.max_test_timepoints,
			show_progress=not args.no_progress,
		)
		row = _test_result_row(
			protocol=protocol,
			method=method,
			backbone=method,
			seed=seed,
			offline_lr=best_lr,
			online_lr="",
			keep_prob=keep_prob,
			online_mode="static",
			args=args,
			seq_len_grid=seq_len_grid,
			adapter_input_dim=adapter_input_dim,
			metrics=metrics,
			hyperparams=hyperparams,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
		)
		row["uses_retained_events"] = 1
		row["uses_dense_grid_adapter"] = 0
		row["checkpoint_path"] = str(_checkpoint_path(args, method, seed))
		_append_row(path, row)
		rows.append(row)


def _run_under_cali_irregular(
	method: str,
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
	source_lr: float,
	source_state: Dict[str, torch.Tensor],
	source_hyperparams: Dict[str, object],
	seq_len_grid: int,
) -> None:
	if method not in UNDER_CALI_IRREGULAR_METHODS:
		raise ValueError(f"unsupported Under-Cali irregular method: {method}")
	source_method = method.replace("UnderCali-", "")
	source_checkpoint = str(_checkpoint_path(args, source_method, seed))
	ue_state, ue_hyperparams, _, _, _, _ = train_under_cali_uncertainty_estimator(
		method=method,
		protocol=protocol,
		seed=seed,
		args=args,
		device=device,
		source_state=source_state,
		rows=rows,
		path=path,
	)
	best_online_lr = _select_best_lr(rows, "online_lr_candidate", method, seed, "online_lr")
	for adapt_lr in args.under_cali_learning_rates:
		if _success_row_exists(rows, "online_lr_candidate", method, seed, offline_lr=source_lr, online_lr=adapt_lr):
			continue
		_set_seed(seed)
		try:
			adapter, hyperparams = build_under_cali_irregular_adapter(
				method=method,
				protocol=protocol,
				history_span_hours=args.history_span_hours,
				pred_len=args.pred_len,
				device=device,
				source_state=source_state,
				ue_state=ue_state,
				adapt_lr=adapt_lr,
			)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			val_metrics = evaluate_under_cali_stream(
				adapter=adapter,
				protocol=protocol,
				split="val",
				keep_prob=args.train_keep_prob,
				history_span_hours=args.history_span_hours,
				pred_len=args.pred_len,
				label_delay_time=args.label_delay_time,
				device=device,
				max_timepoints=args.max_val_timepoints,
				show_progress=not args.no_progress,
			)
		except Exception as error:
			if not isinstance(error, FloatingPointError) and not args.continue_on_error:
				raise
			row = _error_row(
				protocol,
				method,
				seed,
				args,
				error,
				offline_lr=source_lr,
				online_lr=adapt_lr,
			)
			row["online_mode"] = "under_cali"
			row["keep_prob"] = args.train_keep_prob
			row["uses_retained_events"] = 1
			row["uses_dense_grid_adapter"] = 0
			row["update_label_mask"] = "retained_future_labels"
			_append_row(path, row)
			rows.append(row)
			continue
		model_hyperparams = {
			**source_hyperparams,
			"under_cali": hyperparams,
			"offline_ue": ue_hyperparams,
			"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
			"stream_clock_protocol": UNDER_CALI_STREAM_CLOCK_PROTOCOL,
			"under_cali_learning_rates": [float(value) for value in args.under_cali_learning_rates],
		}
		row = _metadata_row(
			protocol=protocol,
			method=method,
			backbone=source_method,
			seed=seed,
			batch_size=args.batch_size,
			history_span_hours=args.history_span_hours,
			seq_len_grid=seq_len_grid,
			pred_len=args.pred_len,
			train_keep_prob=args.train_keep_prob,
			model_hyperparams=model_hyperparams,
			adapter_input_dim="",
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=source_checkpoint,
			teacher_method=source_method,
			calibrator_type="Under-Cali AdaptiveGDC",
			uncertainty_lr=args.uncertainty_lr,
			adapt_inner_steps=5,
			uses_dense_grid_adapter=0,
			uses_retained_events=1,
			update_label_mask="retained_future_labels",
			ue_offline_trained=1,
		)
		row.update(
			{
				"row_type": "online_lr_candidate",
				"offline_lr": _lr_key(source_lr),
				"online_lr": _lr_key(adapt_lr),
				"keep_prob": args.train_keep_prob,
				"online_mode": "under_cali",
				"is_best": 0,
				"val_mse": float(val_metrics["mse"]),
				"val_mae": float(val_metrics["mae"]),
				"num_eval": int(val_metrics["num_eval"]),
			}
		)
		_append_row(path, row)
		rows.append(row)
		best_online_lr = _select_best_lr(rows, "online_lr_candidate", method, seed, "online_lr")
	if best_online_lr is None:
		raise RuntimeError(f"no successful online LR candidate for {method}")
	if not _success_row_exists(rows, "online_best", method, seed, offline_lr=source_lr, online_lr=best_online_lr):
		candidate = min(
			[row for row in _candidate_rows(rows, "online_lr_candidate", method, seed) if _lr_key(row["online_lr"]) == _lr_key(best_online_lr)],
			key=lambda row: float(row["val_mse"]),
		)
		best_row = _best_row_from_candidate(candidate, "online_best")
		_append_row(path, best_row)
		rows.append(best_row)
	for keep_prob in _parse_keep_probs(args.keep_probs):
		if _success_row_exists(rows, "test_result", method, seed, offline_lr=source_lr, online_lr=best_online_lr, keep_prob=keep_prob, online_mode="under_cali"):
			continue
		_set_seed(seed)
		adapter, hyperparams = build_under_cali_irregular_adapter(
			method=method,
			protocol=protocol,
			history_span_hours=args.history_span_hours,
			pred_len=args.pred_len,
			device=device,
			source_state=source_state,
			ue_state=ue_state,
			adapt_lr=best_online_lr,
		)
		parameter_count, trainable_parameter_count = _count_parameters(adapter)
		metrics = evaluate_under_cali_stream(
			adapter=adapter,
			protocol=protocol,
			split="test",
			keep_prob=keep_prob,
			history_span_hours=args.history_span_hours,
			pred_len=args.pred_len,
			label_delay_time=args.label_delay_time,
			device=device,
			max_timepoints=args.max_test_timepoints,
			show_progress=not args.no_progress,
		)
		row = _test_result_row(
			protocol=protocol,
			method=method,
			backbone=source_method,
			seed=seed,
			offline_lr=source_lr,
			online_lr=best_online_lr,
			keep_prob=keep_prob,
			online_mode="under_cali",
			args=args,
			seq_len_grid=seq_len_grid,
			adapter_input_dim="",
			metrics=metrics,
			hyperparams={
				**source_hyperparams,
				"under_cali": hyperparams,
				"offline_ue": ue_hyperparams,
				"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
				"stream_clock_protocol": UNDER_CALI_STREAM_CLOCK_PROTOCOL,
				"under_cali_learning_rates": [float(value) for value in args.under_cali_learning_rates],
			},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
		)
		row["source_checkpoint"] = source_checkpoint
		row["teacher_method"] = source_method
		row["calibrator_type"] = "Under-Cali AdaptiveGDC"
		row["uncertainty_lr"] = _lr_key(args.uncertainty_lr)
		row["adapt_inner_steps"] = 5
		row["uses_dense_grid_adapter"] = 0
		row["uses_retained_events"] = 1
		row["update_label_mask"] = "retained_future_labels"
		row["ue_offline_trained"] = 1
		_append_row(path, row)
		rows.append(row)


def _run_eventflow(
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> None:
	if device.type != "cuda":
		raise RuntimeError("EventFlow phase1 branch requires CUDA")
	checkpoint_path = _checkpoint_path(args, "EventFlow", seed)
	train_dataset = protocol.make_dataset("train", args.train_keep_prob, args.history_span_hours, args.pred_len)
	val_dataset = protocol.make_dataset("val", args.train_keep_prob, args.history_span_hours, args.pred_len)
	train_loader = _make_loader(train_dataset, args.batch_size, True, seed + 401, args.num_workers)
	val_loader = _make_loader(val_dataset, args.batch_size, False, seed + 503, args.num_workers)
	best_lr = _select_best_lr(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
	for learning_rate in args.offline_learning_rates:
		if _success_row_exists(rows, "offline_lr_candidate", "EventFlow", seed, offline_lr=learning_rate):
			continue
		_set_seed(seed)
		model = build_eventflow_model(args, protocol.input_dim).to(device=device)
		parameter_count, trainable_parameter_count = _count_parameters(model)
		train_info = train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device,
			epochs=args.epochs,
			patience=args.patience,
			learning_rate=learning_rate,
			train_steps=args.train_steps,
			log_interval=args.log_interval,
			show_progress=not args.no_progress,
			seed=seed,
		)
		val_metrics = evaluate_eventflow(model, val_loader, device, description="val EventFlow", show_progress=not args.no_progress)
		row = _offline_candidate_row(
			protocol=protocol,
			method="EventFlow",
			backbone="EventFlow",
			seed=seed,
			offline_lr=learning_rate,
			args=args,
			seq_len_grid=_seq_len_grid(args.history_span_hours, protocol.expected_interval_hours),
			adapter_input_dim="",
			train_info=train_info,
			val_metrics=val_metrics,
			hyperparams=_eventflow_hyperparams(args, learning_rate),
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
		)
		_append_row(path, row)
		rows.append(row)
		best_lr = _select_best_lr(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError("no successful offline candidates for EventFlow")
	if not _success_row_exists(rows, "offline_best", "EventFlow", seed, offline_lr=best_lr):
		candidate = min(
			[row for row in _candidate_rows(rows, "offline_lr_candidate", "EventFlow", seed) if _lr_key(row["offline_lr"]) == _lr_key(best_lr)],
			key=lambda row: float(row["val_mse"]),
		)
		best_row = _best_row_from_candidate(candidate, "offline_best")
		_append_row(path, best_row)
		rows.append(best_row)
	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
		state_dict = payload.get("state_dict")
		if not isinstance(state_dict, dict):
			raise TypeError(f"{checkpoint_path} missing state_dict")
		best_state = {key: value.detach().cpu().clone() for key, value in state_dict.items()}
		parameter_count = int(payload.get("parameter_count", 0))
		trainable_parameter_count = int(payload.get("trainable_parameter_count", 0))
	else:
		_set_seed(seed)
		model = build_eventflow_model(args, protocol.input_dim).to(device=device)
		parameter_count, trainable_parameter_count = _count_parameters(model)
		train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device,
			epochs=args.epochs,
			patience=args.patience,
			learning_rate=best_lr,
			train_steps=args.train_steps,
			log_interval=args.log_interval,
			show_progress=not args.no_progress,
			seed=seed,
		)
		best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
		_save_checkpoint(
			checkpoint_path,
			{
				"method": "EventFlow",
				"seed": int(seed),
				"offline_lr": float(best_lr),
				"state_dict": best_state,
				"hyperparams": _eventflow_hyperparams(args, best_lr),
				"parameter_count": int(parameter_count),
				"trainable_parameter_count": int(trainable_parameter_count),
				"seq_len_grid": int(_seq_len_grid(args.history_span_hours, protocol.expected_interval_hours)),
				"adapter_input_dim": "",
				"protocol": PROTOCOL,
			},
		)
	for method, online_mode in (
		("EventFlow-static", "static"),
		("EventFlow-fast", "fast"),
		("EventFlow-fast_slow", "fast_slow"),
	):
		for keep_prob in _parse_keep_probs(args.keep_probs):
			if _success_row_exists(rows, "test_result", method, seed, offline_lr=best_lr, keep_prob=keep_prob, online_mode=online_mode):
				continue
			_set_seed(seed)
			model = build_eventflow_model(args, protocol.input_dim).to(device=device)
			model.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
			metrics = evaluate_eventflow_stream(model, protocol, args, keep_prob, online_mode, device)
			row = _test_result_row(
				protocol=protocol,
				method=method,
				backbone="EventFlow",
				seed=seed,
				offline_lr=best_lr,
				online_lr="",
				keep_prob=keep_prob,
				online_mode=online_mode,
				args=args,
				seq_len_grid=_seq_len_grid(args.history_span_hours, protocol.expected_interval_hours),
				adapter_input_dim="",
				metrics=metrics,
				hyperparams=_eventflow_hyperparams(args, best_lr),
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
			)
			row["checkpoint_path"] = str(checkpoint_path)
			_append_row(path, row)
			rows.append(row)


def _odestream_checkpoint_paths(
	args: argparse.Namespace,
	protocol: ETTOnlineProtocol,
	seed: int,
) -> tuple[Path, Path]:
	prefix = f"{ODESTREAM_METHOD}_{protocol.dataset_name}_seed{seed}"
	return (
		_checkpoint_dir(args) / f"{prefix}_best.pt",
		_checkpoint_dir(args) / f"{prefix}_online_init.pt",
	)


def _select_odestream_online_lr(
	rows: Iterable[Dict[str, object]],
	*,
	seed: int,
	offline_lr: float,
) -> Optional[float]:
	candidates = [
		row
		for row in _candidate_rows(
			rows,
			"online_lr_candidate",
			ODESTREAM_METHOD,
			seed,
		)
		if _lr_key(row.get("offline_lr")) == _lr_key(offline_lr)
	]
	if not candidates:
		return None
	best = min(
		candidates,
		key=lambda row: (
			float(row["val_mse"]),
			float(row["online_lr"]),
			int(row.get("_candidate_index", 0)),
		),
	)
	return float(best["online_lr"])


def _odestream_checkpoint_metadata(
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	*,
	source_fingerprint: Optional[str] = None,
) -> Dict[str, object]:
	metadata: Dict[str, object] = {
		"dataset": protocol.dataset_name,
		"seed": int(seed),
		"protocol": PROTOCOL,
		"adapter_protocol": ODESTREAM_ADAPTER_PROTOCOL,
		"official_commit": ODESTREAM_OFFICIAL_COMMIT,
		"history_span_hours": float(args.history_span_hours),
		"pred_len": int(args.pred_len),
		"input_dim": int(protocol.input_dim),
		"hidden_dim": ODESTREAM_HIDDEN_DIM,
		"latent_dim": ODESTREAM_LATENT_DIM,
		"til_layers": ODESTREAM_TIL_LAYERS,
		"train_ratio": float(args.train_ratio),
		"val_ratio": float(args.val_ratio),
		"train_keep_prob": float(args.train_keep_prob),
		"latent_inference_mode": "single_posterior_sample",
	}
	if source_fingerprint is not None:
		metadata["source_state_fingerprint"] = source_fingerprint
	return metadata


def _odestream_candidate_error(
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	rows: List[Dict[str, object]],
	path: Path,
	error: Exception,
	*,
	offline_lr: float | str = "",
	online_lr: float | str = "",
	online_mode: str,
) -> None:
	row = _error_row(
		protocol,
		ODESTREAM_METHOD,
		seed,
		args,
		error,
		offline_lr=offline_lr,
		online_lr=online_lr,
	)
	row.update(
		{
			"backbone": "ODEStream",
			"adapter_protocol": ODESTREAM_ADAPTER_PROTOCOL,
			"online_mode": online_mode,
			"uses_dense_grid_adapter": 0,
			"uses_retained_events": 1,
			"update_label_mask": "retained_future_labels",
			"ue_offline_trained": 0,
			"model_hyperparams": _json_dumps(
				odestream_hyperparams(offline_batch_size=args.batch_size)
			),
		}
	)
	_append_row(path, row)
	rows.append(row)
	setattr(error, "_odestream_error_recorded", True)


def _odestream_loaders(
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader]:
	train_dataset = protocol.make_dataset(
		"train", args.train_keep_prob, args.history_span_hours, args.pred_len
	)
	val_dataset = protocol.make_dataset(
		"val", args.train_keep_prob, args.history_span_hours, args.pred_len
	)
	return (
		_make_loader(train_dataset, args.batch_size, True, seed + 401, args.num_workers),
		_make_loader(val_dataset, args.batch_size, False, seed + 503, args.num_workers),
	)


def _load_odestream_online_adapter(
	source_state: Dict[str, torch.Tensor],
	init_state: Dict[str, torch.Tensor],
	device: torch.device,
) -> ODEStreamOnlineAdapter:
	adapter = ODEStreamOnlineAdapter(
		source_state=source_state,
		input_dim=ODESTREAM_INPUT_DIM,
		pred_len=24,
	).to(device)
	adapter.load_state_dict(
		{key: value.to(device=device) for key, value in init_state.items()},
		strict=True,
	)
	return adapter


def _run_odestream(
	protocol: ETTOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> None:
	if protocol.input_dim != ODESTREAM_INPUT_DIM:
		raise ValueError(
			f"ODEStream ETT requires input_dim={ODESTREAM_INPUT_DIM}, got {protocol.input_dim}"
		)
	if not math.isclose(float(args.history_span_hours), 96.0):
		raise ValueError("ODEStream-online requires --history-span-hours 96")
	if int(args.pred_len) != 24:
		raise ValueError("ODEStream-online requires --pred-len 24")

	seq_len_grid = _seq_len_grid(args.history_span_hours, protocol.expected_interval_hours)
	hyperparams = odestream_hyperparams(offline_batch_size=args.batch_size)
	source_checkpoint, online_init_checkpoint = _odestream_checkpoint_paths(args, protocol, seed)
	trained_states: Dict[str, Dict[str, torch.Tensor]] = {}
	parameter_count = 0
	trainable_parameter_count = 0

	for learning_rate in args.offline_learning_rates:
		if _success_row_exists(
			rows,
			"offline_lr_candidate",
			ODESTREAM_METHOD,
			seed,
			offline_lr=learning_rate,
		):
			continue
		try:
			_set_seed(seed)
			train_loader, val_loader = _odestream_loaders(protocol, seed, args)
			adapter = ODEStreamSourceAdapter(protocol.input_dim, args.pred_len).to(device)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			train_info = train_odestream_source(
				adapter,
				train_loader,
				val_loader,
				device,
				args.epochs,
				args.patience,
				learning_rate,
				args.train_steps,
				show_progress=not args.no_progress,
			)
			val_metrics = evaluate_odestream_source(
				adapter,
				val_loader,
				device,
				description="val ODEStream-online",
				show_progress=not args.no_progress,
			)
			state = {
				key: value.detach().cpu().clone()
				for key, value in adapter.state_dict().items()
			}
			trained_states[_lr_key(learning_rate)] = state
			row = _offline_candidate_row(
				protocol=protocol,
				method=ODESTREAM_METHOD,
				backbone="ODEStream",
				seed=seed,
				offline_lr=learning_rate,
				args=args,
				seq_len_grid=seq_len_grid,
				adapter_input_dim=ODESTREAM_INPUT_DIM,
				train_info=train_info,
				val_metrics=val_metrics,
				hyperparams=hyperparams,
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
			)
			row.update(
				{
					"source_checkpoint": str(source_checkpoint),
					"checkpoint_path": str(source_checkpoint),
					"uses_dense_grid_adapter": 0,
					"uses_retained_events": 1,
					"update_label_mask": "full_future_grid",
					"ue_offline_trained": 0,
				}
			)
			_append_row(path, row)
			rows.append(row)
		except Exception as error:
			_odestream_candidate_error(
				protocol,
				seed,
				args,
				rows,
				path,
				error,
				offline_lr=learning_rate,
				online_mode="offline_source",
			)
			if not args.continue_on_error:
				raise

	best_offline_lr = _select_best_lr(
		rows, "offline_lr_candidate", ODESTREAM_METHOD, seed, "offline_lr"
	)
	if best_offline_lr is None:
		raise RuntimeError("no successful offline LR candidate for ODEStream-online")

	source_state: Dict[str, torch.Tensor]
	source_key = _lr_key(best_offline_lr)
	if source_checkpoint.exists() and _success_row_exists(
		rows,
		"offline_best",
		ODESTREAM_METHOD,
		seed,
		offline_lr=best_offline_lr,
	):
		payload = _load_checkpoint(source_checkpoint, torch.device("cpu"))
		state_value = payload.get("state_dict")
		if not isinstance(state_value, dict):
			raise TypeError(f"{source_checkpoint} missing state_dict")
		source_state = {
			key: value.detach().cpu().clone()
			for key, value in state_value.items()
		}
		source_fingerprint = state_dict_fingerprint(source_state)
		validate_odestream_checkpoint(
			payload,
			{
				**_odestream_checkpoint_metadata(
					protocol,
					seed,
					args,
					source_fingerprint=source_fingerprint,
				),
				"checkpoint_kind": "offline_source",
				"offline_lr": float(best_offline_lr),
			},
		)
		parameter_count = int(payload.get("parameter_count", 0))
		trainable_parameter_count = int(payload.get("trainable_parameter_count", 0))
	else:
		if source_key in trained_states:
			source_state = trained_states[source_key]
		else:
			_set_seed(seed)
			train_loader, val_loader = _odestream_loaders(protocol, seed, args)
			adapter = ODEStreamSourceAdapter(protocol.input_dim, args.pred_len).to(device)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			train_odestream_source(
				adapter,
				train_loader,
				val_loader,
				device,
				args.epochs,
				args.patience,
				best_offline_lr,
				args.train_steps,
				show_progress=not args.no_progress,
			)
			source_state = {
				key: value.detach().cpu().clone()
				for key, value in adapter.state_dict().items()
			}
		source_fingerprint = state_dict_fingerprint(source_state)
		_save_checkpoint(
			source_checkpoint,
			{
				**_odestream_checkpoint_metadata(
					protocol,
					seed,
					args,
					source_fingerprint=source_fingerprint,
				),
				"checkpoint_kind": "offline_source",
				"offline_lr": float(best_offline_lr),
				"state_dict": source_state,
				"hyperparams": hyperparams,
				"parameter_count": int(parameter_count),
				"trainable_parameter_count": int(trainable_parameter_count),
			},
		)

	if not _success_row_exists(
		rows,
		"offline_best",
		ODESTREAM_METHOD,
		seed,
		offline_lr=best_offline_lr,
	):
		candidate = min(
			[
				row
				for row in _candidate_rows(rows, "offline_lr_candidate", ODESTREAM_METHOD, seed)
				if _lr_key(row["offline_lr"]) == _lr_key(best_offline_lr)
			],
			key=lambda row: float(row["val_mse"]),
		)
		best_row = _best_row_from_candidate(candidate, "offline_best")
		best_row["source_checkpoint"] = str(source_checkpoint)
		best_row["checkpoint_path"] = str(source_checkpoint)
		_append_row(path, best_row)
		rows.append(best_row)

	source_fingerprint = state_dict_fingerprint(source_state)
	init_state: Dict[str, torch.Tensor]
	if online_init_checkpoint.exists():
		init_payload = _load_checkpoint(online_init_checkpoint, torch.device("cpu"))
		init_value = init_payload.get("state_dict")
		if not isinstance(init_value, dict):
			raise TypeError(f"{online_init_checkpoint} missing state_dict")
		validate_odestream_checkpoint(
			init_payload,
			{
				**_odestream_checkpoint_metadata(
					protocol,
					seed,
					args,
					source_fingerprint=source_fingerprint,
				),
				"checkpoint_kind": "online_initialization",
				"offline_lr": float(best_offline_lr),
				"online_initialization_seed": int(seed + 1701),
			},
		)
		init_state = {
			key: value.detach().cpu().clone()
			for key, value in init_value.items()
		}
	else:
		_set_seed(seed + 1701)
		online_adapter = ODEStreamOnlineAdapter(
			source_state,
			input_dim=protocol.input_dim,
			pred_len=args.pred_len,
		)
		init_state = {
			key: value.detach().cpu().clone()
			for key, value in online_adapter.state_dict().items()
		}
		_save_checkpoint(
			online_init_checkpoint,
			{
				**_odestream_checkpoint_metadata(
					protocol,
					seed,
					args,
					source_fingerprint=source_fingerprint,
				),
				"checkpoint_kind": "online_initialization",
				"offline_lr": float(best_offline_lr),
				"online_initialization_seed": int(seed + 1701),
				"state_dict": init_state,
			},
		)

	best_online_lr = _select_odestream_online_lr(
		rows,
		seed=seed,
		offline_lr=best_offline_lr,
	)
	for online_lr in args.online_learning_rates:
		if _success_row_exists(
			rows,
			"online_lr_candidate",
			ODESTREAM_METHOD,
			seed,
			offline_lr=best_offline_lr,
			online_lr=online_lr,
		):
			continue
		try:
			_set_seed(seed + 1801)
			online_adapter = _load_odestream_online_adapter(
				source_state, init_state, device
			)
			_set_seed(seed + 1901)
			parameter_count, trainable_parameter_count = _count_parameters(online_adapter)
			val_metrics = evaluate_odestream_stream(
				online_adapter,
				protocol,
				split="val",
				keep_prob=args.train_keep_prob,
				history_span_hours=args.history_span_hours,
				pred_len=args.pred_len,
				label_delay_time=args.label_delay_time,
				online_lr=online_lr,
				device=device,
				max_timepoints=args.max_val_timepoints,
				show_progress=not args.no_progress,
			)
			row = _metadata_row(
				protocol=protocol,
				method=ODESTREAM_METHOD,
				backbone="ODEStream",
				seed=seed,
				batch_size=args.batch_size,
				history_span_hours=args.history_span_hours,
				seq_len_grid=seq_len_grid,
				pred_len=args.pred_len,
				train_keep_prob=args.train_keep_prob,
				model_hyperparams={**hyperparams, "online_lr": float(online_lr)},
				adapter_input_dim=ODESTREAM_INPUT_DIM,
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				source_checkpoint=str(source_checkpoint),
				checkpoint_path=str(online_init_checkpoint),
				uses_dense_grid_adapter=0,
				uses_retained_events=1,
				update_label_mask="retained_future_labels",
				ue_offline_trained=0,
			)
			row.update(
				{
					"row_type": "online_lr_candidate",
					"offline_lr": _lr_key(best_offline_lr),
					"online_lr": _lr_key(online_lr),
					"keep_prob": args.train_keep_prob,
					"online_mode": "buffer_free",
					"is_best": 0,
					"val_mse": float(val_metrics["mse"]),
					"val_mae": float(val_metrics["mae"]),
					"num_eval": int(val_metrics["num_eval"]),
				}
			)
			_append_row(path, row)
			rows.append(row)
		except Exception as error:
			_odestream_candidate_error(
				protocol,
				seed,
				args,
				rows,
				path,
				error,
				offline_lr=best_offline_lr,
				online_lr=online_lr,
				online_mode="buffer_free",
			)
			if not args.continue_on_error:
				raise
		best_online_lr = _select_odestream_online_lr(
			rows,
			seed=seed,
			offline_lr=best_offline_lr,
		)

	if best_online_lr is None:
		raise RuntimeError("no successful online LR candidate for ODEStream-online")
	if not _success_row_exists(
		rows,
		"online_best",
		ODESTREAM_METHOD,
		seed,
		offline_lr=best_offline_lr,
		online_lr=best_online_lr,
	):
		candidate = min(
			[
				row
				for row in _candidate_rows(rows, "online_lr_candidate", ODESTREAM_METHOD, seed)
				if _lr_key(row["online_lr"]) == _lr_key(best_online_lr)
				and _lr_key(row.get("offline_lr")) == _lr_key(best_offline_lr)
			],
			key=lambda row: float(row["val_mse"]),
		)
		best_row = _best_row_from_candidate(candidate, "online_best")
		_append_row(path, best_row)
		rows.append(best_row)

	for keep_prob in _parse_keep_probs(args.keep_probs):
		if _success_row_exists(
			rows,
			"test_result",
			ODESTREAM_METHOD,
			seed,
			offline_lr=best_offline_lr,
			online_lr=best_online_lr,
			keep_prob=keep_prob,
			online_mode="buffer_free",
		):
			continue
		_set_seed(seed + 1801)
		online_adapter = _load_odestream_online_adapter(
			source_state, init_state, device
		)
		_set_seed(seed + 1901)
		parameter_count, trainable_parameter_count = _count_parameters(online_adapter)
		metrics = evaluate_odestream_stream(
			online_adapter,
			protocol,
			split="test",
			keep_prob=keep_prob,
			history_span_hours=args.history_span_hours,
			pred_len=args.pred_len,
			label_delay_time=args.label_delay_time,
			online_lr=best_online_lr,
			device=device,
			max_timepoints=args.max_test_timepoints,
			show_progress=not args.no_progress,
		)
		row = _test_result_row(
			protocol=protocol,
			method=ODESTREAM_METHOD,
			backbone="ODEStream",
			seed=seed,
			offline_lr=best_offline_lr,
			online_lr=best_online_lr,
			keep_prob=keep_prob,
			online_mode="buffer_free",
			args=args,
			seq_len_grid=seq_len_grid,
			adapter_input_dim=ODESTREAM_INPUT_DIM,
			metrics=metrics,
			hyperparams={**hyperparams, "online_lr": float(best_online_lr)},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
		)
		row.update(
			{
				"source_checkpoint": str(source_checkpoint),
				"checkpoint_path": str(online_init_checkpoint),
				"uses_dense_grid_adapter": 0,
				"uses_retained_events": 1,
				"update_label_mask": "retained_future_labels",
				"ue_offline_trained": 0,
			}
		)
		_append_row(path, row)
		rows.append(row)


def run(args: argparse.Namespace) -> List[Dict[str, object]]:
	path = Path(args.save_results)
	if path.exists() and not args.resume:
		raise FileExistsError(f"result CSV already exists; use --resume: {path}")
	args.offline_learning_rates = _parse_float_list(args.offline_learning_rates)
	args.online_learning_rates = _parse_float_list(args.online_learning_rates)
	args.under_cali_learning_rates = _parse_float_list(args.under_cali_learning_rates)
	args.keep_probs = ",".join(str(value) for value in _parse_keep_probs(args.keep_probs))
	if args.train_keep_prob <= 0.0 or args.train_keep_prob > 1.0:
		raise ValueError("train_keep_prob must be in (0, 1]")
	device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested but is not available")
	methods = _resolve_methods(args.model_name, skip_eventflow=args.skip_eventflow)
	_validate_reference_windows(
		methods,
		dataset=args.dataset,
		history_span_hours=args.history_span_hours,
		pred_len=args.pred_len,
	)
	rows: List[Dict[str, object]] = [dict(row) for row in _read_rows(path)]
	_validate_under_cali_resume_rows(rows, methods)
	_validate_reference_resume_rows(rows, methods, dataset=args.dataset)
	if path.exists() and args.resume:
		_write_rows(path, rows)
	source_cache: Dict[str, object] = {}
	for seed_offset in range(args.num_seeds):
		seed = args.seed_start + seed_offset
		protocol = ETTOnlineProtocol(
			csv_path=args.csv_path,
			dataset_name=args.dataset,
			train_ratio=args.train_ratio,
			val_ratio=args.val_ratio,
			seed=seed,
			max_rows=args.max_rows,
		)
		for method in methods:
			try:
				if method in IRREGULAR_METHODS:
					result = _run_irregular_offline_search(method, protocol, seed, args, device, rows, path)
					best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count, seq_len_grid, adapter_input_dim = result
					source_cache[f"{method}:{seed}"] = result
					_run_irregular_static_tests(
						method=method,
						protocol=protocol,
						seed=seed,
						args=args,
						device=device,
						rows=rows,
						path=path,
						best_lr=best_lr,
						best_state=best_state,
						hyperparams=hyperparams,
						parameter_count=parameter_count,
						trainable_parameter_count=trainable_parameter_count,
						seq_len_grid=seq_len_grid,
						adapter_input_dim=adapter_input_dim,
					)
				elif method in UNDER_CALI_IRREGULAR_METHODS:
					source_method = method.replace("UnderCali-", "")
					cache_key = f"{source_method}:{seed}"
					if cache_key not in source_cache:
						source_cache[cache_key] = _run_irregular_offline_search(
							source_method,
							protocol,
							seed,
							args,
							device,
							rows,
							path,
						)
					source_lr, source_state, source_hyperparams, _, _, seq_len_grid, _ = source_cache[cache_key]  # type: ignore[misc]
					_run_under_cali_irregular(
						method=method,
						protocol=protocol,
						seed=seed,
						args=args,
						device=device,
						rows=rows,
						path=path,
						source_lr=source_lr,
						source_state=source_state,
						source_hyperparams=source_hyperparams,
						seq_len_grid=seq_len_grid,
					)
				elif method == ODESTREAM_METHOD:
					_run_odestream(protocol, seed, args, device, rows, path)
				elif method == "EventFlow":
					_run_eventflow(protocol, seed, args, device, rows, path)
				else:
					raise ValueError(f"unsupported method: {method}")
			except Exception as error:
				if not getattr(error, "_odestream_error_recorded", False):
					row = _error_row(protocol, method, seed, args, error)
					_append_row(path, row)
					rows.append(row)
				if not args.continue_on_error:
					raise
	return rows


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Unified ETT online baseline runner.")
	parser.add_argument("--csv-path", required=True)
	parser.add_argument("--dataset", choices=("ETTh1", "ETTh2", "ETTm1", "ETTm2"), required=True)
	parser.add_argument("--model-name", default="all")
	parser.add_argument("--save-results", default=DEFAULT_SAVE_RESULTS)
	parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--continue-on-error", action="store_true")
	parser.add_argument("--skip-eventflow", action="store_true")
	parser.add_argument("--train-ratio", type=float, default=0.2)
	parser.add_argument("--val-ratio", type=float, default=0.05)
	parser.add_argument("--history-span-hours", type=float, default=96.0)
	parser.add_argument("--pred-len", type=int, default=24)
	parser.add_argument("--keep-probs", default="0.8,0.6,0.4,0.3,0.2")
	parser.add_argument("--train-keep-prob", type=float, default=0.8)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10)
	parser.add_argument("--num-seeds", type=int, default=1)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--offline-learning-rates", default=",".join(str(value) for value in DEFAULT_OFFLINE_LRS))
	parser.add_argument("--online-learning-rates", default=",".join(str(value) for value in DEFAULT_ONLINE_LRS))
	parser.add_argument("--under-cali-learning-rates", default=",".join(str(value) for value in DEFAULT_UNDER_CALI_LRS))
	parser.add_argument("--uncertainty-lr", "--uncertainty-learning-rate", dest="uncertainty_lr", type=float, default=1e-4)
	parser.add_argument("--uncertainty-hidden-dim", type=int, default=128)
	parser.add_argument("--uncertainty-epochs", type=int, default=None)
	parser.add_argument("--uncertainty-patience", type=int, default=None)
	parser.add_argument("--label-delay-time", type=float, default=0.0)
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--max-rows", type=int, default=None)
	parser.add_argument("--max-val-timepoints", type=int, default=None)
	parser.add_argument("--max-test-timepoints", type=int, default=None)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--no-progress", action="store_true")
	parser.add_argument("--latent-dim", type=int, default=24)
	parser.add_argument("--token-dim", type=int, default=24)
	parser.add_argument("--memory-dim", type=int, default=24)
	parser.add_argument("--observer-hidden-dim", type=int, default=48)
	parser.add_argument("--tokenizer-hidden-dim", type=int, default=64)
	parser.add_argument("--head-hidden-dim", type=int, default=48)
	parser.add_argument("--observer-mode", choices=("ct", "no_ct"), default="ct")
	parser.add_argument("--observer-dt-scale", type=float, default=1.0)
	parser.add_argument(
		"--tokenizer-branch-mode",
		choices=("obs", "obs_time", "obs_state", "obs_state_time"),
		default="obs_state_time",
	)
	parser.set_defaults(use_variable_age=False)
	parser.add_argument("--use-variable-age", dest="use_variable_age", action="store_true")
	parser.add_argument("--no-variable-age", dest="use_variable_age", action="store_false")
	parser.add_argument("--fast-lr", type=float, default=3e-4)
	parser.add_argument("--slow-lr", type=float, default=3e-5)
	parser.add_argument("--slow-mamba-lr", type=float, default=3e-5)
	parser.add_argument("--slow-tokenizer-lr", type=float, default=0.0)
	parser.add_argument("--slow-observer-lr", type=float, default=0.0)
	parser.add_argument("--slow-update-interval", type=int, default=50)
	parser.add_argument("--slow-priority-sampling", action="store_true")
	parser.add_argument("--slow-recent-fraction", type=float, default=0.5)
	parser.add_argument("--slow-recent-pool-multiplier", type=float, default=4.0)
	parser.add_argument("--slow-priority-age-alpha", type=float, default=0.5)
	parser.add_argument("--slow-priority-metric", choices=("mse", "mae"), default="mse")
	parser.add_argument("--slow-burnin-events", type=int, default=96)
	parser.add_argument("--fast-batch-size", type=int, default=32)
	parser.add_argument("--slow-batch-size", type=int, default=8)
	parser.add_argument("--fast-replay-capacity", type=int, default=10000)
	parser.add_argument("--slow-replay-capacity", type=int, default=2000)
	parser.add_argument("--lambda-pred-distill", type=float, default=0.1)
	parser.add_argument("--lambda-unc-distill", type=float, default=0.01)
	parser.add_argument("--lambda-anchor", type=float, default=0.001)
	return parser.parse_args(argv)


from experiments import irregular_online_baseline_common as _irregular_common

METHOD_ORDER = (
	*_irregular_common.IRREGULAR_METHODS,
	*_irregular_common.UNDER_CALI_IRREGULAR_METHODS,
	"ODEStream-online",
	"EventFlow",
)
IRREGULAR_METHODS = _irregular_common.IRREGULAR_METHODS
UNDER_CALI_IRREGULAR_METHODS = _irregular_common.UNDER_CALI_IRREGULAR_METHODS
IRREGULAR_ADAPTER_PROTOCOL = _irregular_common.IRREGULAR_ADAPTER_PROTOCOL
UNDER_CALI_ADAPTER_PROTOCOL = _irregular_common.UNDER_CALI_ADAPTER_PROTOCOL
import_under_cali_classes = _irregular_common.import_under_cali_classes
_import_apn_model_class = _irregular_common.import_apn_model_class
IrregularBackboneAdapter = _irregular_common.IrregularBackboneAdapter
UnderCaliIrregularAdapter = _irregular_common.UnderCaliIrregularAdapter
_adapter_batch_for_under_cali = _irregular_common._adapter_batch_for_under_cali
_compute_source_prediction_error = _irregular_common._compute_source_prediction_error
evaluate_regular = _irregular_common.evaluate_regular
train_regular = _irregular_common.train_regular
RegularStreamingEvaluator = _irregular_common.RegularStreamingEvaluator
UnderCaliStreamingEvaluator = _irregular_common.UnderCaliStreamingEvaluator


def build_irregular_adapter(
	method: str,
	protocol: Optional[object] = None,
	history_span_hours: Optional[float] = None,
	pred_len: Optional[int] = None,
	batch_size: int = 32,
	learning_rate: float = 1e-3,
	device: torch.device = torch.device("cpu"),
	tiny: bool = False,
	input_dim: Optional[int] = None,
	seq_len_max_irr: Optional[int] = None,
	time_mark_scale: Optional[float] = None,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> tuple[IrregularBackboneAdapter, Dict[str, object]]:
	automatic_spec: Optional[IrregularReferenceSpec] = None
	if protocol is not None:
		automatic_spec = _reference_adapter_spec(protocol, method)  # type: ignore[arg-type]
	if automatic_spec is not None:
		if reference_spec is not None and reference_spec != automatic_spec:
			raise ValueError("explicit reference_spec conflicts with the ETTh reference adapter")
		if history_span_hours is None or pred_len is None:
			raise ValueError("ETTh reference adapters require explicit history_span_hours and pred_len")
		_validate_reference_windows(
			[method],
			dataset=str(getattr(protocol, "dataset_name")),
			history_span_hours=history_span_hours,
			pred_len=pred_len,
		)
		reference_spec = automatic_spec
	return _irregular_common.build_irregular_adapter(
		method=method,
		protocol=protocol,
		history_span_hours=history_span_hours,
		pred_len=pred_len,
		batch_size=batch_size,
		learning_rate=learning_rate,
		device=device,
		tiny=tiny,
		input_dim=input_dim,
		seq_len_max_irr=seq_len_max_irr,
		time_mark_scale=time_mark_scale,
		reference_spec=reference_spec,
	)


if __name__ == "__main__":
	run(_parse_args())
