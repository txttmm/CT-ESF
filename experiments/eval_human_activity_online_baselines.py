from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eventflow_apn_common import (
	_build_eventflow_model as _build_eventflow_model_impl,
	_set_seed,
	evaluate_eventflow,
	masked_metric_sums,
	train_eventflow,
)
from experiments.eventflow_online_reporting_common import append_csv_row, copy_profile_fields
from experiments.irregular_online_baseline_common import (
	IRREGULAR_METHODS,
	METHOD_ORDER,
	UNDER_CALI_IRREGULAR_METHODS,
	UNDER_CALI_UPDATE_PROTOCOL,
	IrregularReferenceSpec,
	UnderCaliStreamingEvaluator,
	RegularStreamingEvaluator,
	build_irregular_adapter,
	build_under_cali_irregular_adapter,
	candidate_rows,
	evaluate_regular,
	evaluation_manifest_hashes,
	import_under_cali_classes,
	select_best_candidate,
	select_best_lr,
	success_row_exists,
	train_regular,
	train_under_cali_uncertainty_estimator_from_loaders,
	_count_parameters,
	_lr_key,
	_resolve_irregular_methods,
)
from src.datasets import (
	HUMAN_ACTIVITY_ONLINE_PROTOCOL,
	HUMAN_ACTIVITY_QUERY_PROTOCOL,
	HUMAN_ACTIVITY_REFERENCE_HISTORY_MS,
	HUMAN_ACTIVITY_REFERENCE_PREDICTION_MS,
	HUMAN_ACTIVITY_STREAM_CLOCK_PROTOCOL,
	HumanActivityOnlineProtocol,
	load_human_activity_online_protocol,
)
from src.stream import (
	EventFlowOnlineRunner,
	OnlineContinualLearner,
	OnlineLearningConfig,
	OnlineObservationEvent,
	OnlineQueryEvent,
	PROFILE_FIELDS,
	SealedTarget,
	SlowCausalReplaySample,
)
from src.stream.eventflow_online.config import build_online_learning_config
from src.stream.eventflow_online.slow_replay import (
	StudentSlowReplayOptions,
	student_short_burnin_slow_update,
)


PROTOCOL = "human_activity_online_irregular_baselines_v3"
DATA_PROTOCOL = HUMAN_ACTIVITY_ONLINE_PROTOCOL
BASE_EVENTFLOW_PROTOCOL = "eventflow_online_continual_v1"
SOURCE_TRAINING_PROTOCOL = "human_activity_recent_window_rolling_source_v1"
DEFAULT_SAVE_RESULTS = "outputs/tables/human_activity_online_irregular_baselines_stride4000_recordsplit_4_2_19_seed2024_v3.csv"
DEFAULT_CHECKPOINT_DIR = "outputs/checkpoints/human_activity_online_irregular_baselines_stride4000_recordsplit_4_2_19_seed2024_v3"
DEFAULT_OFFLINE_LRS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
DEFAULT_ONLINE_LRS = (1e-5, 3e-5, 1e-4)
EVENTFLOW_STATE_HISTORY_RECORD_ALL = "record_all_history"
EVENTFLOW_STATE_HISTORY_RECENT_WINDOW = "recent_window"
HUMAN_ACTIVITY_EVENTFLOW_WINDOWED_STATE_PROTOCOL = "recent_3000ms_window_start_reset_v1"
HUMAN_ACTIVITY_SLOW_REPLAY_OPTIONS = StudentSlowReplayOptions(
	bad_update_prefix="HumanActivity slow",
)
HUMAN_ACTIVITY_REFERENCE_TIME_MODE = "window_local_0_1"
HUMAN_ACTIVITY_APN_ADAPTER_PROTOCOL = "human_activity_apn_local_reference_time_v1"
HUMAN_ACTIVITY_GRAFITI_ADAPTER_PROTOCOL = "human_activity_grafiti_local_reference_time_query_valid_v1"
HUMAN_ACTIVITY_TPATCH_ADAPTER_PROTOCOL = "human_activity_tpatch_local_reference_time_physical_patch300_v1"
HUMAN_ACTIVITY_REFERENCE_SOURCE_METHODS = {"APN", "GraFITi", "tPatchGNN"}

CSV_FIELDNAMES = [
	"row_type",
	"method",
	"backbone",
	"seed",
	"offline_lr",
	"online_lr",
	"uncertainty_lr",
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
	"history_window_ms",
	"pred_window_ms",
	"anchor_stride_ms",
	"time_scale_ms",
	"label_delay_time",
	"prediction_anchor_count",
	"anchor_schedule_hash",
	"target_schedule_hash",
	"under_cali_update_protocol",
	"stream_clock_protocol",
	"query_protocol",
	"source_history_rule",
	"online_state_history_rule",
	"slow_bptt_span_physical",
	"slow_bptt_span_unit",
	"slow_burnin_events",
	"prediction_steps",
	"feedback_steps",
	"online_updates",
	"slow_updates",
	"state_rebuilds",
	"rebuild_seconds",
	"online_seconds",
	*PROFILE_FIELDS,
	"protocol",
	"data_protocol",
	"base_eventflow_protocol",
	"split_rule",
	"nominal_train_ratio",
	"nominal_val_ratio",
	"nominal_test_ratio",
	"actual_train_ratio",
	"actual_val_ratio",
	"actual_test_ratio",
	"num_train_records",
	"num_val_records",
	"num_test_records",
	"train_record_ids",
	"val_record_ids",
	"test_record_ids",
	"adapter_protocol",
	"normalization",
	"feature_names",
	"input_dim",
	"parameter_count",
	"trainable_parameter_count",
	"source_checkpoint",
	"uncertainty_checkpoint",
	"checkpoint_path",
	"uses_recent_window",
	"uses_all_history",
	"uses_target_mask_for_prediction",
	"model_hyperparams",
	"error_message",
]


def _json_dumps(value: object) -> str:
	return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _split_metadata(protocol: HumanActivityOnlineProtocol) -> Dict[str, object]:
	return {
		"split_rule": protocol.split_rule,
		"nominal_train_ratio": float(protocol.nominal_split_ratios["train"]),
		"nominal_val_ratio": float(protocol.nominal_split_ratios["val"]),
		"nominal_test_ratio": float(protocol.nominal_split_ratios["test"]),
		"actual_train_ratio": float(protocol.actual_split_ratios["train"]),
		"actual_val_ratio": float(protocol.actual_split_ratios["val"]),
		"actual_test_ratio": float(protocol.actual_split_ratios["test"]),
		"num_train_records": len(protocol.train_ids),
		"num_val_records": len(protocol.val_ids),
		"num_test_records": len(protocol.test_ids),
		"train_record_ids": _json_dumps(list(protocol.train_ids)),
		"val_record_ids": _json_dumps(list(protocol.val_ids)),
		"test_record_ids": _json_dumps(list(protocol.test_ids)),
	}


def _reference_source_method(method: str) -> str:
	return method.replace("UnderCali-", "")


def _reference_adapter_protocol(method: str) -> str:
	source_method = _reference_source_method(method)
	protocols = {
		"APN": HUMAN_ACTIVITY_APN_ADAPTER_PROTOCOL,
		"GraFITi": HUMAN_ACTIVITY_GRAFITI_ADAPTER_PROTOCOL,
		"tPatchGNN": HUMAN_ACTIVITY_TPATCH_ADAPTER_PROTOCOL,
	}
	return protocols.get(source_method, "")


def _result_adapter_protocol(method: str, backbone: str = "") -> str:
	reference_protocol = _reference_adapter_protocol(method or backbone)
	if method in UNDER_CALI_IRREGULAR_METHODS and reference_protocol:
		return f"under_cali_irregular_source_calibration_v1+{reference_protocol}"
	if reference_protocol:
		return reference_protocol
	if method in UNDER_CALI_IRREGULAR_METHODS:
		return "under_cali_irregular_source_calibration_v1"
	if backbone in IRREGULAR_METHODS:
		return "retained_events_padding_v1"
	return ""


def _reference_adapter_spec(
	protocol: HumanActivityOnlineProtocol,
	method: str,
) -> Optional[IrregularReferenceSpec]:
	source_method = _reference_source_method(method)
	if source_method not in HUMAN_ACTIVITY_REFERENCE_SOURCE_METHODS:
		return None
	return IrregularReferenceSpec(
		protocol_id=protocol.reference_time_protocol,
		reference_time_mode=HUMAN_ACTIVITY_REFERENCE_TIME_MODE,
		history_span=HUMAN_ACTIVITY_REFERENCE_HISTORY_MS,
		prediction_span=HUMAN_ACTIVITY_REFERENCE_PREDICTION_MS,
		tpatch_physical_patch_width=protocol.tpatch_patch_width_ms,
		tpatch_history_patch_count=protocol.tpatch_history_patch_count,
		tpatch_event_capacity=protocol.tpatch_event_capacity,
		use_query_schedule_mask=source_method == "GraFITi",
		reference_anchor_time_key="anchor_time_ms",
	)


def _reference_checkpoint_metadata(
	protocol: HumanActivityOnlineProtocol,
	method: Optional[str],
) -> Dict[str, object]:
	if method is None or _reference_adapter_spec(protocol, method) is None:
		return {}
	source_method = _reference_source_method(method)
	metadata: Dict[str, object] = {
		"reference_adapter_protocol": _reference_adapter_protocol(method),
		"reference_time_protocol": protocol.reference_time_protocol,
		"reference_time_mode": HUMAN_ACTIVITY_REFERENCE_TIME_MODE,
		"reference_history_span_ms": HUMAN_ACTIVITY_REFERENCE_HISTORY_MS,
		"reference_prediction_span_ms": HUMAN_ACTIVITY_REFERENCE_PREDICTION_MS,
		"normalization": "train_record_zscore",
	}
	if source_method == "GraFITi":
		metadata.update(
			{
				"grafiti_query_mask_protocol": protocol.grafiti_query_mask_protocol,
				"use_query_schedule_mask": True,
			}
		)
	if source_method == "tPatchGNN":
		metadata.update(
			{
				"tpatch_patch_protocol": protocol.tpatch_patch_protocol,
				"tpatch_physical_patch_width_ms": float(protocol.tpatch_patch_width_ms),
				"tpatch_history_patch_count": int(protocol.tpatch_history_patch_count),
				"tpatch_event_capacity": int(protocol.tpatch_event_capacity),
				"tpatch_packed_seq_len": int(protocol.tpatch_history_patch_count * protocol.tpatch_event_capacity),
				"tpatch_history_order_protocol": "physical_time_ascending_v1",
			}
		)
	return metadata


def _validate_reference_windows(methods: Sequence[str], history_window_ms: Optional[float], pred_window_ms: float) -> None:
	reference_methods = [
		method
		for method in methods
		if _reference_source_method(method) in HUMAN_ACTIVITY_REFERENCE_SOURCE_METHODS
	]
	if not reference_methods:
		return
	formal_history = history_window_ms is not None and math.isclose(
		float(history_window_ms), HUMAN_ACTIVITY_REFERENCE_HISTORY_MS, rel_tol=0.0, abs_tol=1e-8
	)
	formal_prediction = math.isclose(
		float(pred_window_ms), HUMAN_ACTIVITY_REFERENCE_PREDICTION_MS, rel_tol=0.0, abs_tol=1e-8
	)
	if not formal_history or not formal_prediction:
		raise ValueError(
			"HumanActivity APN/GraFITi/tPatchGNN reference adapters require "
			"--history-window-ms 3000 and --pred-window-ms 300; selected: "
			+ ",".join(reference_methods)
		)


def _checkpoint_protocol_metadata(
	protocol: HumanActivityOnlineProtocol,
	method: Optional[str] = None,
) -> Dict[str, object]:
	metadata = _split_metadata(protocol)
	metadata.update(
		{
			"protocol": PROTOCOL,
			"data_protocol": DATA_PROTOCOL,
			"train_record_ids": list(protocol.train_ids),
			"val_record_ids": list(protocol.val_ids),
			"test_record_ids": list(protocol.test_ids),
			"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
			"history_window_ms": None if protocol.history_window_ms is None else float(protocol.history_window_ms),
			"pred_window_ms": float(protocol.pred_window_ms),
			"anchor_stride_ms": float(protocol.anchor_stride_ms),
			"time_scale_ms": float(protocol.time_scale_ms),
			"input_dim": int(protocol.input_dim),
			"seq_len_max_irr": int(protocol.seq_len_max_irr),
			"pred_len_max_irr": int(protocol.pred_len_max_irr),
		}
	)
	metadata.update(_reference_checkpoint_metadata(protocol, method))
	return metadata


def _validate_checkpoint_protocol(
	payload: Dict[str, object],
	protocol: HumanActivityOnlineProtocol,
	path: Path,
	method: Optional[str] = None,
) -> None:
	expected = _checkpoint_protocol_metadata(protocol, method=method)
	if payload.get("protocol") == "human_activity_online_irregular_baselines_v2":
		if method is not None and _reference_source_method(method) in HUMAN_ACTIVITY_REFERENCE_SOURCE_METHODS:
			raise ValueError(
				f"legacy v2 checkpoint {path} is incompatible with the HumanActivity reference adapter for {method}"
			)
		legacy_expected = {
			"data_protocol": "human_activity_online_record_order_4_2_19_v2",
			"train_record_ids": list(protocol.train_ids),
			"val_record_ids": list(protocol.val_ids),
			"test_record_ids": list(protocol.test_ids),
		}
		for field, expected_value in legacy_expected.items():
			if payload.get(field) != expected_value:
				raise ValueError(
					f"legacy checkpoint protocol mismatch for {field} in {path}: "
					f"expected {expected_value!r}, found {payload.get(field)!r}"
				)
		if (
			protocol.history_window_ms != 3000.0
			or protocol.pred_window_ms != 300.0
			or protocol.anchor_stride_ms != 4000.0
			or protocol.time_scale_ms != 3000.0
			or "stride4000" not in str(path)
		):
			raise ValueError(
				f"legacy v2 checkpoint {path} is only compatible with the formal 3000/300/4000ms source protocol"
			)
		return
	for field, expected_value in expected.items():
		if payload.get(field) != expected_value:
			raise ValueError(
				f"checkpoint protocol mismatch for {field} in {path}: "
				f"expected {expected_value!r}, found {payload.get(field)!r}"
			)


def _validate_resume_rows(
	rows: Sequence[Dict[str, object]],
	protocol: HumanActivityOnlineProtocol,
	path: Path,
) -> None:
	expected = {
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"split_rule": protocol.split_rule,
		"train_record_ids": _json_dumps(list(protocol.train_ids)),
		"val_record_ids": _json_dumps(list(protocol.val_ids)),
		"test_record_ids": _json_dumps(list(protocol.test_ids)),
	}
	for row_index, row in enumerate(rows, start=2):
		for field, expected_value in expected.items():
			if str(row.get(field, "")) != str(expected_value):
				raise ValueError(
					f"result CSV protocol mismatch for {field} at {path}:{row_index}: "
					f"expected {expected_value!r}, found {row.get(field, '')!r}"
				)
		method = str(row.get("method", ""))
		if row.get("error_message") or str(row.get("row_type", "")) == "error":
			continue
		if _reference_source_method(method) in HUMAN_ACTIVITY_REFERENCE_SOURCE_METHODS:
			expected_adapter = _result_adapter_protocol(method, str(row.get("backbone", "")))
			if str(row.get("adapter_protocol", "")) != expected_adapter:
				raise ValueError(
					f"result CSV reference adapter mismatch at {path}:{row_index}: "
					f"expected {expected_adapter!r}, found {row.get('adapter_protocol', '')!r}"
				)


def _validate_eventflow_online_state_history_args(args: argparse.Namespace) -> None:
	rule = getattr(
		args,
		"eventflow_online_state_history_rule",
		EVENTFLOW_STATE_HISTORY_RECORD_ALL,
	)
	if rule == EVENTFLOW_STATE_HISTORY_RECORD_ALL:
		return
	if args.skip_eventflow:
		raise ValueError("recent_window cannot be used with --skip-eventflow")
	if args.model_name.strip() != "EventFlow":
		raise ValueError("recent_window requires --model-name EventFlow")
	if args.eventflow_fast_lr_search_only:
		raise ValueError(
			"recent_window cannot be combined with --eventflow-fast-lr-search-only"
		)
	if args.history_window_ms is None or not math.isclose(
		float(args.history_window_ms), 3000.0, rel_tol=0.0, abs_tol=1e-8
	):
		raise ValueError("recent_window requires --history-window-ms 3000")
	if not math.isclose(float(args.pred_window_ms), 300.0, rel_tol=0.0, abs_tol=1e-8):
		raise ValueError("recent_window requires --pred-window-ms 300")
	if not math.isclose(float(args.anchor_stride_ms), 4000.0, rel_tol=0.0, abs_tol=1e-8):
		raise ValueError("recent_window requires --anchor-stride-ms 4000")
	if not math.isclose(float(args.time_scale_ms), 3000.0, rel_tol=0.0, abs_tol=1e-8):
		raise ValueError("recent_window requires --time-scale-ms 3000")


def _require_windowed_eventflow_source_checkpoints(args: argparse.Namespace) -> None:
	missing = [
		_checkpoint_path(args, "EventFlow", args.seed_start + seed_offset)
		for seed_offset in range(args.num_seeds)
		if not _checkpoint_path(args, "EventFlow", args.seed_start + seed_offset).is_file()
	]
	if missing:
		raise FileNotFoundError(
			"recent_window requires every pre-existing EventFlow Source checkpoint; missing: "
			+ ", ".join(str(path) for path in missing)
		)


def _validate_eventflow_windowed_resume_rows(
	rows: Sequence[Dict[str, object]],
	path: Path,
) -> None:
	for row_index, row in enumerate(rows, start=2):
		method = str(row.get("method", ""))
		backbone = str(row.get("backbone", ""))
		if method != "EventFlow" and backbone != "EventFlow":
			continue
		actual = str(row.get("online_state_history_rule", ""))
		if actual != HUMAN_ACTIVITY_EVENTFLOW_WINDOWED_STATE_PROTOCOL:
			raise ValueError(
				"recent_window result mismatch for online_state_history_rule "
				f"at {path}:{row_index}: expected "
				f"{HUMAN_ACTIVITY_EVENTFLOW_WINDOWED_STATE_PROTOCOL!r}, found {actual!r}"
			)


def _parse_float_list(text: str) -> List[float]:
	values: List[float] = []
	for part in text.split(","):
		part = part.strip()
		if not part:
			continue
		value = float(part)
		if value <= 0.0:
			raise ValueError("learning rates must be positive")
		values.append(value)
	if not values:
		raise ValueError("at least one value is required")
	return values


def _parse_history_window(value: str | None) -> Optional[float]:
	if value is None:
		return 3000.0
	if str(value).strip().lower() in {"none", "all", "all-history", "all_history"}:
		return None
	parsed = float(value)
	if parsed <= 0.0:
		raise ValueError("history-window-ms must be positive or none")
	return parsed


def _copy_args_with_fast_lr(args: argparse.Namespace, fast_lr: float) -> argparse.Namespace:
	copied = copy.copy(args)
	copied.fast_lr = float(fast_lr)
	return copied


def _resolve_methods(model_name: str, skip_eventflow: bool = False) -> List[str]:
	return _resolve_irregular_methods(model_name, skip_eventflow=skip_eventflow)


def _make_loader(
	dataset,
	batch_size: int,
	shuffle: bool,
	seed: int,
	num_workers: int,
	collate_fn,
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
		collate_fn=collate_fn,
		pin_memory=torch.cuda.is_available(),
	)


def _checkpoint_dir(args: argparse.Namespace) -> Path:
	return Path(args.checkpoint_dir)


def _checkpoint_path(args: argparse.Namespace, method: str, seed: int, suffix: str = "best") -> Path:
	return _checkpoint_dir(args) / f"{method}_seed{seed}_{suffix}.pt"


def _save_checkpoint(path: Path, payload: Dict[str, object]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(payload, path)


def _load_checkpoint(
	path: Path,
	device: torch.device,
	protocol: HumanActivityOnlineProtocol,
	method: Optional[str] = None,
) -> Dict[str, object]:
	if not path.exists():
		raise FileNotFoundError(f"checkpoint not found: {path}")
	try:
		payload = torch.load(path, map_location=device, weights_only=True)
	except TypeError:
		payload = torch.load(path, map_location=device)
	if not isinstance(payload, dict):
		raise TypeError(f"checkpoint must contain a dict: {path}")
	_validate_checkpoint_protocol(payload, protocol, path, method=method)
	return payload


def _under_cali_ue_state_compatible(
	state_dict: Dict[str, torch.Tensor],
	seq_len: int,
	pred_len: int,
	input_dim: int,
) -> bool:
	x_weight = state_dict.get("mlp_x.0.weight")
	y_weight = state_dict.get("mlp_y.0.weight")
	if x_weight is None or y_weight is None:
		return False
	return (
		tuple(x_weight.shape)[1] == int(seq_len) * int(input_dim)
		and tuple(y_weight.shape)[1] == int(pred_len) * int(input_dim)
	)


def _read_rows(path: Path) -> List[Dict[str, str]]:
	if not path.exists():
		return []
	with path.open("r", newline="", encoding="utf-8") as handle:
		return list(csv.DictReader(handle))


def _append_row(path: Path, row: Dict[str, object]) -> None:
	append_csv_row(path, row, CSV_FIELDNAMES)


def _metadata_row(
	protocol: HumanActivityOnlineProtocol,
	method: str,
	backbone: str,
	seed: int,
	args: argparse.Namespace,
	hyperparams: Dict[str, object],
	parameter_count: int | str = "",
	trainable_parameter_count: int | str = "",
	source_checkpoint: str = "",
	uncertainty_checkpoint: str = "",
	checkpoint_path: str = "",
) -> Dict[str, object]:
	adapter_protocol = _result_adapter_protocol(method, backbone)
	manifest = protocol.evaluation_manifest("test")
	anchor_schedule_hash, target_schedule_hash = evaluation_manifest_hashes(manifest)
	return {
		"method": method,
		"backbone": backbone,
		"seed": int(seed),
		"batch_size": int(args.batch_size),
		"history_window_ms": "none" if protocol.history_window_ms is None else float(protocol.history_window_ms),
		"pred_window_ms": float(protocol.pred_window_ms),
		"anchor_stride_ms": float(protocol.anchor_stride_ms),
		"time_scale_ms": float(protocol.time_scale_ms),
		"label_delay_time": float(args.label_delay_time),
		"prediction_anchor_count": len(manifest),
		"anchor_schedule_hash": anchor_schedule_hash,
		"target_schedule_hash": target_schedule_hash,
		"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
		"stream_clock_protocol": HUMAN_ACTIVITY_STREAM_CLOCK_PROTOCOL,
		"query_protocol": HUMAN_ACTIVITY_QUERY_PROTOCOL,
		"source_history_rule": (
			"all_history" if protocol.history_window_ms is None else f"recent_{float(protocol.history_window_ms):.12g}ms"
		),
		"online_state_history_rule": (
			HUMAN_ACTIVITY_EVENTFLOW_WINDOWED_STATE_PROTOCOL
			if backbone == "EventFlow"
			and getattr(
				args,
				"eventflow_online_state_history_rule",
				EVENTFLOW_STATE_HISTORY_RECORD_ALL,
			)
			== EVENTFLOW_STATE_HISTORY_RECENT_WINDOW
			else EVENTFLOW_STATE_HISTORY_RECORD_ALL
			if backbone == "EventFlow"
			else "all_history"
			if protocol.history_window_ms is None
			else f"recent_{float(protocol.history_window_ms):.12g}ms"
		),
		"slow_bptt_span_physical": (
			"" if protocol.history_window_ms is None else float(protocol.history_window_ms)
		),
		"slow_bptt_span_unit": "milliseconds",
		"slow_burnin_events": int(getattr(args, "slow_burnin_events", 96)),
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"base_eventflow_protocol": BASE_EVENTFLOW_PROTOCOL,
		**_split_metadata(protocol),
		"adapter_protocol": adapter_protocol,
		"normalization": "train_record_zscore",
		"feature_names": json.dumps(list(protocol.feature_names)),
		"input_dim": int(protocol.input_dim),
		"parameter_count": parameter_count,
		"trainable_parameter_count": trainable_parameter_count,
		"source_checkpoint": source_checkpoint,
		"uncertainty_checkpoint": uncertainty_checkpoint,
		"checkpoint_path": checkpoint_path,
		"uses_recent_window": 1 if protocol.history_window_ms is not None else 0,
		"uses_all_history": 1 if protocol.history_window_ms is None else 0,
		"uses_target_mask_for_prediction": 0,
		"model_hyperparams": _json_dumps(hyperparams),
		"error_message": "",
	}


def _error_row(
	protocol: Optional[HumanActivityOnlineProtocol],
	method: str,
	seed: int,
	args: argparse.Namespace,
	error: Exception,
	offline_lr: float | str = "",
	online_lr: float | str = "",
	row_type: str = "error",
) -> Dict[str, object]:
	return {
		"row_type": row_type,
		"method": method,
		"backbone": method.replace("UnderCali-", ""),
		"seed": int(seed),
		"offline_lr": _lr_key(offline_lr),
		"online_lr": _lr_key(online_lr),
		"uncertainty_lr": "",
		"online_mode": "",
		"is_best": 0,
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"base_eventflow_protocol": BASE_EVENTFLOW_PROTOCOL,
		**(_split_metadata(protocol) if protocol is not None else {}),
		"normalization": "train_record_zscore",
		"feature_names": json.dumps(list(protocol.feature_names)) if protocol is not None else "",
		"input_dim": int(protocol.input_dim) if protocol is not None else "",
		"error_message": f"{type(error).__name__}: {error}",
	}


def _offline_candidate_row(
	protocol: HumanActivityOnlineProtocol,
	method: str,
	seed: int,
	offline_lr: float,
	args: argparse.Namespace,
	train_info: Dict[str, float | int],
	val_metrics: Dict[str, float | int],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
) -> Dict[str, object]:
	row = _metadata_row(
		protocol,
		method=method,
		backbone=method,
		seed=seed,
		args=args,
		hyperparams=hyperparams,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
	)
	row.update(
		{
			"row_type": "offline_lr_candidate",
			"offline_lr": _lr_key(offline_lr),
			"online_lr": "",
			"uncertainty_lr": "",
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


def _best_row_from_candidate(candidate: Dict[str, object], row_type: str) -> Dict[str, object]:
	row = dict(candidate)
	row["row_type"] = row_type
	row["is_best"] = 1
	row["error_message"] = ""
	return row


def _test_result_row(
	protocol: HumanActivityOnlineProtocol,
	method: str,
	backbone: str,
	seed: int,
	offline_lr: float | str,
	online_lr: float | str,
	online_mode: str,
	args: argparse.Namespace,
	metrics: Dict[str, float | int],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
	source_checkpoint: str = "",
	uncertainty_checkpoint: str = "",
	checkpoint_path: str = "",
) -> Dict[str, object]:
	row = _metadata_row(
		protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		args=args,
		hyperparams=hyperparams,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=source_checkpoint,
		uncertainty_checkpoint=uncertainty_checkpoint,
		checkpoint_path=checkpoint_path,
	)
	row.update(
		{
			"row_type": "test_result",
			"offline_lr": _lr_key(offline_lr),
			"online_lr": _lr_key(online_lr),
			"uncertainty_lr": "",
			"online_mode": online_mode,
			"is_best": 1,
			"val_mse": "",
			"val_mae": "",
			"test_mse": float(metrics["mse"]),
			"test_mae": float(metrics["mae"]),
			"num_eval": int(metrics["num_eval"]),
			"epochs_trained": "",
			"best_val_mse": "",
			"prediction_steps": metrics.get("prediction_steps", ""),
			"feedback_steps": metrics.get("feedback_steps", ""),
			"online_updates": metrics.get("online_updates", ""),
			"slow_updates": metrics.get("slow_updates", ""),
			"state_rebuilds": metrics.get("state_rebuilds", ""),
			"rebuild_seconds": metrics.get("rebuild_seconds", ""),
			"online_seconds": metrics.get("online_seconds", ""),
			"prediction_anchor_count": metrics.get("prediction_anchor_count", row["prediction_anchor_count"]),
			"anchor_schedule_hash": metrics.get("anchor_schedule_hash", row["anchor_schedule_hash"]),
			"target_schedule_hash": metrics.get("target_schedule_hash", row["target_schedule_hash"]),
		}
	)
	copy_profile_fields(row, metrics)
	return row


@dataclass(frozen=True)
class HumanActivityStreamTick:
	record_id: str
	local_time_ms: float
	stream_time: float
	observation_indices: tuple[int, ...]
	query_sample_indices: tuple[int, ...]
	is_record_end: bool


def _iter_human_activity_stream_ticks(
	protocol: HumanActivityOnlineProtocol,
	split: str,
) -> Iterable[HumanActivityStreamTick]:
	samples = protocol.samples[split]
	query_indices_by_record: Dict[str, Dict[float, List[int]]] = {}
	for sample_index, sample in enumerate(samples):
		record_queries = query_indices_by_record.setdefault(str(sample["record_id"]), {})
		record_queries.setdefault(float(sample["anchor_time_ms"]), []).append(sample_index)
	for record_id in protocol.split_ids(split):
		record = protocol.records[record_id]
		offset = float(protocol.stream_offsets[split][record_id])
		observations_by_time: Dict[float, List[int]] = {}
		for event_index, event_time in enumerate(record.times.tolist()):
			observations_by_time.setdefault(float(event_time), []).append(event_index)
		queries_by_time = query_indices_by_record.get(record_id, {})
		tick_times = sorted(set(observations_by_time) | set(queries_by_time))
		for tick_index, local_time in enumerate(tick_times):
			yield HumanActivityStreamTick(
				record_id=record_id,
				local_time_ms=float(local_time),
				stream_time=offset + float(local_time),
				observation_indices=tuple(observations_by_time.get(local_time, ())),
				query_sample_indices=tuple(queries_by_time.get(local_time, ())),
				is_record_end=tick_index == len(tick_times) - 1,
			)


def _assert_evaluation_manifest(
	protocol: HumanActivityOnlineProtocol,
	split: str,
	actual_anchor_ids: Sequence[str],
	truncated: bool,
) -> tuple[str, str]:
	expected = protocol.evaluation_manifest(split)
	if truncated:
		expected = expected[: len(actual_anchor_ids)]
	expected_anchor_ids = [str(entry["anchor_id"]) for entry in expected]
	if list(actual_anchor_ids) != expected_anchor_ids:
		raise RuntimeError(
			f"HumanActivity evaluation manifest mismatch for {split}: "
			f"expected {len(expected_anchor_ids)} anchors, observed {len(actual_anchor_ids)}"
		)
	return evaluation_manifest_hashes(expected)


def _run_irregular_stream(
	adapter: nn.Module,
	protocol: HumanActivityOnlineProtocol,
	split: str,
	args: argparse.Namespace,
	device: torch.device,
	online_lr: Optional[float] = None,
) -> Dict[str, float | int]:
	evaluator = RegularStreamingEvaluator(adapter=adapter, device=device, online_lr=online_lr)
	max_predictions = args.max_val_timepoints if split == "val" else args.max_test_timepoints
	actual_anchor_ids: List[str] = []
	truncated = False
	for tick in tqdm(_iter_human_activity_stream_ticks(protocol, split), desc=f"{split} stream {adapter.method}", unit="tick", leave=False, disable=args.no_progress):
		for sample_index in tick.query_sample_indices:
			if max_predictions is not None and len(actual_anchor_ids) >= max_predictions:
				truncated = True
				break
			sample = protocol.samples[split][sample_index]
			batch = protocol.make_collate_fn()([sample])
			prediction_id = str(sample["anchor_id"])
			evaluator.process_batch(
				batch,
				prediction_id=prediction_id,
				label_delay_time=0.0,
				reveal_feedback=False,
			)
			actual_anchor_ids.append(prediction_id)
		if truncated:
			break
		evaluator.advance_time(tick.stream_time)
		if tick.is_record_end:
			evaluator.end_stream(require_pending_empty=True)
	if truncated:
		evaluator.flush()
	anchor_hash, target_hash = _assert_evaluation_manifest(protocol, split, actual_anchor_ids, truncated)
	result = evaluator.result()
	result.update(
		{
			"prediction_anchor_count": len(actual_anchor_ids),
			"anchor_schedule_hash": anchor_hash,
			"target_schedule_hash": target_hash,
		}
	)
	return result


def _run_under_cali_stream(
	adapter,
	protocol: HumanActivityOnlineProtocol,
	split: str,
	args: argparse.Namespace,
	device: torch.device,
) -> Dict[str, float | int]:
	evaluator = UnderCaliStreamingEvaluator(
		adapter=adapter,
		device=device,
		update_protocol=UNDER_CALI_UPDATE_PROTOCOL,
	)
	max_predictions = args.max_val_timepoints if split == "val" else args.max_test_timepoints
	actual_anchor_ids: List[str] = []
	truncated = False
	for tick in tqdm(_iter_human_activity_stream_ticks(protocol, split), desc=f"{split} stream {adapter.method}", unit="tick", leave=False, disable=args.no_progress):
		for sample_index in tick.query_sample_indices:
			if max_predictions is not None and len(actual_anchor_ids) >= max_predictions:
				truncated = True
				break
			sample = protocol.samples[split][sample_index]
			batch = protocol.make_collate_fn()([sample])
			prediction_id = str(sample["anchor_id"])
			evaluator.process_batch(
				batch,
				prediction_id=prediction_id,
				label_delay_time=0.0,
				reveal_feedback=False,
			)
			actual_anchor_ids.append(prediction_id)
		if truncated:
			break
		evaluator.advance_time(tick.stream_time)
		if tick.is_record_end:
			evaluator.end_stream(require_pending_empty=True)
	if truncated:
		evaluator.flush()
	anchor_hash, target_hash = _assert_evaluation_manifest(protocol, split, actual_anchor_ids, truncated)
	result = evaluator.result()
	result.update(
		{
			"prediction_anchor_count": len(actual_anchor_ids),
			"anchor_schedule_hash": anchor_hash,
			"target_schedule_hash": target_hash,
		}
	)
	return result


def _run_irregular_offline_search(
	method: str,
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[float, Dict[str, torch.Tensor], Dict[str, object], int, int]:
	checkpoint_path = _checkpoint_path(args, method, seed)
	best_lr = select_best_lr(rows, "offline_lr_candidate", method, seed, "offline_lr")
	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, torch.device("cpu"), protocol, method=method)
		if payload.get("method") != method or int(payload.get("seed", -1)) != int(seed):
			raise ValueError(
				f"source checkpoint identity mismatch in {checkpoint_path}: "
				f"expected method={method!r}, seed={int(seed)}"
			)
		state_dict = payload.get("state_dict")
		if not isinstance(state_dict, dict):
			raise TypeError(f"{checkpoint_path} missing state_dict")
		payload_lr = payload.get("offline_lr", best_lr)
		if payload_lr in {"", None}:
			raise ValueError(f"{checkpoint_path} is missing offline_lr")
		loaded_lr = float(payload_lr)
		validation_adapter, validation_hyperparams = build_irregular_adapter(
			method=method,
			input_dim=protocol.input_dim,
			seq_len_max_irr=protocol.seq_len_max_irr,
			pred_len=protocol.pred_len_max_irr,
			batch_size=args.batch_size,
			learning_rate=loaded_lr,
			device=torch.device("cpu"),
			time_mark_scale=protocol.time_scale_ms,
			reference_spec=_reference_adapter_spec(protocol, method),
		)
		validation_adapter.load_state_dict(state_dict, strict=True)
		parameter_count = int(payload.get("parameter_count", _count_parameters(validation_adapter)[0]))
		trainable_parameter_count = int(payload.get("trainable_parameter_count", _count_parameters(validation_adapter)[1]))
		hyperparams = dict(payload.get("hyperparams", validation_hyperparams))
		if not success_row_exists(rows, "offline_best", method, seed, offline_lr=loaded_lr):
			row = _metadata_row(
				protocol,
				method=method,
				backbone=method,
				seed=seed,
				args=args,
				hyperparams={**hyperparams, "reused_source_checkpoint": True},
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				checkpoint_path=str(checkpoint_path),
			)
			row.update(
				{
					"row_type": "offline_best",
					"offline_lr": _lr_key(loaded_lr),
					"online_mode": "offline_source",
					"is_best": 1,
				}
			)
			_append_row(path, row)
			rows.append(row)
		return (
			loaded_lr,
			{key: value.detach().cpu().clone() for key, value in state_dict.items()},
			hyperparams,
			parameter_count,
			trainable_parameter_count,
		)
	train_loader = _make_loader(protocol.make_dataset("train"), args.batch_size, True, seed + 401, args.num_workers, protocol.make_collate_fn())
	val_loader = _make_loader(protocol.make_dataset("val"), args.batch_size, False, seed + 503, args.num_workers, protocol.make_collate_fn())
	for learning_rate in args.offline_learning_rates:
		if success_row_exists(rows, "offline_lr_candidate", method, seed, offline_lr=learning_rate):
			continue
		try:
			_set_seed(seed)
			adapter, hyperparams = build_irregular_adapter(
				method=method,
				input_dim=protocol.input_dim,
				seq_len_max_irr=protocol.seq_len_max_irr,
				pred_len=protocol.pred_len_max_irr,
				batch_size=args.batch_size,
				learning_rate=learning_rate,
				device=device,
				time_mark_scale=protocol.time_scale_ms,
				reference_spec=_reference_adapter_spec(protocol, method),
			)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			train_info = train_regular(adapter, train_loader, val_loader, device, args.epochs, args.patience, learning_rate, args.train_steps, not args.no_progress)
			val_metrics = evaluate_regular(adapter, val_loader, device, description=f"val {method}", show_progress=not args.no_progress)
			row = _offline_candidate_row(protocol, method, seed, learning_rate, args, train_info, val_metrics, hyperparams, parameter_count, trainable_parameter_count)
			_append_row(path, row)
			rows.append(row)
		except (FloatingPointError, RuntimeError, ValueError) as error:
			row = _error_row(protocol, method, seed, args, error, offline_lr=learning_rate, row_type="error")
			_append_row(path, row)
			rows.append(row)
			continue
		best_lr = select_best_lr(rows, "offline_lr_candidate", method, seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError(f"no successful offline candidates for {method}")
	if not success_row_exists(rows, "offline_best", method, seed, offline_lr=best_lr):
		candidate = select_best_candidate(rows, "offline_lr_candidate", method, seed, "offline_lr")
		if candidate is None:
			raise RuntimeError(f"no candidate row available for {method}")
		best_row = _best_row_from_candidate(candidate, "offline_best")
		_append_row(path, best_row)
		rows.append(best_row)
	_set_seed(seed)
	adapter, hyperparams = build_irregular_adapter(
		method=method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=protocol.seq_len_max_irr,
		pred_len=protocol.pred_len_max_irr,
		batch_size=args.batch_size,
		learning_rate=best_lr,
		device=device,
		time_mark_scale=protocol.time_scale_ms,
		reference_spec=_reference_adapter_spec(protocol, method),
	)
	parameter_count, trainable_parameter_count = _count_parameters(adapter)
	train_regular(adapter, train_loader, val_loader, device, args.epochs, args.patience, best_lr, args.train_steps, not args.no_progress)
	best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
	_save_checkpoint(
		checkpoint_path,
		{
			"method": method,
			"seed": int(seed),
			"offline_lr": float(best_lr),
			"state_dict": best_state,
			"hyperparams": hyperparams,
			"parameter_count": int(parameter_count),
			"trainable_parameter_count": int(trainable_parameter_count),
			**_checkpoint_protocol_metadata(protocol, method=method),
		},
	)
	return best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count


def _run_static_test(
	method: str,
	protocol: HumanActivityOnlineProtocol,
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
) -> None:
	if success_row_exists(rows, "test_result", method, seed, offline_lr=best_lr, online_mode="static"):
		return
	adapter, _ = build_irregular_adapter(
		method=method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=protocol.seq_len_max_irr,
		pred_len=protocol.pred_len_max_irr,
		batch_size=args.batch_size,
		learning_rate=best_lr,
		device=device,
		time_mark_scale=protocol.time_scale_ms,
		reference_spec=_reference_adapter_spec(protocol, method),
	)
	adapter.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
	metrics = _run_irregular_stream(adapter, protocol, "test", args, device, online_lr=None)
	row = _test_result_row(
		protocol,
		method=method,
		backbone=method,
		seed=seed,
		offline_lr=best_lr,
		online_lr="",
		online_mode="static",
		args=args,
		metrics=metrics,
		hyperparams=hyperparams,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		checkpoint_path=str(_checkpoint_path(args, method, seed)),
	)
	_append_row(path, row)
	rows.append(row)


def _train_under_cali_ue(
	method: str,
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	source_state: Dict[str, torch.Tensor],
	source_lr: float,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object]]:
	checkpoint_path = _checkpoint_path(args, method, seed, suffix="ue_best")
	force_write_uncertainty_rows = False
	source_method = method.replace("UnderCali-", "")
	source, _ = build_irregular_adapter(
		method=source_method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=protocol.seq_len_max_irr,
		pred_len=protocol.pred_len_max_irr,
		batch_size=args.batch_size,
		learning_rate=source_lr,
		device=device,
		time_mark_scale=protocol.time_scale_ms,
		reference_spec=_reference_adapter_spec(protocol, source_method),
	)
	source.load_state_dict({key: value.to(device=device) for key, value in source_state.items()})
	ue_seq_len = int(source.config.seq_len_max_irr)
	ue_pred_len = int(source.config.pred_len_max_irr)
	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, torch.device("cpu"), protocol, method=method)
		if payload.get("method") != method or int(payload.get("seed", -1)) != int(seed):
			raise ValueError(
				f"Under-Cali UE checkpoint identity mismatch in {checkpoint_path}: "
				f"expected method={method!r}, seed={int(seed)}"
			)
		state_dict = payload.get("state_dict")
		if not isinstance(state_dict, dict):
			raise TypeError(f"{checkpoint_path} missing state_dict")
		if _under_cali_ue_state_compatible(state_dict, ue_seq_len, ue_pred_len, protocol.input_dim):
			ue_hyperparams = dict(payload.get("hyperparams", {}))
			checkpoint_hidden_dim = int(
				ue_hyperparams.get("uncertainty_hidden_dim", args.uncertainty_hidden_dim)
			)
			if checkpoint_hidden_dim != int(args.uncertainty_hidden_dim):
				raise ValueError(
					f"Under-Cali UE checkpoint hidden-dimension mismatch in {checkpoint_path}: "
					f"expected {int(args.uncertainty_hidden_dim)}, found {checkpoint_hidden_dim}"
				)
			validation_ue = import_under_cali_classes()["OfflineUncertaintyEstimator"](
				seq_len=ue_seq_len,
				pred_len=ue_pred_len,
				enc_in=protocol.input_dim,
				hidden_dim=checkpoint_hidden_dim,
			)
			validation_ue.load_state_dict(state_dict, strict=True)
			best_val_loss = float(payload.get("best_val_mse", "nan"))
			if not math.isfinite(best_val_loss):
				raise ValueError(f"{checkpoint_path} is missing a finite best_val_mse")
			epochs_trained = int(payload.get("epochs_trained", 0))
			validated_parameter_count, validated_trainable_count = _count_parameters(validation_ue)
			parameter_count = int(payload.get("parameter_count", validated_parameter_count))
			trainable_parameter_count = int(payload.get("trainable_parameter_count", validated_trainable_count))
			for row_type in ("uncertainty_candidate", "uncertainty_best"):
				if success_row_exists(rows, row_type, method, seed, offline_lr=source_lr, online_mode="uncertainty_estimator"):
					continue
				row = _metadata_row(
					protocol,
					method=method,
					backbone=source_method,
					seed=seed,
					args=args,
					hyperparams={**ue_hyperparams, "reused_uncertainty_checkpoint": True},
					parameter_count=parameter_count,
					trainable_parameter_count=trainable_parameter_count,
					source_checkpoint=str(_checkpoint_path(args, source_method, seed)),
					uncertainty_checkpoint=str(checkpoint_path),
					checkpoint_path=str(checkpoint_path),
				)
				row.update(
					{
						"row_type": row_type,
						"offline_lr": _lr_key(source_lr),
						"online_lr": "",
						"uncertainty_lr": _lr_key(args.uncertainty_lr),
						"online_mode": "uncertainty_estimator",
						"is_best": 1 if row_type == "uncertainty_best" else 0,
						"val_mse": best_val_loss,
						"val_mae": "",
						"num_eval": "",
						"epochs_trained": epochs_trained,
						"best_val_mse": best_val_loss,
					}
				)
				_append_row(path, row)
				rows.append(row)
			return {key: value.detach().cpu().clone() for key, value in state_dict.items()}, ue_hyperparams
		force_write_uncertainty_rows = True
	train_loader = _make_loader(protocol.make_dataset("train"), args.batch_size, True, seed + 607, args.num_workers, protocol.make_collate_fn())
	val_loader = _make_loader(protocol.make_dataset("val"), args.batch_size, False, seed + 709, args.num_workers, protocol.make_collate_fn())
	ue_state, ue_hyperparams, parameter_count, trainable_parameter_count, best_val_loss, epochs_trained = train_under_cali_uncertainty_estimator_from_loaders(
		source=source,
		train_loader=train_loader,
		val_loader=val_loader,
		device=device,
		seq_len=ue_seq_len,
		pred_len=ue_pred_len,
		input_dim=int(protocol.input_dim),
		batch_size=int(args.batch_size),
		uncertainty_lr=float(args.uncertainty_lr),
		uncertainty_hidden_dim=int(args.uncertainty_hidden_dim),
		epochs=int(args.uncertainty_epochs or args.epochs),
		patience=args.uncertainty_patience if args.uncertainty_patience is not None else args.patience,
		train_steps=args.train_steps,
		show_progress=not args.no_progress,
	)
	ue_hyperparams = {**ue_hyperparams, "source_backbone": source_method}
	_save_checkpoint(
		checkpoint_path,
		{
			"method": method,
			"seed": int(seed),
			"state_dict": ue_state,
			"hyperparams": ue_hyperparams,
			"parameter_count": int(parameter_count),
			"trainable_parameter_count": int(trainable_parameter_count),
			"best_val_mse": float(best_val_loss),
			"epochs_trained": int(epochs_trained),
			**_checkpoint_protocol_metadata(protocol, method=method),
		},
	)
	for row_type in ("uncertainty_candidate", "uncertainty_best"):
		if not force_write_uncertainty_rows and success_row_exists(rows, row_type, method, seed, offline_lr=source_lr, online_mode="uncertainty_estimator"):
			continue
		row = _metadata_row(
			protocol,
			method=method,
			backbone=source_method,
			seed=seed,
			args=args,
			hyperparams=ue_hyperparams,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=str(_checkpoint_path(args, source_method, seed)),
			uncertainty_checkpoint=str(checkpoint_path),
			checkpoint_path=str(checkpoint_path),
		)
		row.update(
			{
				"row_type": row_type,
				"offline_lr": _lr_key(source_lr),
				"online_lr": "",
				"uncertainty_lr": _lr_key(args.uncertainty_lr),
				"online_mode": "uncertainty_estimator",
				"is_best": 1 if row_type.endswith("best") else 0,
				"val_mse": float(best_val_loss),
				"val_mae": "",
				"num_eval": "",
				"epochs_trained": int(epochs_trained),
				"best_val_mse": float(best_val_loss),
			}
		)
		_append_row(path, row)
		rows.append(row)
	return ue_state, ue_hyperparams


def _run_under_cali(
	method: str,
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
	source_lr: float,
	source_state: Dict[str, torch.Tensor],
	source_hyperparams: Dict[str, object],
) -> None:
	source_method = method.replace("UnderCali-", "")
	source_checkpoint = str(_checkpoint_path(args, source_method, seed))
	ue_state, ue_hyperparams = _train_under_cali_ue(method, protocol, seed, args, device, source_state, source_lr, rows, path)
	best_online_lr = select_best_lr(rows, "online_lr_candidate", method, seed, "online_lr")
	for adapt_lr in args.online_learning_rates:
		if success_row_exists(rows, "online_lr_candidate", method, seed, offline_lr=source_lr, online_lr=adapt_lr):
			continue
		adapter, hyperparams = build_under_cali_irregular_adapter(
			method=method,
			source_state=source_state,
			ue_state=ue_state,
			device=device,
			adapt_lr=adapt_lr,
			input_dim=protocol.input_dim,
			seq_len_max_irr=protocol.seq_len_max_irr,
			pred_len=protocol.pred_len_max_irr,
			time_mark_scale=protocol.time_scale_ms,
			reference_spec=_reference_adapter_spec(protocol, method),
		)
		parameter_count, trainable_parameter_count = _count_parameters(adapter)
		val_metrics = _run_under_cali_stream(adapter, protocol, "val", args, device)
		row = _metadata_row(
			protocol,
			method=method,
			backbone=source_method,
			seed=seed,
			args=args,
			hyperparams={
				**source_hyperparams,
				"under_cali": {
					**hyperparams,
					"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
				},
				"offline_ue": ue_hyperparams,
			},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=source_checkpoint,
			uncertainty_checkpoint=str(_checkpoint_path(args, method, seed, suffix="ue_best")),
		)
		row.update(
			{
				"row_type": "online_lr_candidate",
				"offline_lr": _lr_key(source_lr),
				"online_lr": _lr_key(adapt_lr),
				"uncertainty_lr": _lr_key(args.uncertainty_lr),
				"online_mode": "under_cali",
				"is_best": 0,
				"val_mse": float(val_metrics["mse"]),
				"val_mae": float(val_metrics["mae"]),
				"num_eval": int(val_metrics["num_eval"]),
			}
		)
		_append_row(path, row)
		rows.append(row)
		best_online_lr = select_best_lr(rows, "online_lr_candidate", method, seed, "online_lr")
	if best_online_lr is None:
		raise RuntimeError(f"no successful online LR candidate for {method}")
	if not success_row_exists(rows, "online_best", method, seed, offline_lr=source_lr, online_lr=best_online_lr):
		candidate = select_best_candidate(rows, "online_lr_candidate", method, seed, "online_lr")
		if candidate is None:
			raise RuntimeError(f"no online candidate row available for {method}")
		best_row = _best_row_from_candidate(candidate, "online_best")
		_append_row(path, best_row)
		rows.append(best_row)
	if success_row_exists(rows, "test_result", method, seed, offline_lr=source_lr, online_lr=best_online_lr, online_mode="under_cali"):
		return
	adapter, hyperparams = build_under_cali_irregular_adapter(
		method=method,
		source_state=source_state,
		ue_state=ue_state,
		device=device,
		adapt_lr=best_online_lr,
		input_dim=protocol.input_dim,
		seq_len_max_irr=protocol.seq_len_max_irr,
		pred_len=protocol.pred_len_max_irr,
		time_mark_scale=protocol.time_scale_ms,
		reference_spec=_reference_adapter_spec(protocol, method),
	)
	parameter_count, trainable_parameter_count = _count_parameters(adapter)
	metrics = _run_under_cali_stream(adapter, protocol, "test", args, device)
	row = _test_result_row(
		protocol,
		method=method,
		backbone=source_method,
		seed=seed,
		offline_lr=source_lr,
		online_lr=best_online_lr,
		online_mode="under_cali",
		args=args,
		metrics=metrics,
		hyperparams={
			**source_hyperparams,
			"under_cali": {
				**hyperparams,
				"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
			},
			"offline_ue": ue_hyperparams,
		},
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=source_checkpoint,
		uncertainty_checkpoint=str(_checkpoint_path(args, method, seed, suffix="ue_best")),
	)
	_append_row(path, row)
	rows.append(row)


class _SimpleEventFlowMetricAccumulator:
	def __init__(self) -> None:
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0

	def add(self, record) -> None:
		mse_sum, mae_sum, count = masked_metric_sums(record.prediction.detach().cpu(), record.target.detach().cpu(), record.metric_mask.detach().cpu())
		self.mse_sum += mse_sum
		self.mae_sum += mae_sum
		self.count += count

	def result(self) -> Dict[str, float | int]:
		denominator = max(self.count, 1)
		return {"mse": self.mse_sum / denominator, "mae": self.mae_sum / denominator, "num_eval": self.count}


def _eventflow_recent_window_starts(
	protocol: HumanActivityOnlineProtocol,
	split: str,
) -> Dict[str, tuple[float, ...]]:
	if protocol.history_window_ms is None:
		raise ValueError("recent_window requires a finite history_window_ms")
	starts_by_record: Dict[str, List[float]] = {}
	for sample in protocol.samples[split]:
		record_id = str(sample["record_id"])
		record = protocol.records[record_id]
		if record.times.numel() == 0:
			raise RuntimeError(f"HumanActivity record {record_id} has no observations")
		record_start = float(record.times.min().item())
		anchor_time = float(sample["anchor_time_ms"])
		window_start = max(record_start, anchor_time - float(protocol.history_window_ms))
		starts_by_record.setdefault(record_id, []).append(window_start)
	return {
		record_id: tuple(sorted(set(starts)))
		for record_id, starts in starts_by_record.items()
	}


class _EventFlowRecentWindowState:
	def __init__(self, input_dim: int, dtype: torch.dtype) -> None:
		if input_dim <= 0:
			raise ValueError("input_dim must be positive")
		self.input_dim = int(input_dim)
		self.dtype = dtype
		self.window_start_ms: Optional[float] = None
		self.previous_event_time: Optional[float] = None
		self.last_observed_time = torch.zeros(self.input_dim, dtype=self.dtype)
		self.seen = torch.zeros(self.input_dim, dtype=torch.bool)

	def reset(self, window_start_ms: float) -> None:
		window_start = float(window_start_ms)
		if not math.isfinite(window_start):
			raise ValueError("window_start_ms must be finite")
		self.window_start_ms = window_start
		self.previous_event_time = None
		self.last_observed_time.zero_()
		self.seen.zero_()

	def observe(self, event_time_ms: float, mask: torch.Tensor) -> tuple[float, torch.Tensor]:
		if self.window_start_ms is None:
			raise RuntimeError("recent-window state must be reset before observing events")
		event_time = float(event_time_ms)
		if event_time < self.window_start_ms - 1e-8:
			raise ValueError(
				f"event time {event_time:.12g} precedes active window start "
				f"{self.window_start_ms:.12g}"
			)
		if self.previous_event_time is not None and event_time < self.previous_event_time - 1e-8:
			raise ValueError("recent-window event times must be nondecreasing")
		if mask.ndim != 1 or int(mask.shape[0]) != self.input_dim:
			raise ValueError(
				f"recent-window mask must have shape [{self.input_dim}], got {tuple(mask.shape)}"
			)
		dt = 0.0 if self.previous_event_time is None else event_time - self.previous_event_time
		current = torch.tensor(event_time, dtype=self.dtype)
		age = torch.where(self.seen, current - self.last_observed_time, current)
		age = torch.nan_to_num(age, nan=0.0, posinf=1e9, neginf=0.0).clamp_min(0.0)
		observed = mask.detach().cpu().bool()
		self.last_observed_time = torch.where(observed, current, self.last_observed_time)
		self.seen = self.seen | observed
		self.previous_event_time = event_time
		return max(float(dt), 0.0), age

	def target_age(self, target_times: torch.Tensor) -> torch.Tensor:
		if self.window_start_ms is None:
			raise RuntimeError("recent-window state must be reset before querying")
		if target_times.ndim != 1:
			raise ValueError(
				f"recent-window target_times must have shape [Q], got {tuple(target_times.shape)}"
			)
		times = target_times.detach().cpu().to(dtype=self.dtype)
		age = times.unsqueeze(-1) - self.last_observed_time.unsqueeze(0)
		default_age = times.unsqueeze(-1).expand_as(age)
		age = torch.where(self.seen.unsqueeze(0), age, default_age)
		return torch.nan_to_num(age, nan=0.0, posinf=1e9, neginf=0.0).clamp_min(0.0)


def _eventflow_observation(
	protocol: HumanActivityOnlineProtocol,
	split: str,
	record_id: str,
	event_index: int,
	dt_value: float,
	age_since_observed: torch.Tensor,
) -> OnlineObservationEvent:
	record = protocol.records[record_id]
	event_time = float(record.times[event_index].item())
	stream_time = float(protocol.stream_offsets[split][record_id]) + event_time
	return OnlineObservationEvent(
		stream_id=f"HumanActivity:{split}:{record_id}",
		event_id=f"{record_id}-observation-{event_index}",
		stream_time=stream_time,
		event_time=event_time,
		local_time=event_time / protocol.time_scale_ms,
		global_time=event_time / protocol.time_scale_ms,
		x=record.values[event_index].unsqueeze(0),
		mask=record.masks[event_index].float().unsqueeze(0),
		dt=torch.tensor([[dt_value]], dtype=record.values.dtype),
		age_since_observed=age_since_observed.unsqueeze(0),
	)


def _query_target_age_all_history(
	protocol: HumanActivityOnlineProtocol,
	record_id: str,
	anchor_time_ms: float,
	target_times: torch.Tensor,
) -> torch.Tensor:
	record = protocol.records[record_id]
	history_indices = torch.where(record.times <= float(anchor_time_ms))[0]
	if history_indices.numel() == 0:
		raise RuntimeError("HumanActivity query requires at least one revealed observation")
	_, last_observed, seen = _record_age(
		record.times[history_indices].float(),
		record.masks[history_indices],
	)
	age = target_times.unsqueeze(-1) - last_observed.unsqueeze(0)
	default_age = target_times.unsqueeze(-1).expand_as(age)
	return torch.where(seen.unsqueeze(0), age, default_age).clamp_min(0.0)


def _eventflow_query(
	protocol: HumanActivityOnlineProtocol,
	split: str,
	sample_index: int,
	target_age_since_observed: Optional[torch.Tensor] = None,
) -> OnlineQueryEvent:
	sample = protocol.samples[split][sample_index]
	record_id = str(sample["record_id"])
	anchor_time = float(sample["anchor_time_ms"])
	target = sample["target"].unsqueeze(0)
	metric_mask = sample["target_mask"].unsqueeze(0)
	replay_mask = metric_mask * sample["target_retained_mask"].view(1, -1, 1)
	target_valid = torch.ones(1, target.shape[1], dtype=target.dtype)
	target_times = sample["target_times"].unsqueeze(0)
	target_stream_time = float(sample["target_stream_times"][-1].item())
	sealed_target = SealedTarget(
		prediction_id=str(sample["anchor_id"]),
		target_stream_time=target_stream_time,
		label_available_stream_time=target_stream_time,
		y_true=target,
		metric_mask=metric_mask,
		replay_mask=replay_mask,
		target_valid_mask=target_valid,
		metadata={
			"record_id": record_id,
			"anchor_id": str(sample["anchor_id"]),
			"query_horizons": (sample["target_times"] - anchor_time).tolist(),
		},
	)
	if target_age_since_observed is None:
		target_age_since_observed = _query_target_age_all_history(
			protocol,
			record_id,
			anchor_time,
			sample["target_times"],
		)
	return OnlineQueryEvent(
		stream_id=f"HumanActivity:{split}:{record_id}",
		query_id=str(sample["anchor_id"]),
		stream_time=float(sample["anchor_stream_time"]),
		anchor_time=anchor_time,
		local_time=anchor_time / protocol.time_scale_ms,
		global_time=anchor_time / protocol.time_scale_ms,
		target_times=target_times,
		target_local_times=sample["target_local_times"].unsqueeze(0),
		target_global_times=sample["target_global_times"].unsqueeze(0),
		target_age_since_observed=target_age_since_observed.unsqueeze(0),
		sealed_target=sealed_target,
	)


def _record_age(times: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	last = torch.zeros(mask.shape[-1], dtype=times.dtype)
	seen = torch.zeros(mask.shape[-1], dtype=torch.bool)
	ages = []
	for index in range(times.shape[0]):
		current = times[index]
		age = torch.where(seen, current - last, current)
		ages.append(age.clamp_min(0.0))
		observed = mask[index].bool()
		last = torch.where(observed, current, last)
		seen = seen | observed
	return torch.stack(ages, dim=0), last, seen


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


def _eventflow_stream_hyperparams(
	args: argparse.Namespace,
	learning_rate: float,
	online_mode: str,
	metrics: Dict[str, float | int],
) -> Dict[str, object]:
	hyperparams = {
		**_eventflow_hyperparams(args, learning_rate),
		"eventflow_online_mode": online_mode,
	}
	if getattr(
		args,
		"eventflow_online_state_history_rule",
		EVENTFLOW_STATE_HISTORY_RECORD_ALL,
	) == EVENTFLOW_STATE_HISTORY_RECENT_WINDOW:
		hyperparams.update(
			{
				"eventflow_online_state_history_rule": HUMAN_ACTIVITY_EVENTFLOW_WINDOWED_STATE_PROTOCOL,
				"window_state_reset_count": int(metrics["window_state_resets"]),
				"window_state_reset_seconds": float(metrics["window_state_reset_seconds"]),
			}
		)
	return hyperparams


def _build_eventflow_model(args: argparse.Namespace, input_dim: int) -> nn.Module:
	return _build_eventflow_model_impl(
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


def _online_config(args: argparse.Namespace, online_mode: str) -> OnlineLearningConfig:
	return build_online_learning_config(
		online_mode=online_mode,
		fast_replay_capacity=args.fast_replay_capacity,
		fast_batch_size=args.fast_batch_size,
		fast_lr=args.fast_lr,
		lambda_pred_distill=args.lambda_pred_distill,
		lambda_unc_distill=args.lambda_unc_distill,
		slow_replay_capacity=args.slow_replay_capacity,
		slow_batch_size=args.slow_batch_size,
		slow_update_interval=args.slow_update_interval,
		slow_priority_sampling=args.slow_priority_sampling,
		slow_recent_fraction=args.slow_recent_fraction,
		slow_recent_pool_multiplier=args.slow_recent_pool_multiplier,
		slow_priority_age_alpha=args.slow_priority_age_alpha,
		slow_priority_metric=args.slow_priority_metric,
		slow_burnin_events=args.slow_burnin_events,
		slow_lr=args.slow_lr,
		slow_mamba_lr=args.slow_mamba_lr,
		slow_tokenizer_lr=args.slow_tokenizer_lr,
		slow_observer_lr=args.slow_observer_lr,
		lambda_anchor=args.lambda_anchor,
	)


def _slow_replay_update(
	learner: OnlineContinualLearner,
	samples: Sequence[SlowCausalReplaySample],
) -> Optional[float]:
	return student_short_burnin_slow_update(
		learner,
		samples,
		options=HUMAN_ACTIVITY_SLOW_REPLAY_OPTIONS,
	)


def _evaluate_eventflow_stream(
	model: nn.Module,
	protocol: HumanActivityOnlineProtocol,
	args: argparse.Namespace,
	split: str,
	online_mode: str,
	device: torch.device,
	max_events: Optional[int],
) -> Dict[str, float | int]:
	if online_mode == "fast_slow" and protocol.history_window_ms is None:
		raise ValueError("EventFlow fast_slow short_burnin requires a finite history_window_ms")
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
		slow_bptt_span_hours=(float(protocol.history_window_ms) if protocol.history_window_ms is not None else None),
	)
	metrics = _SimpleEventFlowMetricAccumulator()
	state_history_rule = getattr(
		args,
		"eventflow_online_state_history_rule",
		EVENTFLOW_STATE_HISTORY_RECORD_ALL,
	)
	use_recent_window = state_history_rule == EVENTFLOW_STATE_HISTORY_RECENT_WINDOW
	window_starts_by_record = (
		_eventflow_recent_window_starts(protocol, split) if use_recent_window else {}
	)
	online_started = time.perf_counter()
	observation_count = 0
	actual_anchor_ids: List[str] = []
	truncated = False
	current_record_id: Optional[str] = None
	previous_event_time: Optional[float] = None
	current_age_sequence: Optional[torch.Tensor] = None
	recent_window_state: Optional[_EventFlowRecentWindowState] = None
	current_window_starts: tuple[float, ...] = ()
	next_window_start_index = 0
	for tick in tqdm(_iter_human_activity_stream_ticks(protocol, split), desc=f"EventFlow {split} {online_mode}", unit="tick", leave=False, disable=args.no_progress):
		if tick.record_id != current_record_id:
			if current_record_id is not None:
				runner.end_stream(require_pending_empty=True)
			current_record_id = tick.record_id
			previous_event_time = None
			current_record = protocol.records[tick.record_id]
			if use_recent_window:
				current_age_sequence = None
				recent_window_state = _EventFlowRecentWindowState(
					input_dim=protocol.input_dim,
					dtype=current_record.values.dtype,
				)
				recent_window_state.reset(float(current_record.times.min().item()))
				current_window_starts = window_starts_by_record.get(tick.record_id, ())
				next_window_start_index = 0
			else:
				current_age_sequence, _, _ = _record_age(current_record.times.float(), current_record.masks)
			runner.start_stream(f"HumanActivity:{split}:{tick.record_id}", require_pending_empty=True)
		if use_recent_window:
			if recent_window_state is None:
				raise RuntimeError("HumanActivity recent-window state was not initialized")
			while (
				next_window_start_index < len(current_window_starts)
				and current_window_starts[next_window_start_index] <= tick.local_time_ms + 1e-8
			):
				window_start = current_window_starts[next_window_start_index]
				runner.reset_causal_state()
				recent_window_state.reset(window_start)
				previous_event_time = None
				next_window_start_index += 1
		for event_index in tick.observation_indices:
			if max_events is not None and observation_count >= max_events:
				truncated = True
				break
			record = protocol.records[tick.record_id]
			event_time = float(record.times[event_index].item())
			if use_recent_window:
				if recent_window_state is None:
					raise RuntimeError("HumanActivity recent-window state was not initialized")
				dt_value, event_age = recent_window_state.observe(
					event_time,
					record.masks[event_index],
				)
			else:
				if current_age_sequence is None:
					raise RuntimeError("HumanActivity record age sequence was not initialized")
				dt_value = (
					0.0
					if previous_event_time is None
					else event_time - float(previous_event_time)
				)
				event_age = current_age_sequence[event_index]
			event = _eventflow_observation(
				protocol,
				split,
				tick.record_id,
				event_index,
				dt_value,
				event_age,
			)
			runner.ingest_observation(event, reveal_feedback=False)
			previous_event_time = float(event.event_time)
			observation_count += 1
		if truncated:
			break
		for sample_index in tick.query_sample_indices:
			target_age_since_observed = None
			if use_recent_window:
				if recent_window_state is None or protocol.history_window_ms is None:
					raise RuntimeError("HumanActivity recent-window query state was not initialized")
				sample = protocol.samples[split][sample_index]
				record = protocol.records[tick.record_id]
				expected_window_start = max(
					float(record.times.min().item()),
					float(sample["anchor_time_ms"]) - float(protocol.history_window_ms),
				)
				if recent_window_state.window_start_ms is None or not math.isclose(
					recent_window_state.window_start_ms,
					expected_window_start,
					rel_tol=0.0,
					abs_tol=1e-8,
				):
					raise RuntimeError(
						"HumanActivity EventFlow query did not use its scheduled recent window"
					)
				target_age_since_observed = recent_window_state.target_age(
					sample["target_times"]
				)
			query = _eventflow_query(
				protocol,
				split,
				sample_index,
				target_age_since_observed=target_age_since_observed,
			)
			runner.process_query(query, reveal_feedback=False)
			actual_anchor_ids.append(query.query_id)
		feedback = runner.advance_time(tick.stream_time)
		for record in feedback.feedback:
			metrics.add(record)
		if tick.is_record_end:
			runner.end_stream(require_pending_empty=True)
			current_record_id = None
			current_age_sequence = None
			recent_window_state = None
			current_window_starts = ()
			next_window_start_index = 0
	if truncated:
		flush = runner.flush_metrics_only()
		for record in flush.feedback:
			metrics.add(record)
	else:
		runner.end_stream(require_pending_empty=True)
	anchor_hash, target_hash = _assert_evaluation_manifest(protocol, split, actual_anchor_ids, truncated)
	result = metrics.result()
	result["prediction_anchor_count"] = len(actual_anchor_ids)
	result["anchor_schedule_hash"] = anchor_hash
	result["target_schedule_hash"] = target_hash
	result["prediction_steps"] = runner.prediction_steps
	result["feedback_steps"] = learner.feedback_step
	result["online_updates"] = learner.fast_updates + learner.slow_updates
	result["slow_updates"] = learner.slow_updates
	result["state_rebuilds"] = runner.rebuild_count
	result["rebuild_seconds"] = runner.rebuild_seconds
	result["window_state_resets"] = runner.causal_state_reset_count
	result["window_state_reset_seconds"] = runner.causal_state_reset_seconds
	result["online_seconds"] = time.perf_counter() - online_started
	result.update(learner.timing.to_dict())
	return result


def _eventflow_source_loaders(
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader]:
	train_loader = _make_loader(protocol.make_dataset("train"), args.batch_size, True, seed + 401, args.num_workers, protocol.make_collate_fn())
	val_loader = _make_loader(protocol.make_dataset("val"), args.batch_size, False, seed + 503, args.num_workers, protocol.make_collate_fn())
	return train_loader, val_loader


def _eventflow_checkpoint_offline_best_row(
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	best_lr: float,
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
	checkpoint_path: Path,
) -> Dict[str, object]:
	row = _metadata_row(
		protocol,
		"EventFlow",
		"EventFlow",
		seed,
		args,
		hyperparams,
		parameter_count,
		trainable_parameter_count,
		checkpoint_path=str(checkpoint_path),
	)
	row.update(
		{
			"row_type": "offline_best",
			"offline_lr": _lr_key(best_lr),
			"online_lr": "",
			"uncertainty_lr": "",
			"online_mode": "offline_source",
			"is_best": 1,
			"val_mse": "",
			"val_mae": "",
			"test_mse": "",
			"test_mae": "",
			"num_eval": "",
			"epochs_trained": "",
			"best_val_mse": "",
		}
	)
	return row


def _load_or_train_eventflow_source(
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[float, Dict[str, torch.Tensor], Dict[str, object], int, int, Path]:
	if device.type != "cuda":
		raise RuntimeError("HumanActivity EventFlow branch requires CUDA")
	checkpoint_path = _checkpoint_path(args, "EventFlow", seed)
	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, torch.device("cpu"), protocol, method="EventFlow")
		if payload.get("method") != "EventFlow" or int(payload.get("seed", -1)) != int(seed):
			raise ValueError(
				f"EventFlow source checkpoint identity mismatch in {checkpoint_path}: "
				f"expected method='EventFlow', seed={int(seed)}"
			)
		state_dict = payload.get("state_dict")
		if not isinstance(state_dict, dict):
			raise TypeError(f"EventFlow checkpoint is missing state_dict: {checkpoint_path}")
		payload_lr = payload.get("offline_lr")
		if payload_lr in {"", None}:
			best_lr = select_best_lr(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
			if best_lr is None:
				raise ValueError(f"EventFlow checkpoint is missing offline_lr: {checkpoint_path}")
		else:
			best_lr = float(payload_lr)
		best_state = {
			key: value.detach().cpu().clone()
			for key, value in state_dict.items()
			if torch.is_tensor(value)
		}
		payload_hyperparams = payload.get("hyperparams")
		hyperparams = dict(payload_hyperparams) if isinstance(payload_hyperparams, dict) else _eventflow_hyperparams(args, best_lr)
		expected_hyperparams = _eventflow_hyperparams(args, best_lr)
		for field in (
			"latent_dim",
			"token_dim",
			"memory_dim",
			"observer_hidden_dim",
			"tokenizer_hidden_dim",
			"head_hidden_dim",
			"observer_dt_scale",
			"use_variable_age",
			"observer_mode",
			"tokenizer_branch_mode",
		):
			if hyperparams.get(field) != expected_hyperparams[field]:
				raise ValueError(
					f"EventFlow source checkpoint hyperparameter mismatch for {field} in {checkpoint_path}: "
					f"expected {expected_hyperparams[field]!r}, found {hyperparams.get(field)!r}"
				)
		validation_model = _build_eventflow_model(args, protocol.input_dim).to(device=device)
		validation_model.load_state_dict(
			{key: value.to(device=device) for key, value in state_dict.items()},
			strict=True,
		)
		parameter_count, trainable_parameter_count = _count_parameters(validation_model)
		del validation_model
		if not success_row_exists(rows, "offline_best", "EventFlow", seed, offline_lr=best_lr, online_mode="offline_source"):
			candidate = select_best_candidate(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
			if candidate is not None and _lr_key(candidate.get("offline_lr")) == _lr_key(best_lr):
				row = _best_row_from_candidate(candidate, "offline_best")
			else:
				row = _eventflow_checkpoint_offline_best_row(
					protocol,
					seed,
					args,
					best_lr,
					hyperparams,
					parameter_count,
					trainable_parameter_count,
					checkpoint_path,
				)
			_append_row(path, row)
			rows.append(row)
		return best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count, checkpoint_path

	train_loader, val_loader = _eventflow_source_loaders(protocol, seed, args)
	for learning_rate in args.offline_learning_rates:
		if success_row_exists(rows, "offline_lr_candidate", "EventFlow", seed, offline_lr=learning_rate):
			continue
		model = _build_eventflow_model(args, protocol.input_dim).to(device=device)
		parameter_count, trainable_parameter_count = _count_parameters(model)
		try:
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
		except Exception as error:
			if args.continue_on_error:
				row = _error_row(protocol, "EventFlow", seed, args, error, offline_lr=learning_rate)
				_append_row(path, row)
				rows.append(row)
				continue
			raise
		row = _metadata_row(protocol, "EventFlow", "EventFlow", seed, args, _eventflow_hyperparams(args, learning_rate), parameter_count, trainable_parameter_count)
		row.update(
			{
				"row_type": "offline_lr_candidate",
				"offline_lr": _lr_key(learning_rate),
				"online_lr": "",
				"online_mode": "offline_source",
				"is_best": 0,
				"val_mse": float(val_metrics["mse"]),
				"val_mae": float(val_metrics["mae"]),
				"num_eval": int(val_metrics["num_eval"]),
				"epochs_trained": int(train_info["epochs_trained"]),
				"best_val_mse": float(train_info["best_val_mse"]),
			}
		)
		_append_row(path, row)
		rows.append(row)
	best_lr = select_best_lr(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError("no successful offline candidates for EventFlow")
	if not success_row_exists(rows, "offline_best", "EventFlow", seed, offline_lr=best_lr):
		candidate = select_best_candidate(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
		if candidate is not None:
			row = _best_row_from_candidate(candidate, "offline_best")
			_append_row(path, row)
			rows.append(row)
	model = _build_eventflow_model(args, protocol.input_dim).to(device=device)
	parameter_count, trainable_parameter_count = _count_parameters(model)
	train_info = train_eventflow(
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
	hyperparams = _eventflow_hyperparams(args, best_lr)
	_save_checkpoint(
		checkpoint_path,
		{
			"method": "EventFlow",
			"seed": int(seed),
			"offline_lr": float(best_lr),
			"state_dict": best_state,
			"hyperparams": hyperparams,
			"parameter_count": int(parameter_count),
			"trainable_parameter_count": int(trainable_parameter_count),
			"best_val_mse": float(train_info["best_val_mse"]),
			**_checkpoint_protocol_metadata(protocol, method="EventFlow"),
		},
	)
	return best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count, checkpoint_path


def _eventflow_fast_hyperparams(args: argparse.Namespace, offline_lr: float, fast_lr: float) -> Dict[str, object]:
	hyperparams = _eventflow_hyperparams(args, offline_lr)
	hyperparams.update(
		{
			"eventflow_online_mode": "fast",
			"fast_lr": float(fast_lr),
			"source_offline_lr": float(offline_lr),
			"exploratory_only": True,
		}
	)
	return hyperparams


def _run_eventflow_fast_lr_search_only(
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> None:
	best_lr, best_state, _, parameter_count, trainable_parameter_count, checkpoint_path = _load_or_train_eventflow_source(
		protocol,
		seed,
		args,
		device,
		rows,
		path,
	)
	for adapt_lr in args.online_learning_rates:
		if success_row_exists(rows, "online_lr_candidate", "EventFlow-fast", seed, offline_lr=best_lr, online_lr=adapt_lr, online_mode="fast"):
			continue
		fast_args = _copy_args_with_fast_lr(args, adapt_lr)
		model = _build_eventflow_model(fast_args, protocol.input_dim).to(device=device)
		model.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
		metrics = _evaluate_eventflow_stream(model, protocol, fast_args, "val", "fast", device, args.max_val_timepoints)
		row = _metadata_row(
			protocol,
			"EventFlow-fast",
			"EventFlow",
			seed,
			fast_args,
			_eventflow_fast_hyperparams(fast_args, best_lr, adapt_lr),
			parameter_count,
			trainable_parameter_count,
			source_checkpoint=str(checkpoint_path),
			checkpoint_path=str(checkpoint_path),
		)
		row.update(
			{
				"row_type": "online_lr_candidate",
				"offline_lr": _lr_key(best_lr),
				"online_lr": _lr_key(adapt_lr),
				"uncertainty_lr": "",
				"online_mode": "fast",
				"is_best": 0,
				"val_mse": float(metrics["mse"]),
				"val_mae": float(metrics["mae"]),
				"test_mse": "",
				"test_mae": "",
				"num_eval": int(metrics["num_eval"]),
				"epochs_trained": "",
				"best_val_mse": "",
			}
		)
		_append_row(path, row)
		rows.append(row)
	best_online_lr = select_best_lr(rows, "online_lr_candidate", "EventFlow-fast", seed, "online_lr")
	if best_online_lr is None:
		raise RuntimeError("no successful online candidates for EventFlow-fast")
	if not success_row_exists(rows, "online_best", "EventFlow-fast", seed, offline_lr=best_lr, online_lr=best_online_lr, online_mode="fast"):
		candidate = select_best_candidate(rows, "online_lr_candidate", "EventFlow-fast", seed, "online_lr")
		if candidate is not None:
			row = _best_row_from_candidate(candidate, "online_best")
			_append_row(path, row)
			rows.append(row)
	if success_row_exists(rows, "test_result", "EventFlow-fast", seed, offline_lr=best_lr, online_lr=best_online_lr, online_mode="fast"):
		return
	fast_args = _copy_args_with_fast_lr(args, best_online_lr)
	model = _build_eventflow_model(fast_args, protocol.input_dim).to(device=device)
	model.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
	metrics = _evaluate_eventflow_stream(model, protocol, fast_args, "test", "fast", device, args.max_test_timepoints)
	row = _test_result_row(
		protocol,
		method="EventFlow-fast",
		backbone="EventFlow",
		seed=seed,
		offline_lr=best_lr,
		online_lr=best_online_lr,
		online_mode="fast",
		args=fast_args,
		metrics=metrics,
		hyperparams=_eventflow_fast_hyperparams(fast_args, best_lr, best_online_lr),
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=str(checkpoint_path),
		checkpoint_path=str(checkpoint_path),
	)
	_append_row(path, row)
	rows.append(row)


def _run_eventflow(
	protocol: HumanActivityOnlineProtocol,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> None:
	best_lr, best_state, _, parameter_count, trainable_parameter_count, checkpoint_path = _load_or_train_eventflow_source(
		protocol,
		seed,
		args,
		device,
		rows,
		path,
	)
	for method, online_mode in (("EventFlow-static", "static"), ("EventFlow-online", "fast_slow")):
		if success_row_exists(rows, "test_result", method, seed, offline_lr=best_lr, online_mode=online_mode):
			continue
		model = _build_eventflow_model(args, protocol.input_dim).to(device=device)
		model.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
		metrics = _evaluate_eventflow_stream(model, protocol, args, "test", online_mode, device, args.max_test_timepoints)
		row = _test_result_row(
			protocol,
			method=method,
			backbone="EventFlow",
			seed=seed,
			offline_lr=best_lr,
			online_lr="",
			online_mode=online_mode,
			args=args,
			metrics=metrics,
			hyperparams=_eventflow_stream_hyperparams(
				args,
				best_lr,
				online_mode,
				metrics,
			),
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			checkpoint_path=str(checkpoint_path),
		)
		_append_row(path, row)
		rows.append(row)


def run(args: argparse.Namespace) -> List[Dict[str, object]]:
	path = Path(args.save_results)
	if path.exists() and not args.resume:
		raise FileExistsError(f"result CSV already exists; use --resume: {path}")
	args.offline_learning_rates = _parse_float_list(args.offline_learning_rates)
	args.online_learning_rates = _parse_float_list(args.online_learning_rates)
	args.history_window_ms = _parse_history_window(args.history_window_ms)
	_validate_eventflow_online_state_history_args(args)
	if float(args.label_delay_time) != 0.0:
		raise ValueError("label-delay-time must be 0 for the HumanActivity online protocol")
	if args.eventflow_fast_lr_search_only:
		if args.skip_eventflow:
			raise ValueError("--eventflow-fast-lr-search-only cannot be used with --skip-eventflow")
		if args.model_name.strip() != "EventFlow":
			raise ValueError("--eventflow-fast-lr-search-only requires --model-name EventFlow")
	device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested but is not available")
	rows: List[Dict[str, object]] = [dict(row) for row in _read_rows(path)]
	if getattr(
		args,
		"eventflow_online_state_history_rule",
		EVENTFLOW_STATE_HISTORY_RECORD_ALL,
	) == EVENTFLOW_STATE_HISTORY_RECENT_WINDOW:
		_require_windowed_eventflow_source_checkpoints(args)
		_validate_eventflow_windowed_resume_rows(rows, path)
	if args.eventflow_fast_lr_search_only:
		for seed_offset in range(args.num_seeds):
			seed = args.seed_start + seed_offset
			_set_seed(seed)
			protocol = load_human_activity_online_protocol(
				raw_path=args.raw_path,
				history_window_ms=args.history_window_ms,
				pred_window_ms=args.pred_window_ms,
				anchor_stride_ms=args.anchor_stride_ms,
				min_history_events=args.min_history_events,
				time_scale_ms=args.time_scale_ms,
			)
			_validate_resume_rows(rows, protocol, path)
			try:
				_run_eventflow_fast_lr_search_only(protocol, seed, args, device, rows, path)
			except Exception as error:
				row = _error_row(protocol, "EventFlow-fast", seed, args, error)
				_append_row(path, row)
				rows.append(row)
				if not args.continue_on_error:
					raise
		return rows
	methods = _resolve_methods(args.model_name, skip_eventflow=args.skip_eventflow)
	_validate_reference_windows(methods, args.history_window_ms, args.pred_window_ms)
	source_cache: Dict[str, object] = {}
	for seed_offset in range(args.num_seeds):
		seed = args.seed_start + seed_offset
		_set_seed(seed)
		protocol = load_human_activity_online_protocol(
			raw_path=args.raw_path,
			history_window_ms=args.history_window_ms,
			pred_window_ms=args.pred_window_ms,
			anchor_stride_ms=args.anchor_stride_ms,
			min_history_events=args.min_history_events,
			time_scale_ms=args.time_scale_ms,
		)
		if any(_reference_source_method(method) == "tPatchGNN" for method in methods):
			protocol.validate_tpatch_event_capacity()
		_validate_resume_rows(rows, protocol, path)
		for method in methods:
			try:
				if method in IRREGULAR_METHODS:
					result = _run_irregular_offline_search(method, protocol, seed, args, device, rows, path)
					source_cache[f"{method}:{seed}"] = result
					best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count = result
					_run_static_test(method, protocol, seed, args, device, rows, path, best_lr, best_state, hyperparams, parameter_count, trainable_parameter_count)
				elif method in UNDER_CALI_IRREGULAR_METHODS:
					source_method = method.replace("UnderCali-", "")
					cache_key = f"{source_method}:{seed}"
					if cache_key not in source_cache:
						source_cache[cache_key] = _run_irregular_offline_search(source_method, protocol, seed, args, device, rows, path)
					source_lr, source_state, source_hyperparams, _, _ = source_cache[cache_key]  # type: ignore[misc]
					_run_under_cali(method, protocol, seed, args, device, rows, path, source_lr, source_state, source_hyperparams)
				elif method == "EventFlow":
					_run_eventflow(protocol, seed, args, device, rows, path)
				else:
					raise ValueError(f"unsupported method: {method}")
			except Exception as error:
				row = _error_row(protocol, method, seed, args, error)
				_append_row(path, row)
				rows.append(row)
				if not args.continue_on_error:
					raise
	return rows


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="HumanActivity online irregular baseline runner.")
	parser.add_argument("--raw-path", required=True)
	parser.add_argument("--model-name", default="all")
	parser.add_argument("--save-results", default=DEFAULT_SAVE_RESULTS)
	parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--continue-on-error", action="store_true")
	parser.add_argument("--skip-eventflow", action="store_true")
	parser.add_argument("--eventflow-fast-lr-search-only", action="store_true")
	parser.add_argument(
		"--eventflow-online-state-history-rule",
		choices=(EVENTFLOW_STATE_HISTORY_RECORD_ALL, EVENTFLOW_STATE_HISTORY_RECENT_WINDOW),
		default=EVENTFLOW_STATE_HISTORY_RECORD_ALL,
	)
	parser.add_argument("--history-window-ms", default="3000")
	parser.add_argument("--pred-window-ms", type=float, default=300.0)
	parser.add_argument("--anchor-stride-ms", type=float, default=4000.0)
	parser.add_argument("--min-history-events", type=int, default=1)
	parser.add_argument("--time-scale-ms", type=float, default=3000.0)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10)
	parser.add_argument("--num-seeds", type=int, default=1)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--offline-learning-rates", default=",".join(str(value) for value in DEFAULT_OFFLINE_LRS))
	parser.add_argument("--online-learning-rates", default=",".join(str(value) for value in DEFAULT_ONLINE_LRS))
	parser.add_argument("--uncertainty-lr", "--uncertainty-learning-rate", dest="uncertainty_lr", type=float, default=1e-4)
	parser.add_argument("--uncertainty-hidden-dim", type=int, default=128)
	parser.add_argument("--uncertainty-epochs", type=int, default=None)
	parser.add_argument("--uncertainty-patience", type=int, default=None)
	parser.add_argument("--label-delay-time", type=float, default=0.0)
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-workers", type=int, default=0)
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
	parser.add_argument("--observer-dt-scale", type=float, default=3000.0)
	parser.add_argument(
		"--tokenizer-branch-mode",
		choices=("obs", "obs_time", "obs_state", "obs_state_time"),
		default="obs_state_time",
	)
	parser.set_defaults(use_variable_age=True)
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


if __name__ == "__main__":
	run(_parse_args())
