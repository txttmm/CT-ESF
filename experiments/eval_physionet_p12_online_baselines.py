from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eventflow_apn_common import (
	_resolve_device,
	_set_seed,
	_to_device,
	masked_metric_sums,
	masked_mse_loss,
)
from experiments.eventflow_online_reporting_common import (
	append_csv_row,
	profile_field_values,
	write_csv_rows,
)
from experiments.eval_ett_online_baselines import import_under_cali_classes
from experiments.irregular_online_baseline_common import (
	UNDER_CALI_UPDATE_PROTOCOL,
	IrregularReferenceSpec,
	UnderCaliRoutingDecision,
	_adapter_batch_for_under_cali,
	evaluation_manifest_hashes,
)
from experiments.eval_physionet_p12_baselines import (
	BASELINE_METHODS,
	PhysionetBaselineAdapter,
	build_baseline_adapter,
	evaluate_baseline,
	train_baseline,
)
from src.datasets import (
	PhysionetP12EventFlowProtocol,
	collate_physionet_p12_eventflow,
	load_physionet_p12_eventflow_protocol,
)
from src.stream import PROFILE_FIELDS


PROTOCOL = "physionet_p12_online_irregular_baselines_v7"
BASE_EVENTFLOW_PROTOCOL = "physionet_p12_eventflow_online_v6"
DATA_PROTOCOL = "physionet_p12_eventflow_v1"
SOURCE_TRAINING_PROTOCOL = "rolling_anchor_stride_v1"
EVENTFLOW_SELECTION_PROTOCOL = "rolling_anchor_loader_v1"
ROLLING_STATIC_VAL_PROTOCOL = "rolling_anchor_loader_v1"
IRREGULAR_ADAPTER_PROTOCOL = "retained_events_all_history_padding_v1"
UNDER_CALI_ADAPTER_PROTOCOL = "under_cali_physionet_value_only_calibration_v1"
STREAM_CLOCK_PROTOCOL = "patient_global_offset_all_observed_events_v1"
QUERY_PROTOCOL = "stride_observed_event_anchor_v1"
GRAFITI_REFERENCE_PROTOCOL = "physionet_p12_grafiti_query_valid_mask_v1"
TPATCH_REFERENCE_PROTOCOL = "physionet_p12_tpatch_admission_aligned_6h_v1"
REFERENCE_TIME_MODE = "admission_time_over_48"
REFERENCE_HISTORY_SPAN_HOURS = 48.0
TPATCH_PATCH_WIDTH_HOURS = 6.0
TPATCH_PATCH_COUNT = 8
TPATCH_EVENT_CAPACITY = 6
METHOD_ORDER = (
	"GRU_D",
	"CRU",
	"GraFITi",
	"tPatchGNN",
	"APN",
	"UnderCali-GRU_D",
	"UnderCali-GraFITi",
	"UnderCali-tPatchGNN",
	"EventFlow",
)
STATIC_METHODS = BASELINE_METHODS
UNDER_CALI_METHODS = ("UnderCali-GRU_D", "UnderCali-GraFITi", "UnderCali-tPatchGNN")
DEFAULT_OFFLINE_LRS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
DEFAULT_ONLINE_LRS = (1e-5, 3e-5, 1e-4)
DEFAULT_SAVE_RESULTS = "outputs/tables/physionet_p12_online_irregular_baselines_stride10_seed2024_v7.csv"
DEFAULT_CHECKPOINT_DIR = "outputs/checkpoints/physionet_p12_online_irregular_baselines_stride10_seed2024_v7"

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
	"fixed_anchor_val_mse",
	"fixed_anchor_val_mae",
	"fixed_anchor_val_num_eval",
	"fixed_anchor_best_val_mse",
	"selection_val_mse",
	"selection_val_mae",
	"val_protocol",
	"val_anchor_stride_events",
	"eventflow_selection_protocol",
	"source_training_protocol",
	"batch_size",
	"seq_len",
	"pred_len",
	"train_ratio",
	"val_ratio",
	"protocol",
	"base_eventflow_protocol",
	"data_protocol",
	"history_rule",
	"target_rule",
	"anchor_rule",
	"anchor_stride_events",
	"normalization",
	"feature_names",
	"input_dim",
	"parameter_count",
	"trainable_parameter_count",
	"source_checkpoint",
	"uncertainty_checkpoint",
	"checkpoint_path",
	"uses_all_history",
	"uses_retained_events",
	"uses_target_mask_for_prediction",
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
	"min_history_events",
	"max_history_hours",
	"slow_burnin_events",
	*PROFILE_FIELDS,
	"train_steps",
	"model_hyperparams",
	"error_message",
]


@dataclass(frozen=True)
class RollingIndex:
	record_id: int
	patient_order: int
	event_index: int
	history_start: int
	target_end: int
	stream_time: float
	target_stream_time: float
	label_available_stream_time: float


@dataclass(frozen=True)
class PhysionetStreamTick:
	record_id: int
	patient_order: int
	event_index: int
	stream_time: float
	sample_index: Optional[int]
	is_record_end: bool


@dataclass
class PendingTarget:
	prediction_id: str
	label_available_time: float
	prediction: torch.Tensor
	true: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	batch: Dict[str, torch.Tensor]
	routing_decision: Optional[UnderCaliRoutingDecision] = None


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
			raise ValueError("all numeric list values must be positive")
		values.append(value)
	if not values:
		raise ValueError("at least one numeric value is required")
	return values


def _resolve_methods(model_name: str, skip_eventflow: bool) -> List[str]:
	if model_name == "all":
		methods = list(METHOD_ORDER)
	else:
		methods = [part.strip() for part in model_name.split(",") if part.strip()]
	unknown = [method for method in methods if method not in METHOD_ORDER]
	if unknown:
		raise ValueError(f"unknown model-name(s): {','.join(unknown)}")
	if skip_eventflow:
		methods = [method for method in methods if method != "EventFlow"]
	if not methods:
		raise ValueError("no methods selected")
	return methods


def _source_method(method: str) -> str:
	return method.replace("UnderCali-", "") if method.startswith("UnderCali-") else method


def _reference_adapter_spec(method: str) -> Optional[IrregularReferenceSpec]:
	backbone = _source_method(method)
	if backbone == "GraFITi":
		return IrregularReferenceSpec(
			protocol_id=GRAFITI_REFERENCE_PROTOCOL,
			reference_time_mode=REFERENCE_TIME_MODE,
			history_span=REFERENCE_HISTORY_SPAN_HOURS,
			prediction_span=None,
			use_query_schedule_mask=True,
			tpatch_alignment_mode="fixed_origin",
			tpatch_time_origin=0.0,
			tpatch_mark_denominator=REFERENCE_HISTORY_SPAN_HOURS,
			tpatch_history_endpoint="exclusive",
			tpatch_require_monotonic_input=True,
		)
	if backbone == "tPatchGNN":
		return IrregularReferenceSpec(
			protocol_id=TPATCH_REFERENCE_PROTOCOL,
			reference_time_mode=REFERENCE_TIME_MODE,
			history_span=REFERENCE_HISTORY_SPAN_HOURS,
			prediction_span=None,
			tpatch_physical_patch_width=TPATCH_PATCH_WIDTH_HOURS,
			tpatch_history_patch_count=TPATCH_PATCH_COUNT,
			tpatch_event_capacity=TPATCH_EVENT_CAPACITY,
			use_query_schedule_mask=False,
			tpatch_alignment_mode="fixed_origin",
			tpatch_time_origin=0.0,
			tpatch_mark_denominator=REFERENCE_HISTORY_SPAN_HOURS,
			tpatch_history_endpoint="exclusive",
			tpatch_require_monotonic_input=True,
		)
	return None


def _effective_source_seq_len(method: str, raw_seq_len_max_irr: int) -> int:
	spec = _reference_adapter_spec(method)
	if spec is None or spec.tpatch_history_patch_count is None or spec.tpatch_event_capacity is None:
		return int(raw_seq_len_max_irr)
	return int(spec.tpatch_history_patch_count) * int(spec.tpatch_event_capacity)


def _read_rows(path: Path) -> List[Dict[str, str]]:
	if not path.exists():
		return []
	with path.open("r", newline="", encoding="utf-8") as handle:
		return list(csv.DictReader(handle))


def _validate_reference_resume_rows(
	rows: Sequence[Dict[str, object]],
	methods: Sequence[str],
) -> None:
	affected_methods = {
		"GraFITi",
		"tPatchGNN",
		"UnderCali-GraFITi",
		"UnderCali-tPatchGNN",
	}
	selected = affected_methods.intersection(methods)
	for row in rows:
		method = str(row.get("method", ""))
		if method not in selected:
			continue
		if row.get("protocol") != PROTOCOL:
			raise ValueError(
				f"resume row for {method} uses protocol={row.get('protocol')!r}; expected {PROTOCOL!r}"
			)
		if row.get("error_message"):
			continue
		raw_hyperparams = row.get("model_hyperparams")
		if isinstance(raw_hyperparams, str):
			try:
				hyperparams = json.loads(raw_hyperparams)
			except json.JSONDecodeError as error:
				raise ValueError(f"resume row for {method} has invalid model_hyperparams JSON") from error
		else:
			hyperparams = raw_hyperparams
		if not isinstance(hyperparams, dict):
			raise ValueError(f"resume row for {method} is missing model_hyperparams")
		expected_spec = _reference_adapter_spec(method)
		assert expected_spec is not None
		expected = expected_spec.as_hyperparams()
		if method.startswith("UnderCali-"):
			loaded = hyperparams.get("reference_adapter")
		else:
			loaded = {key: hyperparams.get(key) for key in expected}
		if loaded != expected:
			raise ValueError(
				f"resume row for {method} does not match reference adapter {expected_spec.protocol_id!r}"
			)


def _write_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
	write_csv_rows(path, rows, CSV_FIELDNAMES)


def _append_row(path: Path, row: Dict[str, object]) -> None:
	append_csv_row(path, row, CSV_FIELDNAMES)


def _checkpoint_dir(args: argparse.Namespace) -> Path:
	return Path(args.checkpoint_dir)


def _checkpoint_path(args: argparse.Namespace, method: str, seed: int, suffix: str = "best") -> Path:
	return _checkpoint_dir(args) / f"{method}_seed{seed}_{suffix}.pt"


def _save_checkpoint(path: Path, payload: Dict[str, object]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(payload, path)


def _load_checkpoint(path: Path, device: torch.device) -> Dict[str, object]:
	if not path.exists():
		raise FileNotFoundError(f"checkpoint not found: {path}")
	try:
		payload = torch.load(path, map_location=device, weights_only=True)
	except TypeError:
		payload = torch.load(path, map_location=device)
	if not isinstance(payload, dict):
		raise TypeError(f"checkpoint must contain a dict: {path}")
	return payload


def _success_row_exists(
	rows: Iterable[Dict[str, object]],
	row_type: str,
	method: str,
	seed: int,
	offline_lr: float | str | None = "",
	online_lr: float | str | None = "",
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
		if online_mode and row.get("online_mode") != online_mode:
			continue
		return True
	return False


def _candidate_rows(rows: Iterable[Dict[str, object]], row_type: str, method: str, seed: int) -> List[Dict[str, object]]:
	candidates: List[Dict[str, object]] = []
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
		candidates.append(item)
	return candidates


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


def _best_row_from_candidate(candidate: Dict[str, object], row_type: str) -> Dict[str, object]:
	row = dict(candidate)
	row.pop("_candidate_index", None)
	row["row_type"] = row_type
	row["is_best"] = 1
	row["error_message"] = ""
	return row


def _history_rule(max_history_hours: Optional[float]) -> str:
	if max_history_hours is None:
		return "rolling_event_all_history"
	return f"rolling_event_last_{float(max_history_hours):.12g}h"


def _anchor_rule(anchor_stride_events: int) -> str:
	return f"every_{int(anchor_stride_events)}_observed_events"


def _metadata_row(
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	backbone: str,
	seed: int,
	args: argparse.Namespace,
	model_hyperparams: Dict[str, object],
	parameter_count: int | str = "",
	trainable_parameter_count: int | str = "",
	source_checkpoint: str = "",
	uncertainty_checkpoint: str = "",
	checkpoint_path: str = "",
) -> Dict[str, object]:
	schedule_metadata = _schedule_metadata(protocol, args)
	return {
		"method": method,
		"backbone": backbone,
		"seed": int(seed),
		"batch_size": int(args.batch_size),
		"seq_len": int(args.seq_len),
		"pred_len": int(args.pred_len),
		"train_ratio": float(args.train_ratio),
		"val_ratio": float(args.val_ratio),
		"protocol": PROTOCOL,
		"base_eventflow_protocol": BASE_EVENTFLOW_PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"history_rule": _history_rule(args.max_history_hours),
		"target_rule": f"next_up_to_{int(args.pred_len)}_observed_events",
		"anchor_rule": _anchor_rule(args.anchor_stride_events),
		"anchor_stride_events": int(args.anchor_stride_events),
		"val_protocol": ROLLING_STATIC_VAL_PROTOCOL,
		"val_anchor_stride_events": int(args.anchor_stride_events),
		"eventflow_selection_protocol": "",
		"source_training_protocol": "",
		"normalization": "train_patient_zscore",
		"feature_names": json.dumps(protocol.feature_names),
		"input_dim": int(protocol.input_dim),
		"parameter_count": parameter_count,
		"trainable_parameter_count": trainable_parameter_count,
		"source_checkpoint": source_checkpoint,
		"uncertainty_checkpoint": uncertainty_checkpoint,
		"checkpoint_path": checkpoint_path,
		"uses_all_history": int(args.max_history_hours is None),
		"uses_retained_events": 1,
		"uses_target_mask_for_prediction": 0,
		"label_delay_time": float(args.label_delay_time),
		**schedule_metadata,
		"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
		"stream_clock_protocol": STREAM_CLOCK_PROTOCOL,
		"query_protocol": QUERY_PROTOCOL,
		"source_history_rule": _history_rule(args.max_history_hours),
		"online_state_history_rule": "patient_all_history" if backbone == "EventFlow" else _history_rule(args.max_history_hours),
		"slow_bptt_span_physical": (
			float(args.seq_len)
			if backbone == "EventFlow"
			else ("" if args.max_history_hours is None else float(args.max_history_hours))
		),
		"slow_bptt_span_unit": "hours",
		"slow_burnin_events": int(args.slow_burnin_events),
		"min_history_events": int(args.min_history_events),
		"max_history_hours": "" if args.max_history_hours is None else float(args.max_history_hours),
		"train_steps": "" if args.train_steps is None else int(args.train_steps),
		"model_hyperparams": _json_dumps(model_hyperparams),
		"error_message": "",
	}


def _eventflow_source_checkpoint_payload(
	state_dict: Dict[str, torch.Tensor],
	hyperparams: Dict[str, object],
	learning_rate: float,
	train_info: Dict[str, float | int],
	parameter_count: int,
	trainable_parameter_count: int,
	args: argparse.Namespace,
	selection_complete: bool = True,
) -> Dict[str, object]:
	return {
		"state_dict": state_dict,
		"hyperparams": hyperparams,
		"learning_rate": float(learning_rate),
		"train_info": train_info,
		"parameter_count": int(parameter_count),
		"trainable_parameter_count": int(trainable_parameter_count),
		"protocol": PROTOCOL,
		"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
		"anchor_stride_events": int(args.anchor_stride_events),
		"selection_complete": bool(selection_complete),
	}


def _validate_eventflow_checkpoint_metadata(payload: Dict[str, object], args: argparse.Namespace, path: Path) -> bool:
	protocol = payload.get("protocol")
	source_training_protocol = payload.get("source_training_protocol")
	anchor_stride_events = payload.get("anchor_stride_events")
	compatible_protocols = {
		PROTOCOL,
		"physionet_p12_online_irregular_baselines_v6",
		"physionet_p12_online_irregular_baselines_v5",
	}
	if protocol not in compatible_protocols:
		raise ValueError(
			f"{path} protocol={protocol!r} is incompatible with expected source protocols {sorted(compatible_protocols)!r}"
		)
	if source_training_protocol != SOURCE_TRAINING_PROTOCOL:
		raise ValueError(
			f"{path} source_training_protocol={source_training_protocol!r} is incompatible with expected {SOURCE_TRAINING_PROTOCOL!r}"
		)
	try:
		loaded_stride = int(anchor_stride_events)
	except (TypeError, ValueError) as error:
		raise ValueError(f"{path} missing valid anchor_stride_events") from error
	if loaded_stride != int(args.anchor_stride_events):
		raise ValueError(
			f"{path} anchor_stride_events={loaded_stride} is incompatible with requested {int(args.anchor_stride_events)}"
		)
	if protocol == "physionet_p12_online_irregular_baselines_v5":
		return True
	return bool(payload.get("selection_complete", False))


def _source_checkpoint_metadata(
	method: str,
	seed: int,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	selection_complete: bool = True,
) -> Dict[str, object]:
	reference_spec = _reference_adapter_spec(method)
	effective_seq_len = _effective_source_seq_len(method, seq_len_max_irr)
	return {
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
		"method": str(method),
		"seed": int(seed),
		"anchor_stride_events": int(args.anchor_stride_events),
		"train_ratio": float(args.train_ratio),
		"val_ratio": float(args.val_ratio),
		"pred_len": int(args.pred_len),
		"input_dim": int(protocol.input_dim),
		"seq_len_max_irr": int(effective_seq_len),
		"collate_seq_len_max_irr": int(seq_len_max_irr),
		"pred_len_max_irr": int(pred_len_max_irr),
		"min_history_events": int(args.min_history_events),
		"max_history_hours": None if args.max_history_hours is None else float(args.max_history_hours),
		"reference_adapter": None if reference_spec is None else reference_spec.as_hyperparams(),
		"selection_complete": bool(selection_complete),
	}


def _validate_source_checkpoint_metadata(
	payload: Dict[str, object],
	method: str,
	seed: int,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	path: Path,
) -> bool:
	expected = _source_checkpoint_metadata(
		method=method,
		seed=seed,
		protocol=protocol,
		args=args,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
	)
	loaded_protocol = payload.get("protocol")
	if loaded_protocol == PROTOCOL:
		for field, expected_value in expected.items():
			if field == "selection_complete":
				continue
			if payload.get(field) != expected_value:
				raise ValueError(
					f"source checkpoint protocol mismatch for {field} in {path}: "
					f"expected {expected_value!r}, found {payload.get(field)!r}"
				)
		return bool(payload.get("selection_complete", False))
	if _reference_adapter_spec(method) is not None:
		raise ValueError(
			f"source checkpoint {path} predates the required "
			f"{_reference_adapter_spec(method).protocol_id} adapter protocol"
		)
	if loaded_protocol == "physionet_p12_online_irregular_baselines_v6":
		legacy_v6_expected = {
			key: value
			for key, value in expected.items()
			if key not in {"protocol", "collate_seq_len_max_irr", "reference_adapter", "selection_complete"}
		}
		for field, expected_value in legacy_v6_expected.items():
			if payload.get(field) != expected_value:
				raise ValueError(
					f"v6 source checkpoint mismatch for {field} in {path}: "
					f"expected {expected_value!r}, found {payload.get(field)!r}"
				)
		return bool(payload.get("selection_complete", False))

	# v5 source checkpoints predate protocol metadata. They are reusable only for
	# the unchanged formal stride-10 source protocol, and strict state loading below
	# still validates every parameter shape.
	path_text = str(path)
	legacy_path_ok = (
		"physionet_p12_online_irregular_baselines" in path_text
		and "stride10" in path_text
		and "v5" in path_text
		and path.name == f"{method}_seed{int(seed)}_best.pt"
	)
	if loaded_protocol not in {None, "physionet_p12_online_irregular_baselines_v5"} or not legacy_path_ok:
		raise ValueError(f"source checkpoint {path} does not identify a compatible v5 source protocol")
	if int(args.anchor_stride_events) != 10:
		raise ValueError(f"legacy v5 source checkpoint {path} is only compatible with anchor_stride_events=10")
	hyperparams = payload.get("hyperparams")
	if not isinstance(hyperparams, dict):
		raise TypeError(f"legacy source checkpoint {path} is missing hyperparams")
	legacy_expected = {
		"model_name": method,
		"enc_in": int(protocol.input_dim),
		"pred_len_max_irr": int(pred_len_max_irr),
	}
	for field, expected_value in legacy_expected.items():
		if hyperparams.get(field) != expected_value:
			raise ValueError(
				f"legacy source checkpoint hyperparameter mismatch for {field} in {path}: "
				f"expected {expected_value!r}, found {hyperparams.get(field)!r}"
			)
	try:
		loaded_seq_len = int(hyperparams["seq_len_max_irr"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"legacy source checkpoint {path} is missing seq_len_max_irr") from error
	if method == "tPatchGNN":
		patch_len = int(hyperparams.get("patch_len", 0))
		seq_len_matches = (
			patch_len > 0
			and loaded_seq_len >= int(seq_len_max_irr)
			and loaded_seq_len - int(seq_len_max_irr) < patch_len
			and loaded_seq_len % patch_len == 0
		)
	else:
		seq_len_matches = loaded_seq_len == int(seq_len_max_irr)
	if not seq_len_matches:
		raise ValueError(
			f"legacy source checkpoint sequence length mismatch in {path}: "
			f"requested {int(seq_len_max_irr)}, found {loaded_seq_len}"
		)
	try:
		learning_rate = float(payload["learning_rate"])
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"legacy source checkpoint {path} is missing a valid learning_rate") from error
	if not math.isfinite(learning_rate) or _lr_key(learning_rate) not in {
		_lr_key(value) for value in args.offline_learning_rates
	}:
		raise ValueError(f"legacy source checkpoint {path} learning_rate={learning_rate!r} is outside the requested LR set")
	return True


def _under_cali_ue_checkpoint_metadata(
	method: str,
	backbone: str,
	seed: int,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
) -> Dict[str, object]:
	reference_spec = _reference_adapter_spec(backbone)
	effective_seq_len = _effective_source_seq_len(backbone, seq_len_max_irr)
	return {
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
		"method": str(method),
		"backbone": str(backbone),
		"seed": int(seed),
		"anchor_stride_events": int(args.anchor_stride_events),
		"input_dim": int(protocol.input_dim),
		"seq_len_max_irr": int(effective_seq_len),
		"collate_seq_len_max_irr": int(seq_len_max_irr),
		"pred_len_max_irr": int(pred_len_max_irr),
		"uncertainty_hidden_dim": int(args.uncertainty_hidden_dim),
		"reference_adapter": None if reference_spec is None else reference_spec.as_hyperparams(),
	}


def _validate_under_cali_ue_checkpoint_metadata(
	payload: Dict[str, object],
	method: str,
	backbone: str,
	seed: int,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	path: Path,
) -> None:
	expected = _under_cali_ue_checkpoint_metadata(
		method=method,
		backbone=backbone,
		seed=seed,
		protocol=protocol,
		args=args,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
	)
	if payload.get("protocol") == PROTOCOL:
		for field, expected_value in expected.items():
			if payload.get(field) != expected_value:
				raise ValueError(
					f"Under-Cali UE checkpoint mismatch for {field} in {path}: "
					f"expected {expected_value!r}, found {payload.get(field)!r}"
				)
		return
	if _reference_adapter_spec(backbone) is not None:
		raise ValueError(
			f"Under-Cali UE checkpoint {path} predates the required "
			f"{_reference_adapter_spec(backbone).protocol_id} source adapter protocol"
		)
	if payload.get("protocol") == "physionet_p12_online_irregular_baselines_v6":
		legacy_v6_expected = {
			key: value
			for key, value in expected.items()
			if key not in {"protocol", "collate_seq_len_max_irr", "reference_adapter"}
		}
		for field, expected_value in legacy_v6_expected.items():
			if payload.get(field) != expected_value:
				raise ValueError(
					f"v6 Under-Cali UE checkpoint mismatch for {field} in {path}: "
					f"expected {expected_value!r}, found {payload.get(field)!r}"
				)
		return
	path_text = str(path)
	if not (
		payload.get("protocol") in {None, "physionet_p12_online_irregular_baselines_v5"}
		and "physionet_p12_online_irregular_baselines" in path_text
		and "stride10" in path_text
		and "v5" in path_text
		and path.name == f"{method}_seed{int(seed)}_ue_best.pt"
		and int(args.anchor_stride_events) == 10
	):
		raise ValueError(f"Under-Cali UE checkpoint {path} does not identify a compatible v5 protocol")
	hyperparams = payload.get("hyperparams")
	if not isinstance(hyperparams, dict):
		raise TypeError(f"legacy Under-Cali UE checkpoint {path} is missing hyperparams")
	if hyperparams.get("source_backbone") != backbone:
		raise ValueError(
			f"legacy Under-Cali UE checkpoint backbone mismatch in {path}: "
			f"expected {backbone!r}, found {hyperparams.get('source_backbone')!r}"
		)
	if int(hyperparams.get("uncertainty_hidden_dim", -1)) != int(args.uncertainty_hidden_dim):
		raise ValueError(f"legacy Under-Cali UE checkpoint hidden dimension mismatch in {path}")


def _candidate_error_row(
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	backbone: str,
	seed: int,
	args: argparse.Namespace,
	error: BaseException,
	offline_lr: float | str | None = "",
	online_lr: float | str | None = "",
	uncertainty_lr: float | str | None = "",
	online_mode: str = "",
	model_hyperparams: Optional[Dict[str, object]] = None,
	parameter_count: int | str = "",
	trainable_parameter_count: int | str = "",
	source_checkpoint: str = "",
	uncertainty_checkpoint: str = "",
	checkpoint_path: str = "",
) -> Dict[str, object]:
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		args=args,
		model_hyperparams=model_hyperparams or {},
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=source_checkpoint,
		uncertainty_checkpoint=uncertainty_checkpoint,
		checkpoint_path=checkpoint_path,
	)
	row.update(
		{
			"row_type": "error",
			"offline_lr": _lr_key(offline_lr),
			"online_lr": _lr_key(online_lr),
			"uncertainty_lr": _lr_key(uncertainty_lr),
			"online_mode": online_mode,
			"is_best": 0,
			"error_message": repr(error),
		}
	)
	return row


def _physionet_stream_stride(protocol: PhysionetP12EventFlowProtocol, split: str, label_delay_time: float) -> float:
	max_time = 0.0
	for record_id in protocol.split_ids(split):
		times, _ = protocol.tensors[record_id]
		if times.numel() > 0:
			max_time = max(max_time, float(times.max().item()))
	return max_time + max(float(label_delay_time), 0.0) + 1.0


class PhysionetOnlineRollingDataset(Dataset):
	def __init__(
		self,
		protocol: PhysionetP12EventFlowProtocol,
		split: str,
		pred_len: int,
		label_delay_time: float,
		min_history_events: int = 1,
		max_history_hours: Optional[float] = None,
		anchor_stride_events: int = 10,
	) -> None:
		if pred_len <= 0:
			raise ValueError("pred_len must be positive")
		if float(label_delay_time) != 0.0:
			raise ValueError("label_delay_time must be 0 for the PhysioNet online protocol")
		if min_history_events <= 0:
			raise ValueError("min_history_events must be positive")
		if max_history_hours is not None and max_history_hours <= 0.0:
			raise ValueError("max_history_hours must be positive when provided")
		if anchor_stride_events <= 0:
			raise ValueError("anchor_stride_events must be positive")
		self.protocol = protocol
		self.split = split
		self.pred_len = int(pred_len)
		self.label_delay_time = float(label_delay_time)
		self.min_history_events = int(min_history_events)
		self.max_history_hours = max_history_hours
		self.anchor_stride_events = int(anchor_stride_events)
		self.indices: List[RollingIndex] = []
		patient_stride = _physionet_stream_stride(protocol, split, label_delay_time)
		for patient_order, record_id in enumerate(protocol.split_ids(split)):
			times, _ = protocol.tensors[record_id]
			if times.numel() == 0:
				continue
			order = torch.argsort(times)
			sorted_times = times[order].detach().cpu()
			patient_offset = float(patient_order) * patient_stride
			for event_index in range(sorted_times.shape[0]):
				if event_index % self.anchor_stride_events != 0:
					continue
				target_start = event_index + 1
				target_end = min(target_start + self.pred_len, sorted_times.shape[0])
				if target_start >= target_end:
					continue
				anchor_time = float(sorted_times[event_index].item())
				if max_history_hours is None:
					history_start = 0
				else:
					min_time = anchor_time - float(max_history_hours)
					history_start = int(torch.searchsorted(sorted_times, torch.tensor(min_time, dtype=sorted_times.dtype), right=False).item())
					history_start = min(history_start, event_index)
				history_len = event_index - history_start + 1
				if history_len < self.min_history_events:
					continue
				target_last_time = float(sorted_times[target_end - 1].item())
				self.indices.append(
					RollingIndex(
						record_id=record_id,
						patient_order=patient_order,
						event_index=event_index,
						history_start=history_start,
						target_end=target_end,
						stream_time=patient_offset + anchor_time,
						target_stream_time=patient_offset + target_last_time,
						label_available_stream_time=patient_offset + target_last_time + self.label_delay_time,
					)
				)

	def __len__(self) -> int:
		return len(self.indices)

	def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
		item = self.indices[index]
		times, values = self.protocol.tensors[item.record_id]
		order = torch.argsort(times)
		times = times[order]
		values = values[order]
		history_end = item.event_index + 1
		target_start = item.event_index + 1
		return {
			"x_mark": times[item.history_start:history_end],
			"x": values[item.history_start:history_end],
			"y_mark": times[target_start:item.target_end],
			"y": values[target_start:item.target_end],
			"sample_ID": torch.tensor(float(item.record_id), dtype=values.dtype),
			"record_id": torch.tensor(int(item.record_id), dtype=torch.long),
			"patient_order": torch.tensor(int(item.patient_order), dtype=torch.long),
			"event_index": torch.tensor(int(item.event_index), dtype=torch.long),
			"stream_time": torch.tensor(float(item.stream_time), dtype=values.dtype),
			"target_stream_time": torch.tensor(float(item.target_stream_time), dtype=values.dtype),
			"label_available_stream_time": torch.tensor(float(item.label_available_stream_time), dtype=values.dtype),
			"prediction_id": f"patient-{item.record_id}-event-{item.event_index}",
		}

	def iter_stream_clock(self) -> Iterable[PhysionetStreamTick]:
		anchor_indices = {
			(item.patient_order, item.event_index): sample_index
			for sample_index, item in enumerate(self.indices)
		}
		patient_stride = _physionet_stream_stride(self.protocol, self.split, self.label_delay_time)
		for patient_order, record_id in enumerate(self.protocol.split_ids(self.split)):
			times, _ = self.protocol.tensors[record_id]
			if times.numel() == 0:
				continue
			sorted_times = times[torch.argsort(times)].detach().cpu()
			patient_offset = float(patient_order) * patient_stride
			for event_index, event_time in enumerate(sorted_times.tolist()):
				yield PhysionetStreamTick(
					record_id=int(record_id),
					patient_order=int(patient_order),
					event_index=int(event_index),
					stream_time=patient_offset + float(event_time),
					sample_index=anchor_indices.get((patient_order, event_index)),
					is_record_end=event_index == int(sorted_times.shape[0]) - 1,
				)

	def evaluation_manifest(self) -> List[Dict[str, object]]:
		manifest: List[Dict[str, object]] = []
		for item in self.indices:
			times, values = self.protocol.tensors[item.record_id]
			order = torch.argsort(times)
			sorted_times = times[order]
			sorted_values = values[order]
			target_start = item.event_index + 1
			target_times = sorted_times[target_start:item.target_end]
			target_values = sorted_values[target_start:item.target_end]
			manifest.append(
				{
					"record_id": int(item.record_id),
					"anchor_id": f"patient-{item.record_id}-event-{item.event_index}",
					"anchor_stream_time": float(item.stream_time),
					"target_times": [float(value) for value in target_times.tolist()],
					"target_valid_length": int(target_times.shape[0]),
					"target_observed_mask_count": int(torch.isfinite(target_values).sum().item()),
				}
			)
		return manifest

	@property
	def max_history_length(self) -> int:
		if not self.indices:
			return 1
		return max(item.event_index - item.history_start + 1 for item in self.indices)

	@property
	def max_target_length(self) -> int:
		if not self.indices:
			return 1
		return max(item.target_end - item.event_index - 1 for item in self.indices)


def _schedule_metadata(
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
) -> Dict[str, object]:
	cache_key = (
		int(args.pred_len),
		int(args.min_history_events),
		None if args.max_history_hours is None else float(args.max_history_hours),
		int(args.anchor_stride_events),
	)
	cache = getattr(protocol, "_online_schedule_metadata_cache", {})
	if cache_key not in cache:
		dataset = PhysionetOnlineRollingDataset(
			protocol=protocol,
			split="test",
			pred_len=args.pred_len,
			label_delay_time=0.0,
			min_history_events=args.min_history_events,
			max_history_hours=args.max_history_hours,
			anchor_stride_events=args.anchor_stride_events,
		)
		manifest = dataset.evaluation_manifest()
		anchor_hash, target_hash = evaluation_manifest_hashes(manifest)
		cache[cache_key] = {
			"prediction_anchor_count": len(manifest),
			"anchor_schedule_hash": anchor_hash,
			"target_schedule_hash": target_hash,
		}
		setattr(protocol, "_online_schedule_metadata_cache", cache)
	return dict(cache[cache_key])


def collate_physionet_online_rolling(
	batch: List[Dict[str, torch.Tensor | str]],
	seq_len_max_irr: int,
	pred_len_max_irr: int,
) -> Dict[str, torch.Tensor | List[str]]:
	base = collate_physionet_p12_eventflow(
		batch=batch,  # type: ignore[arg-type]
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
	)
	for key in ("record_id", "patient_order", "event_index"):
		base[key] = torch.stack([sample[key] for sample in batch])  # type: ignore[index]
	for key in ("stream_time", "target_stream_time", "label_available_stream_time"):
		base[key] = torch.stack([sample[key] for sample in batch]).float()  # type: ignore[index]
	return base


def _online_lengths(
	protocol: PhysionetP12EventFlowProtocol,
	pred_len: int,
	label_delay_time: float,
	min_history_events: int,
	max_history_hours: Optional[float],
	anchor_stride_events: int,
) -> tuple[int, int]:
	max_history = 1
	max_target = 1
	for split in ("train", "val", "test"):
		dataset = PhysionetOnlineRollingDataset(
			protocol=protocol,
			split=split,
			pred_len=pred_len,
			label_delay_time=label_delay_time,
			min_history_events=min_history_events,
			max_history_hours=max_history_hours,
			anchor_stride_events=anchor_stride_events,
		)
		max_history = max(max_history, dataset.max_history_length)
		max_target = max(max_target, dataset.max_target_length)
	return max_history, max_target


def _make_rolling_dataset(args: argparse.Namespace, protocol: PhysionetP12EventFlowProtocol, split: str) -> PhysionetOnlineRollingDataset:
	return PhysionetOnlineRollingDataset(
		protocol=protocol,
		split=split,
		pred_len=args.pred_len,
		label_delay_time=args.label_delay_time,
		min_history_events=args.min_history_events,
		max_history_hours=args.max_history_hours,
		anchor_stride_events=args.anchor_stride_events,
	)


def _make_loader(
	dataset: PhysionetOnlineRollingDataset,
	batch_size: int,
	shuffle: bool,
	seed: int,
	num_workers: int,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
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
		collate_fn=lambda batch: collate_physionet_online_rolling(
			batch=batch,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
		),
		pin_memory=torch.cuda.is_available(),
	)


def _clone_batch_cpu(batch: Dict[str, object]) -> Dict[str, torch.Tensor]:
	clone: Dict[str, torch.Tensor] = {}
	for key, value in batch.items():
		if isinstance(value, torch.Tensor):
			clone[key] = value.detach().cpu().clone()
	return clone


def _per_sample_masked_mse(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
	mask = mask.float()
	numerator = ((pred - true) ** 2 * mask).sum(dim=(1, 2))
	denominator = mask.sum(dim=(1, 2)).clamp_min(1.0)
	return numerator / denominator


class PhysionetStreamingEvaluator:
	def __init__(
		self,
		adapter: PhysionetBaselineAdapter,
		device: torch.device,
		online_lr: Optional[float] = None,
	) -> None:
		self.adapter = adapter
		self.device = device
		self.optimizer = torch.optim.Adam(adapter.parameters(), lr=float(online_lr)) if online_lr is not None else None
		self.pending: List[PendingTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _update(self, record: PendingTarget) -> None:
		if self.optimizer is None or record.replay_mask.sum().item() <= 0:
			return
		batch = _to_device(record.batch, self.device)
		replay_mask = record.replay_mask.to(device=self.device)
		self.adapter.train()
		self.optimizer.zero_grad(set_to_none=True)
		output = self.adapter(batch)
		loss = masked_mse_loss(output["pred"], output["true"], replay_mask)
		if not torch.isfinite(loss):
			raise FloatingPointError(f"{self.adapter.method} online update produced non-finite loss")
		loss.backward()
		for name, parameter in self.adapter.named_parameters():
			if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
				raise FloatingPointError(f"{self.adapter.method} produced non-finite online gradient in {name}")
		torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=1.0)
		self.optimizer.step()
		self.online_updates += 1

	def _record_feedback(self, record: PendingTarget, allow_updates: bool) -> None:
		batch_mse, batch_mae, batch_count = masked_metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += batch_mse
		self.mae_sum += batch_mae
		self.count += batch_count
		self.feedback_steps += 1
		if allow_updates:
			self._update(record)

	def _reveal(self, current_time: float, allow_updates: bool) -> None:
		revealed = [item for item in self.pending if item.label_available_time <= current_time]
		self.pending = [item for item in self.pending if item.label_available_time > current_time]
		revealed.sort(key=lambda item: item.label_available_time)
		for item in revealed:
			self._record_feedback(item, allow_updates=allow_updates)

	def process_batch(
		self,
		batch: Dict[str, torch.Tensor],
		label_delay_time: float,
		reveal_feedback: bool = True,
	) -> None:
		batch = _to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output = self.adapter(batch)
		current_time = float(batch["stream_time"][0].detach().cpu().item())
		label_available_time = float(batch["label_available_stream_time"][0].detach().cpu().item())
		self.pending.append(
			PendingTarget(
				prediction_id=(
					f"patient-{int(batch['record_id'][0].detach().cpu().item())}-"
					f"event-{int(batch['event_index'][0].detach().cpu().item())}"
				),
				label_available_time=label_available_time,
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=output["mask"].detach().cpu(),
				replay_mask=output["mask"].detach().cpu(),
				batch=_clone_batch_cpu(batch),
			)
		)
		self.prediction_steps += 1
		if reveal_feedback:
			self._reveal(current_time=current_time, allow_updates=True)

	def advance_time(self, current_time: float, allow_updates: bool = True) -> None:
		self._reveal(float(current_time), allow_updates=allow_updates)

	def end_stream(self, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending:
			raise RuntimeError(f"patient stream ended with {len(self.pending)} pending target(s)")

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


class UnderCaliPhysionetAdapter(nn.Module):
	def __init__(
		self,
		method: str,
		source: PhysionetBaselineAdapter,
		uncertainty_estimator: nn.Module,
		calibration: nn.Module,
		config: SimpleNamespace,
		device: torch.device,
	) -> None:
		super().__init__()
		self.method = method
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
		seq_len = int(getattr(self.config, "seq_len", batch["x"].shape[1]))
		return _adapter_batch_for_under_cali(batch, seq_len)

	def _history_valid_mask(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		seq_len = int(batch["x"].shape[1])
		history_length = batch["history_length"].long().to(device=batch["x"].device)
		valid = torch.arange(seq_len, device=batch["x"].device).unsqueeze(0) < history_length.unsqueeze(1)
		return valid.to(dtype=batch["x"].dtype).unsqueeze(-1)

	def _zero_history_padding(self, batch: Dict[str, torch.Tensor], value: torch.Tensor) -> torch.Tensor:
		return torch.where(self._history_valid_mask(batch) > 0.0, value, torch.zeros_like(value))

	def _batch_with_value(self, batch: Dict[str, torch.Tensor], value: torch.Tensor) -> Dict[str, torch.Tensor]:
		changed = dict(batch)
		changed["x"] = value
		return changed

	def _source_predict(self, batch: Dict[str, torch.Tensor], value: torch.Tensor) -> torch.Tensor:
		self.source.eval()
		with torch.set_grad_enabled(value.requires_grad):
			output = self.source(self._batch_with_value(batch, value))
		return torch.nan_to_num(output["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)

	def _predict_with_uncertainty(self, batch: Dict[str, torch.Tensor]) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
		batch = self._prepare_batch(batch)
		x = torch.nan_to_num(batch["x"]).float()
		true = torch.nan_to_num(batch["target"]).float()
		mask = (torch.nan_to_num(batch["target_mask"]).float() * batch["target_valid_mask"].unsqueeze(-1).float()).clamp(0.0, 1.0)
		with torch.no_grad():
			reliable_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(x)
			reliable_x = self._zero_history_padding(batch, reliable_x)
			reliable_pred = self._source_predict(batch, reliable_x)
			reliable_pred = self.adaptive_GDC_calibration.expert_reliable.output_calibration(reliable_pred)
			uncertainty = self.uncertainty_estimator(x, reliable_pred)
		calibrated_x, _, _ = self.adaptive_GDC_calibration.input_calibration(x, uncertainty)
		calibrated_x = self._zero_history_padding(batch, calibrated_x)
		source_pred = self._source_predict(batch, calibrated_x)
		pred, _ = self.adaptive_GDC_calibration.output_calibration(source_pred, uncertainty)
		pred = torch.nan_to_num(pred.float(), nan=0.0, posinf=0.0, neginf=0.0)
		return {"pred": pred, "true": true, "mask": mask}, uncertainty.detach()

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		output, _ = self._predict_with_uncertainty(batch)
		return output

	def predict_for_stream(
		self,
		batch: Dict[str, torch.Tensor],
	) -> tuple[Dict[str, torch.Tensor], UnderCaliRoutingDecision]:
		output, uncertainty = self._predict_with_uncertainty(batch)
		adaptation_trigger = self._should_trigger_adaptation(uncertainty)
		allocation_threshold = float(self.adaptive_GDC_calibration.get_adaptive_threshold())
		decision = UnderCaliRoutingDecision(
			uncertainty=uncertainty.detach().cpu().clone(),
			reliable_mask=(uncertainty < allocation_threshold).detach().cpu().bool().clone(),
			adaptation_trigger=bool(adaptation_trigger),
			allocation_threshold=allocation_threshold,
		)
		return output, decision

	def _should_trigger_adaptation(self, uncertainty_scores: torch.Tensor) -> bool:
		u = uncertainty_scores.detach().cpu().flatten()
		avg = u.mean().item()
		var = u.var(unbiased=False).item()
		if self._trg_ema_mean is None:
			self._trg_ema_mean = avg
			self._trg_ema_var = var
		else:
			alpha = self._trg_ema_alpha
			self._trg_ema_mean = (1.0 - alpha) * self._trg_ema_mean + alpha * avg
			self._trg_ema_var = (1.0 - alpha) * float(self._trg_ema_var) + alpha * var
		threshold = float(self._trg_ema_mean) + self._trg_std_k * math.sqrt(max(float(self._trg_ema_var), 1e-12))
		return (avg > threshold) or (u.max().item() > threshold)

	def _update_expert(
		self,
		expert: nn.Module,
		optimizer: torch.optim.Optimizer,
		batch: Dict[str, torch.Tensor],
		replay_mask: torch.Tensor,
	) -> Optional[float]:
		if replay_mask.sum().item() <= 0:
			return None
		x = torch.nan_to_num(batch["x"]).float()
		true = torch.nan_to_num(batch["target"]).float()
		total = 0.0
		expert.train()
		for _ in range(int(self.config.adapt_inner_steps)):
			optimizer.zero_grad(set_to_none=True)
			calibrated_x = expert.input_calibration(x)
			calibrated_x = self._zero_history_padding(batch, calibrated_x)
			source_pred = self._source_predict(batch, calibrated_x)
			pred = expert.output_calibration(source_pred)
			loss = masked_mse_loss(pred, true, replay_mask)
			if not torch.isfinite(loss):
				raise FloatingPointError(f"{self.method} expert update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(expert.parameters(), max_norm=1.0)
			optimizer.step()
			total += float(loss.detach().cpu().item())
		expert.eval()
		return total / float(self.config.adapt_inner_steps)

	def _update_uncertainty_estimator(self, batch: Dict[str, torch.Tensor], replay_mask: torch.Tensor) -> Optional[float]:
		if replay_mask.sum().item() <= 0:
			return None
		x = torch.nan_to_num(batch["x"]).float()
		total = 0.0
		self.uncertainty_estimator.train()
		for _ in range(int(self.config.adapt_inner_steps)):
			self.ue_optimizer.zero_grad(set_to_none=True)
			with torch.no_grad():
				calibrated_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(x)
				calibrated_x = self._zero_history_padding(batch, calibrated_x)
				source_pred = self._source_predict(batch, calibrated_x)
				pred = self.adaptive_GDC_calibration.expert_reliable.output_calibration(source_pred)
				true_errors = _per_sample_masked_mse(pred, torch.nan_to_num(batch["target"]).float(), replay_mask)
				denom = (self.uncertainty_estimator.error_max - self.uncertainty_estimator.error_min).clamp_min(1e-8)
				true_errors = ((true_errors - self.uncertainty_estimator.error_min) / denom).clamp(0.0, 1.0)
			estimated = self.uncertainty_estimator(x.detach(), pred.detach())
			loss = torch.nn.functional.l1_loss(estimated, true_errors)
			if not torch.isfinite(loss):
				raise FloatingPointError(f"{self.method} UE update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.uncertainty_estimator.parameters(), max_norm=1.0)
			self.ue_optimizer.step()
			total += float(loss.detach().cpu().item())
		self.uncertainty_estimator.eval()
		return total / float(self.config.adapt_inner_steps)

	def adapt_with_routing_decision(
		self,
		batch: Dict[str, torch.Tensor],
		replay_mask: torch.Tensor,
		decision: UnderCaliRoutingDecision,
	) -> bool:
		if not isinstance(decision, UnderCaliRoutingDecision):
			raise TypeError("decision must be an UnderCaliRoutingDecision")
		if not decision.adaptation_trigger:
			return False
		if decision.reliable_mask.numel() != 1:
			raise ValueError("strict PhysioNet streaming requires one route per feedback")
		batch = _to_device(batch, self.device)
		batch = self._prepare_batch(batch)
		replay_mask = replay_mask.to(device=self.device)
		use_reliable = bool(decision.reliable_mask.flatten()[0].item())
		if use_reliable:
			self._update_expert(
				self.adaptive_GDC_calibration.expert_reliable,
				self.reliable_expert_optimizer,
				batch,
				replay_mask,
			)
			self._update_uncertainty_estimator(batch, replay_mask)
		else:
			self._update_expert(
				self.adaptive_GDC_calibration.expert_unreliable,
				self.unreliable_expert_optimizer,
				batch,
				replay_mask,
			)
		self.online_updates += 1
		return True

class UnderCaliPhysionetStreamingEvaluator:
	def __init__(self, adapter: UnderCaliPhysionetAdapter, device: torch.device) -> None:
		self.adapter = adapter
		self.device = device
		self.pending: List[PendingTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _record_feedback(self, record: PendingTarget, allow_updates: bool) -> None:
		batch_mse, batch_mae, batch_count = masked_metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += batch_mse
		self.mae_sum += batch_mae
		self.count += batch_count
		self.feedback_steps += 1
		if allow_updates and record.replay_mask.sum().item() > 0:
			if record.routing_decision is None:
				raise RuntimeError("PhysioNet Under-Cali feedback is missing its prediction-time route")
			if self.adapter.adapt_with_routing_decision(
				record.batch,
				record.replay_mask,
				record.routing_decision,
			):
				self.online_updates += 1

	def _reveal(self, current_time: float, allow_updates: bool) -> None:
		revealed = [item for item in self.pending if item.label_available_time <= current_time]
		self.pending = [item for item in self.pending if item.label_available_time > current_time]
		revealed.sort(key=lambda item: item.label_available_time)
		for item in revealed:
			self._record_feedback(item, allow_updates=allow_updates)

	def process_batch(self, batch: Dict[str, torch.Tensor], reveal_feedback: bool = True) -> None:
		batch = _to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output, routing_decision = self.adapter.predict_for_stream(batch)
		current_time = float(batch["stream_time"][0].detach().cpu().item())
		label_available_time = float(batch["label_available_stream_time"][0].detach().cpu().item())
		self.pending.append(
			PendingTarget(
				prediction_id=(
					f"patient-{int(batch['record_id'][0].detach().cpu().item())}-"
					f"event-{int(batch['event_index'][0].detach().cpu().item())}"
				),
				label_available_time=label_available_time,
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=output["mask"].detach().cpu(),
				replay_mask=output["mask"].detach().cpu(),
				batch=_clone_batch_cpu(batch),
				routing_decision=routing_decision,
			)
		)
		self.prediction_steps += 1
		if reveal_feedback:
			self._reveal(current_time=current_time, allow_updates=True)

	def advance_time(self, current_time: float, allow_updates: bool = True) -> None:
		self._reveal(float(current_time), allow_updates=allow_updates)

	def end_stream(self, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending:
			raise RuntimeError(f"patient stream ended with {len(self.pending)} pending target(s)")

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


def evaluate_stream(
	adapter: PhysionetBaselineAdapter,
	loader: DataLoader,
	device: torch.device,
	online_lr: Optional[float] = None,
	show_progress: bool = True,
	description: str = "stream",
) -> Dict[str, float | int]:
	evaluator = PhysionetStreamingEvaluator(adapter=adapter, device=device, online_lr=online_lr)
	dataset = loader.dataset
	if not isinstance(dataset, PhysionetOnlineRollingDataset):
		raise TypeError("PhysioNet stream loader must wrap PhysionetOnlineRollingDataset")
	actual_anchor_ids: List[str] = []
	for tick in tqdm(dataset.iter_stream_clock(), desc=description, unit="event", leave=False, disable=not show_progress):
		if tick.sample_index is not None:
			batch = loader.collate_fn([dataset[tick.sample_index]])
			prediction_id = (
				f"patient-{int(batch['record_id'][0].item())}-event-{int(batch['event_index'][0].item())}"
			)
			evaluator.process_batch(batch, label_delay_time=0.0, reveal_feedback=False)
			actual_anchor_ids.append(prediction_id)
		evaluator.advance_time(tick.stream_time)
		if tick.is_record_end:
			evaluator.end_stream(require_pending_empty=True)
	expected_manifest = dataset.evaluation_manifest()
	expected_anchor_ids = [str(entry["anchor_id"]) for entry in expected_manifest]
	if actual_anchor_ids != expected_anchor_ids:
		raise RuntimeError("PhysioNet static evaluation manifest does not match the scheduled anchors")
	anchor_hash, target_hash = evaluation_manifest_hashes(expected_manifest)
	result = evaluator.result()
	result.update(
		{
			"prediction_anchor_count": len(actual_anchor_ids),
			"anchor_schedule_hash": anchor_hash,
			"target_schedule_hash": target_hash,
		}
	)
	return result


def evaluate_under_cali_stream(
	adapter: UnderCaliPhysionetAdapter,
	loader: DataLoader,
	device: torch.device,
	show_progress: bool = True,
	description: str = "under-cali stream",
) -> Dict[str, float | int]:
	evaluator = UnderCaliPhysionetStreamingEvaluator(adapter=adapter, device=device)
	dataset = loader.dataset
	if not isinstance(dataset, PhysionetOnlineRollingDataset):
		raise TypeError("PhysioNet stream loader must wrap PhysionetOnlineRollingDataset")
	actual_anchor_ids: List[str] = []
	for tick in tqdm(dataset.iter_stream_clock(), desc=description, unit="event", leave=False, disable=not show_progress):
		if tick.sample_index is not None:
			batch = loader.collate_fn([dataset[tick.sample_index]])
			prediction_id = (
				f"patient-{int(batch['record_id'][0].item())}-event-{int(batch['event_index'][0].item())}"
			)
			evaluator.process_batch(batch, reveal_feedback=False)
			actual_anchor_ids.append(prediction_id)
		evaluator.advance_time(tick.stream_time)
		if tick.is_record_end:
			evaluator.end_stream(require_pending_empty=True)
	expected_manifest = dataset.evaluation_manifest()
	expected_anchor_ids = [str(entry["anchor_id"]) for entry in expected_manifest]
	if actual_anchor_ids != expected_anchor_ids:
		raise RuntimeError("PhysioNet Under-Cali evaluation manifest does not match the scheduled anchors")
	anchor_hash, target_hash = evaluation_manifest_hashes(expected_manifest)
	result = evaluator.result()
	result.update(
		{
			"prediction_anchor_count": len(actual_anchor_ids),
			"anchor_schedule_hash": anchor_hash,
			"target_schedule_hash": target_hash,
		}
	)
	return result


def _build_source_adapter(
	method: str,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	device: torch.device,
	learning_rate: float,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
) -> tuple[PhysionetBaselineAdapter, Dict[str, object]]:
	return build_baseline_adapter(
		method=method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=seq_len_max_irr,
		pred_len=args.pred_len,
		pred_len_max_irr=pred_len_max_irr,
		batch_size=args.batch_size,
		learning_rate=learning_rate,
		device=device,
		reference_spec=_reference_adapter_spec(method),
	)


def _load_source_adapter(
	method: str,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	device: torch.device,
	learning_rate: float,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	checkpoint_path: Path,
) -> tuple[PhysionetBaselineAdapter, Dict[str, object], Dict[str, object]]:
	adapter, hyperparams = _build_source_adapter(
		method=method,
		protocol=protocol,
		args=args,
		device=device,
		learning_rate=learning_rate,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
	)
	payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
	state_dict = payload.get("state_dict")
	if not isinstance(state_dict, dict):
		raise TypeError(f"{checkpoint_path} missing state_dict")
	adapter.load_state_dict({key: value.to(device=device) for key, value in state_dict.items()})
	return adapter, hyperparams, payload


def _save_source_checkpoint(
	path: Path,
	adapter: PhysionetBaselineAdapter,
	hyperparams: Dict[str, object],
	learning_rate: float,
	train_info: Dict[str, float | int],
	parameter_count: int,
	trainable_parameter_count: int,
	method: str,
	seed: int,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	selection_complete: bool,
) -> None:
	_save_checkpoint(
		path,
		{
			"state_dict": {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()},
			"hyperparams": hyperparams,
			"learning_rate": float(learning_rate),
			"train_info": train_info,
			"parameter_count": int(parameter_count),
			"trainable_parameter_count": int(trainable_parameter_count),
			**_source_checkpoint_metadata(
				method=method,
				seed=seed,
				protocol=protocol,
				args=args,
				seq_len_max_irr=seq_len_max_irr,
				pred_len_max_irr=pred_len_max_irr,
				selection_complete=selection_complete,
			),
		},
	)


def _run_static_source(
	method: str,
	protocol: PhysionetP12EventFlowProtocol,
	datasets: Dict[str, PhysionetOnlineRollingDataset],
	loaders: Dict[str, DataLoader],
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[float, Path, Dict[str, object]]:
	checkpoint_path = _checkpoint_path(args, method, seed)

	def write_static_test(
		learning_rate: float,
		hyperparams: Dict[str, object],
		payload: Dict[str, object],
	) -> None:
		if _success_row_exists(rows, "test_result", method, seed, offline_lr=learning_rate, online_mode="static"):
			return
		adapter, built_hyperparams, loaded_payload = _load_source_adapter(
			method=method,
			protocol=protocol,
			args=args,
			device=device,
			learning_rate=learning_rate,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			checkpoint_path=checkpoint_path,
		)
		metrics = evaluate_stream(
			adapter=adapter,
			loader=loaders["test_stream"],
			device=device,
			online_lr=None,
			show_progress=not args.no_progress,
			description=f"test stream {method}",
		)
		parameter_count = int(loaded_payload.get("parameter_count", _count_parameters(adapter)[0]))
		trainable_parameter_count = int(
			loaded_payload.get("trainable_parameter_count", _count_parameters(adapter)[1])
		)
		row = _metadata_row(
			protocol=protocol,
			method=method,
			backbone=method,
			seed=seed,
			args=args,
			model_hyperparams=hyperparams or built_hyperparams,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=str(checkpoint_path),
			checkpoint_path=str(checkpoint_path),
		)
		row.update(
			{
				"row_type": "test_result",
				"offline_lr": _lr_key(learning_rate),
				"online_mode": "static",
				"is_best": 1,
				"test_mse": float(metrics["mse"]),
				"test_mae": float(metrics["mae"]),
				"num_eval": int(metrics["num_eval"]),
				"prediction_anchor_count": int(metrics["prediction_anchor_count"]),
				"anchor_schedule_hash": str(metrics["anchor_schedule_hash"]),
				"target_schedule_hash": str(metrics["target_schedule_hash"]),
				"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
			}
		)
		_append_row(path, row)
		rows.append(row)

	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
		selection_complete = _validate_source_checkpoint_metadata(
			payload=payload,
			method=method,
			seed=seed,
			protocol=protocol,
			args=args,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			path=checkpoint_path,
		)
		if selection_complete:
			try:
				best_lr = float(payload["learning_rate"])
			except (KeyError, TypeError, ValueError) as error:
				raise ValueError(f"{checkpoint_path} is missing a valid learning_rate") from error
			adapter, built_hyperparams, payload = _load_source_adapter(
				method=method,
				protocol=protocol,
				args=args,
				device=torch.device("cpu"),
				learning_rate=best_lr,
				seq_len_max_irr=seq_len_max_irr,
				pred_len_max_irr=pred_len_max_irr,
				checkpoint_path=checkpoint_path,
			)
			hyperparams = dict(payload.get("hyperparams", built_hyperparams))
			parameter_count = int(payload.get("parameter_count", _count_parameters(adapter)[0]))
			trainable_parameter_count = int(
				payload.get("trainable_parameter_count", _count_parameters(adapter)[1])
			)
			if not _success_row_exists(rows, "offline_best", method, seed, offline_lr=best_lr):
				train_info = dict(payload.get("train_info", {}))
				best_val_mse = train_info.get("best_val_mse", payload.get("best_val_mse", ""))
				row = _metadata_row(
					protocol=protocol,
					method=method,
					backbone=method,
					seed=seed,
					args=args,
					model_hyperparams={**hyperparams, "reused_source_checkpoint": True},
					parameter_count=parameter_count,
					trainable_parameter_count=trainable_parameter_count,
					source_checkpoint=str(checkpoint_path),
					checkpoint_path=str(checkpoint_path),
				)
				row.update(
					{
						"row_type": "offline_best",
						"offline_lr": _lr_key(best_lr),
						"online_mode": "static",
						"is_best": 1,
						"val_mse": best_val_mse,
						"best_val_mse": best_val_mse,
						"epochs_trained": train_info.get("epochs_trained", ""),
						"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
					}
				)
				_append_row(path, row)
				rows.append(row)
			write_static_test(best_lr, hyperparams, payload)
			return best_lr, checkpoint_path, hyperparams

	existing_candidates = _candidate_rows(rows, "offline_lr_candidate", method, seed)
	best_val = min((float(row["val_mse"]) for row in existing_candidates), default=float("inf"))
	for learning_rate in args.offline_learning_rates:
		if _success_row_exists(rows, "offline_lr_candidate", method, seed, offline_lr=learning_rate):
			continue
		_set_seed(seed)
		hyperparams: Dict[str, object] = {}
		parameter_count: int | str = ""
		trainable_parameter_count: int | str = ""
		try:
			adapter, hyperparams = _build_source_adapter(
				method=method,
				protocol=protocol,
				args=args,
				device=device,
				learning_rate=learning_rate,
				seq_len_max_irr=seq_len_max_irr,
				pred_len_max_irr=pred_len_max_irr,
			)
			parameter_count, trainable_parameter_count = _count_parameters(adapter)
			train_info = train_baseline(
				adapter=adapter,
				train_loader=loaders["train"],
				val_loader=loaders["val"],
				device=device,
				epochs=args.epochs,
				patience=args.patience,
				learning_rate=learning_rate,
				train_steps=args.train_steps,
				show_progress=not args.no_progress,
			)
			val_metrics = evaluate_baseline(
				adapter=adapter,
				loader=loaders["val"],
				device=device,
				description=f"val {method}",
				show_progress=not args.no_progress,
			)
			row = _metadata_row(
				protocol=protocol,
				method=method,
				backbone=method,
				seed=seed,
				args=args,
				model_hyperparams=hyperparams,
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				checkpoint_path=str(checkpoint_path),
			)
			row.update(
				{
					"row_type": "offline_lr_candidate",
					"offline_lr": _lr_key(learning_rate),
					"online_mode": "static",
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
			if float(val_metrics["mse"]) < best_val:
				best_val = float(val_metrics["mse"])
				_save_source_checkpoint(
					checkpoint_path,
					adapter=adapter,
					hyperparams=hyperparams,
					learning_rate=learning_rate,
					train_info=train_info,
					parameter_count=parameter_count,
					trainable_parameter_count=trainable_parameter_count,
					method=method,
					seed=seed,
					protocol=protocol,
					args=args,
					seq_len_max_irr=seq_len_max_irr,
					pred_len_max_irr=pred_len_max_irr,
					selection_complete=False,
				)
		except (FloatingPointError, RuntimeError, ValueError) as error:
			row = _candidate_error_row(
				protocol=protocol,
				method=method,
				backbone=method,
				seed=seed,
				args=args,
				error=error,
				offline_lr=learning_rate,
				online_mode="static",
				model_hyperparams=hyperparams,
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				checkpoint_path=str(checkpoint_path),
			)
			_append_row(path, row)
			rows.append(row)
			continue
	best_lr = _select_best_lr(rows, "offline_lr_candidate", method, seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError(f"no successful LR candidate for {method}")
	candidate = min(
		[row for row in _candidate_rows(rows, "offline_lr_candidate", method, seed) if _lr_key(row["offline_lr"]) == _lr_key(best_lr)],
		key=lambda row: float(row["val_mse"]),
	)
	checkpoint_lr: Optional[float] = None
	checkpoint_payload: Optional[Dict[str, object]] = None
	if checkpoint_path.exists():
		checkpoint_payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
		_validate_source_checkpoint_metadata(
			payload=checkpoint_payload,
			method=method,
			seed=seed,
			protocol=protocol,
			args=args,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			path=checkpoint_path,
		)
		try:
			checkpoint_lr = float(checkpoint_payload["learning_rate"])
		except (KeyError, TypeError, ValueError):
			checkpoint_lr = None
	if checkpoint_payload is None or _lr_key(checkpoint_lr) != _lr_key(best_lr):
		_set_seed(seed)
		adapter, hyperparams = _build_source_adapter(
			method=method,
			protocol=protocol,
			args=args,
			device=device,
			learning_rate=best_lr,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
		)
		parameter_count, trainable_parameter_count = _count_parameters(adapter)
		train_info = train_baseline(
			adapter=adapter,
			train_loader=loaders["train"],
			val_loader=loaders["val"],
			device=device,
			epochs=args.epochs,
			patience=args.patience,
			learning_rate=best_lr,
			train_steps=args.train_steps,
			show_progress=not args.no_progress,
		)
		_save_source_checkpoint(
			checkpoint_path,
			adapter=adapter,
			hyperparams=hyperparams,
			learning_rate=best_lr,
			train_info=train_info,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			method=method,
			seed=seed,
			protocol=protocol,
			args=args,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			selection_complete=True,
		)
	else:
		checkpoint_payload.update(
			_source_checkpoint_metadata(
				method=method,
				seed=seed,
				protocol=protocol,
				args=args,
				seq_len_max_irr=seq_len_max_irr,
				pred_len_max_irr=pred_len_max_irr,
				selection_complete=True,
			)
		)
		_save_checkpoint(checkpoint_path, checkpoint_payload)
	if not _success_row_exists(rows, "offline_best", method, seed, offline_lr=best_lr):
		best_row = _best_row_from_candidate(candidate, "offline_best")
		best_row["checkpoint_path"] = str(checkpoint_path)
		_append_row(path, best_row)
		rows.append(best_row)
	payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
	hyperparams = dict(payload.get("hyperparams", {}))
	write_static_test(best_lr, hyperparams, payload)
	return best_lr, checkpoint_path, hyperparams


def _collect_ue_data(
	source: PhysionetBaselineAdapter,
	loader: DataLoader,
	device: torch.device,
	max_batches: Optional[int],
	show_progress: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	source.eval()
	source_seq_len = int(source.config.seq_len_max_irr)
	inputs: List[torch.Tensor] = []
	preds: List[torch.Tensor] = []
	errors: List[torch.Tensor] = []
	with torch.no_grad():
		for batch_index, batch in enumerate(tqdm(loader, desc="collect Under-Cali UE", unit="batch", leave=False, disable=not show_progress)):
			if max_batches is not None and batch_index >= max_batches:
				break
			batch = _to_device(batch, device)
			prepared_batch = _adapter_batch_for_under_cali(batch, source_seq_len)
			output = source(prepared_batch)
			inputs.append(torch.nan_to_num(prepared_batch["x"]).detach().cpu())
			preds.append(output["pred"].detach().cpu())
			errors.append(_per_sample_masked_mse(output["pred"], output["true"], output["mask"]).detach().cpu())
	if not inputs:
		raise RuntimeError("no data collected for Under-Cali uncertainty estimator")
	return torch.cat(inputs, dim=0), torch.cat(preds, dim=0), torch.cat(errors, dim=0)


def train_under_cali_uncertainty_estimator(
	method: str,
	backbone: str,
	protocol: PhysionetP12EventFlowProtocol,
	loaders: Dict[str, DataLoader],
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	source_lr: float,
	source_checkpoint: Path,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	rows: List[Dict[str, object]],
	path: Path,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object], Path]:
	checkpoint_path = _checkpoint_path(args, method, seed, suffix="ue_best")
	classes = import_under_cali_classes()
	ue_seq_len = _effective_source_seq_len(backbone, seq_len_max_irr)
	if checkpoint_path.exists():
		payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
		_validate_under_cali_ue_checkpoint_metadata(
			payload=payload,
			method=method,
			backbone=backbone,
			seed=seed,
			protocol=protocol,
			args=args,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			path=checkpoint_path,
		)
		state_dict = payload.get("state_dict")
		if not isinstance(state_dict, dict):
			raise TypeError(f"{checkpoint_path} missing state_dict")
		validation_ue = classes["OfflineUncertaintyEstimator"](
			seq_len=ue_seq_len,
			pred_len=pred_len_max_irr,
			enc_in=protocol.input_dim,
			hidden_dim=args.uncertainty_hidden_dim,
		)
		validation_ue.load_state_dict(state_dict, strict=True)
		hyperparams = dict(payload.get("hyperparams", {}))
		best_val_loss = float(payload.get("best_val_mse", "nan"))
		if not math.isfinite(best_val_loss):
			raise ValueError(f"{checkpoint_path} is missing a finite best_val_mse")
		epochs_trained = int(payload.get("epochs_trained", 0))
		parameter_count, trainable_parameter_count = _count_parameters(validation_ue)
		for row_type in ("uncertainty_candidate", "uncertainty_best"):
			if _success_row_exists(
				rows,
				row_type,
				method,
				seed,
				offline_lr=source_lr,
				online_mode="under_cali_ue_offline",
			):
				continue
			row = _metadata_row(
				protocol=protocol,
				method=method,
				backbone=backbone,
				seed=seed,
				args=args,
				model_hyperparams={**hyperparams, "reused_uncertainty_checkpoint": True},
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				source_checkpoint=str(source_checkpoint),
				uncertainty_checkpoint=str(checkpoint_path),
				checkpoint_path=str(checkpoint_path),
			)
			row.update(
				{
					"row_type": row_type,
					"offline_lr": _lr_key(source_lr),
					"uncertainty_lr": _lr_key(args.uncertainty_learning_rate),
					"online_mode": "under_cali_ue_offline",
					"is_best": 1 if row_type == "uncertainty_best" else 0,
					"val_mse": best_val_loss,
					"epochs_trained": epochs_trained,
					"best_val_mse": best_val_loss,
				}
			)
			_append_row(path, row)
			rows.append(row)
		return {key: value.detach().cpu().clone() for key, value in state_dict.items()}, hyperparams, checkpoint_path
	source, _, _ = _load_source_adapter(
		method=backbone,
		protocol=protocol,
		args=args,
		device=device,
		learning_rate=source_lr,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
		checkpoint_path=source_checkpoint,
	)
	for parameter in source.parameters():
		parameter.requires_grad_(False)
	source.eval()
	max_batches = args.train_steps if args.train_steps is not None else None
	train_x, train_pred, train_error = _collect_ue_data(source, loaders["train"], device, max_batches, not args.no_progress)
	val_x, val_pred, val_error = _collect_ue_data(source, loaders["val"], device, max_batches, not args.no_progress)
	error_min = train_error.min()
	error_max = train_error.max()
	train_error = ((train_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	val_error = ((val_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=ue_seq_len,
		pred_len=pred_len_max_irr,
		enc_in=protocol.input_dim,
		hidden_dim=args.uncertainty_hidden_dim,
	).to(device=device)
	uncertainty_estimator.error_min.data = error_min.to(device=device)
	uncertainty_estimator.error_max.data = error_max.to(device=device)
	parameter_count, trainable_parameter_count = _count_parameters(uncertainty_estimator)
	optimizer = torch.optim.Adam(uncertainty_estimator.parameters(), lr=args.uncertainty_learning_rate)
	train_tensor_loader = DataLoader(TensorDataset(train_x, train_pred, train_error), batch_size=args.batch_size, shuffle=True)
	val_tensor_loader = DataLoader(TensorDataset(val_x, val_pred, val_error), batch_size=args.batch_size, shuffle=False)
	best_state: Optional[Dict[str, torch.Tensor]] = None
	best_val_loss = float("inf")
	stale_epochs = 0
	epochs_trained = 0
	for epoch in range(1, int(args.uncertainty_epochs) + 1):
		uncertainty_estimator.train()
		for x_batch, pred_batch, error_batch in train_tensor_loader:
			x_batch = x_batch.to(device=device)
			pred_batch = pred_batch.to(device=device)
			error_batch = error_batch.to(device=device)
			optimizer.zero_grad(set_to_none=True)
			estimated = uncertainty_estimator(x_batch, pred_batch)
			loss = torch.nn.functional.l1_loss(estimated, error_batch)
			if not torch.isfinite(loss):
				raise FloatingPointError(f"{method} UE offline training produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(uncertainty_estimator.parameters(), max_norm=1.0)
			optimizer.step()
		epochs_trained = epoch
		val_loss_sum = 0.0
		val_count = 0
		uncertainty_estimator.eval()
		with torch.no_grad():
			for x_batch, pred_batch, error_batch in val_tensor_loader:
				x_batch = x_batch.to(device=device)
				pred_batch = pred_batch.to(device=device)
				error_batch = error_batch.to(device=device)
				estimated = uncertainty_estimator(x_batch, pred_batch)
				val_loss_sum += float(torch.nn.functional.l1_loss(estimated, error_batch, reduction="sum").detach().cpu().item())
				val_count += int(error_batch.numel())
		val_loss = val_loss_sum / max(val_count, 1)
		if val_loss < best_val_loss:
			best_val_loss = val_loss
			best_state = {key: value.detach().cpu().clone() for key, value in uncertainty_estimator.state_dict().items()}
			stale_epochs = 0
		else:
			stale_epochs += 1
		if args.uncertainty_patience is not None and stale_epochs >= args.uncertainty_patience:
			break
	if best_state is None:
		raise RuntimeError(f"{method} did not produce a valid UE state")
	hyperparams = {
		"uncertainty_hidden_dim": int(args.uncertainty_hidden_dim),
		"uncertainty_lr": float(args.uncertainty_learning_rate),
		"uncertainty_epochs": int(args.uncertainty_epochs),
		"uncertainty_patience": args.uncertainty_patience,
		"source_backbone": backbone,
		"seq_len_max_irr": int(ue_seq_len),
		"reference_adapter": (
			None
			if _reference_adapter_spec(backbone) is None
			else _reference_adapter_spec(backbone).as_hyperparams()
		),
	}
	_save_checkpoint(
		checkpoint_path,
		{
			"state_dict": best_state,
			"hyperparams": hyperparams,
			"parameter_count": parameter_count,
			"trainable_parameter_count": trainable_parameter_count,
			"best_val_mse": best_val_loss,
			"epochs_trained": epochs_trained,
			**_under_cali_ue_checkpoint_metadata(
				method=method,
				backbone=backbone,
				seed=seed,
				protocol=protocol,
				args=args,
				seq_len_max_irr=seq_len_max_irr,
				pred_len_max_irr=pred_len_max_irr,
			),
		},
	)
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		args=args,
		model_hyperparams=hyperparams,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
		source_checkpoint=str(source_checkpoint),
		uncertainty_checkpoint=str(checkpoint_path),
		checkpoint_path=str(checkpoint_path),
	)
	row.update(
		{
			"row_type": "uncertainty_candidate",
			"offline_lr": _lr_key(source_lr),
			"uncertainty_lr": _lr_key(args.uncertainty_learning_rate),
			"online_mode": "under_cali_ue_offline",
			"is_best": 0,
			"val_mse": float(best_val_loss),
			"epochs_trained": int(epochs_trained),
			"best_val_mse": float(best_val_loss),
		}
	)
	_append_row(path, row)
	rows.append(row)
	best_row = dict(row)
	best_row["row_type"] = "uncertainty_best"
	best_row["is_best"] = 1
	_append_row(path, best_row)
	rows.append(best_row)
	return best_state, hyperparams, checkpoint_path


def build_under_cali_physionet_adapter(
	method: str,
	backbone: str,
	protocol: PhysionetP12EventFlowProtocol,
	args: argparse.Namespace,
	device: torch.device,
	source_lr: float,
	source_checkpoint: Path,
	ue_state: Dict[str, torch.Tensor],
	adapt_lr: float,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	tiny: bool = False,
) -> tuple[UnderCaliPhysionetAdapter, Dict[str, object]]:
	source, source_hyperparams, _ = _load_source_adapter(
		method=backbone,
		protocol=protocol,
		args=args,
		device=device,
		learning_rate=source_lr,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
		checkpoint_path=source_checkpoint,
	)
	classes = import_under_cali_classes()
	source_seq_len = int(source.config.seq_len_max_irr)
	config = SimpleNamespace(
		seq_len=source_seq_len,
		seq_len_max_irr=source_seq_len,
		pred_len=pred_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
		enc_in=int(protocol.input_dim),
		cali_hidden_dim=16 if tiny else int(args.cali_hidden_dim),
		uncertainty_hidden_dim=16 if tiny else int(args.uncertainty_hidden_dim),
		cali_var_wise=True,
		adapt_lr=float(adapt_lr),
		ue_adapt_lr=float(adapt_lr) * 0.1,
		adapt_inner_steps=int(args.adapt_inner_steps),
		use_multi_gpu=False,
		_ema_alpha_trigger=0.25,
		_std_k_trigger=0.75,
		_ema_alpha_alloc=0.75,
		_std_k_alloc=0.25,
	)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=source_seq_len,
		pred_len=pred_len_max_irr,
		enc_in=int(protocol.input_dim),
		hidden_dim=int(config.uncertainty_hidden_dim),
	).to(device=device)
	uncertainty_estimator.load_state_dict({key: value.to(device=device) for key, value in ue_state.items()})
	calibration = classes["AdaptiveGDC_Calibration"](
		seq_len=source_seq_len,
		pred_len=pred_len_max_irr,
		n_var=int(protocol.input_dim),
		configs=config,
		hidden_dim=int(config.cali_hidden_dim),
		var_wise=True,
	).to(device=device)
	adapter = UnderCaliPhysionetAdapter(
		method=method,
		source=source,
		uncertainty_estimator=uncertainty_estimator,
		calibration=calibration,
		config=config,
		device=device,
	).to(device=device)
	hyperparams = {
		"source": backbone,
		"source_hyperparams": source_hyperparams,
		"calibrator": "Under-Cali AdaptiveGDC",
		"cali_hidden_dim": int(config.cali_hidden_dim),
		"uncertainty_hidden_dim": int(config.uncertainty_hidden_dim),
		"cali_var_wise": bool(config.cali_var_wise),
		"adapt_inner_steps": int(config.adapt_inner_steps),
		"adapt_lr": float(adapt_lr),
		"ue_adapt_lr": float(config.ue_adapt_lr),
		"seq_len_max_irr": int(source_seq_len),
		"reference_adapter": (
			None
			if _reference_adapter_spec(backbone) is None
			else _reference_adapter_spec(backbone).as_hyperparams()
		),
		"under_cali_update_protocol": UNDER_CALI_UPDATE_PROTOCOL,
	}
	return adapter, hyperparams


def _run_under_cali(
	method: str,
	backbone: str,
	protocol: PhysionetP12EventFlowProtocol,
	loaders: Dict[str, DataLoader],
	seed: int,
	args: argparse.Namespace,
	device: torch.device,
	rows: List[Dict[str, object]],
	path: Path,
	source_lr: float,
	source_checkpoint: Path,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
) -> None:
	ue_state, ue_hyperparams, ue_checkpoint = train_under_cali_uncertainty_estimator(
		method=method,
		backbone=backbone,
		protocol=protocol,
		loaders=loaders,
		seed=seed,
		args=args,
		device=device,
		source_lr=source_lr,
		source_checkpoint=source_checkpoint,
		seq_len_max_irr=seq_len_max_irr,
		pred_len_max_irr=pred_len_max_irr,
		rows=rows,
		path=path,
	)
	best_online_lr = _select_best_lr(rows, "online_lr_candidate", method, seed, "online_lr")
	for adapt_lr in args.online_learning_rates:
		if _success_row_exists(rows, "online_lr_candidate", method, seed, offline_lr=source_lr, online_lr=adapt_lr):
			continue
		adapter, hyperparams = build_under_cali_physionet_adapter(
			method=method,
			backbone=backbone,
			protocol=protocol,
			args=args,
			device=device,
			source_lr=source_lr,
			source_checkpoint=source_checkpoint,
			ue_state=ue_state,
			adapt_lr=adapt_lr,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
		)
		parameter_count, trainable_parameter_count = _count_parameters(adapter)
		metrics = evaluate_under_cali_stream(
			adapter=adapter,
			loader=loaders["val_stream"],
			device=device,
			show_progress=not args.no_progress,
			description=f"val stream {method}",
		)
		row = _metadata_row(
			protocol=protocol,
			method=method,
			backbone=backbone,
			seed=seed,
			args=args,
			model_hyperparams={**hyperparams, "offline_ue": ue_hyperparams},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=str(source_checkpoint),
			uncertainty_checkpoint=str(ue_checkpoint),
		)
		row.update(
			{
				"row_type": "online_lr_candidate",
				"offline_lr": _lr_key(source_lr),
				"online_lr": _lr_key(adapt_lr),
				"uncertainty_lr": _lr_key(float(adapt_lr) * 0.1),
				"online_mode": "under_cali_online",
				"is_best": 0,
				"val_mse": float(metrics["mse"]),
				"val_mae": float(metrics["mae"]),
				"num_eval": int(metrics["num_eval"]),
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
	if not _success_row_exists(rows, "test_result", method, seed, offline_lr=source_lr, online_lr=best_online_lr, online_mode="under_cali_online"):
		adapter, hyperparams = build_under_cali_physionet_adapter(
			method=method,
			backbone=backbone,
			protocol=protocol,
			args=args,
			device=device,
			source_lr=source_lr,
			source_checkpoint=source_checkpoint,
			ue_state=ue_state,
			adapt_lr=best_online_lr,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
		)
		parameter_count, trainable_parameter_count = _count_parameters(adapter)
		metrics = evaluate_under_cali_stream(
			adapter=adapter,
			loader=loaders["test_stream"],
			device=device,
			show_progress=not args.no_progress,
			description=f"test stream {method}",
		)
		row = _metadata_row(
			protocol=protocol,
			method=method,
			backbone=backbone,
			seed=seed,
			args=args,
			model_hyperparams={**hyperparams, "offline_ue": ue_hyperparams},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=str(source_checkpoint),
			uncertainty_checkpoint=str(ue_checkpoint),
		)
		row.update(
			{
				"row_type": "test_result",
				"offline_lr": _lr_key(source_lr),
				"online_lr": _lr_key(best_online_lr),
				"uncertainty_lr": _lr_key(float(best_online_lr) * 0.1),
				"online_mode": "under_cali_online",
				"is_best": 1,
				"test_mse": float(metrics["mse"]),
				"test_mae": float(metrics["mae"]),
				"num_eval": int(metrics["num_eval"]),
			}
		)
		_append_row(path, row)
		rows.append(row)


def _run_eventflow_branch(
	protocol: PhysionetP12EventFlowProtocol,
	seed: int,
	args: argparse.Namespace,
	rows: List[Dict[str, object]],
	path: Path,
) -> None:
	import experiments.eval_physionet_p12_online_continual_eventflow as eventflow_online

	device_obj = _resolve_device(args.device)
	if device_obj.type != "cuda":
		raise RuntimeError("EventFlow requires CUDA/Mamba2; rerun with --device cuda or --skip-eventflow")
	hyperparams = {
		"latent_dim": int(args.latent_dim),
		"token_dim": int(args.token_dim),
		"memory_dim": int(args.memory_dim),
		"observer_hidden_dim": int(args.observer_hidden_dim),
		"tokenizer_hidden_dim": int(args.tokenizer_hidden_dim),
		"head_hidden_dim": int(args.head_hidden_dim),
		"observer_dt_scale": float(args.observer_dt_scale),
		"use_variable_age": True,
		"tokenizer_branch_mode": str(args.tokenizer_branch_mode),
	}

	def build_model() -> nn.Module:
		return eventflow_online._build_eventflow_model(
			input_dim=protocol.input_dim,
			latent_dim=int(hyperparams["latent_dim"]),
			token_dim=int(hyperparams["token_dim"]),
			memory_dim=int(hyperparams["memory_dim"]),
			observer_hidden_dim=int(hyperparams["observer_hidden_dim"]),
			tokenizer_hidden_dim=int(hyperparams["tokenizer_hidden_dim"]),
			head_hidden_dim=int(hyperparams["head_hidden_dim"]),
			observer_dt_scale=float(hyperparams["observer_dt_scale"]),
			use_variable_age=bool(hyperparams["use_variable_age"]),
			tokenizer_branch_mode=str(hyperparams["tokenizer_branch_mode"]),
		).to(device_obj)

	seq_len_max_irr, pred_len_max_irr = _online_lengths(
		protocol=protocol,
		pred_len=args.pred_len,
		label_delay_time=args.label_delay_time,
		min_history_events=args.min_history_events,
		max_history_hours=args.max_history_hours,
		anchor_stride_events=args.anchor_stride_events,
	)
	train_dataset = _make_rolling_dataset(args, protocol, "train")
	val_dataset = _make_rolling_dataset(args, protocol, "val")
	train_loader = _make_loader(
		train_dataset,
		args.batch_size,
		True,
		seed,
		args.num_workers,
		seq_len_max_irr,
		pred_len_max_irr,
	)
	val_loader = _make_loader(
		val_dataset,
		args.batch_size,
		False,
		seed + 1,
		args.num_workers,
		seq_len_max_irr,
		pred_len_max_irr,
	)
	if len(train_loader) == 0 or len(val_loader) == 0:
		raise ValueError("EventFlow train/val loader is empty; check split ratios")
	checkpoint_path = _checkpoint_path(args, "EventFlow", seed)
	reused_source_checkpoint = False
	if checkpoint_path.exists():
		checkpoint_payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
		selection_complete = _validate_eventflow_checkpoint_metadata(checkpoint_payload, args, checkpoint_path)
		if selection_complete:
			loaded_hyperparams = checkpoint_payload.get("hyperparams")
			if not isinstance(loaded_hyperparams, dict):
				raise TypeError(f"{checkpoint_path} missing EventFlow hyperparams")
			for field, expected_value in hyperparams.items():
				if loaded_hyperparams.get(field) != expected_value:
					raise ValueError(
						f"EventFlow checkpoint hyperparameter mismatch for {field} in {checkpoint_path}: "
						f"expected {expected_value!r}, found {loaded_hyperparams.get(field)!r}"
					)
			state_dict = checkpoint_payload.get("state_dict")
			if not isinstance(state_dict, dict):
				raise TypeError(f"{checkpoint_path} missing state_dict")
			validation_model = build_model()
			validation_model.load_state_dict(state_dict, strict=True)
			try:
				loaded_lr = float(checkpoint_payload["learning_rate"])
			except (KeyError, TypeError, ValueError) as error:
				raise ValueError(f"{checkpoint_path} missing a valid learning_rate") from error
			if _lr_key(loaded_lr) not in {_lr_key(value) for value in args.offline_learning_rates}:
				raise ValueError(
					f"EventFlow checkpoint learning_rate={loaded_lr!r} is outside the requested offline LR set"
				)
			if not _success_row_exists(rows, "offline_lr_candidate", "EventFlow", seed, offline_lr=loaded_lr):
				train_info = dict(checkpoint_payload.get("train_info", {}))
				best_val_mse = float(train_info.get("best_val_mse", "nan"))
				if not math.isfinite(best_val_mse):
					raise ValueError(f"{checkpoint_path} is missing finite rolling-anchor validation MSE")
				row = _metadata_row(
					protocol=protocol,
					method="EventFlow",
					backbone="EventFlow",
					seed=seed,
					args=args,
					model_hyperparams={**hyperparams, "reused_source_checkpoint": True},
					parameter_count=int(checkpoint_payload.get("parameter_count", _count_parameters(validation_model)[0])),
					trainable_parameter_count=int(
						checkpoint_payload.get("trainable_parameter_count", _count_parameters(validation_model)[1])
					),
					checkpoint_path=str(checkpoint_path),
				)
				row.update(
					{
						"row_type": "offline_lr_candidate",
						"offline_lr": _lr_key(loaded_lr),
						"online_mode": "static",
						"is_best": 0,
						"val_mse": best_val_mse,
						"best_val_mse": best_val_mse,
						"epochs_trained": train_info.get("epochs_trained", ""),
						"fixed_anchor_val_mse": best_val_mse,
						"selection_val_mse": best_val_mse,
						"val_protocol": ROLLING_STATIC_VAL_PROTOCOL,
						"val_anchor_stride_events": int(args.anchor_stride_events),
						"eventflow_selection_protocol": EVENTFLOW_SELECTION_PROTOCOL,
						"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
					}
				)
				_append_row(path, row)
				rows.append(row)
			reused_source_checkpoint = True

	existing_candidates = _candidate_rows(rows, "offline_lr_candidate", "EventFlow", seed)
	best_val = min((float(row["val_mse"]) for row in existing_candidates), default=float("inf"))
	learning_rates_to_run = () if reused_source_checkpoint else args.offline_learning_rates
	for learning_rate in learning_rates_to_run:
		if _success_row_exists(rows, "offline_lr_candidate", "EventFlow", seed, offline_lr=learning_rate):
			continue
		_set_seed(seed)
		model = build_model()
		parameter_count, trainable_parameter_count = _count_parameters(model)
		train_info = eventflow_online.train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device_obj,
			epochs=args.epochs,
			patience=args.patience,
			learning_rate=learning_rate,
			train_steps=args.train_steps,
			log_interval=10,
			show_progress=not args.no_progress,
		)
		val_metrics = eventflow_online.evaluate_eventflow(
			model=model,
			loader=val_loader,
			device=device_obj,
			description=f"val EventFlow seed={seed}",
			show_progress=not args.no_progress,
		)
		row = _metadata_row(
			protocol=protocol,
			method="EventFlow",
			backbone="EventFlow",
			seed=seed,
			args=args,
			model_hyperparams=hyperparams,
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			checkpoint_path=str(checkpoint_path),
		)
		row.update(
			{
				"row_type": "offline_lr_candidate",
				"offline_lr": _lr_key(learning_rate),
				"online_mode": "static",
				"is_best": 0,
				"val_mse": float(val_metrics["mse"]),
				"val_mae": float(val_metrics["mae"]),
				"num_eval": int(val_metrics["num_eval"]),
				"epochs_trained": int(train_info["epochs_trained"]),
				"best_val_mse": float(train_info["best_val_mse"]),
				"fixed_anchor_val_mse": float(val_metrics["mse"]),
				"fixed_anchor_val_mae": float(val_metrics["mae"]),
				"fixed_anchor_val_num_eval": int(val_metrics["num_eval"]),
				"fixed_anchor_best_val_mse": "",
				"selection_val_mse": float(val_metrics["mse"]),
				"selection_val_mae": float(val_metrics["mae"]),
				"val_protocol": ROLLING_STATIC_VAL_PROTOCOL,
				"val_anchor_stride_events": int(args.anchor_stride_events),
				"eventflow_selection_protocol": EVENTFLOW_SELECTION_PROTOCOL,
				"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
			}
		)
		_append_row(path, row)
		rows.append(row)
		if float(val_metrics["mse"]) < best_val:
			best_val = float(val_metrics["mse"])
			_save_checkpoint(
				checkpoint_path,
				_eventflow_source_checkpoint_payload(
					state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
					hyperparams=hyperparams,
					learning_rate=learning_rate,
					train_info=train_info,
					parameter_count=parameter_count,
					trainable_parameter_count=trainable_parameter_count,
					args=args,
					selection_complete=False,
				),
			)
	best_lr = _select_best_lr(rows, "offline_lr_candidate", "EventFlow", seed, "offline_lr")
	if best_lr is None:
		raise RuntimeError("no successful EventFlow LR candidate")
	checkpoint_payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu")) if checkpoint_path.exists() else None
	checkpoint_lr: Optional[float] = None
	checkpoint_complete = False
	if checkpoint_payload is not None:
		checkpoint_complete = _validate_eventflow_checkpoint_metadata(checkpoint_payload, args, checkpoint_path)
		try:
			checkpoint_lr = float(checkpoint_payload["learning_rate"])
		except (KeyError, TypeError, ValueError):
			checkpoint_lr = None
	if checkpoint_payload is None or _lr_key(checkpoint_lr) != _lr_key(best_lr):
		_set_seed(seed)
		model = build_model()
		parameter_count, trainable_parameter_count = _count_parameters(model)
		train_info = eventflow_online.train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device_obj,
			epochs=args.epochs,
			patience=args.patience,
			learning_rate=best_lr,
			train_steps=args.train_steps,
			log_interval=10,
			show_progress=not args.no_progress,
		)
		_save_checkpoint(
			checkpoint_path,
			_eventflow_source_checkpoint_payload(
				state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
				hyperparams=hyperparams,
				learning_rate=best_lr,
				train_info=train_info,
				parameter_count=parameter_count,
				trainable_parameter_count=trainable_parameter_count,
				args=args,
				selection_complete=True,
			),
		)
	elif not checkpoint_complete:
		checkpoint_payload["selection_complete"] = True
		_save_checkpoint(checkpoint_path, checkpoint_payload)
	if not _success_row_exists(rows, "offline_best", "EventFlow", seed, offline_lr=best_lr):
		candidate = min(
			[row for row in _candidate_rows(rows, "offline_lr_candidate", "EventFlow", seed) if _lr_key(row["offline_lr"]) == _lr_key(best_lr)],
			key=lambda row: float(row["val_mse"]),
		)
		best_row = _best_row_from_candidate(candidate, "offline_best")
		best_row["checkpoint_path"] = str(checkpoint_path)
		_append_row(path, best_row)
		rows.append(best_row)
	best_candidate = min(
		[
			row
			for row in _candidate_rows(rows, "offline_lr_candidate", "EventFlow", seed)
			if _lr_key(row["offline_lr"]) == _lr_key(best_lr)
		],
		key=lambda row: float(row["val_mse"]),
	)
	selection_fields = {
		field: best_candidate.get(field, "")
		for field in (
			"val_mse",
			"val_mae",
			"fixed_anchor_val_mse",
			"fixed_anchor_val_mae",
			"fixed_anchor_val_num_eval",
			"fixed_anchor_best_val_mse",
			"selection_val_mse",
			"selection_val_mae",
			"val_protocol",
			"val_anchor_stride_events",
			"eventflow_selection_protocol",
			"source_training_protocol",
		)
	}
	payload = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
	_validate_eventflow_checkpoint_metadata(payload, args, checkpoint_path)
	state_dict = payload.get("state_dict")
	if not isinstance(state_dict, dict):
		raise TypeError(f"{checkpoint_path} missing state_dict")
	train_info = dict(payload.get("train_info", {}))
	parameter_count = int(payload.get("parameter_count", "0") or 0)
	trainable_parameter_count = int(payload.get("trainable_parameter_count", "0") or 0)
	eventflow_modes = (("EventFlow-static", "static"), ("EventFlow-online", "fast_slow"))
	for method, mode in eventflow_modes:
		if _success_row_exists(rows, "test_result", method, seed, offline_lr=best_lr, online_mode=mode):
			continue
		model = build_model()
		model.load_state_dict(state_dict, strict=True)
		config = eventflow_online.OnlineLearningConfig(
			enabled=mode in {"fast", "fast_slow"},
			fast_replay_capacity=10000,
			fast_batch_size=32,
			fast_lr=3e-4,
			lambda_pred_distill=0.1,
			lambda_unc_distill=0.01,
			slow_enabled=mode == "fast_slow",
			slow_replay_capacity=2000,
			slow_batch_size=8,
			slow_update_interval=50,
			slow_lr=3e-5,
			slow_mamba_lr=3e-5,
			slow_tokenizer_lr=0.0,
			slow_observer_lr=0.0,
			slow_burnin_events=args.slow_burnin_events,
			lambda_anchor=0.001,
			parameter_anchor_weight=0.001,
		)
		test_metrics = eventflow_online._evaluate_online_stream(
			model=model,
			protocol=protocol,
			device=device_obj,
			batch_size=1,
			num_workers=args.num_workers,
			label_delay_time=args.label_delay_time,
			anchor_stride_events=args.anchor_stride_events,
			online_mode=mode,
			config=config,
			seed=seed + 2,
			show_progress=not args.no_progress,
			slow_bptt_span_hours=float(args.seq_len) if mode == "fast_slow" else None,
		)
		expected_schedule = _schedule_metadata(protocol, args)
		for field in ("prediction_anchor_count", "anchor_schedule_hash", "target_schedule_hash"):
			if test_metrics.get(field) != expected_schedule[field]:
				raise RuntimeError(
					f"EventFlow {field} does not match the unified PhysioNet evaluation manifest: "
					f"expected {expected_schedule[field]!r}, found {test_metrics.get(field)!r}"
				)
		row = _metadata_row(
			protocol=protocol,
			method=method,
			backbone="EventFlow",
			seed=seed,
			args=args,
			model_hyperparams={**hyperparams, "eventflow_online_mode": mode},
			parameter_count=parameter_count,
			trainable_parameter_count=trainable_parameter_count,
			source_checkpoint=str(checkpoint_path),
			checkpoint_path=str(checkpoint_path),
		)
		row.update(
			{
				"row_type": "test_result",
				"offline_lr": _lr_key(best_lr),
				"online_mode": mode,
				"is_best": 1,
				"test_mse": float(test_metrics["mse"]),
				"test_mae": float(test_metrics["mae"]),
				"num_eval": int(test_metrics["num_eval"]),
				"prediction_anchor_count": int(test_metrics["prediction_anchor_count"]),
				"anchor_schedule_hash": str(test_metrics["anchor_schedule_hash"]),
				"target_schedule_hash": str(test_metrics["target_schedule_hash"]),
				**selection_fields,
				"epochs_trained": int(train_info.get("epochs_trained", 0) or 0),
				"best_val_mse": float(train_info.get("best_val_mse", "nan") or "nan"),
				**profile_field_values(test_metrics),
			}
		)
		_append_row(path, row)
		rows.append(row)


def _write_error_row(
	path: Path,
	rows: List[Dict[str, object]],
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	seed: int,
	args: argparse.Namespace,
	error: BaseException,
) -> None:
	backbone = method.replace("NaiveOnline", "")
	if method.startswith("UnderCali-"):
		backbone = method.replace("UnderCali-", "")
	row = _metadata_row(
		protocol=protocol,
		method=method,
		backbone=backbone,
		seed=seed,
		args=args,
		model_hyperparams={},
	)
	row.update({"row_type": "error", "error_message": repr(error)})
	_append_row(path, row)
	rows.append(row)


def run(args: argparse.Namespace) -> None:
	save_path = Path(args.save_results)
	if save_path.exists() and not args.resume:
		raise FileExistsError(f"{save_path} already exists; pass --resume to append/skip completed rows")
	rows: List[Dict[str, object]] = list(_read_rows(save_path)) if args.resume else []
	device = _resolve_device(args.device)
	methods = _resolve_methods(args.model_name, skip_eventflow=args.skip_eventflow)
	if args.resume:
		_validate_reference_resume_rows(rows, methods)
	protocol = load_physionet_p12_eventflow_protocol(
		raw_root=args.raw_root,
		seq_len=args.seq_len,
		pred_len=args.pred_len,
		expected_feature_dim=args.expected_feature_dim,
		train_ratio=args.train_ratio,
		val_ratio=args.val_ratio,
	)
	seq_len_max_irr, pred_len_max_irr = _online_lengths(
		protocol=protocol,
		pred_len=args.pred_len,
		label_delay_time=args.label_delay_time,
		min_history_events=args.min_history_events,
		max_history_hours=args.max_history_hours,
		anchor_stride_events=args.anchor_stride_events,
	)
	print(
		f"Loaded P12 online baseline protocol: train={len(protocol.train_ids)} val={len(protocol.val_ids)} "
		f"test={len(protocol.test_ids)} input_dim={protocol.input_dim} "
		f"seq_len_max_irr={seq_len_max_irr} pred_len_max_irr={pred_len_max_irr}",
		flush=True,
	)
	for seed in range(args.seed_start, args.seed_start + args.num_seeds):
		_set_seed(seed)
		datasets = {
			"train": _make_rolling_dataset(args, protocol, "train"),
			"val": _make_rolling_dataset(args, protocol, "val"),
			"test": _make_rolling_dataset(args, protocol, "test"),
		}
		if len(datasets["train"]) == 0 or len(datasets["val"]) == 0 or len(datasets["test"]) == 0:
			raise ValueError("rolling train/val/test dataset is empty; check split ratios and min_history_events")
		loaders = {
			"train": _make_loader(datasets["train"], args.batch_size, True, seed, args.num_workers, seq_len_max_irr, pred_len_max_irr),
			"val": _make_loader(datasets["val"], args.batch_size, False, seed + 1, args.num_workers, seq_len_max_irr, pred_len_max_irr),
			"val_stream": _make_loader(datasets["val"], 1, False, seed + 2, args.num_workers, seq_len_max_irr, pred_len_max_irr),
			"test_stream": _make_loader(datasets["test"], 1, False, seed + 3, args.num_workers, seq_len_max_irr, pred_len_max_irr),
		}
		source_cache: Dict[str, tuple[float, Path, Dict[str, object]]] = {}

		def ensure_source(source_method: str) -> tuple[float, Path, Dict[str, object]]:
			if source_method not in source_cache:
				source_cache[source_method] = _run_static_source(
					method=source_method,
					protocol=protocol,
					datasets=datasets,
					loaders=loaders,
					seq_len_max_irr=seq_len_max_irr,
					pred_len_max_irr=pred_len_max_irr,
					seed=seed,
					args=args,
					device=device,
					rows=rows,
					path=save_path,
				)
			return source_cache[source_method]

		for method in methods:
			try:
				if method in STATIC_METHODS:
					ensure_source(method)
				elif method in UNDER_CALI_METHODS:
					source_method = method.replace("UnderCali-", "")
					source_lr, source_checkpoint, _ = ensure_source(source_method)
					_run_under_cali(
						method=method,
						backbone=source_method,
						protocol=protocol,
						loaders=loaders,
						seed=seed,
						args=args,
						device=device,
						rows=rows,
						path=save_path,
						source_lr=source_lr,
						source_checkpoint=source_checkpoint,
						seq_len_max_irr=seq_len_max_irr,
						pred_len_max_irr=pred_len_max_irr,
					)
				elif method == "EventFlow":
					_run_eventflow_branch(protocol=protocol, seed=seed, args=args, rows=rows, path=save_path)
				else:
					raise ValueError(f"unsupported method: {method}")
			except Exception as error:
				if not args.continue_on_error:
					raise
				_write_error_row(save_path, rows, protocol, method, seed, args, error)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="PhysioNet P12 online baseline runner")
	parser.add_argument("--raw-root", required=True)
	parser.add_argument("--model-name", default="all")
	parser.add_argument("--skip-eventflow", action="store_true")
	parser.add_argument("--seq-len", type=int, default=36)
	parser.add_argument("--pred-len", type=int, default=3)
	parser.add_argument("--train-ratio", type=float, default=0.2)
	parser.add_argument("--val-ratio", type=float, default=0.05)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10)
	parser.add_argument("--uncertainty-epochs", type=int, default=100)
	parser.add_argument("--uncertainty-patience", type=int, default=10)
	parser.add_argument("--num-seeds", type=int, default=1)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--offline-learning-rates", default=",".join(_lr_key(value) for value in DEFAULT_OFFLINE_LRS))
	parser.add_argument("--online-learning-rates", default=",".join(_lr_key(value) for value in DEFAULT_ONLINE_LRS))
	parser.add_argument("--uncertainty-learning-rate", type=float, default=1e-4)
	parser.add_argument("--label-delay-time", type=float, default=0.0)
	parser.add_argument("--min-history-events", type=int, default=1)
	parser.add_argument("--max-history-hours", type=float, default=None)
	parser.add_argument("--anchor-stride-events", type=int, default=10)
	parser.add_argument("--slow-burnin-events", type=int, default=48)
	parser.add_argument("--device", default="auto")
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--continue-on-error", action="store_true")
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--save-results", default=DEFAULT_SAVE_RESULTS)
	parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--expected-feature-dim", type=int, default=None)
	parser.add_argument("--cali-hidden-dim", type=int, default=64)
	parser.add_argument("--uncertainty-hidden-dim", type=int, default=128)
	parser.add_argument("--adapt-inner-steps", type=int, default=5)
	parser.add_argument("--latent-dim", type=int, default=24)
	parser.add_argument("--token-dim", type=int, default=24)
	parser.add_argument("--memory-dim", type=int, default=24)
	parser.add_argument("--observer-hidden-dim", type=int, default=48)
	parser.add_argument("--tokenizer-hidden-dim", type=int, default=64)
	parser.add_argument("--head-hidden-dim", type=int, default=48)
	parser.add_argument("--observer-dt-scale", type=float, default=1.0)
	parser.add_argument("--tokenizer-branch-mode", choices=("obs", "obs_time", "obs_state", "obs_state_time"), default="obs_state_time")
	parser.add_argument("--no-progress", action="store_true")
	args = parser.parse_args(argv)
	if args.seq_len <= 0 or args.pred_len <= 0:
		raise ValueError("seq-len and pred-len must be positive")
	if args.batch_size <= 0:
		raise ValueError("batch-size must be positive")
	for name in ("latent_dim", "token_dim", "memory_dim", "observer_hidden_dim", "tokenizer_hidden_dim", "head_hidden_dim"):
		if int(getattr(args, name)) <= 0:
			raise ValueError(f"{name.replace('_', '-')} must be positive")
	if args.observer_dt_scale <= 0.0:
		raise ValueError("observer-dt-scale must be positive")
	if args.epochs <= 0:
		raise ValueError("epochs must be positive")
	if args.uncertainty_epochs <= 0:
		raise ValueError("uncertainty-epochs must be positive")
	if args.patience is not None and args.patience < 0:
		args.patience = None
	if args.uncertainty_patience is not None and args.uncertainty_patience < 0:
		args.uncertainty_patience = None
	if args.train_steps is not None and args.train_steps <= 0:
		raise ValueError("train-steps must be positive when provided")
	if args.label_delay_time != 0.0:
		raise ValueError("label-delay-time must be 0 for the PhysioNet online protocol")
	if args.anchor_stride_events <= 0:
		raise ValueError("anchor-stride-events must be positive")
	if args.slow_burnin_events < 0:
		raise ValueError("slow-burnin-events must be non-negative")
	args.offline_learning_rates = _parse_float_list(args.offline_learning_rates)
	args.online_learning_rates = _parse_float_list(args.online_learning_rates)
	return args


def main() -> None:
	run(_parse_args())


if __name__ == "__main__":
	main()
