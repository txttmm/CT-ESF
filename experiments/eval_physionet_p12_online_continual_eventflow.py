from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eval_physionet_p12_eventflow import (
	DEFAULT_OBSERVER_DT_SCALE,
	OBSERVER_MODES,
	_build_eventflow_model,
	_resolve_device,
	_set_seed,
	_to_device,
	evaluate_eventflow,
	eventflow_p12_prediction,
	masked_metric_sums,
	train_eventflow,
)
from experiments.eventflow_apn_common import MEMORY_BACKENDS
from experiments.eventflow_online_reporting_common import write_csv_rows
from experiments.irregular_online_baseline_common import evaluation_manifest_hashes
from src.datasets import PhysionetP12EventFlowProtocol, load_physionet_p12_eventflow_protocol
from src.models import EventFlowModel
from src.stream import (
	EventFlowOnlineRunner,
	OnlineContinualLearner,
	OnlineLearningConfig,
	OnlineObservationEvent,
	PROFILE_FIELDS,
	SealedTarget,
	SlowCausalReplaySample,
)
from src.stream.eventflow_online.config import build_online_learning_config
from src.stream.eventflow_online.slow_replay import (
	DEFAULT_SLOW_GATE_REG_WEIGHT,
	StudentSlowReplayOptions,
	assert_finite_named_parameters,
	student_short_burnin_slow_update,
)


ResultRow = Dict[str, Union[float, int, str]]
ONLINE_PROTOCOL_NAME = "physionet_p12_eventflow_online_v6"
SOURCE_TRAINING_PROTOCOL = "rolling_anchor_stride_v1"
EVENTFLOW_SELECTION_PROTOCOL = "rolling_anchor_loader_v1"
ROLLING_STATIC_VAL_PROTOCOL = "rolling_anchor_loader_v1"
ONLINE_MODES = ("static", "fast", "fast_slow")
TOKENIZER_BRANCH_MODES = ("obs", "obs_time", "obs_state", "obs_state_time")
BASELINE_MODES = ("adaptive", "persistence")
PHYSIONET_SLOW_REPLAY_OPTIONS = StudentSlowReplayOptions(
	check_named_gradients=True,
	check_clipped_named_gradients=True,
	check_named_parameters_after_step=True,
	bad_update_prefix="PhysioNet slow",
)


def _resolve_online_modes(
	online_mode: str,
	online_modes: Optional[str | Sequence[str]],
) -> tuple[str, ...]:
	if online_modes is None:
		values = (online_mode,)
	elif isinstance(online_modes, str):
		values = tuple(value.strip() for value in online_modes.split(",") if value.strip())
	else:
		values = tuple(str(value).strip() for value in online_modes if str(value).strip())
	if not values:
		raise ValueError("online_modes must contain at least one mode")
	if any(value not in ONLINE_MODES for value in values):
		raise ValueError(f"online_modes must contain only: {', '.join(ONLINE_MODES)}")
	return tuple(dict.fromkeys(values))


def _state_hash(state: Dict[str, torch.Tensor]) -> str:
	digest = hashlib.sha256()
	for key in sorted(state):
		tensor = state[key].detach().cpu().contiguous()
		digest.update(key.encode("utf-8"))
		digest.update(str(tensor.dtype).encode("ascii"))
		digest.update(str(tuple(tensor.shape)).encode("ascii"))
		digest.update(tensor.numpy().tobytes())
	return digest.hexdigest()


@dataclass
class PhysionetOnlineEvent:
	record_id: int
	patient_order: int
	event_index: int
	event_time: float
	stream_time: float
	event_local_time: float
	event_global_time: float
	dt: torch.Tensor
	x: torch.Tensor
	mask: torch.Tensor
	age_since_observed: torch.Tensor
	prediction_id: Optional[str]
	target_stream_time: Optional[float]
	label_available_stream_time: Optional[float]
	target: Optional[torch.Tensor]
	target_mask: Optional[torch.Tensor]
	target_times: Optional[torch.Tensor]
	target_local_times: Optional[torch.Tensor]
	target_global_times: Optional[torch.Tensor]
	target_age_since_observed: Optional[torch.Tensor]


def load_physionet_p12_online_protocol(
	raw_root: str | Path,
	seq_len: int = 36,
	pred_len: int = 3,
	train_ratio: float = 0.2,
	val_ratio: float = 0.05,
	expected_feature_dim: Optional[int] = None,
	dtype: torch.dtype = torch.float32,
) -> PhysionetP12EventFlowProtocol:
	return load_physionet_p12_eventflow_protocol(
		raw_root=raw_root,
		seq_len=seq_len,
		pred_len=pred_len,
		expected_feature_dim=expected_feature_dim,
		train_ratio=train_ratio,
		val_ratio=val_ratio,
		dtype=dtype,
	)


def _make_loader(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	batch_size: int,
	shuffle: bool,
	drop_last: bool,
	seed: int,
	num_workers: int,
) -> DataLoader:
	generator = torch.Generator()
	generator.manual_seed(seed)
	return DataLoader(
		protocol.get_dataset(split),
		batch_size=batch_size,
		shuffle=shuffle,
		drop_last=drop_last,
		num_workers=num_workers,
		generator=generator,
		collate_fn=protocol.make_collate_fn(),
		pin_memory=torch.cuda.is_available(),
	)


def _make_rolling_dataset(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	pred_len: int,
	label_delay_time: float,
	anchor_stride_events: int,
):
	from experiments.eval_physionet_p12_online_baselines import PhysionetOnlineRollingDataset

	return PhysionetOnlineRollingDataset(
		protocol=protocol,
		split=split,
		pred_len=pred_len,
		label_delay_time=label_delay_time,
		min_history_events=1,
		max_history_hours=None,
		anchor_stride_events=anchor_stride_events,
	)


def _rolling_lengths(
	protocol: PhysionetP12EventFlowProtocol,
	pred_len: int,
	label_delay_time: float,
	anchor_stride_events: int,
) -> tuple[int, int]:
	max_history = 1
	max_target = 1
	for split in ("train", "val", "test"):
		dataset = _make_rolling_dataset(
			protocol=protocol,
			split=split,
			pred_len=pred_len,
			label_delay_time=label_delay_time,
			anchor_stride_events=anchor_stride_events,
		)
		max_history = max(max_history, dataset.max_history_length)
		max_target = max(max_target, dataset.max_target_length)
	return max_history, max_target


def _make_rolling_loader(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	pred_len: int,
	label_delay_time: float,
	anchor_stride_events: int,
	seq_len_max_irr: int,
	pred_len_max_irr: int,
	batch_size: int,
	shuffle: bool,
	drop_last: bool,
	seed: int,
	num_workers: int,
) -> DataLoader:
	from experiments.eval_physionet_p12_online_baselines import collate_physionet_online_rolling

	dataset = _make_rolling_dataset(
		protocol=protocol,
		split=split,
		pred_len=pred_len,
		label_delay_time=label_delay_time,
		anchor_stride_events=anchor_stride_events,
	)
	generator = torch.Generator()
	generator.manual_seed(seed)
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


def _physionet_stream_stride(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	label_delay_time: float,
) -> float:
	max_time = 0.0
	for record_id in protocol.split_ids(split):
		times, _ = protocol.tensors[record_id]
		if times.numel() > 0:
			max_time = max(max_time, float(times.max().item()))
	return max_time + max(float(label_delay_time), 0.0) + 1.0


def _iter_physionet_online_events(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	pred_len: int,
	label_delay_time: float,
	anchor_stride_events: int = 10,
) -> Iterable[PhysionetOnlineEvent]:
	if pred_len <= 0:
		raise ValueError("pred_len must be positive")
	if label_delay_time != 0.0:
		raise ValueError("label_delay_time must be 0 for the PhysioNet online protocol")
	if anchor_stride_events <= 0:
		raise ValueError("anchor_stride_events must be positive")
	patient_stride = _physionet_stream_stride(
		protocol=protocol,
		split=split,
		label_delay_time=label_delay_time,
	)
	for patient_order, record_id in enumerate(protocol.split_ids(split)):
		times, values = protocol.tensors[record_id]
		if times.numel() == 0:
			continue
		order = torch.argsort(times)
		times = times[order].detach().cpu()
		values = values[order].detach().cpu()
		input_dim = values.shape[-1]
		last_variable_time = torch.zeros(input_dim, dtype=values.dtype)
		variable_seen = torch.zeros(input_dim, dtype=torch.bool)
		last_event_time: Optional[float] = None
		patient_offset = float(patient_order) * patient_stride
		for event_index in range(times.shape[0]):
			raw_time = float(times[event_index].item())
			stream_time = patient_offset + raw_time
			if last_event_time is None:
				dt_value = max(raw_time, 0.0)
			else:
				dt_value = max(raw_time - last_event_time, 0.0)
			last_event_time = raw_time
			raw_row = values[event_index]
			observed = torch.isfinite(raw_row)
			event_time_tensor = torch.tensor([raw_time], dtype=values.dtype)
			event_age = torch.where(
				variable_seen,
				event_time_tensor.expand_as(last_variable_time) - last_variable_time,
				event_time_tensor.expand_as(last_variable_time),
			)
			event_age = torch.nan_to_num(event_age, nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)
			x = torch.where(
				observed,
				torch.nan_to_num(raw_row, nan=0.0, posinf=0.0, neginf=0.0),
				torch.zeros_like(raw_row),
			)
			mask = observed.to(dtype=values.dtype)

			current_time_for_age = event_time_tensor.expand_as(last_variable_time)
			last_variable_time = torch.where(observed, current_time_for_age, last_variable_time)
			variable_seen = variable_seen | observed

			prediction_id: Optional[str] = None
			target_time: Optional[float] = None
			label_available_time: Optional[float] = None
			target: Optional[torch.Tensor] = None
			target_mask: Optional[torch.Tensor] = None
			target_times: Optional[torch.Tensor] = None
			target_age: Optional[torch.Tensor] = None
			is_anchor = event_index % int(anchor_stride_events) == 0
			target_start = event_index + 1
			target_end = min(target_start + pred_len, times.shape[0])
			if is_anchor and target_start < target_end:
				target_rows = values[target_start:target_end]
				target_times_raw = times[target_start:target_end]
				target_mask_bool = torch.isfinite(target_rows)
				target = torch.nan_to_num(
					target_rows,
					nan=0.0,
					posinf=0.0,
					neginf=0.0,
				).unsqueeze(0)
				target_mask = target_mask_bool.to(dtype=values.dtype).unsqueeze(0)
				target_times = target_times_raw.unsqueeze(0)
				query_len = target_times_raw.shape[0]
				target_age = target_times_raw.view(1, query_len, 1) - last_variable_time.view(1, 1, input_dim)
				default_age = target_times_raw.view(1, query_len, 1).expand_as(target_age)
				target_age = torch.where(variable_seen.view(1, 1, input_dim), target_age, default_age)
				target_age = torch.nan_to_num(target_age, nan=0.0, posinf=1e6, neginf=0.0).clamp_min(0.0)
				target_time = patient_offset + float(target_times_raw[-1].item())
				label_available_time = target_time + float(label_delay_time)
				prediction_id = f"patient-{record_id}-event-{event_index}"

			yield PhysionetOnlineEvent(
				record_id=record_id,
				patient_order=patient_order,
				event_index=event_index,
				event_time=raw_time,
				stream_time=stream_time,
				event_local_time=raw_time / 48.0,
				event_global_time=raw_time / 48.0,
				dt=torch.tensor([[dt_value]], dtype=values.dtype),
				x=x.unsqueeze(0),
				mask=mask.unsqueeze(0),
				age_since_observed=event_age.unsqueeze(0),
				prediction_id=prediction_id,
				target_stream_time=target_time,
				label_available_stream_time=label_available_time,
				target=target,
				target_mask=target_mask,
				target_times=target_times,
				target_local_times=target_times / 48.0 if target_times is not None else None,
				target_global_times=target_times / 48.0 if target_times is not None else None,
				target_age_since_observed=target_age,
			)


def _count_physionet_online_events(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	anchor_stride_events: int = 10,
) -> int:
	if anchor_stride_events <= 0:
		raise ValueError("anchor_stride_events must be positive")
	total = 0
	for record_id in protocol.split_ids(split):
		times, _ = protocol.tensors[record_id]
		total += int(times.numel())
	return total


def _resolve_slow_bptt_span_hours(
	seq_len: int,
	online_mode: str,
) -> Optional[float]:
	if online_mode == "fast_slow":
		return float(seq_len)
	return None


def _slow_replay_update(
	learner: OnlineContinualLearner,
	samples: Sequence[SlowCausalReplaySample],
) -> Optional[float]:
	return student_short_burnin_slow_update(
		learner,
		samples,
		options=PHYSIONET_SLOW_REPLAY_OPTIONS,
	)


def _evaluate_online_stream(
	model: EventFlowModel,
	protocol: PhysionetP12EventFlowProtocol,
	device: torch.device,
	batch_size: int,
	num_workers: int,
	label_delay_time: float,
	online_mode: str,
	config: OnlineLearningConfig,
	seed: int,
	show_progress: bool,
	anchor_stride_events: int = 10,
	slow_bptt_span_hours: Optional[float] = None,
	split: str = "test",
	allow_updates: bool = True,
) -> Dict[str, float | int]:
	if online_mode not in ONLINE_MODES:
		raise ValueError(f"online_mode must be one of: {', '.join(ONLINE_MODES)}")
	config.enabled = online_mode in {"fast", "fast_slow"}
	config.slow_enabled = online_mode == "fast_slow"
	if not allow_updates:
		config.enabled = False
		config.slow_enabled = False
	learner = OnlineContinualLearner(
		model=model,
		config=config,
		device=device,
		slow_update_fn=_slow_replay_update if config.slow_enabled else None,
		seed=seed,
	)
	runner = EventFlowOnlineRunner(
		model=model,
		learner=learner,
		device=device,
		online_mode=online_mode,
		slow_bptt_span_hours=slow_bptt_span_hours,
	)
	mse_sum = 0.0
	mae_sum = 0.0
	count = 0
	fast_losses = []
	slow_losses = []
	num_events = 0
	num_predictions = 0
	manifest: List[Dict[str, object]] = []
	current_record_id: Optional[int] = None

	def accumulate(result) -> None:
		nonlocal mse_sum, mae_sum, count
		if result.fast_loss is not None:
			fast_losses.append(result.fast_loss)
		if result.slow_loss is not None:
			slow_losses.append(result.slow_loss)
		for record in result.feedback:
			batch_mse, batch_mae, batch_count = masked_metric_sums(
				record.prediction,
				record.target,
				record.metric_mask,
			)
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count

	total_events = _count_physionet_online_events(
		protocol=protocol,
		split=split,
		anchor_stride_events=anchor_stride_events,
	)
	events = tqdm(
		_iter_physionet_online_events(
			protocol=protocol,
			split=split,
			pred_len=protocol.pred_len,
			label_delay_time=label_delay_time,
			anchor_stride_events=anchor_stride_events,
		),
		total=total_events,
		desc=f"{split} {online_mode}",
		unit="event",
		dynamic_ncols=True,
		leave=False,
		disable=not show_progress,
	)
	for event in events:
		if current_record_id != event.record_id:
			if current_record_id is not None:
				runner.end_stream(require_pending_empty=True)
			current_record_id = event.record_id
			runner.start_stream(f"patient-{event.record_id}", require_pending_empty=True)
		num_events += 1
		sealed = None
		if event.prediction_id is not None:
			if event.target is None or event.target_mask is None or event.target_times is None:
				raise RuntimeError("prediction event is missing target tensors")
			num_predictions += 1
			manifest.append(
				{
					"record_id": int(event.record_id),
					"anchor_id": str(event.prediction_id),
					"anchor_stream_time": float(event.stream_time),
					"target_times": [float(value) for value in event.target_times.flatten().tolist()],
					"target_valid_length": int(event.target.shape[1]),
					"target_observed_mask_count": int(event.target_mask.sum().item()),
				}
			)
			valid = torch.ones(event.target.shape[:2], dtype=event.target.dtype)
			sealed = SealedTarget(
				prediction_id=event.prediction_id,
				target_stream_time=float(event.target_stream_time),
				label_available_stream_time=float(event.label_available_stream_time),
				y_true=event.target,
				metric_mask=event.target_mask,
				replay_mask=event.target_mask,
				target_valid_mask=valid,
			)
		adapted = OnlineObservationEvent(
			stream_id=f"patient-{event.record_id}",
			event_id=f"patient-{event.record_id}-event-{event.event_index}",
			stream_time=event.stream_time,
			event_time=event.event_time,
			local_time=event.event_local_time,
			global_time=event.event_global_time,
			x=event.x,
			mask=event.mask,
			dt=event.dt,
			age_since_observed=event.age_since_observed,
			target_times=event.target_times,
			target_local_times=event.target_local_times,
			target_global_times=event.target_global_times,
			target_age_since_observed=event.target_age_since_observed,
			sealed_target=sealed,
		)
		accumulate(runner.process_event(adapted, allow_updates=allow_updates))
	runner.end_stream(require_pending_empty=True)
	anchor_schedule_hash, target_schedule_hash = evaluation_manifest_hashes(manifest)
	return {
		"mse": mse_sum / max(count, 1),
		"mae": mae_sum / max(count, 1),
		"num_eval": count,
		"num_events": num_events,
		"num_predictions": num_predictions,
		"prediction_anchor_count": len(manifest),
		"anchor_schedule_hash": anchor_schedule_hash,
		"target_schedule_hash": target_schedule_hash,
		"fast_updates": learner.fast_updates,
		"slow_updates": learner.slow_updates,
		"state_rebuilds": int(getattr(runner, "rebuild_count", 0)),
		"slow_replay_items": len(learner.slow_replay),
		"slow_replay_peak_items": learner.slow_replay.peak_items,
		"feedback_steps": learner.feedback_step,
		"fast_loss": float(np.mean(fast_losses)) if fast_losses else "",
		"slow_loss": float(np.mean(slow_losses)) if slow_losses else "",
		"slow_supervised_loss": learner.last_slow_loss_terms.get("slow_supervised_loss", ""),
		"slow_anchor_loss": learner.last_slow_loss_terms.get("slow_anchor_loss", ""),
		"slow_gate_regularization": learner.last_slow_loss_terms.get("slow_gate_regularization", ""),
		"model_version": learner.model_version,
		**learner.timing.to_dict(),
	}


def evaluate_rolling_static_validation(
	model: EventFlowModel,
	protocol: PhysionetP12EventFlowProtocol,
	device: torch.device,
	anchor_stride_events: int,
	label_delay_time: float,
	seed: int,
	show_progress: bool,
	num_workers: int = 0,
) -> Dict[str, float | int]:
	return _evaluate_online_stream(
		model=model,
		protocol=protocol,
		device=device,
		batch_size=1,
		num_workers=num_workers,
		label_delay_time=label_delay_time,
		online_mode="static",
		config=OnlineLearningConfig(enabled=False, slow_enabled=False),
		seed=seed,
		show_progress=show_progress,
		anchor_stride_events=anchor_stride_events,
		split="val",
		allow_updates=False,
		slow_bptt_span_hours=None,
	)


def _aggregate_rows(rows: List[ResultRow]) -> List[ResultRow]:
	groups: Dict[tuple[str, str, str, str], List[ResultRow]] = {}
	for row in rows:
		if row.get("row_type") != "seed":
			continue
		key = (
			str(row.get("online_mode", "")),
			str(row.get("event_memory_enabled", "")),
			str(row.get("memory_backend", "")),
			str(row.get("model_variant", "")),
		)
		groups.setdefault(key, []).append(row)
	aggregates: List[ResultRow] = []
	for group_rows in groups.values():
		aggregates.extend(_aggregate_group_rows(group_rows))
	return aggregates


def _aggregate_group_rows(rows: List[ResultRow]) -> List[ResultRow]:
	seed_rows = [row for row in rows if row["row_type"] == "seed"]
	if not seed_rows:
		return []
	aggregates: List[ResultRow] = []
	for stat_name, reducer in (("mean", np.mean), ("std", np.std)):
		row: ResultRow = {
			"row_type": stat_name,
			"method": "eventflow",
			"split": "test",
			"seed": "",
			"mse": float(reducer([float(row["mse"]) for row in seed_rows])),
			"mae": float(reducer([float(row["mae"]) for row in seed_rows])),
			"num_eval": int(sum(int(row["num_eval"]) for row in seed_rows)),
			"val_mse": float(reducer([float(row["val_mse"]) for row in seed_rows])),
			"val_mae": float(reducer([float(row["val_mae"]) for row in seed_rows])),
			"val_num_eval": int(sum(int(row["val_num_eval"]) for row in seed_rows)),
			"fixed_anchor_val_mse": float(reducer([float(row["fixed_anchor_val_mse"]) for row in seed_rows])),
			"fixed_anchor_val_mae": float(reducer([float(row["fixed_anchor_val_mae"]) for row in seed_rows])),
			"fixed_anchor_val_num_eval": int(
				sum(int(row["fixed_anchor_val_num_eval"]) for row in seed_rows)
			),
			"fixed_anchor_best_val_mse": "",
			"selection_val_mse": float(reducer([float(row["selection_val_mse"]) for row in seed_rows])),
			"selection_val_mae": float(reducer([float(row["selection_val_mae"]) for row in seed_rows])),
			"epochs_trained": "",
			"pretrain_updates": "",
			"best_val_mse": "",
			"online_mode": seed_rows[0]["online_mode"],
			"fast_updates": int(sum(int(row["fast_updates"]) for row in seed_rows)),
			"slow_updates": int(sum(int(row["slow_updates"]) for row in seed_rows)),
			"state_rebuilds": int(sum(int(row.get("state_rebuilds", 0)) for row in seed_rows)),
			"slow_replay_items": int(sum(int(row.get("slow_replay_items", 0)) for row in seed_rows)),
			"slow_replay_peak_items": int(
				sum(int(row.get("slow_replay_peak_items", 0)) for row in seed_rows)
			),
			"feedback_steps": int(sum(int(row.get("feedback_steps", 0)) for row in seed_rows)),
			"label_delay_stream_time": seed_rows[0]["label_delay_stream_time"],
			"val_protocol": seed_rows[0].get("val_protocol", ""),
			"val_anchor_stride_events": seed_rows[0].get("val_anchor_stride_events", ""),
			"eventflow_selection_protocol": seed_rows[0].get("eventflow_selection_protocol", ""),
			"source_training_protocol": seed_rows[0].get("source_training_protocol", ""),
			"split_ratio": seed_rows[0]["split_ratio"],
			"normalization": seed_rows[0]["normalization"],
			"protocol": seed_rows[0]["protocol"],
			"seq_len": seed_rows[0]["seq_len"],
			"pred_len": seed_rows[0]["pred_len"],
			"online_unit": seed_rows[0]["online_unit"],
			"num_events": int(sum(int(row["num_events"]) for row in seed_rows)),
			"num_predictions": int(sum(int(row["num_predictions"]) for row in seed_rows)),
			"prediction_anchor_count": int(sum(int(row["prediction_anchor_count"]) for row in seed_rows)),
			"anchor_schedule_hash": seed_rows[0]["anchor_schedule_hash"],
			"target_schedule_hash": seed_rows[0]["target_schedule_hash"],
			"batch_size": seed_rows[0]["batch_size"],
			"learning_rate": seed_rows[0]["learning_rate"],
			"fast_lr": seed_rows[0]["fast_lr"],
			"slow_lr": seed_rows[0]["slow_lr"],
			"slow_mamba_lr": seed_rows[0]["slow_mamba_lr"],
			"slow_tokenizer_lr": seed_rows[0]["slow_tokenizer_lr"],
			"slow_observer_lr": seed_rows[0]["slow_observer_lr"],
			"slow_priority_sampling": seed_rows[0].get("slow_priority_sampling", ""),
			"slow_recent_fraction": seed_rows[0].get("slow_recent_fraction", ""),
			"slow_recent_pool_multiplier": seed_rows[0].get("slow_recent_pool_multiplier", ""),
			"slow_priority_age_alpha": seed_rows[0].get("slow_priority_age_alpha", ""),
			"slow_priority_metric": seed_rows[0].get("slow_priority_metric", ""),
			"slow_burnin_events": seed_rows[0].get("slow_burnin_events", ""),
			"lambda_anchor": seed_rows[0]["lambda_anchor"],
			"use_variable_age": seed_rows[0]["use_variable_age"],
			"observer_mode": seed_rows[0]["observer_mode"],
			"memory_backend": seed_rows[0].get("memory_backend", "mamba2"),
			"baseline_mode": seed_rows[0].get("baseline_mode", "adaptive"),
			"tokenizer_branch_mode": seed_rows[0].get("tokenizer_branch_mode", ""),
			"tokenizer_hidden_dim": seed_rows[0].get("tokenizer_hidden_dim", ""),
			"event_memory_enabled": seed_rows[0].get("event_memory_enabled", 1),
			"memory_context_mode": seed_rows[0].get("memory_context_mode", "last_state"),
			"model_variant": seed_rows[0].get("model_variant", "eventflow_memory_mamba2"),
			"pretrained_state_hash": "",
		}
		for field in PROFILE_FIELDS:
			values = [
				float(item[field])
				for item in seed_rows
				if item.get(field, "") not in {"", None}
			]
			row[field] = float(reducer(values)) if values else ""
		aggregates.append(row)
	return aggregates


def _write_rows(path: str | Path, rows: Iterable[ResultRow]) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = [
		"row_type",
		"method",
		"split",
		"seed",
		"mse",
		"mae",
		"num_eval",
		"val_mse",
		"val_mae",
		"val_num_eval",
		"epochs_trained",
		"pretrain_updates",
		"best_val_mse",
		"fixed_anchor_val_mse",
		"fixed_anchor_val_mae",
		"fixed_anchor_val_num_eval",
		"fixed_anchor_best_val_mse",
		"selection_val_mse",
		"selection_val_mae",
		"online_mode",
		"fast_updates",
		"slow_updates",
		"state_rebuilds",
		"slow_replay_items",
		"slow_replay_peak_items",
		"feedback_steps",
		"fast_loss",
		"slow_loss",
		"slow_supervised_loss",
		"slow_anchor_loss",
		"slow_gate_regularization",
		"model_version",
		*PROFILE_FIELDS,
		"label_delay_stream_time",
		"anchor_rule",
		"anchor_stride_events",
		"val_protocol",
		"val_anchor_stride_events",
		"eventflow_selection_protocol",
		"source_training_protocol",
		"split_ratio",
		"normalization",
		"protocol",
		"seq_len",
		"pred_len",
		"online_unit",
		"num_events",
		"num_predictions",
		"prediction_anchor_count",
		"anchor_schedule_hash",
		"target_schedule_hash",
		"batch_size",
		"learning_rate",
		"fast_lr",
		"slow_lr",
		"slow_mamba_lr",
		"slow_tokenizer_lr",
		"slow_observer_lr",
		"slow_priority_sampling",
		"slow_recent_fraction",
		"slow_recent_pool_multiplier",
		"slow_priority_age_alpha",
		"slow_priority_metric",
		"slow_burnin_events",
		"lambda_anchor",
		"use_variable_age",
		"observer_mode",
		"event_memory_enabled",
		"memory_backend",
		"baseline_mode",
		"tokenizer_branch_mode",
		"tokenizer_hidden_dim",
		"memory_context_mode",
		"model_variant",
		"pretrained_state_hash",
		"checkpoint_path",
		"time_adapter",
		"history_rule",
		"query_rule",
		"hourly_aggregation",
		"value_filter",
		"feature_names",
		"input_dim",
		"time_encoder_scaled_periods",
		"time_encoder_period_hours",
		"time_encoder_local_gates",
		"time_encoder_global_gates",
		"time_encoder_gate_regularization",
		"gate_reg_weight",
		"online_prediction_start",
		"online_query_window",
		"label_delay_clock",
		"metric_weighting",
	]
	write_csv_rows(path, rows, fieldnames)


def run_physionet_p12_online_continual_eval(
	raw_root: str | Path,
	seq_len: int = 36,
	pred_len: int = 3,
	batch_size: int = 32,
	epochs: int = 200,
	patience: Optional[int] = 10,
	num_seeds: int = 5,
	seed_start: int = 2024,
	learning_rate: float = 3e-4,
	device: str = "auto",
	save_results: str | Path = "outputs/tables/physionet_p12_eventflow_online_v6_last_memory.csv",
	checkpoint_dir: Optional[str | Path] = None,
	train_steps: Optional[int] = None,
	num_workers: int = 0,
	log_interval: int = 10,
	latent_dim: int = 24,
	token_dim: int = 24,
	memory_dim: int = 24,
	observer_hidden_dim: int = 48,
	tokenizer_hidden_dim: int = 64,
	head_hidden_dim: int = 48,
	expected_feature_dim: Optional[int] = None,
	observer_dt_scale: float = DEFAULT_OBSERVER_DT_SCALE,
	use_variable_age: bool = True,
	observer_mode: str = "ct",
	memory_backend: str = "mamba2",
	disable_event_memory: bool = False,
	baseline_mode: str = "adaptive",
	tokenizer_branch_mode: str = "obs_state_time",
	train_ratio: float = 0.2,
	val_ratio: float = 0.05,
	online_mode: str = "fast",
	online_modes: Optional[str | Sequence[str]] = None,
	label_delay_time: float = 0.0,
	anchor_stride_events: int = 10,
	fast_replay_capacity: int = 10000,
	fast_batch_size: int = 32,
	fast_lr: float = 3e-4,
	lambda_pred_distill: float = 0.1,
	lambda_unc_distill: float = 0.01,
	slow_replay_capacity: int = 2000,
	slow_batch_size: int = 8,
	slow_update_interval: int = 50,
	slow_priority_sampling: bool = False,
	slow_recent_fraction: float = 0.5,
	slow_recent_pool_multiplier: float = 4.0,
	slow_priority_age_alpha: float = 0.5,
	slow_priority_metric: str = "mse",
	slow_burnin_events: int = 48,
	slow_lr: float = 3e-5,
	slow_mamba_lr: Optional[float] = 3e-5,
	slow_tokenizer_lr: float = 0.0,
	slow_observer_lr: float = 0.0,
	lambda_anchor: float = 0.001,
	parameter_anchor_weight: Optional[float] = None,
	show_progress: bool = True,
) -> List[ResultRow]:
	device_obj = _resolve_device(device)
	if device_obj.type != "cuda":
		raise RuntimeError(
			"EventFlow online continual evaluation requires CUDA. "
			"Run with --device cuda on a machine where torch.cuda.is_available() is true."
		)
	resolved_online_modes = _resolve_online_modes(online_mode, online_modes)
	if observer_mode not in OBSERVER_MODES:
		raise ValueError(f"observer_mode must be one of: {', '.join(OBSERVER_MODES)}")
	if memory_backend not in MEMORY_BACKENDS:
		raise ValueError(f"memory_backend must be one of: {', '.join(MEMORY_BACKENDS)}")
	if baseline_mode not in BASELINE_MODES:
		raise ValueError(f"baseline_mode must be one of: {', '.join(BASELINE_MODES)}")
	if tokenizer_branch_mode not in TOKENIZER_BRANCH_MODES:
		raise ValueError(
			f"tokenizer_branch_mode must be one of: {', '.join(TOKENIZER_BRANCH_MODES)}"
		)
	if parameter_anchor_weight is not None:
		lambda_anchor = parameter_anchor_weight
	if slow_mamba_lr is None:
		slow_mamba_lr = slow_lr
	if label_delay_time != 0.0:
		raise ValueError("label_delay_time must be 0 for the PhysioNet online protocol")
	if anchor_stride_events <= 0:
		raise ValueError("anchor_stride_events must be positive")

	protocol = load_physionet_p12_online_protocol(
		raw_root=raw_root,
		seq_len=seq_len,
		pred_len=pred_len,
		train_ratio=train_ratio,
		val_ratio=val_ratio,
		expected_feature_dim=expected_feature_dim,
	)
	print(
		f"Loaded online P12 protocol: train={len(protocol.train_ids)} val={len(protocol.val_ids)} "
		f"test={len(protocol.test_ids)} input_dim={protocol.input_dim} "
		f"normalization=train_only",
		flush=True,
	)

	def new_model() -> EventFlowModel:
		return _build_eventflow_model(
			input_dim=protocol.input_dim,
			latent_dim=latent_dim,
			token_dim=token_dim,
			memory_dim=memory_dim,
			observer_hidden_dim=observer_hidden_dim,
			tokenizer_hidden_dim=tokenizer_hidden_dim,
			head_hidden_dim=head_hidden_dim,
			observer_dt_scale=observer_dt_scale,
			use_variable_age=use_variable_age,
			observer_mode=observer_mode,
			memory_backend=memory_backend,
			baseline_mode=baseline_mode,
			tokenizer_branch_mode=tokenizer_branch_mode,
			disable_event_memory=disable_event_memory,
		).to(device_obj)

	rows: List[ResultRow] = []
	seed_iter = tqdm(
		range(seed_start, seed_start + num_seeds),
		desc="seeds",
		unit="seed",
		dynamic_ncols=True,
		disable=not show_progress,
	)
	for seed in seed_iter:
		print(f"Starting online continual seed={seed}", flush=True)
		_set_seed(seed)
		seq_len_max_irr, pred_len_max_irr = _rolling_lengths(
			protocol=protocol,
			pred_len=pred_len,
			label_delay_time=label_delay_time,
			anchor_stride_events=anchor_stride_events,
		)
		train_loader = _make_rolling_loader(
			protocol=protocol,
			split="train",
			pred_len=pred_len,
			label_delay_time=label_delay_time,
			anchor_stride_events=anchor_stride_events,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			batch_size=batch_size,
			shuffle=True,
			drop_last=False,
			seed=seed,
			num_workers=num_workers,
		)
		val_loader = _make_rolling_loader(
			protocol=protocol,
			split="val",
			pred_len=pred_len,
			label_delay_time=label_delay_time,
			anchor_stride_events=anchor_stride_events,
			seq_len_max_irr=seq_len_max_irr,
			pred_len_max_irr=pred_len_max_irr,
			batch_size=batch_size,
			shuffle=False,
			drop_last=False,
			seed=seed + 1,
			num_workers=num_workers,
		)
		if len(train_loader) == 0 or len(val_loader) == 0:
			raise ValueError("train/val loader is empty; reduce batch_size or check split ratios")

		model = new_model()

		train_info = train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device_obj,
			epochs=epochs,
			patience=patience,
			learning_rate=learning_rate,
			train_steps=train_steps,
			log_interval=log_interval,
			show_progress=show_progress,
		)
		assert_finite_named_parameters(model, context=f"after pretrain seed={seed}")
		val_metrics = evaluate_eventflow(
			model=model,
			loader=val_loader,
			device=device_obj,
			description=f"val seed={seed}",
			show_progress=show_progress,
		)
		rolling_val_metrics = evaluate_rolling_static_validation(
			model=model,
			protocol=protocol,
			device=device_obj,
			anchor_stride_events=anchor_stride_events,
			label_delay_time=label_delay_time,
			seed=seed + 17,
			show_progress=show_progress,
			num_workers=num_workers,
		)
		best_state = {
			key: value.detach().cpu().clone()
			for key, value in model.state_dict().items()
		}
		pretrained_state_hash = _state_hash(best_state)
		model_variant = model.model_variant
		checkpoint_path = ""
		if checkpoint_dir is not None:
			checkpoint_root = Path(checkpoint_dir)
			checkpoint_root.mkdir(parents=True, exist_ok=True)
			checkpoint_file = checkpoint_root / f"physionet_{model_variant}_seed{seed}_best.pt"
			torch.save(best_state, checkpoint_file)
			checkpoint_path = str(checkpoint_file)
		del model
		gc.collect()
		torch.cuda.empty_cache()

		for current_online_mode in resolved_online_modes:
			_set_seed(seed)
			model = new_model()
			model.load_state_dict(best_state)
			config = build_online_learning_config(
				online_mode=current_online_mode,
				fast_replay_capacity=fast_replay_capacity,
				fast_batch_size=fast_batch_size,
				fast_lr=fast_lr,
				lambda_pred_distill=lambda_pred_distill,
				lambda_unc_distill=lambda_unc_distill,
				slow_replay_capacity=slow_replay_capacity,
				slow_batch_size=slow_batch_size,
				slow_update_interval=slow_update_interval,
				slow_priority_sampling=slow_priority_sampling,
				slow_recent_fraction=slow_recent_fraction,
				slow_recent_pool_multiplier=slow_recent_pool_multiplier,
				slow_priority_age_alpha=slow_priority_age_alpha,
				slow_priority_metric=slow_priority_metric,
				slow_burnin_events=slow_burnin_events,
				slow_lr=slow_lr,
				slow_mamba_lr=slow_mamba_lr,
				slow_tokenizer_lr=slow_tokenizer_lr,
				slow_observer_lr=slow_observer_lr,
				lambda_anchor=lambda_anchor,
			)
			test_metrics = _evaluate_online_stream(
				model=model,
				protocol=protocol,
				device=device_obj,
				batch_size=1,
				num_workers=num_workers,
				label_delay_time=label_delay_time,
				online_mode=current_online_mode,
				config=config,
				seed=seed + 2,
				show_progress=show_progress,
				anchor_stride_events=anchor_stride_events,
				slow_bptt_span_hours=_resolve_slow_bptt_span_hours(
					seq_len=seq_len,
					online_mode=current_online_mode,
				),
			)
			row: ResultRow = {
				"row_type": "seed",
				"method": "eventflow",
				"split": "test",
				"seed": seed,
				"mse": test_metrics["mse"],
				"mae": test_metrics["mae"],
				"num_eval": test_metrics["num_eval"],
				"val_mse": val_metrics["mse"],
				"val_mae": val_metrics["mae"],
				"val_num_eval": val_metrics["num_eval"],
				"epochs_trained": train_info["epochs_trained"],
				"pretrain_updates": train_info["updates"],
				"best_val_mse": train_info["best_val_mse"],
				"fixed_anchor_val_mse": val_metrics["mse"],
				"fixed_anchor_val_mae": val_metrics["mae"],
				"fixed_anchor_val_num_eval": val_metrics["num_eval"],
				"fixed_anchor_best_val_mse": "",
				"selection_val_mse": val_metrics["mse"],
				"selection_val_mae": val_metrics["mae"],
				"online_mode": current_online_mode,
				"fast_updates": test_metrics["fast_updates"],
				"slow_updates": test_metrics["slow_updates"],
				"state_rebuilds": test_metrics["state_rebuilds"],
				"slow_replay_items": test_metrics["slow_replay_items"],
				"slow_replay_peak_items": test_metrics["slow_replay_peak_items"],
				"feedback_steps": test_metrics["feedback_steps"],
				"fast_loss": test_metrics["fast_loss"],
				"slow_loss": test_metrics["slow_loss"],
				"slow_supervised_loss": test_metrics["slow_supervised_loss"],
				"slow_anchor_loss": test_metrics["slow_anchor_loss"],
				"slow_gate_regularization": test_metrics["slow_gate_regularization"],
				"model_version": test_metrics["model_version"],
				"label_delay_stream_time": label_delay_time,
				"anchor_stride_events": anchor_stride_events,
				"anchor_rule": f"every_{int(anchor_stride_events)}_observed_events",
				"val_protocol": ROLLING_STATIC_VAL_PROTOCOL,
				"val_anchor_stride_events": anchor_stride_events,
				"eventflow_selection_protocol": EVENTFLOW_SELECTION_PROTOCOL,
				"source_training_protocol": SOURCE_TRAINING_PROTOCOL,
				"split_ratio": f"{train_ratio:.3g}/{val_ratio:.3g}/{1.0 - train_ratio - val_ratio:.3g}",
				"normalization": "train_patient_zscore",
				"protocol": ONLINE_PROTOCOL_NAME,
				"seq_len": seq_len,
				"pred_len": pred_len,
				"online_unit": "event",
				"num_events": test_metrics["num_events"],
				"num_predictions": test_metrics["num_predictions"],
				"prediction_anchor_count": test_metrics["prediction_anchor_count"],
				"anchor_schedule_hash": test_metrics["anchor_schedule_hash"],
				"target_schedule_hash": test_metrics["target_schedule_hash"],
				"batch_size": batch_size,
				"learning_rate": learning_rate,
				"fast_lr": fast_lr,
				"slow_lr": slow_lr,
				"slow_mamba_lr": slow_mamba_lr,
				"slow_tokenizer_lr": slow_tokenizer_lr,
				"slow_observer_lr": slow_observer_lr,
				"slow_priority_sampling": int(slow_priority_sampling),
				"slow_recent_fraction": slow_recent_fraction,
				"slow_recent_pool_multiplier": slow_recent_pool_multiplier,
				"slow_priority_age_alpha": slow_priority_age_alpha,
				"slow_priority_metric": slow_priority_metric,
				"slow_burnin_events": slow_burnin_events,
				"lambda_anchor": lambda_anchor,
				"use_variable_age": int(use_variable_age),
				"observer_mode": observer_mode,
				"event_memory_enabled": int(model.event_memory_enabled),
				"memory_backend": model.memory_backend,
				"baseline_mode": baseline_mode,
				"tokenizer_branch_mode": tokenizer_branch_mode,
				"tokenizer_hidden_dim": tokenizer_hidden_dim,
				"memory_context_mode": model.memory_context_mode,
				"model_variant": model.model_variant,
				"pretrained_state_hash": pretrained_state_hash,
				"checkpoint_path": checkpoint_path,
				"time_adapter": "hours_since_admission_div_48",
				"history_rule": "rolling_event_all_history",
				"query_rule": f"next_up_to_{int(pred_len)}_observed_events_from_anchor",
				"hourly_aggregation": "mean_with_final_bucket",
				"value_filter": "train_zscore_open_interval_neg5_pos5",
				"feature_names": json.dumps(protocol.feature_names),
				"input_dim": protocol.input_dim,
				"time_encoder_scaled_periods": json.dumps(model.time_encoder.scaled_periods.detach().cpu().tolist()),
				"time_encoder_period_hours": json.dumps((48.0 * model.time_encoder.scaled_periods).detach().cpu().tolist()),
				"time_encoder_local_gates": json.dumps(model.time_encoder.local_gates.detach().cpu().tolist()),
				"time_encoder_global_gates": json.dumps(model.time_encoder.global_gates.detach().cpu().tolist()),
				"time_encoder_gate_regularization": float(model.time_encoder.gate_regularization().detach().cpu()),
				"gate_reg_weight": DEFAULT_SLOW_GATE_REG_WEIGHT,
				"online_prediction_start": "first_available_event",
				"online_query_window": "variable_length_up_to_pred_len",
				"label_delay_clock": "stream_time",
				"metric_weighting": "forecast_instance_observed_scalar",
			}
			rows.append(row)
			print(
				f"seed={seed} mode={current_online_mode} "
				f"loader_val_mse={float(val_metrics['mse']):.6f} "
				f"stateful_val_mse={float(rolling_val_metrics['mse']):.6f} "
				f"test_mse={float(test_metrics['mse']):.6f} "
				f"test_mae={float(test_metrics['mae']):.6f} "
				f"events={int(test_metrics['num_events'])} "
				f"predictions={int(test_metrics['num_predictions'])} "
				f"fast_updates={int(test_metrics['fast_updates'])} "
				f"slow_updates={int(test_metrics['slow_updates'])}",
				flush=True,
			)
			partial_rows = rows if disable_event_memory else rows + _aggregate_rows(rows)
			_write_rows(save_results, partial_rows)
			print(f"Saved partial results to {save_results}", flush=True)
			del model, test_metrics, config
			gc.collect()
			torch.cuda.empty_cache()

		del train_loader, val_loader, train_info, val_metrics, rolling_val_metrics, best_state
		gc.collect()
		if device_obj.type == "cuda":
			torch.cuda.empty_cache()

	final_rows = rows if disable_event_memory else rows + _aggregate_rows(rows)
	_write_rows(save_results, final_rows)
	print(f"Saved results to {save_results}", flush=True)
	return final_rows


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Evaluate EventFlow online continual learning on PhysioNet P12."
	)
	parser.add_argument("--raw-root", type=str, default="data/raw/physionet/files/challenge-2012/1.0.0")
	parser.add_argument("--seq-len", type=int, default=36)
	parser.add_argument("--pred-len", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10, help="Use -1 to disable early stopping.")
	parser.add_argument("--num-seeds", type=int, default=5)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--learning-rate", type=float, default=3e-4)
	parser.add_argument("--device", type=str, default="auto")
	parser.add_argument(
		"--save-results",
		type=str,
		default="outputs/tables/physionet_p12_eventflow_online_v6_last_memory.csv",
	)
	parser.add_argument("--checkpoint-dir", type=str, default=None)
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--latent-dim", type=int, default=24)
	parser.add_argument("--token-dim", type=int, default=24)
	parser.add_argument("--memory-dim", type=int, default=24)
	parser.add_argument("--observer-hidden-dim", type=int, default=48)
	parser.add_argument("--tokenizer-hidden-dim", type=int, default=64)
	parser.add_argument(
		"--tokenizer-branch-mode",
		choices=TOKENIZER_BRANCH_MODES,
		default="obs_state_time",
	)
	parser.add_argument("--head-hidden-dim", type=int, default=48)
	parser.add_argument(
		"--expected-feature-dim",
		type=int,
		default=None,
		help="Optional feature-count assertion. By default, use the train-normalized P12 feature count.",
	)
	parser.add_argument("--observer-dt-scale", type=float, default=DEFAULT_OBSERVER_DT_SCALE)
	parser.add_argument("--observer-mode", choices=OBSERVER_MODES, default="ct")
	parser.add_argument("--memory-backend", choices=MEMORY_BACKENDS, default="mamba2")
	parser.add_argument("--disable-event-memory", action="store_true")
	parser.add_argument("--baseline-mode", choices=BASELINE_MODES, default="adaptive")
	parser.add_argument("--train-ratio", type=float, default=0.2)
	parser.add_argument("--val-ratio", type=float, default=0.05)
	parser.add_argument("--online-mode", choices=ONLINE_MODES, default="fast")
	parser.add_argument(
		"--online-modes",
		default=None,
		help="Optional comma-separated modes evaluated from the same pretrained checkpoint.",
	)
	parser.add_argument(
		"--label-delay-time",
		type=float,
		default=0.0,
		help="Delayed-label interval on the monotonic stream-time clock.",
	)
	parser.add_argument(
		"--anchor-stride-events",
		type=int,
		default=10,
		help="Only events whose patient-local event index is divisible by this value generate online targets.",
	)
	parser.add_argument("--fast-replay-capacity", type=int, default=10000)
	parser.add_argument("--fast-batch-size", type=int, default=32)
	parser.add_argument("--fast-lr", type=float, default=3e-4)
	parser.add_argument("--lambda-pred-distill", type=float, default=0.1)
	parser.add_argument("--lambda-unc-distill", type=float, default=0.01)
	parser.add_argument("--slow-replay-capacity", type=int, default=2000)
	parser.add_argument("--slow-batch-size", type=int, default=8)
	parser.add_argument("--slow-update-interval", type=int, default=50)
	parser.add_argument("--slow-priority-sampling", action="store_true")
	parser.add_argument("--slow-recent-fraction", type=float, default=0.5)
	parser.add_argument("--slow-recent-pool-multiplier", type=float, default=4.0)
	parser.add_argument("--slow-priority-age-alpha", type=float, default=0.5)
	parser.add_argument("--slow-priority-metric", choices=("mse", "mae"), default="mse")
	parser.add_argument("--slow-burnin-events", type=int, default=48)
	parser.add_argument("--slow-lr", type=float, default=3e-5)
	parser.add_argument("--slow-mamba-lr", type=float, default=3e-5)
	parser.add_argument("--slow-tokenizer-lr", type=float, default=0.0)
	parser.add_argument("--slow-observer-lr", type=float, default=0.0)
	parser.add_argument("--lambda-anchor", type=float, default=0.001)
	parser.add_argument("--parameter-anchor-weight", type=float, default=None)
	parser.set_defaults(use_variable_age=True)
	parser.add_argument("--use-variable-age", dest="use_variable_age", action="store_true")
	parser.add_argument("--no-variable-age", dest="use_variable_age", action="store_false")
	parser.add_argument("--no-progress", action="store_true")
	return parser.parse_args()


def main() -> None:
	args = _parse_args()
	patience = None if args.patience < 0 else args.patience
	run_physionet_p12_online_continual_eval(
		raw_root=args.raw_root,
		seq_len=args.seq_len,
		pred_len=args.pred_len,
		batch_size=args.batch_size,
		epochs=args.epochs,
		patience=patience,
		num_seeds=args.num_seeds,
		seed_start=args.seed_start,
		learning_rate=args.learning_rate,
		device=args.device,
		save_results=args.save_results,
		checkpoint_dir=args.checkpoint_dir,
		train_steps=args.train_steps,
		num_workers=args.num_workers,
		log_interval=args.log_interval,
		latent_dim=args.latent_dim,
		token_dim=args.token_dim,
		memory_dim=args.memory_dim,
		observer_hidden_dim=args.observer_hidden_dim,
		tokenizer_hidden_dim=args.tokenizer_hidden_dim,
		head_hidden_dim=args.head_hidden_dim,
		expected_feature_dim=args.expected_feature_dim,
		observer_dt_scale=args.observer_dt_scale,
		use_variable_age=args.use_variable_age,
		observer_mode=args.observer_mode,
		memory_backend=args.memory_backend,
		disable_event_memory=args.disable_event_memory,
		baseline_mode=args.baseline_mode,
		tokenizer_branch_mode=args.tokenizer_branch_mode,
		train_ratio=args.train_ratio,
		val_ratio=args.val_ratio,
		online_mode=args.online_mode,
		online_modes=args.online_modes,
		label_delay_time=args.label_delay_time,
		anchor_stride_events=args.anchor_stride_events,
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
		parameter_anchor_weight=args.parameter_anchor_weight,
		show_progress=not args.no_progress,
	)


if __name__ == "__main__":
	main()
