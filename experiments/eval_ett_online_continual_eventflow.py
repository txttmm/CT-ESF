from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.ett_online_reporting import (
	add_degradation,
	aggregate_rows,
	atomic_write_rows,
	completed_keys,
	json_dumps,
	read_seed_rows,
	write_plots,
)
from experiments.eventflow_apn_common import (
	MEMORY_BACKENDS,
	_build_eventflow_model,
	train_eventflow,
)
from src.datasets import ETTOnlineProtocol, collate_ett_online, validate_keep_probs
from src.models import EventFlowModel
from src.stream import (
	EventFlowOnlineRunner,
	OnlineContinualLearner,
	OnlineLearningConfig,
	OnlineObservationEvent,
	SealedTarget,
	SlowCausalReplaySample,
)
from src.stream.eventflow_online.config import (
	ONLINE_MODES,
	build_online_learning_config,
	resolve_slow_burnin_events,
)
from src.stream.eventflow_online.slow_replay import (
	StudentSlowReplayOptions,
	student_short_burnin_slow_update,
)


PROTOCOL_ID = "ett_eventflow_online_continual_v1"
HORIZON_BUCKETS = (
	("0_1h", 0.0, 1.0),
	("1_6h", 1.0, 6.0),
	("6_12h", 6.0, 12.0),
	("12_24h", 12.0, 24.0),
)
DEFAULT_KEEP_PROBS = (0.8, 0.6, 0.4, 0.3, 0.2)
ETT_SLOW_REPLAY_OPTIONS = StudentSlowReplayOptions(
	bad_update_prefix="ETT slow",
)
SOURCE_CHECKPOINT_VERSION = 1
# Bump when changing fixed model/training/preprocessing defaults that affect sources.
SOURCE_RECIPE_VERSION = 1
SOURCE_ARGUMENTS = (
	"dataset", "train_ratio", "val_ratio", "max_rows", "history_span_hours", "pred_len",
	"batch_size", "epochs", "patience", "learning_rate", "train_steps", "num_workers",
	"latent_dim", "token_dim", "memory_dim", "observer_hidden_dim", "tokenizer_hidden_dim",
	"tokenizer_branch_mode", "head_hidden_dim", "observer_mode", "memory_backend",
	"disable_event_memory", "baseline_mode", "observer_dt_scale", "use_variable_age",
)


def _set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def _state_hash(state: Dict[str, torch.Tensor]) -> str:
	digest = hashlib.sha256()
	for key in sorted(state):
		tensor = state[key].detach().cpu().contiguous()
		digest.update(key.encode("utf-8"))
		digest.update(str(tensor.dtype).encode("ascii"))
		digest.update(str(tuple(tensor.shape)).encode("ascii"))
		digest.update(tensor.numpy().tobytes())
	return digest.hexdigest()


def _config_hash(config: Dict[str, object]) -> str:
	payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
	return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_config(args: argparse.Namespace, protocol: ETTOnlineProtocol, seed: int) -> Dict[str, object]:
	"""Fingerprint source training independently of the requested online matrix."""
	return {
		"recipe_version": SOURCE_RECIPE_VERSION,
		"protocol": PROTOCOL_ID,
		"seed": int(seed),
		"arguments": {name: getattr(args, name) for name in SOURCE_ARGUMENTS},
		"data_sha256": protocol.data_sha256,
		"feature_names": list(protocol.feature_names),
		"input_dim": protocol.input_dim,
		"split_ranges": {name: list(bounds) for name, bounds in protocol.split_ranges.items()},
		"expected_interval_hours": protocol.expected_interval_hours,
		"normalization": "train_split_zscore",
		"normalization_mean": protocol.mean.tolist(),
		"normalization_std": protocol.std.tolist(),
		"sampling": "split_global_nested_bernoulli_events",
		"train_keep_prob": 0.8,
	}


def _training_metadata(train_info: Dict[str, object], pretrain_seconds: object) -> tuple[Dict[str, object], float]:
	try:
		info = {
			"epochs_trained": int(train_info["epochs_trained"]),
			"updates": int(train_info["updates"]),
			"best_val_mse": float(train_info["best_val_mse"]),
		}
		seconds = float(pretrain_seconds)
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError("checkpoint is missing valid offline training metadata") from error
	if (
		info["epochs_trained"] < 0 or info["updates"] < 0
		or not math.isfinite(info["best_val_mse"])
		or not math.isfinite(seconds) or seconds < 0.0
	):
		raise ValueError("invalid offline training metadata")
	return info, seconds


def _save_source_checkpoint(
	path: Path,
	state: Dict[str, torch.Tensor],
	source_config: Dict[str, object],
	train_info: Dict[str, object],
	pretrain_seconds: float,
) -> None:
	"""Publish a completed, validation-selected source; never an online-updated model."""
	path = Path(path)
	if path.exists():
		raise FileExistsError(f"source checkpoint already exists; use --resume or a new directory: {path}")
	info, seconds = _training_metadata(train_info, pretrain_seconds)
	payload = {
		"format_version": SOURCE_CHECKPOINT_VERSION,
		"kind": "ett_eventflow_offline_source",
		"offline_training_complete": True,
		"state_dict": state,
		"source_config": source_config,
		"source_config_hash": _config_hash(source_config),
		"pretrained_state_hash": _state_hash(state),
		"train_info": info,
		"pretrain_seconds": seconds,
	}
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = None
	try:
		with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
			temporary = Path(handle.name)
			torch.save(payload, handle)
			handle.flush()
			os.fsync(handle.fileno())
		os.replace(temporary, path)
	finally:
		if temporary is not None:
			temporary.unlink(missing_ok=True)


def _load_source_checkpoint(
	path: Path,
	source_config: Dict[str, object],
	prior_rows: Sequence[Dict[str, object]],
	run_config_hash: str,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object], float]:
	path = Path(path)
	payload = torch.load(path, map_location="cpu", weights_only=True)
	if not isinstance(payload, dict) or not payload:
		raise ValueError(f"invalid source checkpoint: {path}")
	legacy = all(isinstance(value, torch.Tensor) for value in payload.values())
	if legacy:
		# Old raw state_dict files have no provenance. Only matching original CSV
		# rows can establish the exact run configuration and source identity.
		if not prior_rows or any(
			str(row.get("config_hash", "")) != run_config_hash
			or str(row.get("data_sha256", "")) != source_config["data_sha256"]
			or str(row.get("seed", "")) != str(source_config["seed"])
			for row in prior_rows
		):
			raise ValueError("legacy source checkpoint requires matching original CSV provenance")
		state = payload
		metadata = [
			_training_metadata(
				{"epochs_trained": row.get("epochs_trained"), "updates": row.get("pretrain_updates"),
				 "best_val_mse": row.get("best_val_mse")}, row.get("pretrain_seconds"),
			)
			for row in prior_rows
		]
		if any(item != metadata[0] for item in metadata):
			raise ValueError("legacy CSV contains inconsistent source training metadata")
		train_info, pretrain_seconds = metadata[0]
	else:
		if (
			payload.get("format_version") != SOURCE_CHECKPOINT_VERSION
			or payload.get("kind") != "ett_eventflow_offline_source"
			or payload.get("offline_training_complete") is not True
		):
			raise ValueError("unsupported or incomplete offline source checkpoint")
		expected_hash = _config_hash(source_config)
		if (
			payload.get("source_config_hash") != expected_hash
			or payload.get("source_config") != source_config
		):
			raise ValueError("source checkpoint configuration/data does not match this run")
		state = payload.get("state_dict")
		train_info, pretrain_seconds = _training_metadata(
			payload.get("train_info"), payload.get("pretrain_seconds"),
		)
	if not isinstance(state, dict) or not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
		raise ValueError("source checkpoint state_dict must contain tensors")
	state_hash = _state_hash(state)
	if not legacy and payload.get("pretrained_state_hash") != state_hash:
		raise ValueError("source checkpoint weight hash mismatch")
	if prior_rows and {str(row.get("pretrained_state_hash", "")) for row in prior_rows} != {state_hash}:
		raise ValueError("source checkpoint weight hash does not match existing CSV rows")
	return state, train_info, pretrain_seconds


def _prepare_source(
	args: argparse.Namespace,
	protocol: ETTOnlineProtocol,
	seed: int,
	source_config: Dict[str, object],
	prior_rows: Sequence[Dict[str, object]],
	run_config_hash: str,
	device: torch.device,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object], float, str, bool, float]:
	variant = "eventflow_observer_only" if args.disable_event_memory else f"eventflow_memory_{args.memory_backend}"
	checkpoint_file = None
	if args.checkpoint_dir is not None:
		checkpoint_file = Path(args.checkpoint_dir) / f"{args.dataset}_{variant}_seed{seed}_best.pt"
	elif prior_rows:
		paths = {str(row.get("checkpoint_path", "")) for row in prior_rows}
		if len(paths) == 1 and "" not in paths:
			checkpoint_file = Path(next(iter(paths)))
	if checkpoint_file is not None and checkpoint_file.exists():
		if not args.resume:
			raise FileExistsError(f"source checkpoint exists; use --resume or a new directory: {checkpoint_file}")
		started = time.perf_counter()
		state, info, seconds = _load_source_checkpoint(checkpoint_file, source_config, prior_rows, run_config_hash)
		load_seconds = time.perf_counter() - started
		print(f"seed={seed} loaded offline source {checkpoint_file}; skipping source training", flush=True)
		return state, info, seconds, str(checkpoint_file.resolve()), True, load_seconds
	if prior_rows:
		raise FileNotFoundError(
			f"seed={seed} has existing results but no saved source checkpoint; "
			"restore the original checkpoint or start a new experiment"
		)
	_set_seed(seed)
	model = _build_model(args, protocol.input_dim).to(device)
	train_dataset = protocol.make_dataset("train", 0.8, args.history_span_hours, args.pred_len)
	val_dataset = protocol.make_dataset("val", 0.8, args.history_span_hours, args.pred_len)
	train_loader = _make_loader(train_dataset, args.batch_size, True, seed + 401, args.num_workers)
	val_loader = _make_loader(val_dataset, args.batch_size, False, seed + 503, args.num_workers)
	started = time.perf_counter()
	info = train_eventflow(
		model=model, train_loader=train_loader, val_loader=val_loader, device=device,
		epochs=args.epochs, patience=args.patience, learning_rate=args.learning_rate,
		train_steps=args.train_steps, log_interval=args.log_interval, show_progress=not args.no_progress,
	)
	seconds = time.perf_counter() - started
	state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
	if checkpoint_file is not None:
		_save_source_checkpoint(checkpoint_file, state, source_config, info, seconds)
	return state, info, seconds, str(checkpoint_file.resolve()) if checkpoint_file is not None else "", False, 0.0


def _make_loader(
	dataset,
	batch_size: int,
	shuffle: bool,
	seed: int,
	num_workers: int,
) -> DataLoader:
	generator = torch.Generator().manual_seed(seed)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		drop_last=False,
		num_workers=num_workers,
		generator=generator,
		collate_fn=collate_ett_online,
		pin_memory=torch.cuda.is_available(),
	)


def _masked_feature_sums(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	residual = (prediction - target) * mask
	return residual.square().sum(dim=(0, 1)), residual.abs().sum(dim=(0, 1)), mask.sum(dim=(0, 1))


class MetricAccumulator:
	def __init__(self, input_dim: int) -> None:
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.feature_mse = torch.zeros(input_dim, dtype=torch.float64)
		self.feature_mae = torch.zeros(input_dim, dtype=torch.float64)
		self.feature_count = torch.zeros(input_dim, dtype=torch.float64)
		self.bucket_sums = {name: [0.0, 0.0, 0] for name, _, _ in HORIZON_BUCKETS}
		self.gate_sum = 0.0
		self.delta_sum = 0.0
		self.candidate_sum = 0.0
		self.diag_count = 0.0
		self.forecast_instances = 0
		self.unique_targets: set[int] = set()

	def add(self, record) -> None:
		prediction = record.prediction.detach().cpu().to(torch.float64)
		target = record.target.detach().cpu().to(torch.float64)
		mask = record.metric_mask.detach().cpu().to(torch.float64)
		residual = (prediction - target) * mask
		self.mse_sum += float(residual.square().sum().item())
		self.mae_sum += float(residual.abs().sum().item())
		self.count += int(mask.sum().item())
		feature_mse, feature_mae, feature_count = _masked_feature_sums(prediction, target, mask)
		self.feature_mse += feature_mse
		self.feature_mae += feature_mae
		self.feature_count += feature_count
		horizons = torch.as_tensor(record.metadata["query_horizons"], dtype=torch.float64)
		for name, lower, upper in HORIZON_BUCKETS:
			query_mask = ((horizons > lower) & (horizons <= upper)).view(1, -1, 1).to(mask)
			bucket_mask = mask * query_mask
			bucket_residual = (prediction - target) * bucket_mask
			self.bucket_sums[name][0] += float(bucket_residual.square().sum().item())
			self.bucket_sums[name][1] += float(bucket_residual.abs().sum().item())
			self.bucket_sums[name][2] += int(bucket_mask.sum().item())
		for tensor, attribute in (
			(record.baseline_gate, "gate_sum"),
			(record.prediction_delta, "delta_sum"),
			(record.candidate_base, "candidate_sum"),
		):
			if tensor is not None:
				value = tensor.detach().cpu().to(torch.float64)
				if attribute != "gate_sum":
					value = value.abs()
				setattr(self, attribute, getattr(self, attribute) + float((value * mask).sum().item()))
		self.diag_count += float(mask.sum().item())
		self.forecast_instances += 1
		self.unique_targets.update(int(value) for value in record.metadata["target_indices"])

	def result(self, feature_names: Sequence[str]) -> Dict[str, object]:
		denominator = max(self.count, 1)
		feature_denominator = self.feature_count.clamp_min(1.0)
		buckets = {
			name: {
				"mse": values[0] / max(values[2], 1),
				"mae": values[1] / max(values[2], 1),
				"count": values[2],
			}
			for name, values in self.bucket_sums.items()
		}
		return {
			"mse": self.mse_sum / denominator,
			"mae": self.mae_sum / denominator,
			"num_eval": self.count,
			"per_feature_mse_json": json_dumps(dict(zip(feature_names, (self.feature_mse / feature_denominator).tolist()))),
			"per_feature_mae_json": json_dumps(dict(zip(feature_names, (self.feature_mae / feature_denominator).tolist()))),
			"horizon_metrics_json": json_dumps(buckets),
			"baseline_gate_mean": self.gate_sum / max(self.diag_count, 1.0),
			"prediction_delta_abs_mean": self.delta_sum / max(self.diag_count, 1.0),
			"candidate_base_abs_mean": self.candidate_sum / max(self.diag_count, 1.0),
			"forecast_instances": self.forecast_instances,
			"unique_target_timepoints": len(self.unique_targets),
		}


def _slow_replay_update(
	learner: OnlineContinualLearner,
	samples: Sequence[SlowCausalReplaySample],
) -> Optional[float]:
	return student_short_burnin_slow_update(
		learner,
		samples,
		options=ETT_SLOW_REPLAY_OPTIONS,
	)


def _iter_test_events(
	protocol: ETTOnlineProtocol,
	keep_prob: float,
	pred_len: int,
	label_delay_time: float,
	min_keep_prob: float,
	max_test_timepoints: Optional[int],
) -> Iterable[OnlineObservationEvent]:
	split = protocol.split("test")
	retained_mask = split.retained_mask(keep_prob)
	paired_mask = split.retained_mask(min_keep_prob)
	retained_indices = torch.where(retained_mask)[0]
	last_time = None
	for event_number, index_tensor in enumerate(retained_indices):
		if max_test_timepoints is not None and event_number >= max_test_timepoints:
			break
		index = int(index_tensor.item())
		event_time = float(split.times[index].item())
		dt_value = 0.0 if last_time is None else event_time - last_time
		last_time = event_time
		x = split.values[index].unsqueeze(0)
		age = torch.full_like(x, dt_value)
		target_start = index + 1
		target_end = min(target_start + pred_len, len(split.times))
		sealed_target = None
		target_times = None
		target_local_times = None
		target_global_times = None
		target_age = None
		if target_start < target_end:
			target_indices = torch.arange(target_start, target_end)
			target_times_raw = split.times[target_indices]
			target = split.values[target_indices].unsqueeze(0)
			metric_mask = torch.ones_like(target)
			replay_query_mask = retained_mask[target_indices].to(target.dtype).view(1, -1, 1)
			replay_mask = metric_mask * replay_query_mask
			target_valid = torch.ones(1, target.shape[1], dtype=target.dtype)
			prediction_id = f"{protocol.dataset_name}-test-anchor-{split.start + index}"
			target_stream_time = float(target_times_raw[-1].item())
			sealed_target = SealedTarget(
				prediction_id=prediction_id,
				target_stream_time=target_stream_time,
				label_available_stream_time=target_stream_time + label_delay_time,
				y_true=target,
				metric_mask=metric_mask,
				replay_mask=replay_mask,
				target_valid_mask=target_valid,
				metadata={
					"paired_anchor": bool(paired_mask[index].item()),
					"anchor_index": split.start + index,
					"target_indices": [split.start + int(value) for value in target_indices.tolist()],
					"query_horizons": (target_times_raw - event_time).tolist(),
				},
			)
			target_times = target_times_raw.unsqueeze(0)
			target_local_times = ((target_times_raw - split.split_start_time) / 24.0).unsqueeze(0)
			target_global_times = (target_times_raw / 24.0).unsqueeze(0)
			target_age = (target_times_raw - event_time).view(1, -1, 1).expand(-1, -1, protocol.input_dim)
		yield OnlineObservationEvent(
			stream_id=f"{protocol.dataset_name}:test",
			event_id=f"test-{split.start + index}",
			stream_time=event_time,
			event_time=event_time,
			local_time=(event_time - split.split_start_time) / 24.0,
			global_time=event_time / 24.0,
			x=x,
			mask=torch.ones_like(x),
			dt=torch.tensor([[dt_value]], dtype=x.dtype),
			age_since_observed=age,
			target_times=target_times,
			target_local_times=target_local_times,
			target_global_times=target_global_times,
			target_age_since_observed=target_age,
			sealed_target=sealed_target,
		)


def _dt_statistics(times: torch.Tensor) -> Dict[str, object]:
	if times.numel() <= 1:
		dt = torch.zeros(1, dtype=torch.float64)
	else:
		dt = (times[1:] - times[:-1]).to(torch.float64)
	quantiles = torch.quantile(dt, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64))
	histogram = torch.histc(dt.to(torch.float32), bins=8, min=0.0, max=max(float(dt.max().item()), 1.0))
	return {
		"dt_mean": float(dt.mean().item()),
		"dt_median": float(quantiles[0].item()),
		"dt_p90": float(quantiles[1].item()),
		"dt_p99": float(quantiles[2].item()),
		"dt_max": float(dt.max().item()),
		"dt_histogram_json": json_dumps(histogram.to(torch.int64).tolist()),
	}


def _build_model(args, input_dim: int) -> EventFlowModel:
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
		memory_backend=args.memory_backend,
		tokenizer_branch_mode=args.tokenizer_branch_mode,
		baseline_mode=args.baseline_mode,
		disable_event_memory=args.disable_event_memory,
	)


def _resolve_slow_burnin_events(args: argparse.Namespace) -> int:
	return resolve_slow_burnin_events(getattr(args, "slow_burnin_events", None), default=96)


def _online_config(args, online_mode: str) -> OnlineLearningConfig:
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
		slow_burnin_events=_resolve_slow_burnin_events(args),
		slow_lr=args.slow_lr,
		slow_mamba_lr=args.slow_mamba_lr,
		slow_tokenizer_lr=args.slow_tokenizer_lr,
		slow_observer_lr=args.slow_observer_lr,
		lambda_anchor=args.lambda_anchor,
	)


def run(args: argparse.Namespace) -> List[Dict[str, object]]:
	if args.device != "cuda" or not torch.cuda.is_available():
		raise RuntimeError("ETT EventFlow online experiments require --device cuda and an available CUDA device")
	device = torch.device("cuda")
	keep_probs = validate_keep_probs(float(value) for value in args.keep_probs.split(","))
	online_modes = tuple(value.strip() for value in args.online_modes.split(",") if value.strip())
	if not online_modes or any(value not in ONLINE_MODES for value in online_modes):
		raise ValueError(f"online_modes must contain only: {', '.join(ONLINE_MODES)}")
	if len(set(online_modes)) != len(online_modes) or len(set(keep_probs)) != len(keep_probs):
		raise ValueError("online_modes and keep_probs must not contain duplicates")
	if "slow" in online_modes and (
		args.disable_event_memory or args.slow_update_interval <= 0
		or max(args.slow_mamba_lr, args.slow_tokenizer_lr, args.slow_observer_lr) <= 0.0
	):
		raise ValueError("slow-only requires event memory, a positive interval, and an active slow learning rate")

	config = vars(args).copy()
	config.pop("resume", None)
	config.pop("save_results", None)
	config.pop("checkpoint_dir", None)
	if not config.get("disable_event_memory", False):
		config.pop("disable_event_memory", None)
	config_hash = _config_hash(config)
	path = Path(args.save_results)
	existing = read_seed_rows(path)
	if path.exists() and not args.resume:
		raise FileExistsError(f"result CSV already exists; use --resume: {path}")
	if existing and {str(row.get("config_hash", "")) for row in existing} != {config_hash}:
		raise ValueError("existing CSV config_hash does not match this run")
	rows: List[Dict[str, object]] = [dict(row) for row in existing]
	done = completed_keys(rows)
	if len(done) != len(rows):
		raise ValueError("existing CSV contains duplicate seed result keys")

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
		source_config = _source_config(args, protocol, seed)
		source_hash = _config_hash(source_config)
		seed_rows = [row for row in rows if str(row.get("seed")) == str(seed)]
		# Validate before skipping completed seeds: unchanged paths can hide changed data.
		if seed_rows and any(
			str(row.get("data_sha256", "")) != protocol.data_sha256
			or str(row.get("feature_names", "")) != json_dumps(protocol.feature_names)
			or str(row.get("source_config_hash", "")) not in {"", source_hash}
			for row in seed_rows
		):
			raise ValueError(f"existing CSV source configuration/data mismatch for seed={seed}")
		prior_hashes = {str(row.get("pretrained_state_hash", "")) for row in seed_rows}
		if seed_rows and ("" in prior_hashes or len(prior_hashes) != 1):
			raise ValueError(f"existing CSV has missing/inconsistent source weight hashes for seed={seed}")
		expected_keys = {
			(args.dataset, str(seed), mode, str(keep), view, args.baseline_mode)
			for mode in online_modes
			for keep in keep_probs
			for view in ("native", "paired_anchor")
		}
		if expected_keys and expected_keys.issubset(done):
			print(f"seed={seed} all requested online combinations complete; skipping", flush=True)
			continue
		best_state, train_info, pretrain_seconds, checkpoint_path, source_loaded, source_load_seconds = _prepare_source(
			args, protocol, seed, source_config, seed_rows, config_hash, device,
		)
		pretrained_hash = _state_hash(best_state)
		gc.collect()
		torch.cuda.empty_cache()

		for online_mode in online_modes:
			for keep_prob in keep_probs:
				key_prefix = (args.dataset, str(seed), online_mode, str(keep_prob))
				if all(key_prefix + (view, args.baseline_mode) in done for view in ("native", "paired_anchor")):
					continue
				_set_seed(seed)
				model = _build_model(args, protocol.input_dim).to(device)
				model.load_state_dict(best_state)
				config_online = _online_config(args, online_mode)
				learner = OnlineContinualLearner(
					model=model,
					config=config_online,
					device=device,
					slow_update_fn=_slow_replay_update if config_online.slow_enabled else None,
					seed=seed + 701,
				)
				runner = EventFlowOnlineRunner(
					model=model,
					learner=learner,
					device=device,
					online_mode=online_mode,
					slow_bptt_span_hours=args.history_span_hours,
				)
				metrics = {
					"native": MetricAccumulator(protocol.input_dim),
					"paired_anchor": MetricAccumulator(protocol.input_dim),
				}
				torch.cuda.reset_peak_memory_stats(device)
				online_started = time.perf_counter()
				events = _iter_test_events(
					protocol,
					keep_prob,
					args.pred_len,
					args.label_delay_time,
					min(keep_probs),
					args.max_test_timepoints,
				)
				iterator = tqdm(events, desc=f"{online_mode}/keep={keep_prob}", disable=args.no_progress)
				for event in iterator:
					result = runner.process_event(event)
					for record in result.feedback:
						metrics["native"].add(record)
						if bool(record.metadata.get("paired_anchor", False)):
							metrics["paired_anchor"].add(record)
				flush = runner.flush_metrics_only()
				for record in flush.feedback:
					metrics["native"].add(record)
					if bool(record.metadata.get("paired_anchor", False)):
						metrics["paired_anchor"].add(record)
				online_seconds = time.perf_counter() - online_started
				retained_times = protocol.retained_event_times("test", keep_prob)
				dt_stats = _dt_statistics(retained_times)
				# Both views belong to one completed stream. Replace any partial pair
				# together only after the rerun and terminal scoring have succeeded.
				rows = [
					row for row in rows
					if tuple(str(row.get(field, "")) for field in ("dataset", "seed", "online_mode", "keep_prob"))
					!= key_prefix
				]
				for view, accumulator in metrics.items():
					key = key_prefix + (view, args.baseline_mode)
					row: Dict[str, object] = {
						"row_type": "seed",
						"protocol": PROTOCOL_ID,
						"dataset": args.dataset,
						"seed": seed,
						"online_mode": online_mode,
						"keep_prob": keep_prob,
						"metric_view": view,
						"requested_keep_prob": keep_prob,
						"realized_keep_prob": protocol.realized_keep_prob("test", keep_prob),
						"retained_events": int(retained_times.numel()),
						"prediction_steps": runner.prediction_steps,
						"feedback_steps": learner.feedback_step,
						"fast_updates": learner.fast_updates,
						"slow_updates": learner.slow_updates,
						"state_rebuilds": runner.rebuild_count,
						"rebuild_seconds": runner.rebuild_seconds,
						"pretrain_seconds": pretrain_seconds,
						"online_seconds": online_seconds,
						"parameter_count": sum(parameter.numel() for parameter in model.parameters()),
						"cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
						"fast_replay_items": len(learner.fast_replay),
						"fast_replay_peak_items": learner.fast_replay.peak_items,
						"slow_replay_items": len(learner.slow_replay),
						"slow_replay_peak_items": learner.slow_replay.peak_items,
						"slow_replay_peak_bytes": learner.slow_replay.peak_bytes,
						"slow_replay_current_bytes": learner.slow_replay.current_bytes,
						"slow_replay_max_history_length": learner.slow_replay.max_history_length,
						"fast_version_lag_mean": learner.fast_version_lag_sum / max(learner.fast_version_lag_count, 1),
						"fast_version_lag_max": learner.fast_version_lag_max,
						"epochs_trained": train_info["epochs_trained"],
						"pretrain_updates": train_info["updates"],
						"best_val_mse": train_info["best_val_mse"],
						"pretrained_state_hash": pretrained_hash,
						"source_config_hash": source_hash,
						"source_checkpoint_loaded": int(source_loaded),
						"source_checkpoint_load_seconds": source_load_seconds,
						"config_hash": config_hash,
						"csv_path": str(protocol.csv_path),
						"data_sha256": protocol.data_sha256,
						"feature_names": json_dumps(protocol.feature_names),
						"input_dim": protocol.input_dim,
						"history_span_hours": args.history_span_hours,
						"pred_len": args.pred_len,
						"train_ratio": args.train_ratio,
						"val_ratio": args.val_ratio,
						"train_keep_prob": 0.8,
						"normalization": "train_split_zscore",
						"sampling": "split_global_nested_bernoulli_events",
						"expected_interval_hours": protocol.expected_interval_hours,
						"label_delay_stream_time": args.label_delay_time,
						"fast_lr": args.fast_lr,
						"slow_lr": args.slow_lr,
						"slow_mamba_lr": args.slow_mamba_lr,
						"slow_tokenizer_lr": args.slow_tokenizer_lr,
						"slow_observer_lr": args.slow_observer_lr,
						"slow_update_interval": args.slow_update_interval,
						"slow_priority_sampling": int(args.slow_priority_sampling),
						"slow_recent_fraction": args.slow_recent_fraction,
						"slow_recent_pool_multiplier": args.slow_recent_pool_multiplier,
						"slow_priority_age_alpha": args.slow_priority_age_alpha,
						"slow_priority_metric": args.slow_priority_metric,
						"slow_burnin_events": _resolve_slow_burnin_events(args),
						"event_memory_enabled": int(model.event_memory_enabled),
						"memory_context_mode": model.memory_context_mode,
						"model_variant": model.model_variant,
						"observer_mode": args.observer_mode,
						"memory_backend": model.memory_backend,
						"baseline_mode": args.baseline_mode,
						"use_variable_age": int(args.use_variable_age),
						"tokenizer_branch_mode": args.tokenizer_branch_mode,
						"tokenizer_hidden_dim": args.tokenizer_hidden_dim,
						"checkpoint_path": checkpoint_path,
					}
					row.update(learner.timing.to_dict())
					row.update(accumulator.result(protocol.feature_names))
					row.update(dt_stats)
					rows.append(row)
					done.add(key)
				add_degradation(rows)
				atomic_write_rows(path, rows)
				del runner, learner, model
				gc.collect()
				torch.cuda.empty_cache()

	add_degradation(rows)
	final_rows = rows if args.disable_event_memory else rows + aggregate_rows(rows)
	atomic_write_rows(path, final_rows)
	write_plots(path, rows)
	return final_rows


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Strict stateful EventFlow online continual learning on ETT.")
	parser.add_argument("--csv-path", required=True)
	parser.add_argument("--dataset", choices=("ETTh1", "ETTh2", "ETTm1", "ETTm2"), required=True)
	parser.add_argument("--save-results", required=True)
	parser.add_argument("--checkpoint-dir", default=None, help="Save validation-best offline sources for reuse on --resume.")
	parser.add_argument("--resume", action="store_true", help="Reuse verified offline sources, skip complete combinations, restart incomplete streams.")
	parser.add_argument("--train-ratio", type=float, default=0.2)
	parser.add_argument("--val-ratio", type=float, default=0.05)
	parser.add_argument("--history-span-hours", type=float, default=96.0)
	parser.add_argument("--pred-len", type=int, default=24)
	parser.add_argument("--keep-probs", default="0.8,0.6,0.4,0.3,0.2")
	parser.add_argument("--online-modes", default="static,fast,fast_slow", help="Comma-separated modes: static,fast,slow,fast_slow.")
	parser.add_argument("--batch-size", type=int, default=None)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10)
	parser.add_argument("--learning-rate", type=float, default=3e-4)
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-seeds", type=int, default=5)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--max-rows", type=int, default=None)
	parser.add_argument("--max-test-timepoints", type=int, default=None)
	parser.add_argument("--device", choices=("cuda",), default="cuda")
	parser.add_argument("--latent-dim", type=int, default=24)
	parser.add_argument("--token-dim", type=int, default=24)
	parser.add_argument("--memory-dim", type=int, default=24)
	parser.add_argument("--observer-hidden-dim", type=int, default=48)
	parser.add_argument("--tokenizer-hidden-dim", type=int, default=64)
	parser.add_argument(
		"--tokenizer-branch-mode",
		choices=("obs", "obs_time", "obs_state", "obs_state_time"),
		default="obs_state_time",
	)
	parser.add_argument("--head-hidden-dim", type=int, default=48)
	parser.add_argument("--observer-mode", choices=("ct", "no_ct"), default="ct")
	parser.add_argument("--memory-backend", choices=MEMORY_BACKENDS, default="mamba2")
	parser.add_argument("--disable-event-memory", action="store_true")
	parser.add_argument("--baseline-mode", choices=("adaptive", "persistence"), default="adaptive")
	parser.add_argument("--observer-dt-scale", type=float, default=1.0)
	parser.set_defaults(use_variable_age=False)
	parser.add_argument("--use-variable-age", dest="use_variable_age", action="store_true")
	parser.add_argument("--no-variable-age", dest="use_variable_age", action="store_false")
	parser.add_argument("--label-delay-time", type=float, default=0.0)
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
	parser.add_argument("--no-progress", action="store_true")
	args = parser.parse_args()
	if args.batch_size is None:
		args.batch_size = 32 if args.dataset.startswith("ETTh") else 16
	return args


if __name__ == "__main__":
	run(_parse_args())
