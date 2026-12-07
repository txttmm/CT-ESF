from __future__ import annotations

import random
import warnings
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .label_delay_queue import LabelDelayQueue


TensorDict = Dict[str, torch.Tensor]


PROFILE_TIMING_FIELDS = (
	"profile_event_step_seconds",
	"profile_prediction_seconds",
	"profile_causal_sample_seconds",
	"profile_feedback_seconds",
	"profile_fast_update_seconds",
	"profile_slow_sample_seconds",
	"profile_slow_update_total_seconds",
	"profile_slow_student_replay_seconds",
	"profile_slow_loss_seconds",
	"profile_slow_backward_seconds",
	"profile_slow_optimizer_seconds",
	"profile_rebuild_seconds",
)

PROFILE_COUNT_FIELDS = (
	"profile_short_burnin_batch_fallback_count",
)

PROFILE_FIELDS = PROFILE_TIMING_FIELDS + PROFILE_COUNT_FIELDS


class OnlineTimingStats:
	"""Cumulative wall-clock profiler for EventFlow online execution."""

	def __init__(self, device: Optional[torch.device] = None) -> None:
		self.device = torch.device(device) if device is not None else None
		self._values = {field: 0.0 for field in PROFILE_FIELDS}

	def _sync(self) -> None:
		if (
			self.device is not None
			and self.device.type == "cuda"
			and torch.cuda.is_available()
		):
			torch.cuda.synchronize(self.device)

	@contextmanager
	def measure(self, field: str) -> Iterator[None]:
		if field not in PROFILE_TIMING_FIELDS:
			raise ValueError(f"unknown online timing field: {field}")
		self._sync()
		started = time.perf_counter()
		try:
			yield
		finally:
			self._sync()
			self._values[field] += time.perf_counter() - started

	def increment(self, field: str, value: float = 1.0) -> None:
		if field not in PROFILE_COUNT_FIELDS:
			raise ValueError(f"unknown online profile count field: {field}")
		self._values[field] += float(value)

	def to_dict(self) -> Dict[str, float]:
		return dict(self._values)


@dataclass
class OnlineLearningConfig:
	enabled: bool = True
	fast_replay_capacity: int = 10000
	fast_batch_size: int = 32
	fast_lr: float = 3e-4
	lambda_pred_distill: float = 0.1
	lambda_unc_distill: float = 0.01
	slow_enabled: bool = False
	slow_burnin_events: int = 96
	slow_replay_capacity: int = 2000
	slow_batch_size: int = 8
	slow_update_interval: int = 50
	slow_priority_sampling: bool = False
	slow_recent_fraction: float = 0.5
	slow_recent_pool_multiplier: float = 4.0
	slow_priority_age_alpha: float = 0.5
	slow_priority_metric: str = "mse"
	slow_lr: float = 3e-5
	slow_mamba_lr: Optional[float] = 3e-5
	slow_tokenizer_lr: float = 0.0
	slow_observer_lr: float = 0.0
	lambda_anchor: float = 0.001
	parameter_anchor_weight: float = 0.001
	storage_device: str = "cpu"
	# Independent of the master switch: slow-only still consumes revealed feedback.
	fast_enabled: bool = True


@dataclass
class FastLatentSnapshot:
	prediction_id: str
	prediction_time: float
	target_time: float
	label_available_time: float
	model_version: int
	horizon: torch.Tensor
	h_t: torch.Tensor
	query_time_embedding: torch.Tensor
	query_state: TensorDict
	baseline_state: TensorDict
	old_prediction: torch.Tensor
	old_uncertainty: Optional[torch.Tensor] = None
	baseline_gate: Optional[torch.Tensor] = None
	prediction_delta: Optional[torch.Tensor] = None
	candidate_base: Optional[torch.Tensor] = None
	y_true: Optional[torch.Tensor] = None
	target_mask: Optional[torch.Tensor] = None
	target_valid_mask: Optional[torch.Tensor] = None
	query_length: int = 0
	created_step: int = 0
	replay_age: int = 0


@dataclass
class SlowCausalReplaySample:
	prediction_id: str
	prediction_time: float
	target_time: float
	label_available_time: float
	model_version: int
	causal_sample: Dict[str, Any]
	y_true: torch.Tensor
	target_mask: Optional[torch.Tensor]
	old_prediction: torch.Tensor
	old_uncertainty: Optional[torch.Tensor] = None
	created_step: int = 0
	replay_age: int = 0
	priority: float = 0.0


@dataclass
class OnlineStepResult:
	prediction_id: str
	prediction: torch.Tensor
	revealed_ids: List[str]
	eval_mse_sum: float
	eval_mae_sum: float
	eval_count: int
	fast_loss: Optional[float]
	slow_loss: Optional[float]
	pending_count: int
	slow_rebuild_required: bool = False


@dataclass
class FeedbackRecord:
	prediction_id: str
	prediction: torch.Tensor
	target: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	target_valid_mask: torch.Tensor
	metadata: Dict[str, object]
	baseline_gate: Optional[torch.Tensor] = None
	prediction_delta: Optional[torch.Tensor] = None
	candidate_base: Optional[torch.Tensor] = None


@dataclass
class FeedbackBatchResult:
	records: List[FeedbackRecord]
	fast_loss: Optional[float]
	slow_loss: Optional[float]
	slow_rebuild_required: bool


def _clone_tree(value, storage_device: Optional[str] = "cpu"):
	if value is None:
		return None
	if torch.is_tensor(value):
		output = value.detach().clone()
		if storage_device is not None:
			output = output.to(device=torch.device(storage_device))
		return output
	if isinstance(value, dict):
		return {key: _clone_tree(child, storage_device=storage_device) for key, child in value.items()}
	if isinstance(value, (str, int, float, bool)):
		return value
	raise TypeError(f"cannot clone value of type {type(value).__name__}")


def _clone_fast_snapshot(snapshot: FastLatentSnapshot, storage_device: str) -> FastLatentSnapshot:
	return FastLatentSnapshot(
		prediction_id=snapshot.prediction_id,
		prediction_time=float(snapshot.prediction_time),
		target_time=float(snapshot.target_time),
		label_available_time=float(snapshot.label_available_time),
		model_version=int(snapshot.model_version),
		horizon=_clone_tree(snapshot.horizon, storage_device),
		h_t=_clone_tree(snapshot.h_t, storage_device),
		query_time_embedding=_clone_tree(snapshot.query_time_embedding, storage_device),
		query_state=_clone_tree(snapshot.query_state, storage_device),
		baseline_state=_clone_tree(snapshot.baseline_state, storage_device),
		old_prediction=_clone_tree(snapshot.old_prediction, storage_device),
		old_uncertainty=_clone_tree(snapshot.old_uncertainty, storage_device),
		baseline_gate=_clone_tree(snapshot.baseline_gate, storage_device),
		prediction_delta=_clone_tree(snapshot.prediction_delta, storage_device),
		candidate_base=_clone_tree(snapshot.candidate_base, storage_device),
		y_true=_clone_tree(snapshot.y_true, storage_device),
		target_mask=_clone_tree(snapshot.target_mask, storage_device),
		target_valid_mask=_clone_tree(snapshot.target_valid_mask, storage_device),
		query_length=int(snapshot.query_length or snapshot.old_prediction.shape[1]),
		created_step=int(snapshot.created_step),
		replay_age=int(snapshot.replay_age),
	)


def _tree_to_device(value, device: torch.device):
	if value is None:
		return None
	if torch.is_tensor(value):
		return value.to(device=device)
	if isinstance(value, dict):
		return {key: _tree_to_device(child, device=device) for key, child in value.items()}
	return value


def _cat_tensors(values: Sequence[torch.Tensor]) -> torch.Tensor:
	if not values:
		raise ValueError("values must not be empty")
	return torch.cat([value.detach() for value in values], dim=0)


def _cat_optional_tensors(values: Sequence[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
	if not values or any(value is None for value in values):
		return None
	return _cat_tensors([value for value in values if value is not None])


def _cat_tensor_dicts(values: Sequence[TensorDict]) -> TensorDict:
	if not values:
		raise ValueError("values must not be empty")
	keys = tuple(values[0].keys())
	return {key: _cat_tensors([value[key] for value in values]) for key in keys}


def _pad_query_tensor(value: torch.Tensor, query_len: int, max_query_len: int) -> torch.Tensor:
	if value.dim() < 2 or value.shape[1] != query_len or query_len == max_query_len:
		return value
	padding = list(value.shape)
	padding[1] = max_query_len - query_len
	return torch.cat([value, torch.zeros(*padding, dtype=value.dtype, device=value.device)], dim=1)


def _pad_query_dict(value: TensorDict, query_len: int, max_query_len: int) -> TensorDict:
	return {
		key: _pad_query_tensor(tensor, query_len, max_query_len)
		for key, tensor in value.items()
	}


def _masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
	if prediction.shape != target.shape:
		raise ValueError("prediction and target must have the same shape")
	if mask is None:
		return F.mse_loss(prediction, target)
	mask = torch.nan_to_num(mask.to(device=target.device, dtype=target.dtype), nan=0.0).clamp(0.0, 1.0)
	if mask.shape != target.shape:
		raise ValueError("mask must have the same shape as target")
	residual = (prediction - target) * mask
	return torch.square(residual).sum() / mask.sum().clamp_min(1.0)


def _masked_priority(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: Optional[torch.Tensor],
	metric: str,
) -> torch.Tensor:
	if metric == "mse":
		return _masked_mse(prediction, target, mask)
	if metric != "mae":
		raise ValueError("slow_priority_metric must be 'mse' or 'mae'")
	if prediction.shape != target.shape:
		raise ValueError("prediction and target must have the same shape")
	if mask is None:
		return F.l1_loss(prediction, target)
	mask = torch.nan_to_num(mask.to(device=target.device, dtype=target.dtype), nan=0.0).clamp(0.0, 1.0)
	if mask.shape != target.shape:
		raise ValueError("mask must have the same shape as target")
	residual = torch.abs(prediction - target) * mask
	return residual.sum() / mask.sum().clamp_min(1.0)


def _masked_metric_sums(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: Optional[torch.Tensor],
) -> tuple[float, float, int]:
	if prediction.shape != target.shape:
		raise ValueError("prediction and target must have the same shape")
	if mask is None:
		mask = torch.ones_like(target)
	else:
		mask = torch.nan_to_num(mask.to(device=target.device, dtype=target.dtype), nan=0.0).clamp(0.0, 1.0)
	residual = (prediction.to(device=target.device, dtype=target.dtype) - target) * mask
	return (
		float(torch.square(residual).sum().item()),
		float(torch.abs(residual).sum().item()),
		int(mask.sum().item()),
	)


class FastLatentReplayBuffer:
	def __init__(self, capacity: int, storage_device: str = "cpu") -> None:
		if capacity <= 0:
			raise ValueError("capacity must be positive")
		self.capacity = int(capacity)
		self.storage_device = storage_device
		self._items: List[FastLatentSnapshot] = []
		self._by_id: Dict[str, FastLatentSnapshot] = {}
		self.peak_items = 0

	def __len__(self) -> int:
		return len(self._items)

	def add(self, snapshot: FastLatentSnapshot) -> None:
		if snapshot.prediction_id in self._by_id:
			raise ValueError(f"duplicate prediction_id: {snapshot.prediction_id}")
		stored = _clone_fast_snapshot(snapshot, self.storage_device)
		self._items.append(stored)
		self._by_id[stored.prediction_id] = stored
		self.peak_items = max(self.peak_items, len(self._items))
		self._trim_labeled()

	def _trim_labeled(self) -> None:
		while len(self.labeled()) > self.capacity:
			for index, item in enumerate(self._items):
				if item.y_true is not None:
					removed = self._items.pop(index)
					self._by_id.pop(removed.prediction_id, None)
					break

	def get(self, prediction_id: str) -> FastLatentSnapshot:
		if prediction_id not in self._by_id:
			raise KeyError(f"unknown prediction_id: {prediction_id}")
		return self._by_id[prediction_id]

	def attach_label(
		self,
		prediction_id: str,
		y_true: torch.Tensor,
		target_mask: Optional[torch.Tensor] = None,
	) -> None:
		snapshot = self.get(prediction_id)
		if snapshot.y_true is not None:
			raise ValueError(f"label already attached for prediction_id: {prediction_id}")
		snapshot.y_true = _clone_tree(y_true, self.storage_device)
		snapshot.target_mask = _clone_tree(target_mask, self.storage_device)
		self._trim_labeled()

	def labeled(self) -> List[FastLatentSnapshot]:
		return [item for item in self._items if item.y_true is not None]

	def sample(
		self,
		batch_size: int,
		rng: random.Random,
		min_model_version: Optional[int] = None,
		max_replay_age: Optional[int] = None,
	) -> Optional[Dict[str, object]]:
		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		candidates = self.labeled()
		if min_model_version is not None:
			candidates = [item for item in candidates if item.model_version >= min_model_version]
		if max_replay_age is not None:
			candidates = [item for item in candidates if item.replay_age <= max_replay_age]
		if not candidates:
			return None
		count = min(batch_size, len(candidates))
		selected = rng.sample(candidates, count)
		for item in selected:
			item.replay_age += 1
		max_query_len = max(item.query_length for item in selected)
		def pad(value: torch.Tensor, item: FastLatentSnapshot) -> torch.Tensor:
			return _pad_query_tensor(value, item.query_length, max_query_len)
		def pad_dict(value: TensorDict, item: FastLatentSnapshot) -> TensorDict:
			return _pad_query_dict(value, item.query_length, max_query_len)
		return {
			"prediction_ids": [item.prediction_id for item in selected],
			"horizon": _cat_tensors([pad(item.horizon, item) for item in selected]),
			"h_t": _cat_tensors([item.h_t for item in selected]),
			"query_time_embedding": _cat_tensors([pad(item.query_time_embedding, item) for item in selected]),
			"query_state": _cat_tensor_dicts([pad_dict(item.query_state, item) for item in selected]),
			"baseline_state": _cat_tensor_dicts([pad_dict(item.baseline_state, item) for item in selected]),
			"old_prediction": _cat_tensors([pad(item.old_prediction, item) for item in selected]),
			"old_uncertainty": _cat_optional_tensors([
				pad(item.old_uncertainty, item) if item.old_uncertainty is not None else None
				for item in selected
			]),
			"y_true": _cat_tensors([pad(item.y_true, item) for item in selected if item.y_true is not None]),
			"target_mask": _cat_optional_tensors([
				pad(item.target_mask, item) if item.target_mask is not None else None
				for item in selected
			]),
			"target_valid_mask": _cat_tensors([
				pad(
					item.target_valid_mask
					if item.target_valid_mask is not None
					else torch.ones(1, item.query_length, device=item.old_prediction.device),
					item,
				)
				for item in selected
			]),
			"model_version": torch.tensor([item.model_version for item in selected], dtype=torch.long),
			"replay_age": torch.tensor([item.replay_age for item in selected], dtype=torch.long),
		}


class SlowCausalReplayBuffer:
	def __init__(self, capacity: int, storage_device: str = "cpu") -> None:
		if capacity <= 0:
			raise ValueError("capacity must be positive")
		self.capacity = int(capacity)
		self.storage_device = storage_device
		self._items: List[SlowCausalReplaySample] = []
		self.peak_items = 0
		self.current_bytes = 0
		self.peak_bytes = 0
		self.max_history_length = 0
		self._warned_over_8gb = False

	def __len__(self) -> int:
		return len(self._items)

	def add(self, sample: SlowCausalReplaySample) -> None:
		if sample.y_true is None:
			raise ValueError("slow causal replay samples must already have y_true")
		stored = SlowCausalReplaySample(
			prediction_id=sample.prediction_id,
			prediction_time=float(sample.prediction_time),
			target_time=float(sample.target_time),
			label_available_time=float(sample.label_available_time),
			model_version=int(sample.model_version),
			causal_sample=_clone_tree(sample.causal_sample, self.storage_device),
			y_true=_clone_tree(sample.y_true, self.storage_device),
			target_mask=_clone_tree(sample.target_mask, self.storage_device),
			old_prediction=_clone_tree(sample.old_prediction, self.storage_device),
			old_uncertainty=_clone_tree(sample.old_uncertainty, self.storage_device),
			created_step=int(sample.created_step),
			replay_age=int(sample.replay_age),
			priority=self._sanitize_priority(sample.priority),
		)
		self._items.append(stored)
		self.peak_items = max(self.peak_items, len(self._items))
		item_bytes = self._tree_bytes(stored.causal_sample)
		item_bytes += self._tree_bytes(stored.y_true) + self._tree_bytes(stored.target_mask)
		item_bytes += self._tree_bytes(stored.old_prediction) + self._tree_bytes(stored.old_uncertainty)
		setattr(stored, "storage_bytes", item_bytes)
		self.current_bytes += item_bytes
		self.peak_bytes = max(self.peak_bytes, self.current_bytes)
		history = stored.causal_sample.get("history_length")
		if torch.is_tensor(history) and history.numel() > 0:
			self.max_history_length = max(self.max_history_length, int(history.max().item()))
		if self.peak_bytes > 8 * 1024**3 and not self._warned_over_8gb:
			warnings.warn("slow replay storage exceeded 8GB", RuntimeWarning, stacklevel=2)
			self._warned_over_8gb = True
		while len(self._items) > self.capacity:
			removed = self._items.pop(0)
			self.current_bytes -= int(getattr(removed, "storage_bytes", 0))

	@staticmethod
	def _tree_bytes(value) -> int:
		if value is None:
			return 0
		if torch.is_tensor(value):
			return value.numel() * value.element_size()
		if isinstance(value, dict):
			return sum(SlowCausalReplayBuffer._tree_bytes(child) for child in value.values())
		return 0

	def sample(self, batch_size: int, rng: random.Random) -> List[SlowCausalReplaySample]:
		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		if not self._items:
			return []
		count = min(batch_size, len(self._items))
		selected = rng.sample(self._items, count)
		for item in selected:
			item.replay_age += 1
		return selected

	@staticmethod
	def _sanitize_priority(value: float) -> float:
		try:
			priority = float(value)
		except (TypeError, ValueError):
			return 0.0
		if not torch.isfinite(torch.tensor(priority)):
			return 0.0
		return max(priority, 0.0)

	def sample_priority_recent(
		self,
		batch_size: int,
		rng: random.Random,
		recent_fraction: float = 0.5,
		recent_pool_multiplier: float = 4.0,
		priority_age_alpha: float = 0.5,
	) -> List[SlowCausalReplaySample]:
		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		if not 0.0 <= recent_fraction <= 1.0:
			raise ValueError("recent_fraction must be in [0, 1]")
		if recent_pool_multiplier < 1.0:
			raise ValueError("recent_pool_multiplier must be at least 1")
		if priority_age_alpha < 0.0:
			raise ValueError("priority_age_alpha must be non-negative")
		if not self._items:
			return []

		count = min(batch_size, len(self._items))
		recent_count = min(count, int(round(count * recent_fraction)))
		priority_count = count - recent_count
		selected: List[SlowCausalReplaySample] = []
		selected_ids: set[int] = set()

		def add_items(items: Sequence[SlowCausalReplaySample]) -> None:
			for item in items:
				identity = id(item)
				if identity in selected_ids:
					continue
				selected.append(item)
				selected_ids.add(identity)

		if recent_count > 0:
			recent_pool_size = max(count, int(count * recent_pool_multiplier))
			recent_pool = self._items[-recent_pool_size:]
			add_items(rng.sample(recent_pool, min(recent_count, len(recent_pool))))

		if priority_count > 0:
			remaining = [item for item in self._items if id(item) not in selected_ids]
			ranked = []
			for item in remaining:
				priority = self._sanitize_priority(item.priority)
				effective_priority = priority / ((item.replay_age + 1) ** priority_age_alpha)
				ranked.append((effective_priority, rng.random(), item))
			ranked.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
			add_items([entry[2] for entry in ranked[:priority_count]])

		if len(selected) < count:
			remaining = [item for item in self._items if id(item) not in selected_ids]
			add_items(rng.sample(remaining, min(count - len(selected), len(remaining))))

		for item in selected:
			item.replay_age += 1
		return selected

	def sample_labeled(
		self,
		batch_size: int,
		rng: random.Random,
		priority_sampling: bool = False,
		recent_fraction: float = 0.5,
		recent_pool_multiplier: float = 4.0,
		priority_age_alpha: float = 0.5,
	) -> List[SlowCausalReplaySample]:
		if not priority_sampling:
			return self.sample(batch_size=batch_size, rng=rng)
		return self.sample_priority_recent(
			batch_size=batch_size,
			rng=rng,
			recent_fraction=recent_fraction,
			recent_pool_multiplier=recent_pool_multiplier,
			priority_age_alpha=priority_age_alpha,
		)


SlowUpdateFn = Callable[["OnlineContinualLearner", Sequence[SlowCausalReplaySample]], Optional[float]]
SnapshotBuilder = Callable[[int, int], FastLatentSnapshot]


class OnlineContinualLearner:
	"""Delayed-label learner that predicts before revealing labels or updating."""

	def __init__(
		self,
		model: nn.Module,
		config: Optional[OnlineLearningConfig] = None,
		device: Optional[torch.device] = None,
		fast_optimizer: Optional[torch.optim.Optimizer] = None,
		slow_optimizer: Optional[torch.optim.Optimizer] = None,
		slow_update_fn: Optional[SlowUpdateFn] = None,
		seed: int = 0,
	) -> None:
		self.model = model
		self.config = config or OnlineLearningConfig()
		self.config.slow_priority_metric = str(self.config.slow_priority_metric).lower()
		if self.config.slow_priority_metric not in {"mse", "mae"}:
			raise ValueError("slow_priority_metric must be 'mse' or 'mae'")
		self.config.slow_burnin_events = int(self.config.slow_burnin_events)
		if self.config.slow_burnin_events < 0:
			raise ValueError("slow_burnin_events must be non-negative")
		self.device = device or next(model.parameters()).device
		self.label_queue = LabelDelayQueue()
		self.fast_replay = FastLatentReplayBuffer(
			capacity=self.config.fast_replay_capacity,
			storage_device=self.config.storage_device,
		)
		self.slow_replay = SlowCausalReplayBuffer(
			capacity=self.config.slow_replay_capacity,
			storage_device=self.config.storage_device,
		)
		self.rng = random.Random(seed)
		self.fast_optimizer = None
		if self.config.fast_enabled:
			self.fast_optimizer = fast_optimizer or torch.optim.Adam(
				self.fast_parameters(),
				lr=self.config.fast_lr,
			)
		event_memory_enabled = bool(getattr(self.model, "event_memory_enabled", True))
		self.slow_learning_enabled = bool(self.config.slow_enabled and event_memory_enabled)
		self.slow_optimizer = slow_optimizer if event_memory_enabled else None
		if self.slow_learning_enabled and self.slow_optimizer is None:
			parameter_groups = self.slow_optimizer_param_groups()
			if parameter_groups:
				self.slow_optimizer = torch.optim.Adam(
					parameter_groups,
					lr=self.config.slow_lr,
				)
		if self.slow_learning_enabled and self.slow_optimizer is None:
			self.slow_learning_enabled = False
		self.slow_update_fn = slow_update_fn
		self.timing = OnlineTimingStats(device=self.device)
		self.anchor_parameters = (
			{
				name: parameter.detach().clone().to(device=self.device)
				for name, parameter in self.slow_backbone_named_parameters()
			}
			if event_memory_enabled
			else {}
		)
		self.global_step = 0
		self.prediction_step = 0
		self.feedback_step = 0
		self.model_version = 0
		self.fast_updates = 0
		self.slow_updates = 0
		self.last_slow_loss_terms: Dict[str, float] = {}
		self.last_slow_rebuild_required = False
		self._pending_target_masks: Dict[str, Optional[torch.Tensor]] = {}
		self._pending_causal_samples: Dict[str, Optional[Dict[str, Any]]] = {}
		self._pending_snapshots: Dict[str, FastLatentSnapshot] = {}
		self.fast_version_lag_sum = 0.0
		self.fast_version_lag_count = 0
		self.fast_version_lag_max = 0
		self._consecutive_bad_updates = 0

	def fast_parameters(self) -> List[nn.Parameter]:
		modules: List[nn.Module] = []
		for name in ("prediction_head", "adapter", "confidence_head"):
			module = getattr(self.model, name, None)
			if isinstance(module, nn.Module):
				modules.append(module)
		adaptive_baseline = getattr(self.model, "adaptive_baseline", None)
		gate = getattr(adaptive_baseline, "gate_net", None)
		if isinstance(gate, nn.Module):
			modules.append(gate)
		parameters: List[nn.Parameter] = []
		seen: set[int] = set()
		for module in modules:
			for parameter in module.parameters():
				if id(parameter) not in seen:
					parameters.append(parameter)
					seen.add(id(parameter))
		if not parameters:
			raise ValueError("no fast parameters were found")
		return parameters

	def _set_fast_requires_grad(self) -> None:
		fast_ids = {id(parameter) for parameter in self.fast_parameters()}
		for parameter in self.model.parameters():
			parameter.requires_grad_(id(parameter) in fast_ids)

	def slow_backbone_named_parameters(self) -> List[tuple[str, nn.Parameter]]:
		parameters: List[tuple[str, nn.Parameter]] = []
		seen: set[int] = set()
		for module_name in ("memory", "tokenizer", "time_encoder", "observer"):
			module = getattr(self.model, module_name, None)
			if not isinstance(module, nn.Module):
				continue
			for parameter_name, parameter in module.named_parameters():
				if id(parameter) in seen:
					continue
				parameters.append((f"{module_name}.{parameter_name}", parameter))
				seen.add(id(parameter))
		return parameters

	def slow_optimizer_param_groups(self) -> List[Dict[str, object]]:
		module_specs = (
			(
				"memory",
				self.config.slow_mamba_lr
				if self.config.slow_mamba_lr is not None
				else self.config.slow_lr,
			),
			("tokenizer", self.config.slow_tokenizer_lr),
			("time_encoder", self.config.slow_tokenizer_lr),
			("observer", self.config.slow_observer_lr),
		)
		groups: List[Dict[str, object]] = []
		seen: set[int] = set()
		for module_name, lr in module_specs:
			lr = float(lr)
			if lr <= 0.0:
				continue
			module = getattr(self.model, module_name, None)
			if not isinstance(module, nn.Module):
				continue
			parameters = []
			for parameter in module.parameters():
				if id(parameter) not in seen:
					parameters.append(parameter)
					seen.add(id(parameter))
			if parameters:
				groups.append({"params": parameters, "lr": lr, "name": module_name})
		if not groups:
			raise ValueError("no slow backbone parameters were found")
		return groups

	def _active_slow_parameter_ids(self) -> set[int]:
		optimizer = self.slow_optimizer
		if optimizer is None:
			groups = self.slow_optimizer_param_groups()
		else:
			groups = list(optimizer.param_groups)
		slow_ids: set[int] = set()
		for group in groups:
			lr = float(group.get("lr", self.config.slow_lr))
			if lr <= 0.0:
				continue
			for parameter in group["params"]:
				slow_ids.add(id(parameter))
		return slow_ids

	def _set_slow_requires_grad(self) -> None:
		slow_ids = self._active_slow_parameter_ids()
		for parameter in self.model.parameters():
			parameter.requires_grad_(id(parameter) in slow_ids)

	def fast_update(self) -> Optional[float]:
		if not self.config.enabled or not self.config.fast_enabled:
			return None
		if self.fast_optimizer is None:
			raise RuntimeError("fast updates require a fast optimizer")
		with self.timing.measure("profile_fast_update_seconds"):
			batch = self.fast_replay.sample(
				batch_size=self.config.fast_batch_size,
				rng=self.rng,
			)
			if batch is None:
				return None
			batch = _tree_to_device(batch, self.device)
			versions = batch.get("model_version")
			if torch.is_tensor(versions):
				lags = (self.model_version - versions).clamp_min(0)
				self.fast_version_lag_sum += float(lags.sum().item())
				self.fast_version_lag_count += int(lags.numel())
				self.fast_version_lag_max = max(self.fast_version_lag_max, int(lags.max().item()))
			self._set_fast_requires_grad()
			self.model.train()
			self.fast_optimizer.zero_grad(set_to_none=True)
			output = self.model.predict_from_latent(
				h_t=batch["h_t"],
				horizon=batch["horizon"],
				baseline_state=batch["baseline_state"],
				query_state=batch["query_state"],
				query_time_embedding=batch["query_time_embedding"],
			)
			prediction = output["prediction"]
			target = batch["y_true"]
			target_mask = batch.get("target_mask")
			valid = batch.get("target_valid_mask")
			if valid is not None:
				valid = valid.unsqueeze(-1)
				target_mask = valid if target_mask is None else target_mask * valid
			loss = _masked_mse(prediction, target, target_mask)
			if self.config.lambda_pred_distill > 0.0:
				loss = loss + self.config.lambda_pred_distill * _masked_mse(
					prediction,
					batch["old_prediction"],
					target_mask,
				)
			old_uncertainty = batch.get("old_uncertainty")
			if (
				self.config.lambda_unc_distill > 0.0
				and old_uncertainty is not None
				and "uncertainty" in output
			):
				loss = loss + self.config.lambda_unc_distill * _masked_mse(
					output["uncertainty"],
					old_uncertainty,
					target_mask,
				)
			if not torch.isfinite(loss):
				return self._bad_update("non-finite fast loss")
			loss.backward()
			parameters = [parameter for group in self.fast_optimizer.param_groups for parameter in group["params"]]
			if not self._gradients_finite(parameters):
				self.fast_optimizer.zero_grad(set_to_none=True)
				return self._bad_update("non-finite fast gradients")
			torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
			self.fast_optimizer.step()
			self._consecutive_bad_updates = 0
			self.fast_updates += 1
			self.model_version += 1
			return float(loss.detach().cpu().item())

	def _gradients_finite(self, parameters: Sequence[nn.Parameter]) -> bool:
		return all(
			parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
			for parameter in parameters
		)

	def _bad_update(self, reason: str) -> None:
		self._consecutive_bad_updates += 1
		if self._consecutive_bad_updates >= 5:
			raise RuntimeError(f"five consecutive invalid online updates: {reason}")
		return None

	def maybe_slow_update(self) -> Optional[float]:
		if (
			not self.config.enabled
			or not self.slow_learning_enabled
			or self.slow_update_fn is None
			or self.slow_optimizer is None
			or self.config.slow_update_interval <= 0
		):
			return None
		if self.feedback_step <= 0:
			return None
		if self.feedback_step % self.config.slow_update_interval != 0:
			return None
		with self.timing.measure("profile_slow_sample_seconds"):
			samples = self.slow_replay.sample_labeled(
				batch_size=self.config.slow_batch_size,
				rng=self.rng,
				priority_sampling=self.config.slow_priority_sampling,
				recent_fraction=self.config.slow_recent_fraction,
				recent_pool_multiplier=self.config.slow_recent_pool_multiplier,
				priority_age_alpha=self.config.slow_priority_age_alpha,
			)
		if not samples:
			return None
		self._set_slow_requires_grad()
		self.last_slow_loss_terms = {}
		with self.timing.measure("profile_slow_update_total_seconds"):
			loss = self.slow_update_fn(self, samples)
		if loss is None:
			return None
		self.slow_updates += 1
		self.model_version += 1
		active_names = {
			str(group.get("name", ""))
			for group in self.slow_optimizer.param_groups
			if float(group.get("lr", 0.0)) > 0.0
		}
		self.last_slow_rebuild_required = bool(
			active_names & {"memory", "tokenizer", "time_encoder", "observer"}
		)
		return loss

	def register_prediction(
		self,
		snapshot: FastLatentSnapshot,
		causal_sample: Optional[Dict[str, Any]] = None,
	) -> None:
		if snapshot.prediction_id in self._pending_snapshots:
			raise ValueError(f"duplicate prediction_id: {snapshot.prediction_id}")
		stored = _clone_fast_snapshot(snapshot, self.config.storage_device)
		self._pending_snapshots[snapshot.prediction_id] = stored
		if self.config.enabled and self.config.fast_enabled:
			self.fast_replay.add(snapshot)
		if self.slow_learning_enabled and causal_sample is not None:
			self._pending_causal_samples[snapshot.prediction_id] = _clone_tree(
				causal_sample,
				self.config.storage_device,
			)
		self.prediction_step += 1
		self.global_step = self.prediction_step

	def process_feedback(
		self,
		revealed: Sequence[object],
		allow_updates: bool,
	) -> FeedbackBatchResult:
		records: List[FeedbackRecord] = []
		has_replay = False
		for target in revealed:
			prediction_id = str(getattr(target, "prediction_id"))
			if prediction_id not in self._pending_snapshots:
				raise KeyError(f"unknown pending prediction_id: {prediction_id}")
			snapshot = self._pending_snapshots.pop(prediction_id)
			y_true = getattr(target, "y_true").detach().cpu()
			metric_mask = getattr(target, "metric_mask").detach().cpu()
			replay_mask = getattr(target, "replay_mask").detach().cpu()
			valid = getattr(target, "target_valid_mask").detach().cpu()
			effective_metric = metric_mask * valid.unsqueeze(-1)
			effective_replay = replay_mask * valid.unsqueeze(-1)
			records.append(
				FeedbackRecord(
					prediction_id=prediction_id,
					prediction=snapshot.old_prediction,
					target=y_true,
					metric_mask=effective_metric,
					replay_mask=effective_replay,
					target_valid_mask=valid,
					metadata=dict(getattr(target, "metadata", {})),
					baseline_gate=snapshot.baseline_gate,
					prediction_delta=snapshot.prediction_delta,
					candidate_base=snapshot.candidate_base,
				)
			)
			replay_available = float(effective_replay.sum().item()) > 0.0
			if allow_updates and replay_available:
				has_replay = True
			if not allow_updates or not self.config.enabled or not replay_available:
				self._pending_causal_samples.pop(prediction_id, None)
				continue
			if self.config.fast_enabled:
				self.fast_replay.attach_label(prediction_id, y_true, effective_replay)
			causal_sample = self._pending_causal_samples.pop(prediction_id, None)
			if self.slow_learning_enabled and causal_sample is not None:
				priority_tensor = _masked_priority(
					snapshot.old_prediction,
					y_true,
					effective_replay,
					self.config.slow_priority_metric,
				).detach().cpu()
				priority = float(priority_tensor.item()) if bool(torch.isfinite(priority_tensor)) else 0.0
				self.slow_replay.add(
					SlowCausalReplaySample(
						prediction_id=prediction_id,
						prediction_time=snapshot.prediction_time,
						target_time=snapshot.target_time,
						label_available_time=snapshot.label_available_time,
						model_version=snapshot.model_version,
						causal_sample=causal_sample,
						y_true=y_true,
						target_mask=effective_replay,
						old_prediction=snapshot.old_prediction,
						old_uncertainty=snapshot.old_uncertainty,
						created_step=snapshot.created_step,
						priority=priority,
					)
				)
		fast_loss = None
		slow_loss = None
		self.last_slow_rebuild_required = False
		if allow_updates and has_replay:
			self.feedback_step += 1
			if self.config.fast_enabled:
				fast_loss = self.fast_update()
			slow_loss = self.maybe_slow_update()
		return FeedbackBatchResult(
			records=records,
			fast_loss=fast_loss,
			slow_loss=slow_loss,
			slow_rebuild_required=self.last_slow_rebuild_required,
		)

	def _process_available(
		self,
		current_time: float,
		allow_updates: bool = True,
	) -> tuple[List[str], float, float, int, Optional[float], Optional[float], bool]:
		revealed = self.label_queue.reveal_available(current_time=current_time)
		feedback = []
		for record in revealed:
			target_mask = self._pending_target_masks.pop(record.prediction_id, None)
			if target_mask is None:
				target_mask = torch.ones_like(record.y_true)
			snapshot = self._pending_snapshots[record.prediction_id]
			valid = snapshot.target_valid_mask
			if valid is None:
				valid = torch.ones(record.y_true.shape[:2], dtype=record.y_true.dtype)
			feedback.append(
				SimpleNamespace(
					prediction_id=record.prediction_id,
					y_true=record.y_true,
					metric_mask=target_mask,
					replay_mask=target_mask,
					target_valid_mask=valid,
					metadata={},
				)
			)
		result = self.process_feedback(feedback, allow_updates=allow_updates)
		mse_sum = 0.0
		mae_sum = 0.0
		count = 0
		for record in result.records:
			batch_mse, batch_mae, batch_count = _masked_metric_sums(
				record.prediction,
				record.target,
				record.metric_mask,
			)
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
		return (
			[record.prediction_id for record in result.records],
			mse_sum,
			mae_sum,
			count,
			result.fast_loss,
			result.slow_loss,
			result.slow_rebuild_required,
		)

	def online_step(
		self,
		prediction_id: str,
		current_time: float,
		target_time: float,
		label_available_time: float,
		snapshot_builder: SnapshotBuilder,
		y_true: Optional[torch.Tensor] = None,
		target_mask: Optional[torch.Tensor] = None,
		causal_sample: Optional[Dict[str, Any]] = None,
	) -> OnlineStepResult:
		self.model.eval()
		with torch.no_grad():
			snapshot = snapshot_builder(self.model_version, self.global_step)
		if snapshot.prediction_id != prediction_id:
			raise ValueError("snapshot prediction_id must match online_step prediction_id")
		self.register_prediction(snapshot, causal_sample)
		self.label_queue.add_pending_prediction(
			prediction_id=prediction_id,
			prediction_time=current_time,
			target_time=target_time,
			label_available_time=label_available_time,
		)
		self._pending_target_masks[prediction_id] = _clone_tree(target_mask, self.config.storage_device)
		if y_true is not None:
			self.label_queue.attach_label(prediction_id=prediction_id, y_true=y_true)
		self.last_slow_rebuild_required = False
		revealed_ids, mse_sum, mae_sum, count, fast_loss, slow_loss, rebuild = self._process_available(
			current_time=current_time
		)
		return OnlineStepResult(
			prediction_id=prediction_id,
			prediction=snapshot.old_prediction,
			revealed_ids=revealed_ids,
			eval_mse_sum=mse_sum,
			eval_mae_sum=mae_sum,
			eval_count=count,
			fast_loss=fast_loss,
			slow_loss=slow_loss,
			pending_count=len(self.label_queue.pending()),
			slow_rebuild_required=rebuild,
		)

	def flush(self, current_time: float) -> OnlineStepResult:
		self.last_slow_rebuild_required = False
		revealed_ids, mse_sum, mae_sum, count, fast_loss, slow_loss, rebuild = self._process_available(
			current_time=current_time,
			allow_updates=False,
		)
		return OnlineStepResult(
			prediction_id="flush",
			prediction=torch.empty(0),
			revealed_ids=revealed_ids,
			eval_mse_sum=mse_sum,
			eval_mae_sum=mae_sum,
			eval_count=count,
			fast_loss=fast_loss,
			slow_loss=slow_loss,
			pending_count=len(self.label_queue.pending()),
			slow_rebuild_required=rebuild,
		)
