from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass(frozen=True)
class RevealedTarget:
	prediction_id: str
	target_stream_time: float
	label_available_stream_time: float
	y_true: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	target_valid_mask: torch.Tensor
	metadata: Dict[str, object] = field(default_factory=dict)


class SealedTarget:
	"""Evaluator-owned target whose tensors are exposed only after maturity."""

	def __init__(
		self,
		prediction_id: str,
		target_stream_time: float,
		label_available_stream_time: float,
		y_true: torch.Tensor,
		metric_mask: torch.Tensor,
		replay_mask: torch.Tensor,
		target_valid_mask: torch.Tensor,
		metadata: Optional[Dict[str, object]] = None,
	) -> None:
		if label_available_stream_time < target_stream_time:
			raise ValueError("label_available_stream_time must be >= target_stream_time")
		if y_true.shape != metric_mask.shape or y_true.shape != replay_mask.shape:
			raise ValueError("y_true, metric_mask, and replay_mask must have the same shape")
		if target_valid_mask.shape != y_true.shape[:2]:
			raise ValueError("target_valid_mask must have shape [B, Q]")
		self.prediction_id = str(prediction_id)
		self.target_stream_time = float(target_stream_time)
		self.label_available_stream_time = float(label_available_stream_time)
		self._y_true = y_true.detach().cpu().clone()
		self._metric_mask = metric_mask.detach().cpu().clone()
		self._replay_mask = replay_mask.detach().cpu().clone()
		self._target_valid_mask = target_valid_mask.detach().cpu().clone()
		self._metadata = dict(metadata or {})
		self._revealed = False

	@property
	def revealed(self) -> bool:
		return self._revealed

	def reveal(self, current_time: float) -> Optional[RevealedTarget]:
		if self._revealed:
			return None
		if float(current_time) < self.label_available_stream_time:
			return None
		self._revealed = True
		return RevealedTarget(
			prediction_id=self.prediction_id,
			target_stream_time=self.target_stream_time,
			label_available_stream_time=self.label_available_stream_time,
			y_true=self._y_true.clone(),
			metric_mask=self._metric_mask.clone(),
			replay_mask=self._replay_mask.clone(),
			target_valid_mask=self._target_valid_mask.clone(),
			metadata=dict(self._metadata),
		)


@dataclass
class OnlineObservationEvent:
	stream_id: str
	event_id: str
	stream_time: float
	event_time: float
	local_time: float
	global_time: float
	x: torch.Tensor
	mask: torch.Tensor
	dt: torch.Tensor
	age_since_observed: Optional[torch.Tensor]
	target_times: Optional[torch.Tensor] = None
	target_local_times: Optional[torch.Tensor] = None
	target_global_times: Optional[torch.Tensor] = None
	target_age_since_observed: Optional[torch.Tensor] = None
	sealed_target: Optional[SealedTarget] = None


@dataclass
class OnlineQueryEvent:
	"""A forecast query that advances neither the observer nor event memory."""

	stream_id: str
	query_id: str
	stream_time: float
	anchor_time: float
	local_time: float
	global_time: float
	target_times: torch.Tensor
	target_local_times: torch.Tensor
	target_global_times: torch.Tensor
	target_age_since_observed: Optional[torch.Tensor]
	sealed_target: SealedTarget
