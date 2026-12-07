from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class DelayedLabelRecord:
	"""Metadata and optional label for a delayed online prediction."""

	prediction_id: str
	prediction_time: float
	target_time: float
	label_available_time: float
	y_true: Optional[torch.Tensor] = None


class LabelDelayQueue:
	"""Manage delayed labels with non-strict ``<= current_time`` release."""

	def __init__(self) -> None:
		self._pending: Dict[str, DelayedLabelRecord] = {}
		self._revealed: set[str] = set()

	def add_pending_prediction(
		self,
		prediction_id: str,
		prediction_time: float,
		target_time: float,
		label_available_time: float,
	) -> None:
		if prediction_id in self._pending or prediction_id in self._revealed:
			raise ValueError(f"prediction_id already exists: {prediction_id}")
		prediction_time = float(prediction_time)
		target_time = float(target_time)
		label_available_time = float(label_available_time)
		if target_time < prediction_time:
			raise ValueError("target_time must be >= prediction_time")
		if label_available_time < target_time:
			raise ValueError("label_available_time must be >= target_time")
		self._pending[prediction_id] = DelayedLabelRecord(
			prediction_id=prediction_id,
			prediction_time=prediction_time,
			target_time=target_time,
			label_available_time=label_available_time,
		)

	def attach_label(self, prediction_id: str, y_true: torch.Tensor) -> None:
		if prediction_id not in self._pending:
			raise KeyError(f"unknown pending prediction_id: {prediction_id}")
		if not torch.is_tensor(y_true):
			raise ValueError("y_true must be a tensor")
		record = self._pending[prediction_id]
		if record.y_true is not None:
			raise ValueError(f"label already attached for prediction_id: {prediction_id}")
		record.y_true = y_true.detach().clone()

	def reveal_available(self, current_time: float) -> List[DelayedLabelRecord]:
		"""Return labeled records whose ``label_available_time <= current_time``."""

		current_time = float(current_time)
		available_ids = [
			prediction_id
			for prediction_id, record in self._pending.items()
			if record.y_true is not None and record.label_available_time <= current_time
		]
		available_ids.sort(key=lambda prediction_id: self._pending[prediction_id].label_available_time)
		revealed = []
		for prediction_id in available_ids:
			record = self._pending.pop(prediction_id)
			self._revealed.add(prediction_id)
			revealed.append(record)
		return revealed

	def pending(self) -> Tuple[DelayedLabelRecord, ...]:
		return tuple(self._pending.values())

	def revealed(self) -> set[str]:
		return set(self._revealed)
