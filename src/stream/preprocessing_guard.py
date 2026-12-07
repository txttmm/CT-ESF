from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .errors import LeakageError


@dataclass(frozen=True)
class PreprocessingRecord:
	"""Metadata describing whether a preprocessing step is causal."""

	name: str
	fit_max_time: Optional[float] = None
	train_fit_end_time: Optional[float] = None
	transform_max_time: Optional[float] = None
	decision_time: Optional[float] = None
	uses_backward_fill: bool = False
	uses_future_interpolation: bool = False
	uses_future_imputation: bool = False


class PreprocessingGuard:
	"""Reject preprocessing that uses future statistics or future values."""

	def check(self, record: PreprocessingRecord) -> None:
		if (
			record.fit_max_time is not None
			and record.train_fit_end_time is not None
			and record.fit_max_time > record.train_fit_end_time
		):
			raise LeakageError(
				f"{record.name}: fit_max_time must be <= train_fit_end_time"
			)
		if (
			record.transform_max_time is not None
			and record.decision_time is not None
			and record.transform_max_time > record.decision_time
		):
			raise LeakageError(
				f"{record.name}: transform_max_time must be <= decision_time"
			)
		if record.uses_backward_fill:
			raise LeakageError(f"{record.name}: backward fill uses future values")
		if record.uses_future_interpolation:
			raise LeakageError(f"{record.name}: interpolation uses future values")
		if record.uses_future_imputation:
			raise LeakageError(f"{record.name}: imputation uses future values")
