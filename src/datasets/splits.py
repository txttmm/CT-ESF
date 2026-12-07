from __future__ import annotations

from typing import Dict, Tuple


def make_temporal_splits(
	num_rows: int,
	train_ratio: float = 0.6,
	val_ratio: float = 0.2,
) -> Dict[str, Tuple[int, int]]:
	"""Return contiguous half-open temporal split ranges."""

	if num_rows <= 0:
		raise ValueError("num_rows must be positive")
	if not 0.0 < train_ratio < 1.0:
		raise ValueError("train_ratio must be in (0, 1)")
	if not 0.0 <= val_ratio < 1.0:
		raise ValueError("val_ratio must be in [0, 1)")
	if train_ratio + val_ratio >= 1.0:
		raise ValueError("train_ratio + val_ratio must be < 1")

	train_end = int(num_rows * train_ratio)
	val_end = train_end + int(num_rows * val_ratio)
	if train_end <= 0 or val_end <= train_end or val_end >= num_rows:
		raise ValueError("split ratios produce an empty split")

	return {
		"train": (0, train_end),
		"val": (train_end, val_end),
		"test": (val_end, num_rows),
	}
