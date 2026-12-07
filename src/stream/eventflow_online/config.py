from __future__ import annotations

from typing import Optional

from ..online_continual import OnlineLearningConfig


ONLINE_MODES = ("static", "fast", "slow", "fast_slow")


def resolve_slow_burnin_events(value: object = None, *, default: int = 96) -> int:
	resolved = default if value is None else int(value)
	if resolved < 0:
		raise ValueError("slow_burnin_events must be non-negative")
	return resolved


def build_online_learning_config(
	*,
	online_mode: str,
	fast_replay_capacity: int,
	fast_batch_size: int,
	fast_lr: float,
	lambda_pred_distill: float,
	lambda_unc_distill: float,
	slow_replay_capacity: int,
	slow_batch_size: int,
	slow_update_interval: int,
	slow_priority_sampling: bool,
	slow_recent_fraction: float,
	slow_recent_pool_multiplier: float,
	slow_priority_age_alpha: float,
	slow_priority_metric: str,
	slow_burnin_events: int,
	slow_lr: float,
	slow_mamba_lr: Optional[float],
	slow_tokenizer_lr: float,
	slow_observer_lr: float,
	lambda_anchor: float,
) -> OnlineLearningConfig:
	if online_mode not in ONLINE_MODES:
		raise ValueError(f"online_mode must be one of: {', '.join(ONLINE_MODES)}")
	if online_mode == "slow" and slow_update_interval <= 0:
		raise ValueError("slow-only requires a positive slow_update_interval")
	return OnlineLearningConfig(
		enabled=online_mode != "static",
		fast_enabled=online_mode in {"fast", "fast_slow"},
		fast_replay_capacity=fast_replay_capacity,
		fast_batch_size=fast_batch_size,
		fast_lr=fast_lr,
		lambda_pred_distill=lambda_pred_distill,
		lambda_unc_distill=lambda_unc_distill,
		slow_enabled=online_mode in {"slow", "fast_slow"},
		slow_replay_capacity=slow_replay_capacity,
		slow_batch_size=slow_batch_size,
		slow_update_interval=slow_update_interval,
		slow_priority_sampling=slow_priority_sampling,
		slow_recent_fraction=slow_recent_fraction,
		slow_recent_pool_multiplier=slow_recent_pool_multiplier,
		slow_priority_age_alpha=slow_priority_age_alpha,
		slow_priority_metric=slow_priority_metric,
		slow_burnin_events=resolve_slow_burnin_events(slow_burnin_events),
		slow_lr=slow_lr,
		slow_mamba_lr=slow_mamba_lr,
		slow_tokenizer_lr=slow_tokenizer_lr,
		slow_observer_lr=slow_observer_lr,
		lambda_anchor=lambda_anchor,
	)
