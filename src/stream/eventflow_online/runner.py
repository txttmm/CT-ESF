from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Union

import torch

from src.models import EventFlowModel
from src.stream.online_continual import (
	FastLatentSnapshot,
	FeedbackRecord,
	OnlineContinualLearner,
)

from .config import ONLINE_MODES
from .types import OnlineObservationEvent, OnlineQueryEvent, RevealedTarget, SealedTarget


PredictionEvent = Union[OnlineObservationEvent, OnlineQueryEvent]


@dataclass
class RunnerStepResult:
	prediction_id: Optional[str] = None
	prediction: Optional[torch.Tensor] = None
	feedback: List[FeedbackRecord] = field(default_factory=list)
	fast_loss: Optional[float] = None
	slow_loss: Optional[float] = None
	slow_rebuild_required: bool = False


class EventFlowOnlineRunner:
	"""Stateful no-leakage EventFlow runner shared by dataset adapters."""

	def __init__(
		self,
		model: EventFlowModel,
		learner: OnlineContinualLearner,
		device: torch.device,
		online_mode: str,
		slow_bptt_span_hours: Optional[float] = 96.0,
	) -> None:
		if online_mode not in ONLINE_MODES:
			raise ValueError(f"online_mode must be one of: {', '.join(ONLINE_MODES)}")
		if online_mode == "slow" and (
			not learner.config.enabled
			or learner.config.fast_enabled
			or not learner.slow_learning_enabled
			or learner.slow_optimizer is None
			or learner.slow_update_fn is None
			or learner.config.slow_update_interval <= 0
		):
			raise ValueError("slow-only requires fast updates disabled and an active slow learner")
		if online_mode in {"slow", "fast_slow"} and getattr(model, "event_memory_enabled", True) and (
			slow_bptt_span_hours is None or float(slow_bptt_span_hours) <= 0.0
		):
			raise ValueError(f"{online_mode} short_burnin replay requires slow_bptt_span_hours")
		self.model = model
		self.learner = learner
		self.device = device
		self.online_mode = online_mode
		self.slow_bptt_span_hours = (
			float(slow_bptt_span_hours) if slow_bptt_span_hours is not None else None
		)
		self.current_stream_id: Optional[str] = None
		self.state: Optional[Dict[str, object]] = None
		self.arrived_event_history: List[Dict[str, torch.Tensor]] = []
		self.pending_targets: List[SealedTarget] = []
		self.prediction_steps = 0
		self.rebuild_count = 0
		self.rebuild_seconds = 0.0
		self.causal_state_reset_count = 0
		self.causal_state_reset_seconds = 0.0

	def _reset_stream(self, stream_id: str) -> None:
		self.current_stream_id = stream_id
		self.state = self.model.init_state(batch_size=1, device=self.device)
		self.arrived_event_history = []

	def reset_causal_state(self) -> None:
		"""Reset recurrent causal state while preserving online-learning state."""
		if self.current_stream_id is None:
			raise RuntimeError("cannot reset causal state without an active stream")
		started = time.perf_counter()
		self.state = self.model.init_state(batch_size=1, device=self.device)
		self.arrived_event_history = []
		self.causal_state_reset_count += 1
		self.causal_state_reset_seconds += time.perf_counter() - started

	@property
	def pending_count(self) -> int:
		return len(self.pending_targets)

	def start_stream(self, stream_id: str, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending_targets:
			raise RuntimeError(
				f"cannot start stream {stream_id!r} with {len(self.pending_targets)} pending target(s)"
			)
		self._reset_stream(stream_id)

	def end_stream(self, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending_targets:
			raise RuntimeError(f"stream ended with {len(self.pending_targets)} pending target(s)")
		self.current_stream_id = None
		self.state = None
		self.arrived_event_history = []

	def _append_history(self, event: OnlineObservationEvent) -> None:
		age = event.age_since_observed
		if age is None:
			age = torch.zeros_like(event.x)
		self.arrived_event_history.append(
			{
				"x": event.x.detach().cpu().clone(),
				"mask": event.mask.detach().cpu().clone(),
				"dt": event.dt.detach().cpu().clone(),
				"event_time": torch.tensor([[event.event_time]], dtype=event.x.dtype),
				"local_time": torch.tensor([[event.local_time]], dtype=event.x.dtype),
				"global_time": torch.tensor([[event.global_time]], dtype=event.x.dtype),
				"age": age.detach().cpu().clone(),
			}
		)

	def _causal_sample(self, event: PredictionEvent) -> Optional[Dict[str, Any]]:
		if (
			self.online_mode not in {"slow", "fast_slow"}
			or not getattr(self.model, "event_memory_enabled", True)
			or event.target_times is None
		):
			return None
		if not self.arrived_event_history:
			raise RuntimeError("causal history must contain the current event")
		query_len = event.target_times.shape[1]
		anchor_time = float(event.event_time) if isinstance(event, OnlineObservationEvent) else float(event.anchor_time)
		dtype = self.arrived_event_history[-1]["x"].dtype
		result = {
			"target_times": event.target_times.detach().cpu().clone(),
			"target_local_times": event.target_local_times.detach().cpu().clone(),
			"target_global_times": event.target_global_times.detach().cpu().clone(),
			"target_age_since_observed": (
				event.target_age_since_observed.detach().cpu().clone()
				if event.target_age_since_observed is not None
				else None
			),
			"target_valid_mask": torch.ones(1, query_len, dtype=dtype),
			"x": torch.stack([item["x"] for item in self.arrived_event_history], dim=1),
			"mask": torch.stack([item["mask"] for item in self.arrived_event_history], dim=1),
			"dt": torch.cat([item["dt"] for item in self.arrived_event_history], dim=1),
			"times": torch.cat([item["event_time"] for item in self.arrived_event_history], dim=1),
			"local_times": torch.cat([item["local_time"] for item in self.arrived_event_history], dim=1),
			"global_times": torch.cat([item["global_time"] for item in self.arrived_event_history], dim=1),
			"age_since_observed": torch.stack([item["age"] for item in self.arrived_event_history], dim=1),
			"history_length": torch.tensor([len(self.arrived_event_history)]),
			"last_observed_time": torch.tensor([anchor_time], dtype=dtype),
		}
		if self.slow_bptt_span_hours is not None:
			result["bptt_span_hours"] = torch.tensor(
				self.slow_bptt_span_hours,
				dtype=dtype,
			)
		result["slow_burnin_events"] = torch.tensor(
			int(getattr(self.learner.config, "slow_burnin_events", 96)),
			dtype=torch.long,
		)
		return result

	def _snapshot(self, event: PredictionEvent) -> FastLatentSnapshot:
		if self.state is None or event.sealed_target is None:
			raise RuntimeError("prediction requires initialized state and sealed target")
		if event.target_times is None or event.target_local_times is None or event.target_global_times is None:
			raise ValueError("prediction event is missing query times")
		output = self.model.predict_from_stream_state(
			state=self.state,
			target_times=event.target_times.to(self.device),
			target_local_times=event.target_local_times.to(self.device),
			target_global_times=event.target_global_times.to(self.device),
			target_age_since_observed=(
				event.target_age_since_observed.to(self.device)
				if event.target_age_since_observed is not None
				else None
			),
		)
		query_len = int(output["prediction"].shape[1])
		return FastLatentSnapshot(
			prediction_id=event.sealed_target.prediction_id,
			prediction_time=float(event.stream_time),
			target_time=event.sealed_target.target_stream_time,
			label_available_time=event.sealed_target.label_available_stream_time,
			model_version=self.learner.model_version,
			horizon=output["horizon"],
			h_t=output["h_t"],
			query_time_embedding=output["query_time_embedding"],
			query_state=output["query_state"],
			baseline_state=output["baseline_state"],
			old_prediction=output["prediction"],
			old_uncertainty=output.get("uncertainty"),
			baseline_gate=output.get("baseline_gate"),
			prediction_delta=output.get("prediction_delta"),
			candidate_base=output.get("candidate_base"),
			target_valid_mask=torch.ones(1, query_len, device=self.device),
			query_length=query_len,
			created_step=self.learner.prediction_step,
		)

	def ingest_observation(
		self,
		event: OnlineObservationEvent,
		reveal_feedback: bool = False,
		allow_updates: bool = True,
	) -> RunnerStepResult:
		if self.current_stream_id != event.stream_id:
			self._reset_stream(event.stream_id)
		if self.state is None:
			raise RuntimeError("runner state was not initialized")
		self.model.eval()
		x = event.x.to(self.device)
		with torch.no_grad():
			with self.learner.timing.measure("profile_event_step_seconds"):
				step_output = self.model.step(
					x=x,
					mask=event.mask.to(self.device),
					dt=event.dt.to(self.device),
					state=self.state,
					event_time=torch.tensor([event.event_time], device=self.device, dtype=x.dtype),
					local_time=torch.tensor([event.local_time], device=self.device, dtype=x.dtype),
					global_time=torch.tensor([event.global_time], device=self.device, dtype=x.dtype),
					horizon=torch.zeros(1, 1, device=self.device, dtype=x.dtype),
					age_since_observed=(
						event.age_since_observed.to(self.device)
						if self.model.use_variable_age and event.age_since_observed is not None
						else None
					),
				)
		self.state = step_output["new_state"]
		if getattr(self.model, "event_memory_enabled", True):
			self._append_history(event)
		if reveal_feedback:
			return self.advance_time(event.stream_time, allow_updates=allow_updates)
		return RunnerStepResult()

	def process_query(
		self,
		event: PredictionEvent,
		reveal_feedback: bool = False,
		allow_updates: bool = True,
	) -> RunnerStepResult:
		if self.current_stream_id != event.stream_id:
			self._reset_stream(event.stream_id)
		if self.state is None:
			raise RuntimeError("runner state was not initialized")
		if event.sealed_target is None:
			raise ValueError("query event requires a sealed target")
		with torch.no_grad():
			with self.learner.timing.measure("profile_prediction_seconds"):
				snapshot = self._snapshot(event)
		with self.learner.timing.measure("profile_causal_sample_seconds"):
			causal_sample = self._causal_sample(event)
		self.learner.register_prediction(snapshot, causal_sample)
		self.pending_targets.append(event.sealed_target)
		self.prediction_steps += 1
		result = RunnerStepResult(
			prediction_id=snapshot.prediction_id,
			prediction=snapshot.old_prediction.detach().cpu(),
		)
		if reveal_feedback:
			feedback = self.advance_time(event.stream_time, allow_updates=allow_updates)
			result.feedback = feedback.feedback
			result.fast_loss = feedback.fast_loss
			result.slow_loss = feedback.slow_loss
			result.slow_rebuild_required = feedback.slow_rebuild_required
		return result

	def advance_time(self, current_time: float, allow_updates: bool = True) -> RunnerStepResult:
		with self.learner.timing.measure("profile_feedback_seconds"):
			feedback_result = self.learner.process_feedback(
				self._reveal(float(current_time)),
				allow_updates=allow_updates,
			)
		if feedback_result.slow_rebuild_required:
			self._rebuild_current_stream()
		return RunnerStepResult(
			feedback=feedback_result.records,
			fast_loss=feedback_result.fast_loss,
			slow_loss=feedback_result.slow_loss,
			slow_rebuild_required=feedback_result.slow_rebuild_required,
		)

	def _reveal(self, current_time: float) -> List[RevealedTarget]:
		revealed = []
		remaining = []
		for target in self.pending_targets:
			record = target.reveal(current_time)
			if record is None:
				remaining.append(target)
			else:
				revealed.append(record)
		self.pending_targets = remaining
		revealed.sort(key=lambda item: item.label_available_stream_time)
		return revealed

	def _rebuild_current_stream(self) -> None:
		if not self.arrived_event_history:
			return
		with self.learner.timing.measure("profile_rebuild_seconds"):
			started = time.perf_counter()
			self.model.eval()
			with torch.no_grad():
				x = torch.stack([item["x"] for item in self.arrived_event_history], dim=1).to(self.device)
				mask = torch.stack([item["mask"] for item in self.arrived_event_history], dim=1).to(self.device)
				dt = torch.cat([item["dt"] for item in self.arrived_event_history], dim=1).to(self.device)
				times = torch.cat([item["event_time"] for item in self.arrived_event_history], dim=1).to(self.device)
				local_times = torch.cat([item["local_time"] for item in self.arrived_event_history], dim=1).to(self.device)
				global_times = torch.cat([item["global_time"] for item in self.arrived_event_history], dim=1).to(self.device)
				age_since_observed = (
					torch.stack([item["age"] for item in self.arrived_event_history], dim=1).to(self.device)
					if self.model.use_variable_age
					else None
				)
				self.state = self.model.rebuild_state_sequence(
					x=x,
					mask=mask,
					times=times,
					local_times=local_times,
					global_times=global_times,
					dt=dt,
					age_since_observed=age_since_observed,
				)
			self.rebuild_count += 1
			self.rebuild_seconds += time.perf_counter() - started

	def process_event(
		self,
		event: OnlineObservationEvent,
		allow_updates: bool = True,
	) -> RunnerStepResult:
		self.ingest_observation(event, reveal_feedback=False, allow_updates=allow_updates)
		query_result = RunnerStepResult()
		if event.sealed_target is not None:
			query_result = self.process_query(event, reveal_feedback=False, allow_updates=allow_updates)
		feedback_result = self.advance_time(event.stream_time, allow_updates=allow_updates)
		return RunnerStepResult(
			prediction_id=query_result.prediction_id,
			prediction=query_result.prediction,
			feedback=feedback_result.feedback,
			fast_loss=feedback_result.fast_loss,
			slow_loss=feedback_result.slow_loss,
			slow_rebuild_required=feedback_result.slow_rebuild_required,
		)

	def flush_metrics_only(self) -> RunnerStepResult:
		if not self.pending_targets:
			return RunnerStepResult()
		final_time = max(target.label_available_stream_time for target in self.pending_targets)
		with self.learner.timing.measure("profile_feedback_seconds"):
			result = self.learner.process_feedback(self._reveal(final_time), allow_updates=False)
		return RunnerStepResult(feedback=result.records)

	def run(self, events: Iterable[OnlineObservationEvent]) -> List[RunnerStepResult]:
		results = [self.process_event(event) for event in events]
		results.append(self.flush_metrics_only())
		return results
