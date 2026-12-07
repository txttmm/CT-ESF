from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F


class OnlineLatentReplayMixin:
	"""EventFlow latent replay prediction path for online adaptation."""

	def _online_snapshot_get(self, snapshot: object, key: str, default=None):
		if isinstance(snapshot, dict):
			return snapshot.get(key, default)
		return getattr(snapshot, key, default)

	def _online_tensor_dict_to_device(self, values: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		parameter = next(self.parameters())
		output: Dict[str, torch.Tensor] = {}
		for key, value in values.items():
			if not torch.is_tensor(value):
				continue
			if torch.is_floating_point(value):
				output[key] = value.to(device=parameter.device, dtype=parameter.dtype)
			else:
				output[key] = value.to(device=parameter.device)
		return output

	def _online_tree_to_device(self, value):
		parameter = next(self.parameters())
		if value is None:
			return None
		if torch.is_tensor(value):
			if torch.is_floating_point(value):
				return value.to(device=parameter.device, dtype=parameter.dtype)
			return value.to(device=parameter.device)
		if isinstance(value, dict):
			return {key: self._online_tree_to_device(child) for key, child in value.items()}
		return value

	def _online_gather_time_indexed(self, sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
		if sequence.dim() < 2:
			raise ValueError("sequence must have at least [B, T] dimensions")
		if sequence.shape[0] != indices.shape[0]:
			raise ValueError("indices batch size must match sequence")
		gather_shape = [indices.shape[0], 1] + [1] * (sequence.dim() - 2)
		expanded = indices.view(*gather_shape).expand(-1, 1, *sequence.shape[2:])
		return sequence.gather(dim=1, index=expanded).squeeze(1)

	def _init_online_latent_replay_modules(self, output_dim: int) -> None:
		self.adapter = nn.Linear(output_dim, output_dim)
		self.confidence_head = nn.Linear(output_dim, output_dim)
		nn.init.zeros_(self.adapter.weight)
		nn.init.zeros_(self.adapter.bias)
		nn.init.zeros_(self.confidence_head.weight)
		nn.init.zeros_(self.confidence_head.bias)

	def _latent_query_dict(
		self,
		query_state: Optional[Dict[str, torch.Tensor]],
		mu_query: Optional[torch.Tensor],
		logvar_query: Optional[torch.Tensor],
		cov_trace_query: Optional[torch.Tensor],
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		if query_state is not None:
			mu_query = query_state.get("mu", mu_query)
			logvar_query = query_state.get("logvar", logvar_query)
			cov_trace_query = query_state.get("cov_trace", cov_trace_query)
			if cov_trace_query is None:
				cov_trace_query = query_state.get("cov_trace_query", None)
		if mu_query is None or logvar_query is None or cov_trace_query is None:
			raise ValueError("query_state or mu/logvar/cov_trace tensors must be provided")
		if mu_query.dim() not in {2, 3} or mu_query.shape[-1] != self.latent_dim:
			raise ValueError("mu_query must have shape [B, latent_dim] or [B, Q, latent_dim]")
		if logvar_query.shape != mu_query.shape:
			raise ValueError("logvar_query must have the same shape as mu_query")
		if mu_query.dim() == 2:
			expected_trace_shape = (mu_query.shape[0], 1)
		else:
			expected_trace_shape = (mu_query.shape[0], mu_query.shape[1], 1)
		if cov_trace_query.shape != expected_trace_shape:
			raise ValueError("cov_trace_query has an unexpected shape")
		return mu_query, logvar_query, cov_trace_query

	def _latent_horizon_tensor(
		self,
		horizon: Optional[torch.Tensor],
		batch_size: int,
		query_len: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if horizon is None:
			return torch.zeros(
				batch_size,
				query_len,
				1,
				device=reference.device,
				dtype=reference.dtype,
			)
		horizon = horizon.to(device=reference.device, dtype=reference.dtype)
		if horizon.dim() == 0:
			horizon = horizon.reshape(1, 1, 1).expand(batch_size, query_len, 1)
		elif horizon.dim() == 1:
			if horizon.shape[0] == 1 and batch_size != 1:
				horizon = horizon.expand(batch_size)
			if horizon.shape[0] != batch_size:
				raise ValueError("horizon must have shape [B], [B, Q], or [B, Q, 1]")
			horizon = horizon.view(batch_size, 1, 1).expand(-1, query_len, -1)
		elif horizon.dim() == 2:
			if horizon.shape == (batch_size, 1):
				horizon = horizon.unsqueeze(1).expand(-1, query_len, -1)
			elif horizon.shape == (batch_size, query_len):
				horizon = horizon.unsqueeze(-1)
			else:
				raise ValueError("horizon must have shape [B, 1], [B, Q], or [B, Q, 1]")
		elif horizon.dim() == 3:
			if horizon.shape == (batch_size, 1, 1) and query_len != 1:
				horizon = horizon.expand(-1, query_len, -1)
			if horizon.shape != (batch_size, query_len, 1):
				raise ValueError("horizon must have shape [B, Q, 1]")
		else:
			raise ValueError("horizon must have shape [B], [B, Q], or [B, Q, 1]")
		return torch.nan_to_num(
			horizon,
			nan=0.0,
			posinf=self.observer.max_dt,
			neginf=0.0,
		).clamp(min=0.0, max=self.observer.max_dt)

	def _memory_context_tensor(
		self,
		h_t: torch.Tensor,
		batch_size: int,
		query_len: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if not getattr(self, "event_memory_enabled", True):
			return torch.zeros(
				batch_size,
				query_len,
				self.memory_dim,
				device=reference.device,
				dtype=reference.dtype,
			)
		memory = h_t.to(device=reference.device, dtype=reference.dtype)
		if memory.dim() == 2:
			if memory.shape != (batch_size, self.memory_dim):
				raise ValueError("memory must have shape [B, memory_dim] or [B, Q, memory_dim]")
			memory = memory.unsqueeze(1).expand(-1, query_len, -1)
		elif memory.dim() == 3:
			if memory.shape == (batch_size, 1, self.memory_dim) and query_len != 1:
				memory = memory.expand(-1, query_len, -1)
			if memory.shape != (batch_size, query_len, self.memory_dim):
				raise ValueError("memory must have shape [B, Q, memory_dim]")
		else:
			raise ValueError("memory must have shape [B, memory_dim] or [B, Q, memory_dim]")
		return torch.nan_to_num(memory, nan=0.0, posinf=0.0, neginf=0.0)

	def _baseline_state_tensor(
		self,
		baseline_state: Dict[str, torch.Tensor],
		key: str,
		batch_size: int,
		query_len: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if key not in baseline_state:
			raise ValueError(f"baseline_state must contain '{key}'")
		value = baseline_state[key].to(device=reference.device, dtype=reference.dtype)
		if value.dim() == 2:
			if value.shape != (batch_size, self.output_dim):
				raise ValueError(f"baseline_state['{key}'] must have shape [B, D] or [B, Q, D]")
			value = value.unsqueeze(1).expand(-1, query_len, -1)
		elif value.dim() == 3:
			if value.shape == (batch_size, 1, self.output_dim) and query_len != 1:
				value = value.expand(-1, query_len, -1)
			if value.shape != (batch_size, query_len, self.output_dim):
				raise ValueError(f"baseline_state['{key}'] must have shape [B, Q, D]")
		else:
			raise ValueError(f"baseline_state['{key}'] must have shape [B, D] or [B, Q, D]")
		return value

	def _baseline_event_time_tensor(
		self,
		baseline_state: Dict[str, torch.Tensor],
		batch_size: int,
		query_len: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if "event_time" not in baseline_state:
			raise ValueError("baseline_state must contain 'event_time'")
		event_time = baseline_state["event_time"].to(device=reference.device, dtype=reference.dtype)
		if event_time.dim() == 2:
			if event_time.shape != (batch_size, 1):
				raise ValueError("baseline_state['event_time'] must have shape [B, 1] or [B, Q, 1]")
			event_time = event_time.unsqueeze(1).expand(-1, query_len, -1)
		elif event_time.dim() == 3:
			if event_time.shape == (batch_size, 1, 1) and query_len != 1:
				event_time = event_time.expand(-1, query_len, -1)
			if event_time.shape != (batch_size, query_len, 1):
				raise ValueError("baseline_state['event_time'] must have shape [B, Q, 1]")
		else:
			raise ValueError("baseline_state['event_time'] must have shape [B, 1] or [B, Q, 1]")
		return event_time

	def _apply_prediction_adapter(self, prediction_delta: torch.Tensor) -> torch.Tensor:
		if prediction_delta.dim() == 2:
			return prediction_delta + self.adapter(prediction_delta)
		if prediction_delta.dim() == 3:
			flat = prediction_delta.reshape(-1, prediction_delta.shape[-1])
			adapted = flat + self.adapter(flat)
			return adapted.view_as(prediction_delta)
		raise ValueError("prediction_delta must have shape [B, D] or [B, Q, D]")

	def _confidence_from_delta(self, prediction_delta: torch.Tensor) -> torch.Tensor:
		if prediction_delta.dim() == 2:
			return F.softplus(self.confidence_head(prediction_delta))
		if prediction_delta.dim() == 3:
			flat = prediction_delta.reshape(-1, prediction_delta.shape[-1])
			confidence = F.softplus(self.confidence_head(flat))
			return confidence.view_as(prediction_delta)
		raise ValueError("prediction_delta must have shape [B, D] or [B, Q, D]")

	def predict_from_latent(
		self,
		h_t: torch.Tensor,
		horizon: Optional[torch.Tensor] = None,
		baseline_state: Optional[Dict[str, torch.Tensor]] = None,
		query_state: Optional[Dict[str, torch.Tensor]] = None,
		mu_query: Optional[torch.Tensor] = None,
		logvar_query: Optional[torch.Tensor] = None,
		cov_trace_query: Optional[torch.Tensor] = None,
		query_age_since_observed: Optional[torch.Tensor] = None,
		query_time_embedding: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Predict from saved causal latent features without rerunning the backbone."""

		mu_query, logvar_query, cov_trace_query = self._latent_query_dict(
			query_state=query_state,
			mu_query=mu_query,
			logvar_query=logvar_query,
			cov_trace_query=cov_trace_query,
		)
		input_was_sequence = mu_query.dim() == 3
		if not input_was_sequence:
			mu_query = mu_query.unsqueeze(1)
			logvar_query = logvar_query.unsqueeze(1)
			cov_trace_query = cov_trace_query.unsqueeze(1)
		batch_size, query_len, _ = mu_query.shape
		if query_time_embedding is None:
			raise ValueError("query_time_embedding must be provided")
		query_time_embedding = query_time_embedding.to(device=mu_query.device, dtype=mu_query.dtype)
		if query_time_embedding.dim() == 2:
			query_time_embedding = query_time_embedding.unsqueeze(1)
		if query_time_embedding.shape != (batch_size, query_len, self.time_encoder.output_dim):
			raise ValueError("query_time_embedding must have shape [B, Q, time_embedding_dim]")
		horizon_tensor = self._latent_horizon_tensor(
			horizon=horizon,
			batch_size=batch_size,
			query_len=query_len,
			reference=mu_query,
		)
		memory_tensor = self._memory_context_tensor(
			h_t=h_t,
			batch_size=batch_size,
			query_len=query_len,
			reference=mu_query,
		)

		baseline_output: Optional[Dict[str, torch.Tensor]] = None
		if not self.use_residual_correction:
			prediction_base = torch.zeros(
				batch_size,
				query_len,
				self.output_dim,
				device=mu_query.device,
				dtype=mu_query.dtype,
			)
		elif baseline_state is None:
			raise ValueError("baseline_state is required when residual correction is enabled")
		elif all(key in baseline_state for key in ("last_value", "last_time", "has_last", "event_time")):
			last_value = self._baseline_state_tensor(
				baseline_state=baseline_state,
				key="last_value",
				batch_size=batch_size,
				query_len=query_len,
				reference=mu_query,
			)
			last_time = self._baseline_state_tensor(
				baseline_state=baseline_state,
				key="last_time",
				batch_size=batch_size,
				query_len=query_len,
				reference=mu_query,
			)
			has_last = self._baseline_state_tensor(
				baseline_state=baseline_state,
				key="has_last",
				batch_size=batch_size,
				query_len=query_len,
				reference=mu_query,
			)
			event_time = self._baseline_event_time_tensor(
				baseline_state=baseline_state,
				batch_size=batch_size,
				query_len=query_len,
				reference=mu_query,
			)
			baseline_output = self.baseline_from_last_observation(
				last_value=last_value,
				last_time=last_time,
				has_last=has_last,
				event_time=event_time,
				horizon=horizon_tensor,
				mu_query=mu_query,
				memory_context=memory_tensor,
				query_time_embedding=query_time_embedding,
			)
			prediction_base = baseline_output["prediction_base"]
		elif "prediction_base" in baseline_state:
			prediction_base = self._baseline_state_tensor(
				baseline_state=baseline_state,
				key="prediction_base",
				batch_size=batch_size,
				query_len=query_len,
				reference=mu_query,
			)
		else:
			raise ValueError(
				"baseline_state must contain either baseline inputs or prediction_base"
			)

		if (
			query_age_since_observed is None
			and baseline_state is not None
			and "query_age_since_observed" in baseline_state
		):
			query_age_since_observed = baseline_state["query_age_since_observed"]
		if query_age_since_observed is None and baseline_output is not None and self.use_variable_age:
			query_age_since_observed = baseline_output["baseline_age"]
		if query_age_since_observed is not None:
			query_age_since_observed = query_age_since_observed.to(
				device=mu_query.device,
				dtype=mu_query.dtype,
			)
			if query_age_since_observed.dim() == 2:
				query_age_since_observed = query_age_since_observed.unsqueeze(1).expand(-1, query_len, -1)
			if query_age_since_observed.shape != (batch_size, query_len, self.output_dim):
				raise ValueError("query_age_since_observed must have shape [B, Q, output_dim]")

		deltas = []
		for index in range(query_len):
			deltas.append(
				self.prediction_head(
					mu_query=mu_query[:, index],
					logvar_query=logvar_query[:, index],
					cov_trace_query=cov_trace_query[:, index],
					h=memory_tensor[:, index],
					horizon=horizon_tensor[:, index],
					query_age_since_observed=(
						query_age_since_observed[:, index]
						if query_age_since_observed is not None
						else None
					),
					query_time_embedding=query_time_embedding[:, index],
				)
			)
		raw_prediction_delta = torch.stack(deltas, dim=1)
		prediction_delta = self._apply_prediction_adapter(raw_prediction_delta)
		prediction = prediction_base + prediction_delta
		uncertainty = self._confidence_from_delta(raw_prediction_delta)

		output = {
			"prediction": prediction,
			"prediction_base": prediction_base,
			"prediction_delta": prediction_delta,
			"raw_prediction_delta": raw_prediction_delta,
			"uncertainty": uncertainty,
		}
		if baseline_output is not None:
			output["candidate_base"] = baseline_output["candidate_base"]
			output["baseline_gate"] = baseline_output["baseline_gate"]
			output["baseline_age"] = baseline_output["baseline_age"]
			output["baseline_has_last"] = baseline_output["baseline_has_last"]
		if input_was_sequence:
			return output
		return {
			key: value.squeeze(1) if torch.is_tensor(value) and value.dim() == 3 else value
			for key, value in output.items()
		}

	def predict_from_stream_state(
		self,
		state: Dict[str, object],
		target_times: torch.Tensor,
		target_local_times: torch.Tensor,
		target_global_times: torch.Tensor,
		target_age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Predict a future target window from an already-updated streaming state."""

		state = self._online_tree_to_device(state)
		parameter = next(self.parameters())
		if "z" not in state or "h" not in state or "event_time" not in state:
			raise ValueError("state must contain 'z', 'h', and 'event_time'")
		h_t = state["h"]
		if not torch.is_tensor(h_t):
			raise ValueError("state['h'] must be a tensor")
		if not getattr(self, "event_memory_enabled", True):
			h_t = torch.zeros_like(h_t)
		batch_size = h_t.shape[0]
		reference = h_t
		target_times = target_times.to(device=parameter.device, dtype=parameter.dtype)
		if target_times.dim() == 1:
			target_times = target_times.unsqueeze(0)
		elif target_times.dim() == 3 and target_times.shape[-1] == 1:
			target_times = target_times.squeeze(-1)
		if target_times.dim() != 2 or target_times.shape[0] != batch_size:
			raise ValueError("target_times must have shape [B, Q]")
		query_len = target_times.shape[1]
		target_local_times = target_local_times.to(device=parameter.device, dtype=parameter.dtype)
		target_global_times = target_global_times.to(device=parameter.device, dtype=parameter.dtype)
		if target_local_times.dim() == 2:
			target_local_times = target_local_times.unsqueeze(-1)
		if target_global_times.dim() == 2:
			target_global_times = target_global_times.unsqueeze(-1)
		if target_local_times.shape != (batch_size, query_len, 1):
			raise ValueError("target_local_times must have shape [B, Q, 1]")
		if target_global_times.shape != (batch_size, query_len, 1):
			raise ValueError("target_global_times must have shape [B, Q, 1]")
		query_time_embedding = self.time_encoder(target_local_times, target_global_times)

		event_time = state["event_time"]
		if not torch.is_tensor(event_time):
			raise ValueError("state['event_time'] must be a tensor")
		event_time = event_time.to(device=parameter.device, dtype=parameter.dtype)
		if event_time.dim() == 1:
			event_time = event_time.unsqueeze(-1)
		if event_time.shape != (batch_size, 1):
			raise ValueError("state['event_time'] must have shape [B, 1]")
		future_horizon = target_times - event_time
		future_horizon = torch.nan_to_num(
			future_horizon,
			nan=0.0,
			posinf=self.observer.max_dt,
			neginf=0.0,
		).clamp(min=0.0, max=self.observer.max_dt)

		target_age = None
		if target_age_since_observed is not None:
			target_age = target_age_since_observed.to(device=parameter.device, dtype=parameter.dtype)
			if target_age.dim() == 2:
				target_age = target_age.unsqueeze(0)
			if target_age.shape != (batch_size, query_len, self.output_dim):
				raise ValueError("target_age_since_observed must have shape [B, Q, output_dim]")
		elif self.use_variable_age:
			raise ValueError("target_age_since_observed is required when model.use_variable_age=True")

		mu_query_seq = []
		logvar_query_seq = []
		cov_trace_seq = []
		horizon_feature_seq = []
		query_age_seq = []
		for index in range(query_len):
			horizon_col = self._query_horizon(
				horizon=future_horizon[:, index],
				batch_size=batch_size,
				reference=reference,
			)
			query_state = self.observer.propagate(z_prev=state["z"], dt=horizon_col)
			cov_trace = self.observer.cov_trace_summary(query_state["cov"])
			horizon_feature = horizon_col
			query_age = None
			if self.use_variable_age:
				query_age = self._sanitize_variable_age_step(
					age_since_observed=target_age[:, index],
					batch_size=batch_size,
					reference=reference,
					name="target_age_since_observed",
				)
			mu_query_seq.append(query_state["mu"])
			logvar_query_seq.append(query_state["logvar"])
			cov_trace_seq.append(cov_trace)
			horizon_feature_seq.append(horizon_feature)
			if self.use_variable_age:
				query_age_seq.append(query_age)

		mu_query_tensor = torch.stack(mu_query_seq, dim=1)
		logvar_query_tensor = torch.stack(logvar_query_seq, dim=1)
		cov_trace_tensor = torch.stack(cov_trace_seq, dim=1)
		horizon_feature_tensor = torch.stack(horizon_feature_seq, dim=1)
		query_age_tensor = torch.stack(query_age_seq, dim=1) if self.use_variable_age else None

		if self.use_residual_correction:
			required = ("persistence", "baseline_last_time", "baseline_has_last")
			missing = [key for key in required if key not in state]
			if missing:
				raise ValueError(f"state is missing baseline keys: {missing}")
			last_value = state["persistence"].to(device=parameter.device, dtype=parameter.dtype)
			last_time = state["baseline_last_time"].to(device=parameter.device, dtype=parameter.dtype)
			has_last = state["baseline_has_last"].to(device=parameter.device, dtype=parameter.dtype)
		else:
			last_value = torch.zeros(batch_size, self.output_dim, device=parameter.device, dtype=parameter.dtype)
			last_time = torch.zeros_like(last_value)
			has_last = torch.zeros_like(last_value)
		baseline_state = {
			"last_value": last_value.unsqueeze(1).expand(-1, query_len, -1),
			"last_time": last_time.unsqueeze(1).expand(-1, query_len, -1),
			"has_last": has_last.unsqueeze(1).expand(-1, query_len, -1),
			"event_time": event_time.unsqueeze(1).expand(-1, query_len, -1),
		}
		if query_age_tensor is not None:
			baseline_state["query_age_since_observed"] = query_age_tensor
		query_state = {
			"mu": mu_query_tensor,
			"logvar": logvar_query_tensor,
			"cov_trace": cov_trace_tensor,
		}
		prediction_output = self.predict_from_latent(
			h_t=h_t,
			horizon=horizon_feature_tensor,
			baseline_state=baseline_state,
			query_state=query_state,
			query_age_since_observed=query_age_tensor,
			query_time_embedding=query_time_embedding,
		)
		prediction_output["pred"] = prediction_output["prediction"]
		prediction_output["h_t"] = h_t
		prediction_output["query_state"] = query_state
		prediction_output["horizon"] = horizon_feature_tensor
		prediction_output["baseline_state"] = baseline_state
		prediction_output["query_time_embedding"] = query_time_embedding
		return prediction_output

	def _online_required_causal_batch(self, causal_sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
		batch = self._online_tensor_dict_to_device(causal_sample)
		required = (
			"x",
			"mask",
			"history_length",
			"times",
			"local_times",
			"global_times",
			"target_times",
			"target_local_times",
			"target_global_times",
			"last_observed_time",
		)
		missing = [key for key in required if key not in batch]
		if missing:
			raise ValueError(f"causal_sample is missing required keys: {missing}")
		return batch

	def _online_optional_scalar(
		self,
		causal_sample: Dict[str, Any],
		batch: Dict[str, torch.Tensor],
		name: str,
	) -> Optional[float]:
		value = batch.get(name)
		if value is None:
			value = causal_sample.get(name)
		if value is None:
			return None
		if torch.is_tensor(value):
			return float(value.reshape(-1)[0].item())
		return float(value)

	def _online_optional_int(
		self,
		causal_sample: Dict[str, Any],
		batch: Dict[str, torch.Tensor],
		name: str,
		default: int,
	) -> int:
		value = batch.get(name)
		if value is None:
			value = causal_sample.get(name)
		if value is None:
			return int(default)
		if torch.is_tensor(value):
			return int(value.reshape(-1)[0].item())
		return int(value)

	def _online_slice_optional(
		self,
		batch: Dict[str, torch.Tensor],
		name: str,
		start: int,
		end: int,
	) -> Optional[torch.Tensor]:
		value = batch.get(name)
		if value is None:
			return None
		return value[:, start:end]

	def _online_detach_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
		state = self._online_tree_to_device(state)
		return {
			key: (
				{child_key: child.detach() for child_key, child in value.items()}
				if isinstance(value, dict)
				else value.detach()
			)
			for key, value in state.items()
		}

	def _online_replay_bounds(
		self,
		causal_sample: Dict[str, Any],
		batch: Dict[str, torch.Tensor],
	) -> tuple[int, int, int, int]:
		x = batch["x"]
		history_length = batch["history_length"].to(device=x.device).long()
		valid_count = int(history_length[0].item())
		if valid_count <= 0:
			raise ValueError("history_length must be positive")
		bptt_span = self._online_optional_scalar(causal_sample, batch, "bptt_span_hours")
		if bptt_span is None:
			raise ValueError("short_burnin replay requires bptt_span_hours")
		if x.shape[0] != 1:
			raise ValueError("short_burnin replay bounds currently require batch size 1")
		span_value = float(bptt_span)
		if span_value <= 0.0:
			raise ValueError("bptt_span_hours must be positive")
		valid_times = batch["times"][0, :valid_count]
		last_observed_time = float(batch["last_observed_time"].reshape(-1)[0].item())
		train_boundary = last_observed_time - span_value
		train_start = int((valid_times <= train_boundary).sum().item())
		if train_start >= valid_count:
			train_start = max(0, valid_count - 1)
		burnin_events = self._online_optional_int(
			causal_sample,
			batch,
			"slow_burnin_events",
			96,
		)
		if burnin_events < 0:
			raise ValueError("slow_burnin_events must be non-negative")
		burnin_start = max(0, train_start - burnin_events)
		return burnin_start, train_start, train_start, valid_count - train_start

	def _online_replay_prediction_from_segment(
		self,
		batch: Dict[str, torch.Tensor],
		x: torch.Tensor,
		output: Dict[str, Any],
		last_indices: torch.Tensor,
	) -> Dict[str, torch.Tensor]:
		batch_size = x.shape[0]
		last_mu = self._online_gather_time_indexed(
			output["observer_output"]["mu_post_seq"],
			last_indices,
		)
		last_cov = self._online_gather_time_indexed(
			output["observer_output"]["cov_post_seq"],
			last_indices,
		)
		last_memory = output["new_state"]["h"]
		last_value = self._online_gather_time_indexed(output["last_value_seq"], last_indices)
		last_time = self._online_gather_time_indexed(output["last_time_seq"], last_indices)
		has_last = self._online_gather_time_indexed(output["baseline_has_last_seq"], last_indices)
		event_time = self._online_gather_time_indexed(output["event_time_seq"], last_indices)
		anchor_state = {"mu": last_mu, "cov": last_cov}

		future_horizon = batch["target_times"] - batch["last_observed_time"].unsqueeze(1)
		future_horizon = torch.nan_to_num(
			future_horizon,
			nan=0.0,
			posinf=self.observer.max_dt,
			neginf=0.0,
		).clamp(min=0.0, max=self.observer.max_dt)
		target_age = batch.get("target_age_since_observed")

		mu_query_seq = []
		logvar_query_seq = []
		cov_trace_seq = []
		horizon_feature_seq = []
		query_age_seq = []
		for index in range(future_horizon.shape[1]):
			horizon_col = self._query_horizon(
				horizon=future_horizon[:, index],
				batch_size=batch_size,
				reference=x,
			)
			query_state = self.observer.propagate(z_prev=anchor_state, dt=horizon_col)
			cov_trace = self.observer.cov_trace_summary(query_state["cov"])
			horizon_feature = horizon_col
			query_age = None
			if self.use_variable_age:
				if target_age is None:
					raise ValueError("target_age_since_observed is required when model.use_variable_age=True")
				query_age = self._sanitize_variable_age_step(
					age_since_observed=target_age[:, index],
					batch_size=batch_size,
					reference=x,
					name="target_age_since_observed",
				)
			mu_query_seq.append(query_state["mu"])
			logvar_query_seq.append(query_state["logvar"])
			cov_trace_seq.append(cov_trace)
			horizon_feature_seq.append(horizon_feature)
			if self.use_variable_age:
				query_age_seq.append(query_age)
		mu_query_tensor = torch.stack(mu_query_seq, dim=1)
		logvar_query_tensor = torch.stack(logvar_query_seq, dim=1)
		cov_trace_tensor = torch.stack(cov_trace_seq, dim=1)
		horizon_feature_tensor = torch.stack(horizon_feature_seq, dim=1)
		query_age_tensor = torch.stack(query_age_seq, dim=1) if self.use_variable_age else None
		query_time_embedding = self.time_encoder(
			local_time=batch["target_local_times"].unsqueeze(-1),
			global_time=batch["target_global_times"].unsqueeze(-1),
		)
		baseline_state = {
			"last_value": last_value.unsqueeze(1).expand(-1, future_horizon.shape[1], -1),
			"last_time": last_time.unsqueeze(1).expand(-1, future_horizon.shape[1], -1),
			"has_last": has_last.unsqueeze(1).expand(-1, future_horizon.shape[1], -1),
			"event_time": event_time.unsqueeze(1).expand(-1, future_horizon.shape[1], -1),
		}
		if query_age_tensor is not None:
			baseline_state["query_age_since_observed"] = query_age_tensor
		prediction_output = self.predict_from_latent(
			h_t=last_memory,
			horizon=horizon_feature_tensor,
			baseline_state=baseline_state,
			query_state={
				"mu": mu_query_tensor,
				"logvar": logvar_query_tensor,
				"cov_trace": cov_trace_tensor,
			},
			query_age_since_observed=query_age_tensor,
			query_time_embedding=query_time_embedding,
		)
		prediction_output["pred"] = prediction_output["prediction"]
		prediction_output["h_t"] = last_memory
		prediction_output["query_state"] = {
			"mu": mu_query_tensor,
			"logvar": logvar_query_tensor,
			"cov_trace": cov_trace_tensor,
		}
		prediction_output["horizon"] = horizon_feature_tensor
		prediction_output["baseline_state"] = baseline_state
		prediction_output["query_time_embedding"] = query_time_embedding
		return prediction_output

	def replay_from_causal_snapshot(self, snapshot: object) -> Dict[str, torch.Tensor]:
		"""Replay a prediction-time causal window through the full EventFlow path."""

		causal_sample = self._online_snapshot_get(snapshot, "causal_sample", None)
		if causal_sample is None:
			raise ValueError("snapshot must contain causal_sample")
		batch = self._online_required_causal_batch(causal_sample)

		x = batch["x"]
		mask = batch["mask"]
		batch_size = x.shape[0]
		warmup_start, warmup_end, segment_start, segment_length = self._online_replay_bounds(
			causal_sample=causal_sample,
			batch=batch,
		)
		initial_state = None
		warmup_length = warmup_end - warmup_start
		if warmup_length > 0:
			with torch.no_grad():
				warmup_output = self.forward_sequence(
					x=x[:, warmup_start:warmup_end],
					mask=mask[:, warmup_start:warmup_end],
					times=batch["times"][:, warmup_start:warmup_end],
					local_times=batch["local_times"][:, warmup_start:warmup_end],
					global_times=batch["global_times"][:, warmup_start:warmup_end],
					dt=self._online_slice_optional(batch, "dt", warmup_start, warmup_end),
					age_since_observed=(
						self._online_slice_optional(batch, "age_since_observed", warmup_start, warmup_end)
						if batch.get("age_since_observed") is not None
						else None
					),
					return_memory_cache=True,
				)
			initial_state = self._online_detach_state(warmup_output["new_state"])
		if segment_length <= 0:
			raise RuntimeError("truncated BPTT segment must contain the anchor event")
		segment_end = segment_start + segment_length
		output = self.forward_sequence(
			x=x[:, segment_start:segment_end],
			mask=mask[:, segment_start:segment_end],
			times=batch["times"][:, segment_start:segment_end],
			local_times=batch["local_times"][:, segment_start:segment_end],
			global_times=batch["global_times"][:, segment_start:segment_end],
			dt=self._online_slice_optional(batch, "dt", segment_start, segment_end),
			state=initial_state,
			age_since_observed=(
				self._online_slice_optional(batch, "age_since_observed", segment_start, segment_end)
				if batch.get("age_since_observed") is not None
				else None
			),
			return_memory_cache=False,
		)
		last_indices = torch.full(
			(batch_size,),
			segment_length - 1,
			device=x.device,
			dtype=torch.long,
		)
		return self._online_replay_prediction_from_segment(
			batch=batch,
			x=x,
			output=output,
			last_indices=last_indices,
		)

	def _online_batch_record(self, sample: object, index: int) -> Dict[str, Any]:
		causal_sample = self._online_snapshot_get(sample, "causal_sample", None)
		if causal_sample is None:
			raise ValueError("snapshot must contain causal_sample")
		batch = self._online_required_causal_batch(causal_sample)
		burnin_start, train_start, segment_start, train_len = self._online_replay_bounds(
			causal_sample=causal_sample,
			batch=batch,
		)
		if train_len <= 0:
			raise RuntimeError("truncated BPTT segment must contain the anchor event")
		target_len = int(batch["target_times"].shape[1])
		return {
			"index": index,
			"sample": sample,
			"causal_sample": causal_sample,
			"batch": batch,
			"burnin_start": burnin_start,
			"burnin_len": train_start - burnin_start,
			"train_start": segment_start,
			"train_len": train_len,
			"target_len": target_len,
		}

	def _online_stack_history_records(
		self,
		records: Sequence[Dict[str, Any]],
		start_key: str,
		length_key: str,
	) -> Dict[str, Optional[torch.Tensor]]:
		length = int(records[0][length_key])
		starts = [int(record[start_key]) for record in records]
		batches = [record["batch"] for record in records]
		end_values = [start + length for start in starts]
		output: Dict[str, Optional[torch.Tensor]] = {
			"x": torch.cat(
				[batch["x"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			),
			"mask": torch.cat(
				[batch["mask"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			),
			"times": torch.cat(
				[batch["times"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			),
			"local_times": torch.cat(
				[batch["local_times"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			),
			"global_times": torch.cat(
				[batch["global_times"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			),
			"dt": None,
			"age_since_observed": None,
		}
		if all(batch.get("dt") is not None for batch in batches):
			output["dt"] = torch.cat(
				[batch["dt"][:, start:end] for batch, start, end in zip(batches, starts, end_values)],
				dim=0,
			)
		if all(batch.get("age_since_observed") is not None for batch in batches):
			output["age_since_observed"] = torch.cat(
				[
					batch["age_since_observed"][:, start:end]
					for batch, start, end in zip(batches, starts, end_values)
				],
				dim=0,
			)
		return output

	def _online_stack_target_records(
		self,
		records: Sequence[Dict[str, Any]],
	) -> Dict[str, torch.Tensor]:
		batches = [record["batch"] for record in records]
		output = {
			"target_times": torch.cat([batch["target_times"] for batch in batches], dim=0),
			"target_local_times": torch.cat([batch["target_local_times"] for batch in batches], dim=0),
			"target_global_times": torch.cat([batch["target_global_times"] for batch in batches], dim=0),
			"last_observed_time": torch.cat([batch["last_observed_time"] for batch in batches], dim=0),
		}
		if all(batch.get("target_age_since_observed") is not None for batch in batches):
			output["target_age_since_observed"] = torch.cat(
				[batch["target_age_since_observed"] for batch in batches],
				dim=0,
			)
		return output

	def _online_row_tensor_outputs(
		self,
		output: Dict[str, Any],
		row: int,
	) -> Dict[str, torch.Tensor]:
		keys = (
			"prediction",
			"pred",
			"h_t",
			"baseline_gate",
			"prediction_delta",
			"candidate_base",
			"uncertainty",
		)
		return {
			key: value[row : row + 1]
			for key, value in output.items()
			if key in keys and torch.is_tensor(value)
		}

	def _online_cat_row_tensor_outputs(
		self,
		row_outputs: Sequence[Dict[str, torch.Tensor]],
		key: str,
	) -> torch.Tensor:
		tensors = [output[key] for output in row_outputs]
		reference = tensors[0]
		if all(tensor.shape[1:] == reference.shape[1:] for tensor in tensors):
			return torch.cat(tensors, dim=0)
		if reference.dim() < 3:
			return torch.cat(tensors, dim=0)
		tail_shape = reference.shape[2:]
		if any(tensor.dim() != reference.dim() or tensor.shape[2:] != tail_shape for tensor in tensors):
			return torch.cat(tensors, dim=0)
		max_len = max(int(tensor.shape[1]) for tensor in tensors)
		padded: List[torch.Tensor] = []
		for tensor in tensors:
			pad_len = max_len - int(tensor.shape[1])
			if pad_len > 0:
				padding = tensor.new_zeros((tensor.shape[0], pad_len, *tensor.shape[2:]))
				tensor = torch.cat([tensor, padding], dim=1)
			padded.append(tensor)
		return torch.cat(padded, dim=0)

	def _online_run_short_burnin_group(
		self,
		records: Sequence[Dict[str, Any]],
	) -> Dict[str, torch.Tensor]:
		burnin_len = int(records[0]["burnin_len"])
		train_len = int(records[0]["train_len"])
		if train_len <= 0:
			raise RuntimeError("truncated BPTT segment must contain the anchor event")
		initial_state = None
		if burnin_len > 0:
			burnin = self._online_stack_history_records(records, "burnin_start", "burnin_len")
			with torch.no_grad():
				warmup_output = self.forward_sequence(
					x=burnin["x"],
					mask=burnin["mask"],
					times=burnin["times"],
					local_times=burnin["local_times"],
					global_times=burnin["global_times"],
					dt=burnin["dt"],
					age_since_observed=(
						burnin["age_since_observed"]
						if burnin["age_since_observed"] is not None
						else None
					),
					return_memory_cache=True,
				)
			initial_state = self._online_detach_state(warmup_output["new_state"])
		train = self._online_stack_history_records(records, "train_start", "train_len")
		output = self.forward_sequence(
			x=train["x"],
			mask=train["mask"],
			times=train["times"],
			local_times=train["local_times"],
			global_times=train["global_times"],
			dt=train["dt"],
			state=initial_state,
			age_since_observed=(
				train["age_since_observed"]
				if train["age_since_observed"] is not None
				else None
			),
			return_memory_cache=False,
		)
		last_indices = torch.full(
			(len(records),),
			train_len - 1,
			device=train["x"].device,
			dtype=torch.long,
		)
		target_batch = self._online_stack_target_records(records)
		return self._online_replay_prediction_from_segment(
			batch=target_batch,
			x=train["x"],
			output=output,
			last_indices=last_indices,
		)

	def replay_short_burnin_batch_from_causal_snapshots(
		self,
		samples: Sequence[object],
	) -> Dict[str, Any]:
		"""Replay teacher-free short burn-in samples in length-grouped batches."""

		if not samples:
			raise ValueError("samples must not be empty")
		records: List[Dict[str, Any]] = []
		for index, sample in enumerate(samples):
			records.append(self._online_batch_record(sample, index))
		groups: Dict[tuple[int, int, int], List[Dict[str, Any]]] = {}
		for record in records:
			key = (
				int(record["burnin_len"]),
				int(record["train_len"]),
				int(record["target_len"]),
			)
			groups.setdefault(key, []).append(record)
		row_outputs: List[Optional[Dict[str, torch.Tensor]]] = [None for _ in samples]
		fallback_count = 0
		for group in groups.values():
			try:
				group_output = self._online_run_short_burnin_group(group)
			except (RuntimeError, ValueError) as error:
				if not bool(getattr(self, "_short_burnin_batch_fallback_warned", False)):
					warnings.warn(
						"batched short_burnin 失败，回退到逐一replay的状态"
						f"（原因：{error}）",
						RuntimeWarning,
						stacklevel=2,
					)
					setattr(self, "_short_burnin_batch_fallback_warned", True)
				fallback_count += len(group)
				for record in group:
					output = self.replay_from_causal_snapshot(record["sample"])
					row_outputs[int(record["index"])] = self._online_row_tensor_outputs(output, 0)
				continue
			for row, record in enumerate(group):
				row_outputs[int(record["index"])] = self._online_row_tensor_outputs(group_output, row)
		if any(output is None for output in row_outputs):
			raise RuntimeError("batched replay did not produce an output for every sample")
		preferred_keys = (
			"prediction",
			"pred",
			"h_t",
			"baseline_gate",
			"prediction_delta",
			"candidate_base",
			"uncertainty",
		)
		result: Dict[str, torch.Tensor] = {}
		for key in preferred_keys:
			if all(output is not None and key in output for output in row_outputs):
				result[key] = self._online_cat_row_tensor_outputs(
					[output for output in row_outputs if output is not None],
					key,
				)
		if "prediction" not in result or "h_t" not in result:
			raise RuntimeError("batched replay output must contain prediction and h_t")
		result["_short_burnin_batch_fallback_count"] = fallback_count
		return result
