from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .adaptive_baseline import FreshnessAwareAdaptiveBaseline
from .ct_observer import CTSSMObserver, NoCTObserver
from .event_mamba import EventMemory, MEMORY_BACKENDS
from .event_tokenizer import EventTokenizer
from .online_latent_replay import OnlineLatentReplayMixin
from .prediction_head import PredictionHead
from .time_encoder import LearnableTimeEncoder


class EventFlowModel(OnlineLatentReplayMixin, nn.Module):
	"""Causal irregular time-series forecasting model with event memory."""

	def __init__(
		self,
		input_dim: int,
		latent_dim: int,
		token_dim: int,
		memory_dim: int,
		output_dim: int,
		control_dim: Optional[int] = None,
		observer_hidden_dim: Optional[int] = None,
		tokenizer_hidden_dim: Optional[int] = None,
		head_hidden_dim: Optional[int] = None,
		memory_backend: str = "mamba2",
		max_dt: float = 1e4,
		mamba_d_state: int = 64,
		mamba_d_conv: int = 4,
		mamba_expand: int = 2,
		mamba_headdim: Optional[int] = None,
		mamba_chunk_size: int = 256,
		mamba_use_mem_eff_path: bool = True,
		use_residual_correction: bool = True,
		observer_dt_scale: float = 1.0,
		use_variable_age: bool = False,
		baseline_mode: str = "adaptive",
		baseline_hidden_dim: Optional[int] = None,
		adaptive_baseline_gate_init_bias: float = 5.0,
		prediction_output_init_scale: float = 0.0,
		observer_mode: str = "ct",
		tokenizer_branch_mode: str = "obs_state_time",
		disable_event_memory: bool = False,
	) -> None:
		super().__init__()
		if use_residual_correction and output_dim != input_dim:
			raise ValueError("use_residual_correction requires output_dim == input_dim")
		if use_variable_age and output_dim != input_dim:
			raise ValueError("use_variable_age requires output_dim == input_dim")
		if baseline_mode not in {"adaptive", "persistence"}:
			raise ValueError("baseline_mode must be 'adaptive' or 'persistence'")
		if observer_mode not in {"ct", "no_ct"}:
			raise ValueError("observer_mode must be 'ct' or 'no_ct'")
		if memory_backend not in MEMORY_BACKENDS:
			raise ValueError(f"memory_backend must be one of: {', '.join(MEMORY_BACKENDS)}")
		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.token_dim = token_dim
		self.memory_dim = memory_dim
		self.output_dim = output_dim
		self.event_memory_enabled = not bool(disable_event_memory)
		self.memory_backend = memory_backend if self.event_memory_enabled else "none"
		self.use_residual_correction = use_residual_correction
		self.use_variable_age = bool(use_variable_age)
		self.baseline_mode = baseline_mode
		self.observer_mode = observer_mode
		self.memory_context_mode = "last_state" if self.event_memory_enabled else "none"
		self.model_variant = (
			f"eventflow_memory_{memory_backend}"
			if self.event_memory_enabled
			else "eventflow_observer_only"
		)
		self.time_encoder = LearnableTimeEncoder()
		time_embedding_dim = self.time_encoder.output_dim

		if observer_mode == "ct":
			self.observer = CTSSMObserver(
				input_dim=input_dim,
				latent_dim=latent_dim,
				control_dim=control_dim,
				hidden_dim=observer_hidden_dim,
				max_dt=max_dt,
				dt_scale=observer_dt_scale,
				use_variable_age=use_variable_age,
			)
		else:
			if control_dim is not None:
				raise ValueError("control_dim is only supported when observer_mode='ct'")
			self.observer = NoCTObserver(
				input_dim=input_dim,
				latent_dim=latent_dim,
				max_dt=max_dt,
				dt_scale=observer_dt_scale,
				use_variable_age=use_variable_age,
			)
		self.tokenizer = EventTokenizer(
			input_dim=input_dim,
			latent_dim=latent_dim,
			token_dim=token_dim,
			hidden_dim=tokenizer_hidden_dim,
			max_dt=max_dt,
			time_embedding_dim=time_embedding_dim,
			use_variable_age=use_variable_age,
			tokenizer_branch_mode=tokenizer_branch_mode,
		)
		try:
			self.memory = EventMemory(
				token_dim=token_dim,
				memory_dim=memory_dim,
				backend=memory_backend,
				max_dt=max_dt,
				mamba_d_state=mamba_d_state,
				mamba_d_conv=mamba_d_conv,
				mamba_expand=mamba_expand,
				mamba_headdim=mamba_headdim,
				mamba_chunk_size=mamba_chunk_size,
				mamba_use_mem_eff_path=mamba_use_mem_eff_path,
			)
		except ImportError:
			if self.event_memory_enabled:
				raise
			# ObserverOnly remains runnable when the removed Mamba dependency is absent.
			self.memory = None
		self.prediction_head = PredictionHead(
			latent_dim=latent_dim,
			memory_dim=memory_dim,
			output_dim=output_dim,
			hidden_dim=head_hidden_dim,
			max_horizon=max_dt,
			output_init_scale=prediction_output_init_scale,
			use_variable_age=use_variable_age,
			time_embedding_dim=time_embedding_dim,
		)
		self.adaptive_baseline = (
			FreshnessAwareAdaptiveBaseline(
				output_dim=output_dim,
				latent_dim=latent_dim,
				memory_dim=memory_dim,
				hidden_dim=baseline_hidden_dim,
				max_age=max_dt,
				gate_init_bias=adaptive_baseline_gate_init_bias,
				time_embedding_dim=time_embedding_dim,
			)
			if use_residual_correction and baseline_mode == "adaptive"
			else None
		)
		self._init_online_latent_replay_modules(output_dim=output_dim)
		if not self.event_memory_enabled:
			self.tokenizer = None
			self.memory = None

	def init_state(
		self,
		batch_size: int,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = None,
	) -> Dict[str, object]:
		"""Return initial continuous latent state, memory summary, and memory cache."""

		param = next(self.parameters())
		state_device = device if device is not None else param.device
		state_dtype = dtype if dtype is not None else param.dtype
		if getattr(self, "event_memory_enabled", True):
			if self.memory is None:
				raise RuntimeError("event memory is enabled but the memory module is unavailable")
			h = self.memory.init_state(batch_size, device=state_device, dtype=state_dtype)
			memory_cache = self.memory.init_cache(batch_size, device=state_device, dtype=state_dtype)
		else:
			h = torch.zeros(batch_size, self.memory_dim, device=state_device, dtype=state_dtype)
			memory_cache = {}
		return {
			"z": self.observer.init_state(batch_size, device=state_device, dtype=state_dtype),
			"h": h,
			"persistence": torch.zeros(
				batch_size,
				self.input_dim,
				device=state_device,
				dtype=state_dtype,
			),
			"baseline_last_time": torch.zeros(
				batch_size,
				self.input_dim,
				device=state_device,
				dtype=state_dtype,
			),
			"baseline_has_last": torch.zeros(
				batch_size,
				self.input_dim,
				device=state_device,
				dtype=state_dtype,
			),
			"event_time": torch.zeros(
				batch_size,
				1,
				device=state_device,
				dtype=state_dtype,
			),
			"local_time": torch.zeros(batch_size, 1, device=state_device, dtype=state_dtype),
			"global_time": torch.zeros(batch_size, 1, device=state_device, dtype=state_dtype),
			"memory_cache": memory_cache,
		}

	def _check_state(
		self,
		state: Dict[str, object],
		batch_size: int,
		reference: torch.Tensor,
		require_memory_cache: bool = False,
	) -> Dict[str, object]:
		if "z" not in state:
			raise ValueError("state must contain 'z'")
		z = self.observer._sanitize_state(state["z"], batch_size, reference)
		checked: Dict[str, object] = {
			"z": z,
		}
		h = state.get("h")
		if h is not None:
			if not torch.is_tensor(h):
				raise ValueError("state['h'] must be a tensor when provided")
			if h.shape != (batch_size, self.memory_dim):
				raise ValueError("state['h'] must have shape [B, memory_dim]")
			checked["h"] = h.to(device=reference.device, dtype=reference.dtype)
		if self.use_residual_correction:
			if "persistence" not in state:
				raise ValueError("state must contain 'persistence' when residual correction is enabled")
			persistence = state["persistence"]
			if not torch.is_tensor(persistence):
				raise ValueError("state['persistence'] must be a tensor")
			if persistence.shape != (batch_size, self.input_dim):
				raise ValueError("state['persistence'] must have shape [B, input_dim]")
			checked["persistence"] = persistence.to(device=reference.device, dtype=reference.dtype)
			baseline_last_time = state.get("baseline_last_time")
			if baseline_last_time is None:
				baseline_last_time = torch.zeros_like(checked["persistence"])
			if not torch.is_tensor(baseline_last_time):
				raise ValueError("state['baseline_last_time'] must be a tensor")
			if baseline_last_time.shape != (batch_size, self.input_dim):
				raise ValueError("state['baseline_last_time'] must have shape [B, input_dim]")
			checked["baseline_last_time"] = baseline_last_time.to(device=reference.device, dtype=reference.dtype)
			baseline_has_last = state.get("baseline_has_last")
			if baseline_has_last is None:
				baseline_has_last = torch.ones_like(checked["persistence"])
			if not torch.is_tensor(baseline_has_last):
				raise ValueError("state['baseline_has_last'] must be a tensor")
			if baseline_has_last.shape != (batch_size, self.input_dim):
				raise ValueError("state['baseline_has_last'] must have shape [B, input_dim]")
			baseline_has_last = baseline_has_last.to(device=reference.device, dtype=reference.dtype)
			checked["baseline_has_last"] = torch.nan_to_num(
				baseline_has_last,
				nan=0.0,
				posinf=1.0,
				neginf=0.0,
			).clamp(0.0, 1.0)
			event_time = state.get("event_time")
			if event_time is None:
				raise ValueError("state must contain 'event_time'")
			if not torch.is_tensor(event_time):
				raise ValueError("state['event_time'] must be a tensor")
			if event_time.shape != (batch_size, 1):
				raise ValueError("state['event_time'] must have shape [B, 1]")
			checked["event_time"] = event_time.to(device=reference.device, dtype=reference.dtype)
			for name in ("local_time", "global_time"):
				value = state.get(name)
				if value is None or not torch.is_tensor(value):
					raise ValueError(f"state must contain tensor '{name}'")
				if value.shape != (batch_size, 1):
					raise ValueError(f"state['{name}'] must have shape [B, 1]")
				checked[name] = value.to(device=reference.device, dtype=reference.dtype)
		if require_memory_cache:
			if "memory_cache" not in state:
				raise ValueError("state must contain 'memory_cache' for memory step")
			memory_cache = state["memory_cache"]
			if not isinstance(memory_cache, dict):
				raise ValueError("state['memory_cache'] must be a dict")
			checked["memory_cache"] = memory_cache
		return checked

	def _persistence_step(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		previous: torch.Tensor,
	) -> torch.Tensor:
		mask_safe = mask.to(device=x.device, dtype=x.dtype).clamp(min=0.0, max=1.0)
		x_safe = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
		observed = mask_safe > 0.0
		return torch.where(observed, x_safe, previous)

	def _persistence_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		initial: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		current = initial
		values = []
		for index in range(x.shape[1]):
			current = self._persistence_step(x[:, index], mask[:, index], current)
			values.append(current)
		return torch.stack(values, dim=1), current

	def _sanitize_step_raw_scalar(
		self,
		value: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
		name: str,
	) -> torch.Tensor:
		value = value.to(device=reference.device, dtype=reference.dtype)
		if value.dim() == 0:
			value = value.reshape(1, 1).expand(batch_size, 1)
		elif value.dim() == 1:
			if value.shape[0] == 1 and batch_size != 1:
				value = value.expand(batch_size)
			if value.shape[0] != batch_size:
				raise ValueError(f"{name} must have shape [B] or [B, 1]")
			value = value.unsqueeze(-1)
		elif value.dim() == 2:
			if value.shape == (1, 1) and batch_size != 1:
				value = value.expand(batch_size, 1)
			if value.shape != (batch_size, 1):
				raise ValueError(f"{name} must have shape [B] or [B, 1]")
		else:
			raise ValueError(f"{name} must have shape [B] or [B, 1]")
		value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
		return value.clamp(min=-1e6, max=1e6)

	def _last_observation_step(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		previous_value: torch.Tensor,
		previous_time: torch.Tensor,
		previous_has: torch.Tensor,
		current_time: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		mask_safe = mask.to(device=x.device, dtype=x.dtype)
		mask_safe = torch.nan_to_num(mask_safe, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
		x_safe = torch.nan_to_num(x.to(device=x.device, dtype=x.dtype), nan=0.0, posinf=0.0, neginf=0.0)
		observed = mask_safe > 0.0
		current_time = current_time.to(device=x.device, dtype=x.dtype)
		if current_time.shape != (x.shape[0], 1):
			raise ValueError("current_time must have shape [B, 1]")
		last_value = torch.where(observed, x_safe, previous_value.to(device=x.device, dtype=x.dtype))
		last_time = torch.where(
			observed,
			current_time.expand_as(x_safe),
			previous_time.to(device=x.device, dtype=x.dtype),
		)
		has_last = torch.where(
			observed,
			torch.ones_like(mask_safe),
			previous_has.to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0),
		)
		return last_value, last_time, has_last

	def _sanitize_step_encoder_time(
		self,
		value: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
		name: str,
	) -> torch.Tensor:
		value = value.to(device=reference.device, dtype=reference.dtype)
		if value.dim() == 1:
			value = value.unsqueeze(-1)
		if value.shape != (batch_size, 1):
			raise ValueError(f"{name} must have shape [B] or [B, 1]")
		return torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)

	def _last_observation_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		time_seq: torch.Tensor,
		initial_value: torch.Tensor,
		initial_time: torch.Tensor,
		initial_has: torch.Tensor,
	) -> Dict[str, torch.Tensor]:
		current_value = initial_value.to(device=x.device, dtype=x.dtype)
		current_time = initial_time.to(device=x.device, dtype=x.dtype)
		current_has = initial_has.to(device=x.device, dtype=x.dtype).clamp(0.0, 1.0)
		physical_time_seq = torch.nan_to_num(
			time_seq.to(device=x.device, dtype=x.dtype),
			nan=0.0,
			posinf=1e6,
			neginf=-1e6,
		).clamp(min=-1e6, max=1e6)
		value_seq = []
		time_value_seq = []
		has_seq = []
		for index in range(x.shape[1]):
			current_value, current_time, current_has = self._last_observation_step(
				x=x[:, index],
				mask=mask[:, index],
				previous_value=current_value,
				previous_time=current_time,
				previous_has=current_has,
				current_time=physical_time_seq[:, index].unsqueeze(-1),
			)
			value_seq.append(current_value)
			time_value_seq.append(current_time)
			has_seq.append(current_has)
		return {
			"last_value_seq": torch.stack(value_seq, dim=1),
			"last_time_seq": torch.stack(time_value_seq, dim=1),
			"has_last_seq": torch.stack(has_seq, dim=1),
			"final_value": current_value,
			"final_time": current_time,
			"final_has": current_has,
			"event_time_seq": physical_time_seq.unsqueeze(-1),
		}

	def baseline_from_last_observation(
		self,
		last_value: torch.Tensor,
		last_time: torch.Tensor,
		has_last: torch.Tensor,
		event_time: torch.Tensor,
		horizon: torch.Tensor,
		mu_query: torch.Tensor,
		memory_context: torch.Tensor,
		query_time_embedding: torch.Tensor,
	) -> Dict[str, torch.Tensor]:
		if last_value.dim() != 3 or last_value.shape[-1] != self.output_dim:
			raise ValueError("last_value must have shape [B, Q, output_dim]")
		if last_time.shape != last_value.shape:
			raise ValueError("last_time must have the same shape as last_value")
		if has_last.shape != last_value.shape:
			raise ValueError("has_last must have the same shape as last_value")
		if event_time.shape != (last_value.shape[0], last_value.shape[1], 1):
			raise ValueError("event_time must have shape [B, Q, 1]")
		if horizon.shape != event_time.shape:
			raise ValueError("horizon must have shape [B, Q, 1]")
		last_value = last_value.to(device=mu_query.device, dtype=mu_query.dtype)
		last_time = last_time.to(device=mu_query.device, dtype=mu_query.dtype)
		has_last = has_last.to(device=mu_query.device, dtype=mu_query.dtype)
		event_time = event_time.to(device=mu_query.device, dtype=mu_query.dtype)
		horizon = horizon.to(device=mu_query.device, dtype=mu_query.dtype)
		last_value = torch.nan_to_num(last_value, nan=0.0, posinf=0.0, neginf=0.0)
		last_time = torch.nan_to_num(last_time, nan=0.0, posinf=self.observer.max_dt, neginf=0.0)
		has_last = torch.nan_to_num(has_last, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
		event_time = torch.nan_to_num(event_time, nan=0.0, posinf=self.observer.max_dt, neginf=0.0)
		horizon = torch.nan_to_num(horizon, nan=0.0, posinf=self.observer.max_dt, neginf=0.0)
		age = (event_time + horizon - last_time).clamp(min=0.0, max=self.observer.max_dt)
		age = torch.where(has_last > 0.0, age, torch.zeros_like(age))
		if not self.use_residual_correction:
			base = torch.zeros_like(last_value)
			candidate = torch.zeros_like(last_value)
			gate = torch.zeros_like(last_value)
		elif self.baseline_mode == "persistence":
			base = last_value
			candidate = torch.zeros_like(last_value)
			gate = has_last
		else:
			if self.adaptive_baseline is None:
				raise ValueError("adaptive baseline module is not initialized")
			baseline_output = self.adaptive_baseline(
				last_value=last_value,
				has_last=has_last,
				age=age,
				mu_query=mu_query,
				memory_context=memory_context,
				horizon=horizon,
				query_time_embedding=query_time_embedding,
			)
			base = baseline_output["adaptive_base"]
			candidate = baseline_output["candidate_base"]
			gate = baseline_output["gate"]
		return {
			"prediction_base": base,
			"candidate_base": candidate,
			"baseline_gate": gate,
			"baseline_age": age,
			"baseline_has_last": has_last,
			"baseline_last_value": last_value,
			"baseline_last_time": last_time,
		}

	def _step_horizon(
		self,
		horizon: Optional[torch.Tensor],
		index: int,
		batch_size: int,
		seq_len: int,
		reference: torch.Tensor,
	) -> Optional[torch.Tensor]:
		if horizon is None:
			return None
		horizon = horizon.to(device=reference.device, dtype=reference.dtype)
		if horizon.dim() <= 1:
			return horizon
		if horizon.dim() == 2:
			if horizon.shape == (batch_size, seq_len):
				return horizon[:, index]
			if horizon.shape == (batch_size, 1):
				return horizon
		if horizon.dim() == 3 and horizon.shape == (batch_size, seq_len, 1):
			return horizon[:, index]
		raise ValueError("horizon must be scalar, [B], [B, 1], [B, T], or [B, T, 1]")

	def _query_horizon(
		self,
		horizon: Optional[torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if horizon is None:
			return torch.zeros(
				batch_size,
				1,
				device=reference.device,
				dtype=reference.dtype,
			)
		return self.prediction_head._sanitize_horizon(
			horizon,
			batch_size,
			reference,
		)

	def _sequence_time(
		self,
		x: torch.Tensor,
		times: torch.Tensor,
		dt_seq: torch.Tensor,
	) -> torch.Tensor:
		return self.observer._sanitize_sequence_values(
			times,
			x.shape[0],
			x.shape[1],
			x,
			"times",
		)

	def _internal_horizon(
		self,
		horizon: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		return self.observer._sanitize_step_dt(horizon, batch_size, reference)

	def _sanitize_sequence_variable_age(
		self,
		age_since_observed: Optional[torch.Tensor],
		x: torch.Tensor,
		mask: torch.Tensor,
		time_seq: torch.Tensor,
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError("age_since_observed must be provided when use_variable_age=True")
		if age_since_observed.shape != x.shape:
			raise ValueError("age_since_observed must have shape [B, T, input_dim]")
		age = age_since_observed.to(device=x.device, dtype=x.dtype)
		age = torch.nan_to_num(age, nan=0.0, posinf=self.observer.max_dt, neginf=0.0)
		return age.clamp(min=0.0, max=self.observer.max_dt)

	def _compute_pre_event_age(
		self,
		mask: torch.Tensor,
		time_seq: torch.Tensor,
		reference: torch.Tensor,
	) -> torch.Tensor:
		mask_safe = mask.to(device=reference.device, dtype=reference.dtype).clamp(min=0.0, max=1.0)
		time_seq = time_seq.to(device=reference.device, dtype=reference.dtype)
		last_time = torch.zeros(
			reference.shape[0],
			reference.shape[-1],
			device=reference.device,
			dtype=reference.dtype,
		)
		seen = torch.zeros_like(last_time, dtype=torch.bool)
		ages = []
		for index in range(reference.shape[1]):
			current_time = time_seq[:, index].unsqueeze(-1)
			age = torch.where(seen, current_time - last_time, current_time)
			age = torch.nan_to_num(
				age,
				nan=0.0,
				posinf=self.observer.max_dt,
				neginf=0.0,
			).clamp(min=0.0, max=self.observer.max_dt)
			ages.append(age)
			observed = mask_safe[:, index] > 0.0
			last_time = torch.where(observed, current_time, last_time)
			seen = seen | observed
		return torch.stack(ages, dim=1)

	def _post_event_age(
		self,
		age_since_observed: torch.Tensor,
		mask: torch.Tensor,
	) -> torch.Tensor:
		mask_safe = mask.to(device=age_since_observed.device, dtype=age_since_observed.dtype)
		mask_safe = torch.nan_to_num(mask_safe, nan=0.0, posinf=1.0, neginf=0.0)
		observed = mask_safe.clamp(min=0.0, max=1.0) > 0.0
		return torch.where(observed, torch.zeros_like(age_since_observed), age_since_observed)

	def _sanitize_variable_age_step(
		self,
		age_since_observed: Optional[torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
		name: str,
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError(f"{name} must be provided when use_variable_age=True")
		age = age_since_observed.to(device=reference.device, dtype=reference.dtype)
		if age.shape != (batch_size, self.input_dim):
			raise ValueError(f"{name} must have shape [B, input_dim]")
		age = torch.nan_to_num(age, nan=0.0, posinf=self.observer.max_dt, neginf=0.0)
		return age.clamp(min=0.0, max=self.observer.max_dt)

	def _query_age(
		self,
		post_event_age: torch.Tensor,
		horizon_col: torch.Tensor,
		query_age_since_observed: Optional[torch.Tensor],
		reference: torch.Tensor,
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if query_age_since_observed is not None:
			return self._sanitize_variable_age_step(
				age_since_observed=query_age_since_observed,
				batch_size=reference.shape[0],
				reference=reference,
				name="query_age_since_observed",
			)
		return (post_event_age + horizon_col).clamp(min=0.0, max=self.observer.max_dt)

	def _sanitize_memory_valid_mask(
		self,
		memory_valid_mask: Optional[torch.Tensor],
		batch_size: int,
		seq_len: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if memory_valid_mask is None:
			return torch.ones(batch_size, seq_len, device=reference.device, dtype=torch.bool)
		if memory_valid_mask.shape != (batch_size, seq_len):
			raise ValueError("history_valid_mask must have shape [B, T]")
		mask = memory_valid_mask.to(device=reference.device)
		if mask.dtype != torch.bool:
			mask = mask > 0
		return mask

	def last_valid_memory(
		self,
		memory_state_seq: torch.Tensor,
		memory_valid_mask: Optional[torch.Tensor] = None,
	) -> torch.Tensor:
		if memory_state_seq.dim() != 3 or memory_state_seq.shape[-1] != self.memory_dim:
			raise ValueError("memory_state_seq must have shape [B, T, memory_dim]")
		valid = self._sanitize_memory_valid_mask(
			memory_valid_mask=memory_valid_mask,
			batch_size=memory_state_seq.shape[0],
			seq_len=memory_state_seq.shape[1],
			reference=memory_state_seq,
		)
		counts = valid.long().sum(dim=1)
		last_index = counts.clamp_min(1) - 1
		gather_index = last_index.view(-1, 1, 1).expand(-1, 1, self.memory_dim)
		last = memory_state_seq.gather(dim=1, index=gather_index).squeeze(1)
		return torch.where(counts.unsqueeze(-1) > 0, last, torch.zeros_like(last))

	def step(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt: torch.Tensor,
		state: Dict[str, object],
		event_time: torch.Tensor,
		local_time: torch.Tensor,
		global_time: torch.Tensor,
		horizon: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
		query_age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, object]:
		"""Run one causal observation-memory-prediction step."""

		if x.dim() != 2 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")

		checked_state = self._check_state(
			state=state,
			batch_size=x.shape[0],
			reference=x,
			require_memory_cache=True,
		)
		current_event_time = self._sanitize_step_raw_scalar(event_time, x.shape[0], x, "event_time")
		current_local_time = self._sanitize_step_encoder_time(local_time, x.shape[0], x, "local_time")
		current_global_time = self._sanitize_step_encoder_time(global_time, x.shape[0], x, "global_time")
		event_age = self._sanitize_variable_age_step(
			age_since_observed=age_since_observed,
			batch_size=x.shape[0],
			reference=x,
			name="age_since_observed",
		)
		event_time_embedding = self.time_encoder(
			local_time=current_local_time,
			global_time=current_global_time,
		)
		observer_output = self.observer.step(
			x=x,
			mask=mask,
			dt=dt,
			z_prev=checked_state["z"],
			age_since_observed=event_age,
		)
		if getattr(self, "event_memory_enabled", True):
			if self.tokenizer is None or self.memory is None:
				raise RuntimeError("event memory is enabled but its modules are unavailable")
			event_token = self.tokenizer(
				x=x,
				mask=mask,
				dt=observer_output["dt"],
				z_pred=observer_output["z_pred"],
				z_post=observer_output["z_post"],
				innovation=observer_output["innovation"],
				gain=observer_output["gain"],
				logvar_pred=observer_output["logvar_pred"],
				logvar_post=observer_output["logvar_post"],
				x_pred=observer_output["x_pred"],
				obs_gain=observer_output["obs_gain"],
				age_since_observed=observer_output["age_since_observed"],
				event_time_embedding=event_time_embedding,
			)
			h_new, memory_cache = self.memory.step(
				token=event_token,
				memory_cache=checked_state["memory_cache"],
			)
		else:
			event_token = torch.zeros(x.shape[0], self.token_dim, device=x.device, dtype=x.dtype)
			h_new = torch.zeros(x.shape[0], self.memory_dim, device=x.device, dtype=x.dtype)
			memory_cache = {}
		if self.use_residual_correction:
			last_value, last_time, has_last = self._last_observation_step(
				x=x,
				mask=mask,
				previous_value=checked_state["persistence"],
				previous_time=checked_state["baseline_last_time"],
				previous_has=checked_state["baseline_has_last"],
				current_time=current_event_time,
			)
		else:
			last_value = torch.zeros(x.shape[0], self.output_dim, device=x.device, dtype=x.dtype)
			last_time = torch.zeros_like(last_value)
			has_last = torch.zeros_like(last_value)
		horizon_col = self._query_horizon(
			horizon=horizon,
			batch_size=x.shape[0],
			reference=x,
		)
		horizon_feature = horizon_col
		query_time_embedding = event_time_embedding
		query_state = self.observer.propagate(
			z_prev=observer_output["state_post"],
			dt=horizon_col,
		)
		cov_trace_query = self.observer.cov_trace_summary(query_state["cov"])
		query_age = None
		if self.use_variable_age:
			post_age = self._post_event_age(
				age_since_observed=observer_output["age_since_observed"],
				mask=mask,
			)
			query_age = self._query_age(
				post_event_age=post_age,
				horizon_col=horizon_feature,
				query_age_since_observed=query_age_since_observed,
				reference=x,
			)
		memory_context = h_new.unsqueeze(1)
		baseline_output = self.baseline_from_last_observation(
			last_value=last_value.unsqueeze(1),
			last_time=last_time.unsqueeze(1),
			has_last=has_last.unsqueeze(1),
			event_time=current_event_time.unsqueeze(1),
			horizon=horizon_feature.unsqueeze(1),
			mu_query=query_state["mu"].unsqueeze(1),
			memory_context=memory_context,
			query_time_embedding=query_time_embedding.unsqueeze(1),
		)
		prediction_base = baseline_output["prediction_base"][:, 0]
		prediction_delta = self.prediction_head(
			mu_query=query_state["mu"],
			logvar_query=query_state["logvar"],
			cov_trace_query=cov_trace_query,
			h=h_new,
			horizon=horizon_feature,
			query_age_since_observed=query_age,
			query_time_embedding=query_time_embedding,
		)
		if self.use_residual_correction:
			prediction = prediction_base + prediction_delta
		else:
			prediction_base = torch.zeros_like(prediction_delta)
			prediction = prediction_delta
		new_state = {
			"z": observer_output["state_post"],
			"h": h_new,
			"persistence": last_value if self.use_residual_correction else prediction_base,
			"baseline_last_time": last_time,
			"baseline_has_last": has_last,
			"event_time": current_event_time,
			"local_time": current_local_time,
			"global_time": current_global_time,
			"memory_cache": memory_cache,
		}
		return {
			"prediction": prediction,
			"prediction_base": prediction_base,
			"prediction_delta": prediction_delta,
			"new_state": new_state,
			"observer_output": observer_output,
			"query_state": query_state,
			"query_cov_trace": cov_trace_query,
			"event_token": event_token,
			"event_time_embedding": event_time_embedding,
			"h_t": h_new,
			"candidate_base": baseline_output["candidate_base"][:, 0],
			"baseline_gate": baseline_output["baseline_gate"][:, 0],
			"baseline_age": baseline_output["baseline_age"][:, 0],
			"baseline_has_last": baseline_output["baseline_has_last"][:, 0],
			"last_value": last_value,
			"last_time": last_time,
		}

	def _observer_tokens(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt_seq: torch.Tensor,
		time_seq: torch.Tensor,
		event_time_embedding_seq: torch.Tensor,
		age_seq: Optional[torch.Tensor],
		z0: object,
	) -> tuple[Dict[str, torch.Tensor], torch.Tensor, object]:
		event_token_seq = []
		current_z = z0
		observer_stacks = {
			"z_pred_seq": [],
			"z_post_seq": [],
			"mu_pred_seq": [],
			"cov_pred_seq": [],
			"logvar_pred_seq": [],
			"mu_post_seq": [],
			"cov_post_seq": [],
			"logvar_post_seq": [],
			"x_pred_seq": [],
			"innovation_seq": [],
			"obs_gain_seq": [],
			"age_since_observed_seq": [],
			"gain_seq": [],
			"dt_seq": [],
			"internal_dt_seq": [],
			"internal_age_since_observed_seq": [],
		}

		for index in range(x.shape[1]):
			observer_output = self.observer.step(
				x=x[:, index],
				mask=mask[:, index],
				dt=dt_seq[:, index],
				z_prev=current_z,
				age_since_observed=(
					age_seq[:, index] if age_seq is not None else None
				),
			)
			current_z = observer_output["state_post"]
			if getattr(self, "event_memory_enabled", True):
				if self.tokenizer is None:
					raise RuntimeError("event memory is enabled but the tokenizer is unavailable")
				event_token = self.tokenizer(
					x=x[:, index],
					mask=mask[:, index],
					dt=observer_output["dt"],
					z_pred=observer_output["z_pred"],
					z_post=observer_output["z_post"],
					innovation=observer_output["innovation"],
					gain=observer_output["gain"],
					logvar_pred=observer_output["logvar_pred"],
					logvar_post=observer_output["logvar_post"],
					x_pred=observer_output["x_pred"],
					obs_gain=observer_output["obs_gain"],
					age_since_observed=observer_output["age_since_observed"],
					event_time_embedding=event_time_embedding_seq[:, index],
				)
			else:
				event_token = torch.zeros(
					x.shape[0],
					self.token_dim,
					device=x.device,
					dtype=x.dtype,
				)
			event_token_seq.append(event_token)
			observer_stacks["z_pred_seq"].append(observer_output["z_pred"])
			observer_stacks["z_post_seq"].append(observer_output["z_post"])
			observer_stacks["mu_pred_seq"].append(observer_output["mu_pred"])
			observer_stacks["cov_pred_seq"].append(observer_output["cov_pred"])
			observer_stacks["logvar_pred_seq"].append(observer_output["logvar_pred"])
			observer_stacks["mu_post_seq"].append(observer_output["mu_post"])
			observer_stacks["cov_post_seq"].append(observer_output["cov_post"])
			observer_stacks["logvar_post_seq"].append(observer_output["logvar_post"])
			observer_stacks["x_pred_seq"].append(observer_output["x_pred"])
			observer_stacks["innovation_seq"].append(observer_output["innovation"])
			observer_stacks["obs_gain_seq"].append(observer_output["obs_gain"])
			observer_stacks["age_since_observed_seq"].append(observer_output["age_since_observed"])
			observer_stacks["gain_seq"].append(observer_output["gain"])
			observer_stacks["dt_seq"].append(observer_output["dt"])
			observer_stacks["internal_dt_seq"].append(observer_output["internal_dt"])
			observer_stacks["internal_age_since_observed_seq"].append(
				observer_output["internal_age_since_observed"]
			)

		observer_output_seq = {
			key: torch.stack(value, dim=1)
			for key, value in observer_stacks.items()
		}
		return observer_output_seq, torch.stack(event_token_seq, dim=1), current_z

	@staticmethod
	def _gather_history_step(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
		if sequence.dim() < 2 or sequence.shape[0] != indices.shape[0]:
			raise ValueError("sequence and indices must have matching batch dimensions")
		gather_shape = [indices.shape[0], 1] + [1] * (sequence.dim() - 2)
		expanded = indices.view(*gather_shape).expand(-1, 1, *sequence.shape[2:])
		return sequence.gather(dim=1, index=expanded).squeeze(1)

	def encode_history(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: torch.Tensor,
		local_times: torch.Tensor,
		global_times: torch.Tensor,
		history_length: torch.Tensor,
		dt: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, object]:
		"""Encode a right-padded offline history without building an online cache."""

		if x.dim() != 3 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, T, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		batch_size, seq_len, _ = x.shape
		if history_length.shape != (batch_size,):
			raise ValueError("history_length must have shape [B]")
		lengths = history_length.to(device=x.device).long()
		if bool(((lengths < 1) | (lengths > seq_len)).any().item()):
			raise ValueError("history_length values must be in [1, T]")
		valid = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
		valid_feature = valid.unsqueeze(-1)

		x_safe = torch.nan_to_num(
			x.to(device=x.device, dtype=x.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		mask_safe = self.observer._sanitize_mask(mask, x_safe)
		x_safe = torch.where(valid_feature, x_safe, torch.zeros_like(x_safe))
		mask_safe = torch.where(valid_feature, mask_safe, torch.zeros_like(mask_safe))

		time_seq = self.observer._sanitize_sequence_values(
			times,
			batch_size,
			seq_len,
			x_safe,
			"times",
		)
		local_time_seq = self.observer._sanitize_sequence_values(
			local_times,
			batch_size,
			seq_len,
			x_safe,
			"local_times",
		)
		global_time_seq = self.observer._sanitize_sequence_values(
			global_times,
			batch_size,
			seq_len,
			x_safe,
			"global_times",
		)
		time_seq = torch.where(valid, time_seq, torch.zeros_like(time_seq))
		local_time_seq = torch.where(valid, local_time_seq, torch.zeros_like(local_time_seq))
		global_time_seq = torch.where(valid, global_time_seq, torch.zeros_like(global_time_seq))
		dt_seq = self.observer._sequence_dt(
			x=x_safe,
			times=time_seq,
			dt=dt,
		)
		dt_seq = torch.where(valid, dt_seq, torch.zeros_like(dt_seq))
		age_seq = self._sanitize_sequence_variable_age(
			age_since_observed=age_since_observed,
			x=x_safe,
			mask=mask_safe,
			time_seq=time_seq,
		)
		if age_seq is not None:
			age_seq = torch.where(valid_feature, age_seq, torch.zeros_like(age_seq))

		event_time_embedding_seq = self.time_encoder(
			local_time=local_time_seq.unsqueeze(-1),
			global_time=global_time_seq.unsqueeze(-1),
		)
		initial_observer_state = self.observer.init_state(
			batch_size,
			device=x.device,
			dtype=x.dtype,
		)
		observer_output_seq, event_token_seq, _ = self._observer_tokens(
			x=x_safe,
			mask=mask_safe,
			dt_seq=dt_seq,
			time_seq=time_seq,
			event_time_embedding_seq=event_time_embedding_seq,
			age_seq=age_seq,
			z0=initial_observer_state,
		)
		memory_state_seq, _ = self._memory_sequence(
			event_token_seq=event_token_seq,
			initial_memory_cache=None,
			return_memory_cache=False,
		)

		initial_value = torch.zeros(batch_size, self.output_dim, device=x.device, dtype=x.dtype)
		if self.use_residual_correction:
			last_observation = self._last_observation_sequence(
				x=x_safe,
				mask=mask_safe,
				time_seq=time_seq,
				initial_value=initial_value,
				initial_time=torch.zeros_like(initial_value),
				initial_has=torch.zeros_like(initial_value),
			)
			last_value_seq = last_observation["last_value_seq"]
			last_time_seq = last_observation["last_time_seq"]
			has_last_seq = last_observation["has_last_seq"]
			event_time_seq = last_observation["event_time_seq"]
		else:
			last_value_seq = torch.zeros(batch_size, seq_len, self.output_dim, device=x.device, dtype=x.dtype)
			last_time_seq = torch.zeros_like(last_value_seq)
			has_last_seq = torch.zeros_like(last_value_seq)
			event_time_seq = time_seq.unsqueeze(-1)

		anchor_indices = lengths - 1
		anchor_mu = self._gather_history_step(observer_output_seq["mu_post_seq"], anchor_indices)
		anchor_cov = self._gather_history_step(observer_output_seq["cov_post_seq"], anchor_indices)
		anchor_logvar = self._gather_history_step(observer_output_seq["logvar_post_seq"], anchor_indices)
		return {
			"anchor_observer_state": {
				"mu": anchor_mu,
				"cov": anchor_cov,
				"logvar": anchor_logvar,
			},
			"anchor_memory": self._gather_history_step(memory_state_seq, anchor_indices),
			"last_value": self._gather_history_step(last_value_seq, anchor_indices),
			"last_time": self._gather_history_step(last_time_seq, anchor_indices),
			"has_last": self._gather_history_step(has_last_seq, anchor_indices),
			"event_time": self._gather_history_step(event_time_seq, anchor_indices),
		}

	def predict_future_from_history(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: torch.Tensor,
		local_times: torch.Tensor,
		global_times: torch.Tensor,
		history_length: torch.Tensor,
		target_times: torch.Tensor,
		target_local_times: torch.Tensor,
		target_global_times: torch.Tensor,
		dt: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
		target_age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Predict an offline future window from one right-padded history batch."""

		encoded = self.encode_history(
			x=x,
			mask=mask,
			times=times,
			local_times=local_times,
			global_times=global_times,
			history_length=history_length,
			dt=dt,
			age_since_observed=age_since_observed,
		)
		batch_size = x.shape[0]
		if target_times.dim() == 2:
			query_len = target_times.shape[1]
		elif target_times.dim() == 3 and target_times.shape[-1] == 1:
			query_len = target_times.shape[1]
		else:
			raise ValueError("target_times must have shape [B, Q] or [B, Q, 1]")
		if query_len <= 0:
			raise ValueError("target_times must contain at least one query")
		target_time_seq = self.observer._sanitize_sequence_values(
			target_times,
			batch_size,
			query_len,
			x,
			"target_times",
		)
		target_local_seq = self.observer._sanitize_sequence_values(
			target_local_times,
			batch_size,
			query_len,
			x,
			"target_local_times",
		)
		target_global_seq = self.observer._sanitize_sequence_values(
			target_global_times,
			batch_size,
			query_len,
			x,
			"target_global_times",
		)
		future_horizon = target_time_seq - encoded["event_time"].squeeze(-1).unsqueeze(1)
		future_horizon = torch.nan_to_num(
			future_horizon,
			nan=0.0,
			posinf=self.observer.max_dt,
			neginf=0.0,
		).clamp(min=0.0, max=self.observer.max_dt)
		horizon_tensor = future_horizon.unsqueeze(-1)

		anchor_state = encoded["anchor_observer_state"]
		anchor_mu = anchor_state["mu"]
		anchor_cov = anchor_state["cov"]
		mu_flat = anchor_mu.unsqueeze(1).expand(-1, query_len, -1).reshape(
			batch_size * query_len,
			self.latent_dim,
		)
		cov_flat = anchor_cov.unsqueeze(1).expand(-1, query_len, -1, -1).reshape(
			batch_size * query_len,
			self.latent_dim,
			self.latent_dim,
		)
		horizon_flat = horizon_tensor.reshape(batch_size * query_len, 1)
		query_state_flat = self.observer.propagate(
			z_prev={"mu": mu_flat, "cov": cov_flat},
			dt=horizon_flat,
		)
		mu_query = query_state_flat["mu"].reshape(batch_size, query_len, self.latent_dim)
		logvar_query = query_state_flat["logvar"].reshape(batch_size, query_len, self.latent_dim)
		cov_trace_query = self.observer.cov_trace_summary(query_state_flat["cov"]).reshape(
			batch_size,
			query_len,
			1,
		)
		query_time_embedding = self.time_encoder(
			local_time=target_local_seq.unsqueeze(-1),
			global_time=target_global_seq.unsqueeze(-1),
		)
		memory_context = encoded["anchor_memory"].unsqueeze(1).expand(-1, query_len, -1)

		query_age = None
		if self.use_variable_age:
			if target_age_since_observed is None:
				raise ValueError(
					"target_age_since_observed is required when use_variable_age=True"
				)
			if target_age_since_observed.shape != (batch_size, query_len, self.output_dim):
				raise ValueError(
					"target_age_since_observed must have shape [B, Q, output_dim]"
				)
			query_age = torch.nan_to_num(
				target_age_since_observed.to(device=x.device, dtype=x.dtype),
				nan=0.0,
				posinf=self.observer.max_dt,
				neginf=0.0,
			).clamp(min=0.0, max=self.observer.max_dt)

		baseline_output = self.baseline_from_last_observation(
			last_value=encoded["last_value"].unsqueeze(1).expand(-1, query_len, -1),
			last_time=encoded["last_time"].unsqueeze(1).expand(-1, query_len, -1),
			has_last=encoded["has_last"].unsqueeze(1).expand(-1, query_len, -1),
			event_time=encoded["event_time"].unsqueeze(1).expand(-1, query_len, -1),
			horizon=horizon_tensor,
			mu_query=mu_query,
			memory_context=memory_context,
			query_time_embedding=query_time_embedding,
		)
		prediction_delta = self.prediction_head(
			mu_query=mu_query.reshape(batch_size * query_len, self.latent_dim),
			logvar_query=logvar_query.reshape(batch_size * query_len, self.latent_dim),
			cov_trace_query=cov_trace_query.reshape(batch_size * query_len, 1),
			h=memory_context.reshape(batch_size * query_len, self.memory_dim),
			horizon=horizon_flat,
			query_age_since_observed=(
				query_age.reshape(batch_size * query_len, self.output_dim)
				if query_age is not None
				else None
			),
			query_time_embedding=query_time_embedding.reshape(
				batch_size * query_len,
				self.time_encoder.output_dim,
			),
		).reshape(batch_size, query_len, self.output_dim)
		return {
			"prediction_seq": baseline_output["prediction_base"] + prediction_delta,
			"prediction_delta_seq": prediction_delta,
			"candidate_base_seq": baseline_output["candidate_base"],
			"baseline_gate_seq": baseline_output["baseline_gate"],
		}

	def _memory_sequence(
		self,
		event_token_seq: torch.Tensor,
		initial_memory_cache: Optional[Dict[str, torch.Tensor]],
		return_memory_cache: bool,
	) -> tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
		if not getattr(self, "event_memory_enabled", True):
			memory_state_seq = torch.zeros(
				event_token_seq.shape[0],
				event_token_seq.shape[1],
				self.memory_dim,
				device=event_token_seq.device,
				dtype=event_token_seq.dtype,
			)
			return memory_state_seq, {} if return_memory_cache else None
		if self.memory is None:
			raise RuntimeError("event memory is enabled but the memory module is unavailable")
		if initial_memory_cache is None:
			if return_memory_cache:
				memory_cache = self.memory.init_cache(
					batch_size=event_token_seq.shape[0],
					device=event_token_seq.device,
					dtype=event_token_seq.dtype,
				)
				memory_state_seq, memory_cache = self.memory.forward_chunk(
					event_token_seq,
					memory_cache,
				)
				return memory_state_seq, {
					key: value.detach() for key, value in memory_cache.items()
				}
			return self.memory.forward_sequence(event_token_seq), None

		memory_state_seq, memory_cache = self.memory.forward_chunk(
			event_token_seq,
			initial_memory_cache,
		)
		return memory_state_seq, memory_cache if return_memory_cache else None

	def forward_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: torch.Tensor,
		local_times: torch.Tensor,
		global_times: torch.Tensor,
		dt: Optional[torch.Tensor] = None,
		horizon: Optional[torch.Tensor] = None,
		state: Optional[Dict[str, object]] = None,
		age_since_observed: Optional[torch.Tensor] = None,
		query_age_since_observed: Optional[torch.Tensor] = None,
		history_valid_mask: Optional[torch.Tensor] = None,
		return_memory_cache: Optional[bool] = None,
	) -> Dict[str, object]:
		"""Process a sequence causally without using future observations."""

		if x.dim() != 3 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, T, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")

		batch_size, seq_len, _ = x.shape
		memory_valid_mask = self._sanitize_memory_valid_mask(
			memory_valid_mask=history_valid_mask,
			batch_size=batch_size,
			seq_len=seq_len,
			reference=x,
		)
		if not bool(memory_valid_mask.all().item()):
			raise ValueError(
				"EventFlow memory requires padding-free histories; group and trim by history_length"
			)
		dt_seq = self.observer._sequence_dt(x=x, times=times, dt=dt)
		time_seq = self._sequence_time(x=x, times=times, dt_seq=dt_seq)
		local_time_seq = self.observer._sanitize_sequence_values(
			local_times,
			batch_size,
			seq_len,
			x,
			"local_times",
		)
		global_time_seq = self.observer._sanitize_sequence_values(
			global_times,
			batch_size,
			seq_len,
			x,
			"global_times",
		)
		event_time_embedding_seq = self.time_encoder(
			local_time=local_time_seq.unsqueeze(-1),
			global_time=global_time_seq.unsqueeze(-1),
		)
		age_seq = self._sanitize_sequence_variable_age(
			age_since_observed=age_since_observed,
			x=x,
			mask=mask,
			time_seq=time_seq,
		)
		query_age_seq = None
		if self.use_variable_age and query_age_since_observed is not None:
			if query_age_since_observed.shape != x.shape:
				raise ValueError("query_age_since_observed must have shape [B, T, input_dim]")
			query_age_seq = query_age_since_observed
		should_return_memory_cache = state is not None if return_memory_cache is None else bool(return_memory_cache)
		if state is None:
			current_z = self.observer.init_state(batch_size, device=x.device, dtype=x.dtype)
			current_persistence = torch.zeros(batch_size, self.input_dim, device=x.device, dtype=x.dtype)
			current_baseline_last_time = torch.zeros_like(current_persistence)
			current_baseline_has_last = torch.zeros_like(current_persistence)
			initial_memory_cache = None
		else:
			current_state = self._check_state(
				state=state,
				batch_size=batch_size,
				reference=x,
				require_memory_cache=True,
			)
			current_z = current_state["z"]
			current_persistence = (
				current_state["persistence"]
				if self.use_residual_correction
				else torch.zeros(batch_size, self.input_dim, device=x.device, dtype=x.dtype)
			)
			current_baseline_last_time = (
				current_state["baseline_last_time"]
				if self.use_residual_correction
				else torch.zeros_like(current_persistence)
			)
			current_baseline_has_last = (
				current_state["baseline_has_last"]
				if self.use_residual_correction
				else torch.zeros_like(current_persistence)
			)
			initial_memory_cache = current_state["memory_cache"]

		observer_output_seq, event_token_seq, z_final = self._observer_tokens(
			x=x,
			mask=mask,
			dt_seq=dt_seq,
			time_seq=time_seq,
			event_time_embedding_seq=event_time_embedding_seq,
			age_seq=age_seq,
			z0=current_z,
		)
		memory_state_seq, memory_cache = self._memory_sequence(
			event_token_seq=event_token_seq,
			initial_memory_cache=initial_memory_cache,
			return_memory_cache=should_return_memory_cache,
		)
		if self.use_residual_correction:
			last_observation = self._last_observation_sequence(
				x=x,
				mask=mask,
				time_seq=time_seq,
				initial_value=current_persistence,
				initial_time=current_baseline_last_time,
				initial_has=current_baseline_has_last,
			)
			last_value_seq = last_observation["last_value_seq"]
			last_time_seq = last_observation["last_time_seq"]
			has_last_seq = last_observation["has_last_seq"]
			persistence_final = last_observation["final_value"]
			baseline_last_time_final = last_observation["final_time"]
			baseline_has_last_final = last_observation["final_has"]
			event_time_seq = last_observation["event_time_seq"]
		else:
			last_value_seq = torch.zeros(batch_size, seq_len, self.output_dim, device=x.device, dtype=x.dtype)
			last_time_seq = torch.zeros_like(last_value_seq)
			has_last_seq = torch.zeros_like(last_value_seq)
			persistence_final = torch.zeros(batch_size, self.output_dim, device=x.device, dtype=x.dtype)
			baseline_last_time_final = torch.zeros_like(persistence_final)
			baseline_has_last_final = torch.zeros_like(persistence_final)
			event_time_seq = time_seq.unsqueeze(-1)

		mu_post_seq = observer_output_seq["mu_post_seq"]
		cov_post_seq = observer_output_seq["cov_post_seq"]
		age_post_seq = None
		if self.use_variable_age:
			age_post_seq = self._post_event_age(
				age_since_observed=observer_output_seq["age_since_observed_seq"],
				mask=mask,
			)
		mu_query_seq = []
		logvar_query_seq = []
		cov_query_trace_seq = []
		horizon_feature_seq = []
		query_age_feature_seq = []
		for index in range(seq_len):
			horizon_i = self._step_horizon(horizon, index, batch_size, seq_len, x)
			horizon_col = self._query_horizon(
				horizon=horizon_i,
				batch_size=batch_size,
				reference=x,
			)
			horizon_feature = horizon_col
			anchor_state_i = {
				"mu": mu_post_seq[:, index],
				"cov": cov_post_seq[:, index],
			}
			query_state_i = self.observer.propagate(
				z_prev=anchor_state_i,
				dt=horizon_col,
			)
			cov_trace_i = self.observer.cov_trace_summary(query_state_i["cov"])
			query_age_i = None
			if self.use_variable_age:
				if age_post_seq is None:
					raise ValueError("age_post_seq should be available when use_variable_age=True")
				query_age_i = self._query_age(
					post_event_age=age_post_seq[:, index],
					horizon_col=horizon_feature,
					query_age_since_observed=(
						query_age_seq[:, index] if query_age_seq is not None else None
					),
					reference=x,
				)
			mu_query_seq.append(query_state_i["mu"])
			logvar_query_seq.append(query_state_i["logvar"])
			cov_query_trace_seq.append(cov_trace_i)
			horizon_feature_seq.append(horizon_feature)
			if self.use_variable_age:
				query_age_feature_seq.append(query_age_i)
		mu_query_tensor = torch.stack(mu_query_seq, dim=1)
		logvar_query_tensor = torch.stack(logvar_query_seq, dim=1)
		cov_query_trace_tensor = torch.stack(cov_query_trace_seq, dim=1)
		horizon_feature_tensor = torch.stack(horizon_feature_seq, dim=1)
		query_age_tensor = (
			torch.stack(query_age_feature_seq, dim=1)
			if self.use_variable_age
			else None
		)
		baseline_output = self.baseline_from_last_observation(
			last_value=last_value_seq,
			last_time=last_time_seq,
			has_last=has_last_seq,
			event_time=event_time_seq,
			horizon=horizon_feature_tensor,
			mu_query=mu_query_tensor,
			memory_context=memory_state_seq,
			query_time_embedding=event_time_embedding_seq,
		)
		prediction_base_seq = baseline_output["prediction_base"]
		prediction_delta_seq = []
		for index in range(seq_len):
			prediction_delta_seq.append(
				self.prediction_head(
					mu_query=mu_query_tensor[:, index],
					logvar_query=logvar_query_tensor[:, index],
					cov_trace_query=cov_query_trace_tensor[:, index],
					h=memory_state_seq[:, index],
					horizon=horizon_feature_tensor[:, index],
					query_age_since_observed=(
						query_age_tensor[:, index] if query_age_tensor is not None else None
					),
					query_time_embedding=event_time_embedding_seq[:, index],
				)
			)
		prediction_delta_tensor = torch.stack(prediction_delta_seq, dim=1)
		if self.use_residual_correction:
			prediction_tensor = prediction_base_seq + prediction_delta_tensor
		else:
			prediction_base_seq = torch.zeros_like(prediction_delta_tensor)
			prediction_tensor = prediction_delta_tensor

		new_state = {
			"z": z_final,
			"h": self.last_valid_memory(memory_state_seq, memory_valid_mask),
			"persistence": persistence_final if self.use_residual_correction else prediction_base_seq[:, -1],
			"baseline_last_time": baseline_last_time_final,
			"baseline_has_last": baseline_has_last_final,
			"event_time": time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
			"local_time": local_time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
			"global_time": global_time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
		}
		if memory_cache is not None:
			new_state["memory_cache"] = memory_cache
		output = {
			"prediction_seq": prediction_tensor,
			"prediction_base_seq": prediction_base_seq,
			"prediction_delta_seq": prediction_delta_tensor,
			"new_state": new_state,
			"observer_output": observer_output_seq,
			"mu_query_seq": mu_query_tensor,
			"logvar_query_seq": logvar_query_tensor,
			"cov_query_trace_seq": cov_query_trace_tensor,
			"event_token_seq": event_token_seq,
			"memory_state_seq": memory_state_seq,
			"memory_valid_mask": memory_valid_mask,
			"candidate_base_seq": baseline_output["candidate_base"],
			"baseline_gate_seq": baseline_output["baseline_gate"],
			"baseline_age_seq": baseline_output["baseline_age"],
			"baseline_has_last_seq": baseline_output["baseline_has_last"],
			"last_value_seq": last_value_seq,
			"last_time_seq": last_time_seq,
			"event_time_seq": event_time_seq,
			"event_local_time_seq": local_time_seq.unsqueeze(-1),
			"event_global_time_seq": global_time_seq.unsqueeze(-1),
			"event_time_embedding_seq": event_time_embedding_seq,
			"observer_internal_dt_seq": observer_output_seq["internal_dt_seq"],
		}
		if age_post_seq is not None:
			output["age_post_seq"] = age_post_seq
		return output

	def rebuild_state_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: torch.Tensor,
		local_times: torch.Tensor,
		global_times: torch.Tensor,
		dt: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, object]:
		"""Rebuild the online state from one padding-free history sequence."""

		if x.dim() != 3 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, T, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		batch_size, seq_len, _ = x.shape
		if seq_len <= 0:
			raise ValueError("x must contain at least one event")

		dt_seq = self.observer._sequence_dt(x=x, times=times, dt=dt)
		time_seq = self._sequence_time(x=x, times=times, dt_seq=dt_seq)
		local_time_seq = self.observer._sanitize_sequence_values(
			local_times,
			batch_size,
			seq_len,
			x,
			"local_times",
		)
		global_time_seq = self.observer._sanitize_sequence_values(
			global_times,
			batch_size,
			seq_len,
			x,
			"global_times",
		)
		event_time_embedding_seq = self.time_encoder(
			local_time=local_time_seq.unsqueeze(-1),
			global_time=global_time_seq.unsqueeze(-1),
		)
		age_seq = self._sanitize_sequence_variable_age(
			age_since_observed=age_since_observed,
			x=x,
			mask=mask,
			time_seq=time_seq,
		)
		initial_observer_state = self.observer.init_state(
			batch_size,
			device=x.device,
			dtype=x.dtype,
		)
		_, event_token_seq, z_final = self._observer_tokens(
			x=x,
			mask=mask,
			dt_seq=dt_seq,
			time_seq=time_seq,
			event_time_embedding_seq=event_time_embedding_seq,
			age_seq=age_seq,
			z0=initial_observer_state,
		)
		memory_state_seq, memory_cache = self._memory_sequence(
			event_token_seq=event_token_seq,
			initial_memory_cache=None,
			return_memory_cache=True,
		)
		if memory_cache is None:
			raise RuntimeError("memory cache was not returned during state rebuild")

		if self.use_residual_correction:
			initial_value = torch.zeros(batch_size, self.output_dim, device=x.device, dtype=x.dtype)
			last_observation = self._last_observation_sequence(
				x=x,
				mask=mask,
				time_seq=time_seq,
				initial_value=initial_value,
				initial_time=torch.zeros_like(initial_value),
				initial_has=torch.zeros_like(initial_value),
			)
			persistence_final = last_observation["final_value"]
			baseline_last_time_final = last_observation["final_time"]
			baseline_has_last_final = last_observation["final_has"]
		else:
			persistence_final = torch.zeros(batch_size, self.output_dim, device=x.device, dtype=x.dtype)
			baseline_last_time_final = torch.zeros_like(persistence_final)
			baseline_has_last_final = torch.zeros_like(persistence_final)

		return {
			"z": z_final,
			"h": memory_state_seq[:, -1],
			"persistence": persistence_final,
			"baseline_last_time": baseline_last_time_final,
			"baseline_has_last": baseline_has_last_final,
			"event_time": time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
			"local_time": local_time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
			"global_time": global_time_seq[:, -1:].to(device=x.device, dtype=x.dtype),
			"memory_cache": memory_cache,
		}

	def forward(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: torch.Tensor,
		local_times: torch.Tensor,
		global_times: torch.Tensor,
		dt: Optional[torch.Tensor] = None,
		horizon: Optional[torch.Tensor] = None,
		state: Optional[Dict[str, object]] = None,
		age_since_observed: Optional[torch.Tensor] = None,
		query_age_since_observed: Optional[torch.Tensor] = None,
		history_valid_mask: Optional[torch.Tensor] = None,
	) -> Dict[str, object]:
		"""Alias for forward_sequence."""

		return self.forward_sequence(
			x=x,
			mask=mask,
			times=times,
			local_times=local_times,
			global_times=global_times,
			dt=dt,
			horizon=horizon,
			state=state,
			age_since_observed=age_since_observed,
			query_age_since_observed=query_age_since_observed,
			history_valid_mask=history_valid_mask,
		)
