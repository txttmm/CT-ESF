from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F


class CTSSMObserver(nn.Module):
	"""Causal full-covariance Gaussian continuous-time SSM observer.

	The observer keeps a posterior latent state ``{"mu", "cov"}`` and
	processes one event at a time. ``logvar`` compatibility fields are still
	exported as ``log(diag(cov))`` for downstream modules that use diagonal
	uncertainty summaries. ``z_pred`` and ``z_post`` are retained as aliases
	for ``mu_pred`` and ``mu_post``.
	"""

	def __init__(
		self,
		input_dim: int,
		latent_dim: int,
		control_dim: Optional[int] = None,
		hidden_dim: Optional[int] = None,
		max_dt: float = 1e4,
		dt_scale: float = 1.0,
		init_decay_rate: float = 1e-2,
		init_logvar: float = 0.0,
		min_logvar: float = -12.0,
		max_logvar: float = 8.0,
		use_variable_age: bool = False,
	) -> None:
		super().__init__()
		if input_dim <= 0:
			raise ValueError("input_dim must be positive")
		if latent_dim <= 0:
			raise ValueError("latent_dim must be positive")
		if control_dim is not None and control_dim <= 0:
			raise ValueError("control_dim must be positive when provided")
		if max_dt <= 0:
			raise ValueError("max_dt must be positive")
		if dt_scale <= 0:
			raise ValueError("dt_scale must be positive")
		if init_decay_rate <= 0:
			raise ValueError("init_decay_rate must be positive")
		if min_logvar >= max_logvar:
			raise ValueError("min_logvar must be smaller than max_logvar")

		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.control_dim = control_dim
		self.max_dt = float(max_dt)
		self.dt_scale = float(dt_scale)
		self.init_logvar = float(init_logvar)
		self.min_logvar = float(min_logvar)
		self.max_logvar = float(max_logvar)
		self.use_variable_age = bool(use_variable_age)
		self.min_decay_raw = -20.0
		self.max_decay_raw = 10.0
		self.min_var_raw = -20.0
		self.max_var_raw = 10.0

		self.a_raw = nn.Parameter(
			torch.full((latent_dim,), self._inverse_softplus(init_decay_rate))
		)
		self.process_logvar = nn.Parameter(torch.zeros(latent_dim))
		self.obs_logvar = nn.Parameter(torch.zeros(input_dim))
		self.readout = nn.Linear(latent_dim, input_dim, bias=False)
		self.control_proj = (
			nn.Linear(control_dim, latent_dim, bias=False)
			if control_dim is not None
			else None
		)

		gain_hidden_dim = hidden_dim or max(8, latent_dim, input_dim)
		gain_input_dim = 5 if self.use_variable_age else 4
		self.obs_gain_net = nn.Sequential(
			nn.Linear(gain_input_dim, gain_hidden_dim),
			nn.SiLU(),
			nn.Linear(gain_hidden_dim, 1),
		)

	@staticmethod
	def _inverse_softplus(value: float) -> float:
		return math.log(math.expm1(float(value)))

	def init_state(
		self,
		batch_size: int,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = None,
	) -> Dict[str, torch.Tensor]:
		"""Return a zero-mean diagonal Gaussian state."""

		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		param = self.a_raw
		state_device = device if device is not None else param.device
		state_dtype = dtype if dtype is not None else param.dtype
		mu = torch.zeros(
			batch_size,
			self.latent_dim,
			device=state_device,
			dtype=state_dtype,
		)
		logvar = torch.full_like(mu, self.init_logvar)
		cov = torch.diag_embed(torch.exp(logvar.clamp(min=self.min_logvar, max=self.max_logvar)))
		return self._make_state(mu=mu, cov=cov)

	def _stable_a(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
		return -F.softplus(self.a_raw.to(dtype=dtype, device=device))

	@torch.no_grad()
	def project_parameters_(self) -> None:
		"""Keep unconstrained dynamics parameters finite after optimizer updates."""

		self.a_raw.nan_to_num_(
			nan=self._inverse_softplus(1e-2),
			posinf=self.max_decay_raw,
			neginf=self.min_decay_raw,
		)
		self.a_raw.clamp_(min=self.min_decay_raw, max=self.max_decay_raw)
		for parameter in (self.process_logvar, self.obs_logvar):
			parameter.nan_to_num_(
				nan=0.0,
				posinf=self.max_var_raw,
				neginf=self.min_var_raw,
			)
			parameter.clamp_(min=self.min_var_raw, max=self.max_var_raw)

	def _positive_var(self, logvar_param: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
		return F.softplus(logvar_param.to(device=reference.device, dtype=reference.dtype)).clamp_min(1e-6)

	def _logvar_from_cov(self, cov: torch.Tensor) -> torch.Tensor:
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		diag = torch.nan_to_num(
			diag,
			nan=math.exp(self.init_logvar),
			posinf=math.exp(self.max_logvar),
			neginf=math.exp(self.min_logvar),
		).clamp(
			min=math.exp(self.min_logvar),
			max=math.exp(self.max_logvar),
		)
		return torch.log(diag).clamp(min=self.min_logvar, max=self.max_logvar)

	def _symmetrize_cov(self, cov: torch.Tensor) -> torch.Tensor:
		cov = torch.nan_to_num(cov, nan=0.0, posinf=1e6, neginf=-1e6)
		cov = 0.5 * (cov + cov.transpose(-1, -2))
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		min_diag = torch.full_like(diag, math.exp(self.min_logvar))
		diag_correction = (min_diag - diag).clamp_min(0.0)
		return cov + torch.diag_embed(diag_correction)

	def _make_state(self, mu: torch.Tensor, cov: torch.Tensor) -> Dict[str, torch.Tensor]:
		mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
		cov = self._symmetrize_cov(cov)
		return {
			"mu": mu,
			"cov": cov,
			"logvar": self._logvar_from_cov(cov),
		}

	def cov_trace_summary(self, cov: torch.Tensor) -> torch.Tensor:
		if cov.dim() != 3 or cov.shape[-1] != self.latent_dim or cov.shape[-2] != self.latent_dim:
			raise ValueError("cov must have shape [B, latent_dim, latent_dim]")
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		diag = torch.nan_to_num(
			diag,
			nan=math.exp(self.init_logvar),
			posinf=math.exp(self.max_logvar),
			neginf=math.exp(self.min_logvar),
		).clamp(
			min=math.exp(self.min_logvar),
			max=math.exp(self.max_logvar),
		)
		trace = diag.sum(dim=-1, keepdim=True)
		return trace / float(self.latent_dim)

	def _solve_observation_system(
		self,
		s: torch.Tensor,
		rhs: torch.Tensor,
	) -> torch.Tensor:
		"""Solve the masked observation system with jitter and a pseudo-inverse fallback."""

		if s.dim() != 3 or s.shape[-1] != s.shape[-2]:
			raise ValueError("s must have shape [B, D, D]")
		if rhs.dim() != 3 or rhs.shape[0] != s.shape[0] or rhs.shape[1] != s.shape[-1]:
			raise ValueError("rhs must have shape [B, D, K]")
		s = torch.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
		s = 0.5 * (s + s.transpose(-1, -2))
		rhs = torch.nan_to_num(rhs, nan=0.0, posinf=0.0, neginf=0.0)
		eye = torch.eye(s.shape[-1], device=s.device, dtype=s.dtype).unsqueeze(0)
		base_jitter = max(1e-6, float(torch.finfo(s.dtype).eps))
		for scale in (1.0, 10.0, 100.0, 1000.0):
			try:
				return torch.linalg.solve(s + (base_jitter * scale) * eye, rhs)
			except RuntimeError:
				continue
		stabilized = s + (base_jitter * 1000.0) * eye
		return torch.linalg.pinv(stabilized) @ rhs

	def _sanitize_state(
		self,
		state: Dict[str, torch.Tensor] | torch.Tensor,
		batch_size: int,
		reference: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Normalize a legacy tensor or state dict to ``{"mu", "cov", "logvar"}``."""

		if torch.is_tensor(state):
			mu = state
			if mu.dim() != 2 or mu.shape != (batch_size, self.latent_dim):
				raise ValueError("latent tensor state must have shape [B, latent_dim]")
			if reference is not None:
				mu = mu.to(device=reference.device, dtype=reference.dtype)
			logvar = torch.full_like(mu, self.init_logvar)
			cov = torch.diag_embed(torch.exp(logvar.clamp(min=self.min_logvar, max=self.max_logvar)))
			return self._make_state(mu=mu, cov=cov)

		if not isinstance(state, dict):
			raise ValueError("latent state must be a tensor or a dict with 'mu' and covariance information")
		if "mu" not in state:
			raise ValueError("latent state dict must contain 'mu'")
		mu = state["mu"]
		if not torch.is_tensor(mu):
			raise ValueError("state['mu'] must be a tensor")
		if mu.dim() != 2 or mu.shape != (batch_size, self.latent_dim):
			raise ValueError("state['mu'] must have shape [B, latent_dim]")
		if reference is not None:
			mu = mu.to(device=reference.device, dtype=reference.dtype)
		if "cov" in state:
			cov = state["cov"]
			if not torch.is_tensor(cov):
				raise ValueError("state['cov'] must be a tensor")
			if cov.dim() != 3 or cov.shape != (batch_size, self.latent_dim, self.latent_dim):
				raise ValueError("state['cov'] must have shape [B, latent_dim, latent_dim]")
			if reference is not None:
				cov = cov.to(device=reference.device, dtype=reference.dtype)
			return self._make_state(mu=mu, cov=cov)
		if "logvar" not in state:
			raise ValueError("latent state dict must contain either 'cov' or 'logvar'")
		logvar = state["logvar"]
		if not torch.is_tensor(logvar):
			raise ValueError("state['logvar'] must be a tensor")
		if logvar.shape != mu.shape:
			raise ValueError("state['logvar'] must have shape [B, latent_dim]")
		if reference is not None:
			logvar = logvar.to(device=reference.device, dtype=reference.dtype)
		logvar = torch.nan_to_num(
			logvar,
			nan=self.init_logvar,
			posinf=self.max_logvar,
			neginf=self.min_logvar,
		).clamp(min=self.min_logvar, max=self.max_logvar)
		return self._make_state(mu=mu, cov=torch.diag_embed(torch.exp(logvar)))

	def _sanitize_step_dt(
		self,
		dt: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		"""Normalize a step-level dt to finite non-negative shape [B, 1]."""

		dt = dt.to(device=reference.device, dtype=reference.dtype)
		if dt.dim() == 0:
			dt = dt.reshape(1, 1).expand(batch_size, 1)
		elif dt.dim() == 1:
			if dt.shape[0] == 1 and batch_size != 1:
				dt = dt.expand(batch_size)
			if dt.shape[0] != batch_size:
				raise ValueError("dt must have shape [B] or [B, 1]")
			dt = dt.unsqueeze(-1)
		elif dt.dim() == 2:
			if dt.shape == (1, 1) and batch_size != 1:
				dt = dt.expand(batch_size, 1)
			if dt.shape != (batch_size, 1):
				raise ValueError("dt must have shape [B] or [B, 1]")
		else:
			raise ValueError("dt must have shape [B] or [B, 1]")

		dt = torch.nan_to_num(dt, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return (dt / self.dt_scale).clamp(min=0.0, max=self.max_dt)

	def _sanitize_step_physical_dt(
		self,
		dt: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		"""Normalize a public physical step interval to finite shape [B, 1]."""

		dt = dt.to(device=reference.device, dtype=reference.dtype)
		if dt.dim() == 0:
			dt = dt.reshape(1, 1).expand(batch_size, 1)
		elif dt.dim() == 1:
			if dt.shape[0] == 1 and batch_size != 1:
				dt = dt.expand(batch_size)
			if dt.shape[0] != batch_size:
				raise ValueError("dt must have shape [B] or [B, 1]")
			dt = dt.unsqueeze(-1)
		elif dt.dim() == 2:
			if dt.shape == (1, 1) and batch_size != 1:
				dt = dt.expand(batch_size, 1)
			if dt.shape != (batch_size, 1):
				raise ValueError("dt must have shape [B] or [B, 1]")
		else:
			raise ValueError("dt must have shape [B] or [B, 1]")
		return torch.nan_to_num(dt, nan=0.0, posinf=self.max_dt, neginf=0.0).clamp(
			min=0.0,
			max=self.max_dt,
		)

	def _sanitize_sequence_values(
		self,
		values: torch.Tensor,
		batch_size: int,
		seq_len: int,
		reference: torch.Tensor,
		name: str,
	) -> torch.Tensor:
		"""Normalize sequence-level times or intervals to shape [B, T]."""

		values = values.to(device=reference.device, dtype=reference.dtype)
		if values.dim() == 1:
			if values.shape[0] != seq_len:
				raise ValueError(f"{name} must have length T when one-dimensional")
			values = values.unsqueeze(0).expand(batch_size, seq_len)
		elif values.dim() == 2:
			if values.shape == (1, seq_len) and batch_size != 1:
				values = values.expand(batch_size, seq_len)
			if values.shape != (batch_size, seq_len):
				raise ValueError(f"{name} must have shape [B, T]")
		elif values.dim() == 3:
			if values.shape[-1] != 1:
				raise ValueError(f"{name} with rank 3 must have shape [B, T, 1]")
			values = values.squeeze(-1)
			if values.shape == (1, seq_len) and batch_size != 1:
				values = values.expand(batch_size, seq_len)
			if values.shape != (batch_size, seq_len):
				raise ValueError(f"{name} must have shape [B, T, 1]")
		else:
			raise ValueError(f"{name} must have shape [T], [B, T], or [B, T, 1]")

		return torch.nan_to_num(values, nan=0.0, posinf=self.max_dt, neginf=0.0)

	def _sequence_dt(
		self,
		x: torch.Tensor,
		times: Optional[torch.Tensor],
		dt: Optional[torch.Tensor],
	) -> torch.Tensor:
		"""Build finite non-negative raw per-step intervals with shape [B, T]."""

		batch_size, seq_len, _ = x.shape
		if dt is not None:
			dt_seq = self._sanitize_sequence_values(dt, batch_size, seq_len, x, "dt")
		elif times is not None:
			time_seq = self._sanitize_sequence_values(
				times,
				batch_size,
				seq_len,
				x,
				"times",
			)
			dt_seq = torch.zeros_like(time_seq)
			if seq_len > 1:
				dt_seq[:, 1:] = time_seq[:, 1:] - time_seq[:, :-1]
		else:
			dt_seq = torch.ones(batch_size, seq_len, device=x.device, dtype=x.dtype)
			dt_seq[:, 0] = 0.0

		dt_seq = torch.nan_to_num(dt_seq, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return dt_seq.clamp(min=0.0, max=self.max_dt)

	def _sanitize_mask(self, mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
		mask = mask.to(device=reference.device, dtype=reference.dtype)
		mask = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
		return mask.clamp(min=0.0, max=1.0)

	def _sanitize_variable_age(
		self,
		age_since_observed: Optional[torch.Tensor],
		reference: torch.Tensor,
		name: str = "age_since_observed",
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError(f"{name} must be provided when use_variable_age=True")
		if age_since_observed.shape != reference.shape:
			raise ValueError(f"{name} must have shape {list(reference.shape)}")
		age = age_since_observed.to(device=reference.device, dtype=reference.dtype)
		age = torch.nan_to_num(age, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return (age / self.dt_scale).clamp(min=0.0, max=self.max_dt)

	def _sanitize_physical_variable_age(
		self,
		age_since_observed: Optional[torch.Tensor],
		reference: torch.Tensor,
		name: str = "age_since_observed",
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError(f"{name} must be provided when use_variable_age=True")
		if age_since_observed.shape != reference.shape:
			raise ValueError(f"{name} must have shape {list(reference.shape)}")
		age = age_since_observed.to(device=reference.device, dtype=reference.dtype)
		return torch.nan_to_num(age, nan=0.0, posinf=self.max_dt, neginf=0.0).clamp(
			min=0.0,
			max=self.max_dt,
		)

	def propagate(
		self,
		z_prev: Dict[str, torch.Tensor] | torch.Tensor,
		dt: torch.Tensor,
		control: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Propagate a full-covariance Gaussian latent state through stable CT dynamics."""

		batch_size = z_prev["mu"].shape[0] if isinstance(z_prev, dict) else z_prev.shape[0]
		state_prev = self._sanitize_state(z_prev, batch_size)
		mu_prev = state_prev["mu"]
		cov_prev = state_prev["cov"]
		dt_col = self._sanitize_step_dt(dt, batch_size, mu_prev)

		if control is None:
			u_proj = torch.zeros_like(mu_prev)
		else:
			if self.control_proj is None:
				raise ValueError("control_dim must be set to use control inputs")
			if control.dim() != 2 or control.shape != (batch_size, self.control_dim):
				raise ValueError("control must have shape [B, control_dim]")
			control = control.to(device=mu_prev.device, dtype=mu_prev.dtype)
			u_proj = self.control_proj(control)

		a = self._stable_a(dtype=mu_prev.dtype, device=mu_prev.device).unsqueeze(0)
		exponent = (a * dt_col).clamp(min=-80.0, max=0.0)
		phi = torch.exp(exponent)
		mu_pred = phi * mu_prev + (1.0 - phi) * u_proj
		process_var = self._positive_var(self.process_logvar, mu_prev).unsqueeze(0)
		cov_pred = (
			phi.unsqueeze(-1)
			* cov_prev
			* phi.unsqueeze(-2)
			+ torch.diag_embed((1.0 - phi.square()) * process_var)
		)
		return self._make_state(mu=mu_pred, cov=cov_pred)

	def observe(
		self,
		z_pred: Dict[str, torch.Tensor] | torch.Tensor,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt: torch.Tensor,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		"""Apply a masked full-covariance Kalman-style observation update."""

		if x.dim() != 2 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		batch_size = x.shape[0]
		state_pred = self._sanitize_state(z_pred, batch_size, x)
		mu_pred = state_pred["mu"]
		cov_pred = state_pred["cov"]
		logvar_pred = state_pred["logvar"]
		physical_dt = self._sanitize_step_physical_dt(dt, batch_size, mu_pred)
		internal_dt = self._sanitize_step_dt(dt, batch_size, mu_pred)
		x_safe = torch.nan_to_num(
			x.to(device=mu_pred.device, dtype=mu_pred.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		mask_safe = self._sanitize_mask(mask, mu_pred)
		physical_age = self._sanitize_physical_variable_age(age_since_observed, x_safe)
		internal_age = self._sanitize_variable_age(age_since_observed, x_safe)

		x_pred = self.readout(mu_pred)
		innovation = mask_safe * (x_safe - x_pred)
		delta_feature = torch.log1p(internal_dt).expand(-1, self.input_dim)
		gain_feature_parts = [
			mask_safe,
			delta_feature,
			innovation,
			x_pred,
		]
		if internal_age is not None:
			gain_feature_parts.append(torch.log1p(internal_age))
		gain_features = torch.stack(gain_feature_parts, dim=-1)
		obs_gain = torch.sigmoid(self.obs_gain_net(gain_features).squeeze(-1)) * mask_safe

		obs_var = self._positive_var(self.obs_logvar, mu_pred).unsqueeze(0)
		readout_weight = self.readout.weight.to(device=mu_pred.device, dtype=mu_pred.dtype)

		sqrt_gain = obs_gain.clamp(min=1e-6, max=1.0).sqrt() * mask_safe
		h_eff = readout_weight.unsqueeze(0) * sqrt_gain.unsqueeze(-1)
		innovation_eff = innovation * sqrt_gain
		ph_t = cov_pred @ h_eff.transpose(-1, -2)
		r = torch.diag_embed(obs_var.expand(batch_size, -1))
		obs_eye = torch.eye(self.input_dim, device=mu_pred.device, dtype=mu_pred.dtype).unsqueeze(0)
		s = h_eff @ ph_t + r + 1e-6 * obs_eye
		kalman_gain = self._solve_observation_system(
			s=s,
			rhs=ph_t.transpose(-1, -2),
		).transpose(-1, -2)
		mu_post = mu_pred + (kalman_gain @ innovation_eff.unsqueeze(-1)).squeeze(-1)

		latent_eye = torch.eye(self.latent_dim, device=mu_pred.device, dtype=mu_pred.dtype).unsqueeze(0)
		kh = kalman_gain @ h_eff
		update_matrix = latent_eye - kh
		cov_post = (
			update_matrix @ cov_pred @ update_matrix.transpose(-1, -2)
			+ kalman_gain @ r @ kalman_gain.transpose(-1, -2)
		)
		cov_post = self._symmetrize_cov(cov_post)
		logvar_post = self._logvar_from_cov(cov_post)
		var_pred = torch.diagonal(cov_pred, dim1=-2, dim2=-1).clamp_min(1e-8)
		var_post = torch.diagonal(cov_post, dim1=-2, dim2=-1).clamp_min(1e-8)
		latent_gain = (var_pred - var_post) / var_pred
		latent_gain = torch.nan_to_num(latent_gain, nan=0.0, posinf=1.0, neginf=0.0).clamp(
			min=0.0,
			max=1.0,
		)

		state_post = self._make_state(mu=mu_post, cov=cov_post)
		return {
			"state_pred": state_pred,
			"state_post": state_post,
			"mu_pred": mu_pred,
			"cov_pred": cov_pred,
			"logvar_pred": logvar_pred,
			"mu_post": mu_post,
			"cov_post": cov_post,
			"logvar_post": logvar_post,
			"z_post": mu_post,
			"x_pred": x_pred,
			"innovation": innovation,
			"obs_gain": obs_gain,
			"age_since_observed": (
				physical_age
				if physical_age is not None
				else torch.zeros_like(x_safe)
			),
			"internal_age_since_observed": (
				internal_age
				if internal_age is not None
				else torch.zeros_like(x_safe)
			),
			"latent_gain": latent_gain,
			"gain": latent_gain,
			"dt": physical_dt,
			"internal_dt": internal_dt,
		}

	def step(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt: torch.Tensor,
		z_prev: Dict[str, torch.Tensor] | torch.Tensor,
		control: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		"""Run one causal predict-observe filtering step."""

		state_pred = self.propagate(z_prev=z_prev, dt=dt, control=control)
		out = self.observe(
			z_pred=state_pred,
			x=x,
			mask=mask,
			dt=dt,
			age_since_observed=age_since_observed,
		)
		out["state_pred"] = state_pred
		out["z_pred"] = state_pred["mu"]
		return out

	def forward_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: Optional[torch.Tensor] = None,
		dt: Optional[torch.Tensor] = None,
		z0: Optional[Dict[str, torch.Tensor] | torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		"""Process a sequence left-to-right without using future observations."""

		if x.dim() != 3 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, T, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")

		batch_size, seq_len, _ = x.shape
		dt_seq = self._sequence_dt(x=x, times=times, dt=dt)
		age_seq = None
		if self.use_variable_age:
			if age_since_observed is None:
				raise ValueError("age_since_observed must be provided when use_variable_age=True")
			if age_since_observed.shape != x.shape:
				raise ValueError("age_since_observed must have shape [B, T, input_dim]")
			age_seq = age_since_observed
		if z0 is None:
			state = self.init_state(batch_size, device=x.device, dtype=x.dtype)
		else:
			state = self._sanitize_state(z0, batch_size, x)

		stacks = {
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

		for index in range(seq_len):
			step_out = self.step(
				x=x[:, index],
				mask=mask[:, index],
				dt=dt_seq[:, index],
				z_prev=state,
				age_since_observed=(
					age_seq[:, index] if age_seq is not None else None
				),
			)
			state = step_out["state_post"]
			stacks["z_pred_seq"].append(step_out["z_pred"])
			stacks["z_post_seq"].append(step_out["z_post"])
			stacks["mu_pred_seq"].append(step_out["mu_pred"])
			stacks["cov_pred_seq"].append(step_out["cov_pred"])
			stacks["logvar_pred_seq"].append(step_out["logvar_pred"])
			stacks["mu_post_seq"].append(step_out["mu_post"])
			stacks["cov_post_seq"].append(step_out["cov_post"])
			stacks["logvar_post_seq"].append(step_out["logvar_post"])
			stacks["x_pred_seq"].append(step_out["x_pred"])
			stacks["innovation_seq"].append(step_out["innovation"])
			stacks["obs_gain_seq"].append(step_out["obs_gain"])
			stacks["age_since_observed_seq"].append(step_out["age_since_observed"])
			stacks["gain_seq"].append(step_out["gain"])
			stacks["dt_seq"].append(step_out["dt"])
			stacks["internal_dt_seq"].append(step_out["internal_dt"])
			stacks["internal_age_since_observed_seq"].append(step_out["internal_age_since_observed"])

		output = {
			key: torch.stack(value, dim=1)
			for key, value in stacks.items()
		}
		output["final_state"] = state
		return output

	def forward(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: Optional[torch.Tensor] = None,
		dt: Optional[torch.Tensor] = None,
		z0: Optional[Dict[str, torch.Tensor] | torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		"""Alias for forward_sequence."""

		return self.forward_sequence(
			x=x,
			mask=mask,
			times=times,
			dt=dt,
			z0=z0,
			age_since_observed=age_since_observed,
		)


class NoCTObserver(nn.Module):
	"""No-CT ablation observer with the same public event contract.

	This module deliberately removes continuous-time latent propagation and
	observation filtering while preserving physical dt, variable age, and raw
	innovation features for downstream tokenization.
	"""

	def __init__(
		self,
		input_dim: int,
		latent_dim: int,
		max_dt: float = 1e4,
		dt_scale: float = 1.0,
		init_logvar: float = 0.0,
		min_logvar: float = -12.0,
		max_logvar: float = 8.0,
		use_variable_age: bool = False,
	) -> None:
		super().__init__()
		if input_dim <= 0:
			raise ValueError("input_dim must be positive")
		if latent_dim <= 0:
			raise ValueError("latent_dim must be positive")
		if max_dt <= 0:
			raise ValueError("max_dt must be positive")
		if dt_scale <= 0:
			raise ValueError("dt_scale must be positive")
		if min_logvar >= max_logvar:
			raise ValueError("min_logvar must be smaller than max_logvar")
		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.max_dt = float(max_dt)
		self.dt_scale = float(dt_scale)
		self.init_logvar = float(init_logvar)
		self.min_logvar = float(min_logvar)
		self.max_logvar = float(max_logvar)
		self.use_variable_age = bool(use_variable_age)

	def init_state(
		self,
		batch_size: int,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = None,
	) -> Dict[str, torch.Tensor]:
		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		state_device = device
		state_dtype = dtype if dtype is not None else torch.get_default_dtype()
		mu = torch.zeros(
			batch_size,
			self.latent_dim,
			device=state_device,
			dtype=state_dtype,
		)
		logvar = torch.full_like(mu, self.init_logvar)
		cov = torch.diag_embed(torch.exp(logvar.clamp(min=self.min_logvar, max=self.max_logvar)))
		return self._make_state(mu=mu, cov=cov)

	def _logvar_from_cov(self, cov: torch.Tensor) -> torch.Tensor:
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		diag = torch.nan_to_num(
			diag,
			nan=math.exp(self.init_logvar),
			posinf=math.exp(self.max_logvar),
			neginf=math.exp(self.min_logvar),
		).clamp(
			min=math.exp(self.min_logvar),
			max=math.exp(self.max_logvar),
		)
		return torch.log(diag).clamp(min=self.min_logvar, max=self.max_logvar)

	def _symmetrize_cov(self, cov: torch.Tensor) -> torch.Tensor:
		cov = torch.nan_to_num(cov, nan=0.0, posinf=1e6, neginf=-1e6)
		cov = 0.5 * (cov + cov.transpose(-1, -2))
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		min_diag = torch.full_like(diag, math.exp(self.min_logvar))
		diag_correction = (min_diag - diag).clamp_min(0.0)
		return cov + torch.diag_embed(diag_correction)

	def _make_state(self, mu: torch.Tensor, cov: torch.Tensor) -> Dict[str, torch.Tensor]:
		mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
		cov = self._symmetrize_cov(cov)
		return {
			"mu": mu,
			"cov": cov,
			"logvar": self._logvar_from_cov(cov),
		}

	def cov_trace_summary(self, cov: torch.Tensor) -> torch.Tensor:
		if cov.dim() != 3 or cov.shape[-1] != self.latent_dim or cov.shape[-2] != self.latent_dim:
			raise ValueError("cov must have shape [B, latent_dim, latent_dim]")
		diag = torch.diagonal(cov, dim1=-2, dim2=-1)
		diag = torch.nan_to_num(
			diag,
			nan=math.exp(self.init_logvar),
			posinf=math.exp(self.max_logvar),
			neginf=math.exp(self.min_logvar),
		).clamp(
			min=math.exp(self.min_logvar),
			max=math.exp(self.max_logvar),
		)
		return diag.sum(dim=-1, keepdim=True) / float(self.latent_dim)

	def _sanitize_state(
		self,
		state: Dict[str, torch.Tensor] | torch.Tensor,
		batch_size: int,
		reference: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		if torch.is_tensor(state):
			mu = state
			if mu.dim() != 2 or mu.shape != (batch_size, self.latent_dim):
				raise ValueError("latent tensor state must have shape [B, latent_dim]")
			if reference is not None:
				mu = mu.to(device=reference.device, dtype=reference.dtype)
			logvar = torch.full_like(mu, self.init_logvar)
			cov = torch.diag_embed(torch.exp(logvar.clamp(min=self.min_logvar, max=self.max_logvar)))
			return self._make_state(mu=mu, cov=cov)

		if not isinstance(state, dict):
			raise ValueError("latent state must be a tensor or a dict with 'mu' and covariance information")
		if "mu" not in state:
			raise ValueError("latent state dict must contain 'mu'")
		mu = state["mu"]
		if not torch.is_tensor(mu):
			raise ValueError("state['mu'] must be a tensor")
		if mu.dim() != 2 or mu.shape != (batch_size, self.latent_dim):
			raise ValueError("state['mu'] must have shape [B, latent_dim]")
		if reference is not None:
			mu = mu.to(device=reference.device, dtype=reference.dtype)
		if "cov" in state:
			cov = state["cov"]
			if not torch.is_tensor(cov):
				raise ValueError("state['cov'] must be a tensor")
			if cov.dim() != 3 or cov.shape != (batch_size, self.latent_dim, self.latent_dim):
				raise ValueError("state['cov'] must have shape [B, latent_dim, latent_dim]")
			if reference is not None:
				cov = cov.to(device=reference.device, dtype=reference.dtype)
			return self._make_state(mu=mu, cov=cov)
		if "logvar" not in state:
			raise ValueError("latent state dict must contain either 'cov' or 'logvar'")
		logvar = state["logvar"]
		if not torch.is_tensor(logvar):
			raise ValueError("state['logvar'] must be a tensor")
		if logvar.shape != mu.shape:
			raise ValueError("state['logvar'] must have shape [B, latent_dim]")
		if reference is not None:
			logvar = logvar.to(device=reference.device, dtype=reference.dtype)
		logvar = torch.nan_to_num(
			logvar,
			nan=self.init_logvar,
			posinf=self.max_logvar,
			neginf=self.min_logvar,
		).clamp(min=self.min_logvar, max=self.max_logvar)
		return self._make_state(mu=mu, cov=torch.diag_embed(torch.exp(logvar)))

	def _sanitize_step_dt(
		self,
		dt: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		dt = dt.to(device=reference.device, dtype=reference.dtype)
		if dt.dim() == 0:
			dt = dt.reshape(1, 1).expand(batch_size, 1)
		elif dt.dim() == 1:
			if dt.shape[0] == 1 and batch_size != 1:
				dt = dt.expand(batch_size)
			if dt.shape[0] != batch_size:
				raise ValueError("dt must have shape [B] or [B, 1]")
			dt = dt.unsqueeze(-1)
		elif dt.dim() == 2:
			if dt.shape == (1, 1) and batch_size != 1:
				dt = dt.expand(batch_size, 1)
			if dt.shape != (batch_size, 1):
				raise ValueError("dt must have shape [B] or [B, 1]")
		else:
			raise ValueError("dt must have shape [B] or [B, 1]")
		dt = torch.nan_to_num(dt, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return (dt / self.dt_scale).clamp(min=0.0, max=self.max_dt)

	def _sanitize_step_physical_dt(
		self,
		dt: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		dt = dt.to(device=reference.device, dtype=reference.dtype)
		if dt.dim() == 0:
			dt = dt.reshape(1, 1).expand(batch_size, 1)
		elif dt.dim() == 1:
			if dt.shape[0] == 1 and batch_size != 1:
				dt = dt.expand(batch_size)
			if dt.shape[0] != batch_size:
				raise ValueError("dt must have shape [B] or [B, 1]")
			dt = dt.unsqueeze(-1)
		elif dt.dim() == 2:
			if dt.shape == (1, 1) and batch_size != 1:
				dt = dt.expand(batch_size, 1)
			if dt.shape != (batch_size, 1):
				raise ValueError("dt must have shape [B] or [B, 1]")
		else:
			raise ValueError("dt must have shape [B] or [B, 1]")
		return torch.nan_to_num(dt, nan=0.0, posinf=self.max_dt, neginf=0.0).clamp(
			min=0.0,
			max=self.max_dt,
		)

	def _sanitize_sequence_values(
		self,
		values: torch.Tensor,
		batch_size: int,
		seq_len: int,
		reference: torch.Tensor,
		name: str,
	) -> torch.Tensor:
		values = values.to(device=reference.device, dtype=reference.dtype)
		if values.dim() == 1:
			if values.shape[0] != seq_len:
				raise ValueError(f"{name} must have length T when one-dimensional")
			values = values.unsqueeze(0).expand(batch_size, seq_len)
		elif values.dim() == 2:
			if values.shape == (1, seq_len) and batch_size != 1:
				values = values.expand(batch_size, seq_len)
			if values.shape != (batch_size, seq_len):
				raise ValueError(f"{name} must have shape [B, T]")
		elif values.dim() == 3:
			if values.shape[-1] != 1:
				raise ValueError(f"{name} with rank 3 must have shape [B, T, 1]")
			values = values.squeeze(-1)
			if values.shape == (1, seq_len) and batch_size != 1:
				values = values.expand(batch_size, seq_len)
			if values.shape != (batch_size, seq_len):
				raise ValueError(f"{name} must have shape [B, T, 1]")
		else:
			raise ValueError(f"{name} must have shape [T], [B, T], or [B, T, 1]")
		return torch.nan_to_num(values, nan=0.0, posinf=self.max_dt, neginf=0.0)

	def _sequence_dt(
		self,
		x: torch.Tensor,
		times: Optional[torch.Tensor],
		dt: Optional[torch.Tensor],
	) -> torch.Tensor:
		batch_size, seq_len, _ = x.shape
		if dt is not None:
			dt_seq = self._sanitize_sequence_values(dt, batch_size, seq_len, x, "dt")
		elif times is not None:
			time_seq = self._sanitize_sequence_values(times, batch_size, seq_len, x, "times")
			dt_seq = torch.zeros_like(time_seq)
			if seq_len > 1:
				dt_seq[:, 1:] = time_seq[:, 1:] - time_seq[:, :-1]
		else:
			dt_seq = torch.ones(batch_size, seq_len, device=x.device, dtype=x.dtype)
			dt_seq[:, 0] = 0.0
		dt_seq = torch.nan_to_num(dt_seq, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return dt_seq.clamp(min=0.0, max=self.max_dt)

	def _sanitize_mask(self, mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
		mask = mask.to(device=reference.device, dtype=reference.dtype)
		mask = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
		return mask.clamp(min=0.0, max=1.0)

	def _sanitize_variable_age(
		self,
		age_since_observed: Optional[torch.Tensor],
		reference: torch.Tensor,
		name: str = "age_since_observed",
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError(f"{name} must be provided when use_variable_age=True")
		if age_since_observed.shape != reference.shape:
			raise ValueError(f"{name} must have shape {list(reference.shape)}")
		age = age_since_observed.to(device=reference.device, dtype=reference.dtype)
		age = torch.nan_to_num(age, nan=0.0, posinf=self.max_dt, neginf=0.0)
		return (age / self.dt_scale).clamp(min=0.0, max=self.max_dt)

	def _sanitize_physical_variable_age(
		self,
		age_since_observed: Optional[torch.Tensor],
		reference: torch.Tensor,
		name: str = "age_since_observed",
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if age_since_observed is None:
			raise ValueError(f"{name} must be provided when use_variable_age=True")
		if age_since_observed.shape != reference.shape:
			raise ValueError(f"{name} must have shape {list(reference.shape)}")
		age = age_since_observed.to(device=reference.device, dtype=reference.dtype)
		return torch.nan_to_num(age, nan=0.0, posinf=self.max_dt, neginf=0.0).clamp(
			min=0.0,
			max=self.max_dt,
		)

	def propagate(
		self,
		z_prev: Dict[str, torch.Tensor] | torch.Tensor,
		dt: torch.Tensor,
		control: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor]:
		if control is not None:
			raise ValueError("NoCTObserver does not support control inputs")
		batch_size = z_prev["mu"].shape[0] if isinstance(z_prev, dict) else z_prev.shape[0]
		return self._sanitize_state(z_prev, batch_size)

	def step(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt: torch.Tensor,
		z_prev: Dict[str, torch.Tensor] | torch.Tensor,
		control: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		if control is not None:
			raise ValueError("NoCTObserver does not support control inputs")
		if x.dim() != 2 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		batch_size = x.shape[0]
		state_pred = self._sanitize_state(z_prev, batch_size, x)
		mu_pred = state_pred["mu"]
		cov_pred = state_pred["cov"]
		logvar_pred = state_pred["logvar"]
		physical_dt = self._sanitize_step_physical_dt(dt, batch_size, mu_pred)
		internal_dt = self._sanitize_step_dt(dt, batch_size, mu_pred)
		x_safe = torch.nan_to_num(
			x.to(device=mu_pred.device, dtype=mu_pred.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		mask_safe = self._sanitize_mask(mask, mu_pred)
		physical_age = self._sanitize_physical_variable_age(age_since_observed, x_safe)
		internal_age = self._sanitize_variable_age(age_since_observed, x_safe)
		x_pred = torch.zeros_like(x_safe)
		innovation = x_safe * mask_safe
		obs_gain = mask_safe
		latent_gain = torch.zeros_like(mu_pred)
		state_post = state_pred
		age_output = physical_age if physical_age is not None else torch.zeros_like(x_safe)
		internal_age_output = internal_age if internal_age is not None else torch.zeros_like(x_safe)
		return {
			"state_pred": state_pred,
			"state_post": state_post,
			"mu_pred": mu_pred,
			"cov_pred": cov_pred,
			"logvar_pred": logvar_pred,
			"mu_post": mu_pred,
			"cov_post": cov_pred,
			"logvar_post": logvar_pred,
			"z_pred": mu_pred,
			"z_post": mu_pred,
			"x_pred": x_pred,
			"innovation": innovation,
			"obs_gain": obs_gain,
			"age_since_observed": age_output,
			"internal_age_since_observed": internal_age_output,
			"latent_gain": latent_gain,
			"gain": latent_gain,
			"dt": physical_dt,
			"internal_dt": internal_dt,
		}

	def forward_sequence(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: Optional[torch.Tensor] = None,
		dt: Optional[torch.Tensor] = None,
		z0: Optional[Dict[str, torch.Tensor] | torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		if x.dim() != 3 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, T, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		batch_size, seq_len, _ = x.shape
		dt_seq = self._sequence_dt(x=x, times=times, dt=dt)
		age_seq = None
		if self.use_variable_age:
			if age_since_observed is None:
				raise ValueError("age_since_observed must be provided when use_variable_age=True")
			if age_since_observed.shape != x.shape:
				raise ValueError("age_since_observed must have shape [B, T, input_dim]")
			age_seq = age_since_observed
		state = self.init_state(batch_size, device=x.device, dtype=x.dtype) if z0 is None else self._sanitize_state(z0, batch_size, x)
		stacks = {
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
		for index in range(seq_len):
			step_out = self.step(
				x=x[:, index],
				mask=mask[:, index],
				dt=dt_seq[:, index],
				z_prev=state,
				age_since_observed=age_seq[:, index] if age_seq is not None else None,
			)
			state = step_out["state_post"]
			stacks["z_pred_seq"].append(step_out["z_pred"])
			stacks["z_post_seq"].append(step_out["z_post"])
			stacks["mu_pred_seq"].append(step_out["mu_pred"])
			stacks["cov_pred_seq"].append(step_out["cov_pred"])
			stacks["logvar_pred_seq"].append(step_out["logvar_pred"])
			stacks["mu_post_seq"].append(step_out["mu_post"])
			stacks["cov_post_seq"].append(step_out["cov_post"])
			stacks["logvar_post_seq"].append(step_out["logvar_post"])
			stacks["x_pred_seq"].append(step_out["x_pred"])
			stacks["innovation_seq"].append(step_out["innovation"])
			stacks["obs_gain_seq"].append(step_out["obs_gain"])
			stacks["age_since_observed_seq"].append(step_out["age_since_observed"])
			stacks["gain_seq"].append(step_out["gain"])
			stacks["dt_seq"].append(step_out["dt"])
			stacks["internal_dt_seq"].append(step_out["internal_dt"])
			stacks["internal_age_since_observed_seq"].append(step_out["internal_age_since_observed"])
		output = {key: torch.stack(value, dim=1) for key, value in stacks.items()}
		output["final_state"] = state
		return output

	def forward(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		times: Optional[torch.Tensor] = None,
		dt: Optional[torch.Tensor] = None,
		z0: Optional[Dict[str, torch.Tensor] | torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor]]:
		return self.forward_sequence(
			x=x,
			mask=mask,
			times=times,
			dt=dt,
			z0=z0,
			age_since_observed=age_since_observed,
		)
