from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class PredictionHead(nn.Module):
	"""Forecast from continuous latent state and event memory."""

	def __init__(
		self,
		latent_dim: int,
		memory_dim: int,
		output_dim: int,
		hidden_dim: Optional[int] = None,
		max_horizon: float = 1e4,
		zero_init_output: bool = True,
		output_init_scale: float = 0.0,
		use_variable_age: bool = False,
		time_embedding_dim: int = 40,
	) -> None:
		super().__init__()
		if latent_dim <= 0:
			raise ValueError("latent_dim must be positive")
		if memory_dim <= 0:
			raise ValueError("memory_dim must be positive")
		if output_dim <= 0:
			raise ValueError("output_dim must be positive")
		if max_horizon <= 0:
			raise ValueError("max_horizon must be positive")
		if output_init_scale < 0.0:
			raise ValueError("output_init_scale must be non-negative")

		self.latent_dim = latent_dim
		self.memory_dim = memory_dim
		self.output_dim = output_dim
		self.max_horizon = float(max_horizon)
		self.zero_init_output = bool(zero_init_output)
		self.output_init_scale = float(output_init_scale)
		self.use_variable_age = bool(use_variable_age)
		self.time_embedding_dim = int(time_embedding_dim)

		in_dim = 2 * latent_dim + memory_dim + 2 + self.time_embedding_dim
		if self.use_variable_age:
			in_dim += output_dim
		mlp_hidden_dim = hidden_dim or max(output_dim, in_dim)
		self.output_layer = nn.Linear(mlp_hidden_dim, output_dim)
		self.net = nn.Sequential(
			nn.Linear(in_dim, mlp_hidden_dim),
			nn.SiLU(),
			self.output_layer,
		)
		self._init_output_layer()

	def _init_output_layer(self) -> None:
		if not self.zero_init_output:
			return
		if self.output_init_scale == 0.0:
			nn.init.zeros_(self.output_layer.weight)
		else:
			nn.init.normal_(self.output_layer.weight, mean=0.0, std=self.output_init_scale)
		nn.init.zeros_(self.output_layer.bias)

	def _sanitize_horizon(
		self,
		horizon: Optional[torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if horizon is None:
			return torch.zeros(batch_size, 1, device=reference.device, dtype=reference.dtype)

		horizon = horizon.to(device=reference.device, dtype=reference.dtype)
		if horizon.dim() == 0:
			horizon = horizon.reshape(1, 1).expand(batch_size, 1)
		elif horizon.dim() == 1:
			if horizon.shape[0] == 1 and batch_size != 1:
				horizon = horizon.expand(batch_size)
			if horizon.shape[0] != batch_size:
				raise ValueError("horizon must have shape [B] or [B, 1]")
			horizon = horizon.unsqueeze(-1)
		elif horizon.dim() == 2:
			if horizon.shape == (1, 1) and batch_size != 1:
				horizon = horizon.expand(batch_size, 1)
			if horizon.shape != (batch_size, 1):
				raise ValueError("horizon must have shape [B] or [B, 1]")
		else:
			raise ValueError("horizon must have shape [B] or [B, 1]")

		horizon = torch.nan_to_num(
			horizon,
			nan=0.0,
			posinf=self.max_horizon,
			neginf=0.0,
		)
		return horizon.clamp(min=0.0, max=self.max_horizon)

	def _sanitize_cov_trace(
		self,
		cov_trace_query: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		cov_trace_query = cov_trace_query.to(device=reference.device, dtype=reference.dtype)
		if cov_trace_query.dim() == 0:
			cov_trace_query = cov_trace_query.reshape(1, 1).expand(batch_size, 1)
		elif cov_trace_query.dim() == 1:
			if cov_trace_query.shape[0] == 1 and batch_size != 1:
				cov_trace_query = cov_trace_query.expand(batch_size)
			if cov_trace_query.shape[0] != batch_size:
				raise ValueError("cov_trace_query must have shape [B] or [B, 1]")
			cov_trace_query = cov_trace_query.unsqueeze(-1)
		elif cov_trace_query.dim() == 2:
			if cov_trace_query.shape == (1, 1) and batch_size != 1:
				cov_trace_query = cov_trace_query.expand(batch_size, 1)
			if cov_trace_query.shape != (batch_size, 1):
				raise ValueError("cov_trace_query must have shape [B] or [B, 1]")
		else:
			raise ValueError("cov_trace_query must have shape [B] or [B, 1]")

		cov_trace_query = torch.nan_to_num(
			cov_trace_query,
			nan=0.0,
			posinf=1e6,
			neginf=0.0,
		)
		return cov_trace_query.clamp(min=0.0, max=1e6)

	def _sanitize_variable_age(
		self,
		query_age_since_observed: Optional[torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
	) -> Optional[torch.Tensor]:
		if not self.use_variable_age:
			return None
		if query_age_since_observed is None:
			raise ValueError("query_age_since_observed must be provided when use_variable_age=True")
		query_age_since_observed = query_age_since_observed.to(
			device=reference.device,
			dtype=reference.dtype,
		)
		if query_age_since_observed.shape != (batch_size, self.output_dim):
			raise ValueError("query_age_since_observed must have shape [B, output_dim]")
		query_age_since_observed = torch.nan_to_num(
			query_age_since_observed,
			nan=0.0,
			posinf=self.max_horizon,
			neginf=0.0,
		)
		return query_age_since_observed.clamp(min=0.0, max=self.max_horizon)

	def forward(
		self,
		mu_query: torch.Tensor,
		logvar_query: torch.Tensor,
		cov_trace_query: torch.Tensor,
		h: torch.Tensor,
		horizon: Optional[torch.Tensor] = None,
		query_age_since_observed: Optional[torch.Tensor] = None,
		query_time_embedding: Optional[torch.Tensor] = None,
	) -> torch.Tensor:
		"""Return prediction with shape [B, output_dim]."""

		if mu_query.dim() != 2 or mu_query.shape[-1] != self.latent_dim:
			raise ValueError("mu_query must have shape [B, latent_dim]")
		if logvar_query.shape != mu_query.shape:
			raise ValueError("logvar_query must have the same shape as mu_query")
		if h.dim() != 2 or h.shape[-1] != self.memory_dim:
			raise ValueError("h must have shape [B, memory_dim]")
		if mu_query.shape[0] != h.shape[0]:
			raise ValueError("mu_query and h must have the same batch size")
		if query_time_embedding is None:
			raise ValueError("query_time_embedding must be provided")
		if query_time_embedding.shape != (mu_query.shape[0], self.time_embedding_dim):
			raise ValueError("query_time_embedding must have shape [B, time_embedding_dim]")

		logvar_query = logvar_query.to(device=mu_query.device, dtype=mu_query.dtype)
		h = h.to(device=mu_query.device, dtype=mu_query.dtype)
		query_time_embedding = torch.nan_to_num(
			query_time_embedding.to(device=mu_query.device, dtype=mu_query.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		horizon_col = self._sanitize_horizon(horizon, mu_query.shape[0], mu_query)
		cov_trace_col = self._sanitize_cov_trace(
			cov_trace_query=cov_trace_query,
			batch_size=mu_query.shape[0],
			reference=mu_query,
		)
		age = self._sanitize_variable_age(
			query_age_since_observed=query_age_since_observed,
			batch_size=mu_query.shape[0],
			reference=mu_query,
		)
		feature_parts = [
			mu_query,
			logvar_query,
			torch.log1p(cov_trace_col),
			h,
			torch.log1p(horizon_col),
			query_time_embedding,
		]
		if age is not None:
			feature_parts.append(torch.log1p(age))
		features = torch.cat(feature_parts, dim=-1)
		return self.net(features)
