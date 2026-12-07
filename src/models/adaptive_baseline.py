from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class FreshnessAwareAdaptiveBaseline(nn.Module):
	"""Build a per-variable residual baseline from last-observation freshness."""

	def __init__(
		self,
		output_dim: int,
		latent_dim: int,
		memory_dim: int,
		hidden_dim: Optional[int] = None,
		variable_embedding_dim: Optional[int] = None,
		max_age: float = 1e4,
		gate_init_bias: float = 5.0,
		time_embedding_dim: int = 40,
	) -> None:
		super().__init__()
		if output_dim <= 0:
			raise ValueError("output_dim must be positive")
		if latent_dim <= 0:
			raise ValueError("latent_dim must be positive")
		if memory_dim <= 0:
			raise ValueError("memory_dim must be positive")
		if max_age <= 0:
			raise ValueError("max_age must be positive")
		if gate_init_bias < 0.0:
			raise ValueError("gate_init_bias must be non-negative")
		self.output_dim = int(output_dim)
		self.latent_dim = int(latent_dim)
		self.memory_dim = int(memory_dim)
		self.max_age = float(max_age)
		self.time_embedding_dim = int(time_embedding_dim)

		embedding_dim = variable_embedding_dim or min(16, max(4, output_dim))
		if embedding_dim <= 0:
			raise ValueError("variable_embedding_dim must be positive")
		self.variable_embedding = nn.Embedding(output_dim, embedding_dim)
		mlp_hidden_dim = hidden_dim or max(32, latent_dim, memory_dim, output_dim)
		candidate_in_dim = latent_dim + memory_dim + 1 + self.time_embedding_dim + embedding_dim
		gate_in_dim = candidate_in_dim + 2
		self.candidate_net = nn.Sequential(
			nn.Linear(candidate_in_dim, mlp_hidden_dim),
			nn.SiLU(),
			nn.Linear(mlp_hidden_dim, 1),
		)
		self.gate_net = nn.Sequential(
			nn.Linear(gate_in_dim, mlp_hidden_dim),
			nn.SiLU(),
			nn.Linear(mlp_hidden_dim, 1),
		)
		self._init_output_layers(gate_init_bias=gate_init_bias)

	def _init_output_layers(self, gate_init_bias: float) -> None:
		candidate_out = self.candidate_net[-1]
		gate_out = self.gate_net[-1]
		if isinstance(candidate_out, nn.Linear):
			nn.init.zeros_(candidate_out.weight)
			nn.init.zeros_(candidate_out.bias)
		if isinstance(gate_out, nn.Linear):
			nn.init.zeros_(gate_out.weight)
			nn.init.constant_(gate_out.bias, float(gate_init_bias))

	def _sanitize_inputs(
		self,
		last_value: torch.Tensor,
		has_last: torch.Tensor,
		age: torch.Tensor,
		mu_query: torch.Tensor,
		memory_context: torch.Tensor,
		horizon: torch.Tensor,
		query_time_embedding: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		if last_value.dim() != 3 or last_value.shape[-1] != self.output_dim:
			raise ValueError("last_value must have shape [B, Q, output_dim]")
		if has_last.shape != last_value.shape:
			raise ValueError("has_last must have the same shape as last_value")
		if age.shape != last_value.shape:
			raise ValueError("age must have the same shape as last_value")
		batch_size, query_len, _ = last_value.shape
		if mu_query.shape != (batch_size, query_len, self.latent_dim):
			raise ValueError("mu_query must have shape [B, Q, latent_dim]")
		if memory_context.shape != (batch_size, query_len, self.memory_dim):
			raise ValueError("memory_context must have shape [B, Q, memory_dim]")
		if horizon.shape != (batch_size, query_len, 1):
			raise ValueError("horizon must have shape [B, Q, 1]")
		if query_time_embedding.shape != (batch_size, query_len, self.time_embedding_dim):
			raise ValueError("query_time_embedding must have shape [B, Q, time_embedding_dim]")

		last_value = last_value.to(device=mu_query.device, dtype=mu_query.dtype)
		has_last = has_last.to(device=mu_query.device, dtype=mu_query.dtype)
		age = age.to(device=mu_query.device, dtype=mu_query.dtype)
		memory_context = memory_context.to(device=mu_query.device, dtype=mu_query.dtype)
		horizon = horizon.to(device=mu_query.device, dtype=mu_query.dtype)
		query_time_embedding = query_time_embedding.to(device=mu_query.device, dtype=mu_query.dtype)
		return (
			torch.nan_to_num(last_value, nan=0.0, posinf=0.0, neginf=0.0),
			torch.nan_to_num(has_last, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0),
			torch.nan_to_num(age, nan=0.0, posinf=self.max_age, neginf=0.0).clamp(0.0, self.max_age),
			torch.nan_to_num(mu_query, nan=0.0, posinf=0.0, neginf=0.0),
			torch.nan_to_num(memory_context, nan=0.0, posinf=0.0, neginf=0.0),
			torch.nan_to_num(horizon, nan=0.0, posinf=self.max_age, neginf=0.0).clamp(0.0, self.max_age),
			torch.nan_to_num(query_time_embedding, nan=0.0, posinf=0.0, neginf=0.0),
		)

	def forward(
		self,
		last_value: torch.Tensor,
		has_last: torch.Tensor,
		age: torch.Tensor,
		mu_query: torch.Tensor,
		memory_context: torch.Tensor,
		horizon: torch.Tensor,
		query_time_embedding: torch.Tensor,
	) -> dict[str, torch.Tensor]:
		"""Return adaptive baseline tensors with shape [B, Q, output_dim]."""

		last_value, has_last, age, mu_query, memory_context, horizon, query_time_embedding = self._sanitize_inputs(
			last_value=last_value,
			has_last=has_last,
			age=age,
			mu_query=mu_query,
			memory_context=memory_context,
			horizon=horizon,
			query_time_embedding=query_time_embedding,
		)
		batch_size, query_len, _ = last_value.shape
		variable_ids = torch.arange(self.output_dim, device=mu_query.device)
		variable_emb = self.variable_embedding(variable_ids).to(dtype=mu_query.dtype)
		variable_emb = variable_emb.view(1, 1, self.output_dim, -1).expand(batch_size, query_len, -1, -1)
		query_features = torch.cat(
			[
				mu_query,
				memory_context,
				torch.log1p(horizon),
				query_time_embedding,
			],
			dim=-1,
		)
		query_features = query_features.unsqueeze(2).expand(-1, -1, self.output_dim, -1)
		candidate_features = torch.cat([query_features, variable_emb], dim=-1)
		candidate_base = self.candidate_net(candidate_features).squeeze(-1)
		gate_features = torch.cat(
			[
				candidate_features,
				torch.log1p(age).unsqueeze(-1),
				has_last.unsqueeze(-1),
			],
			dim=-1,
		)
		gate = torch.sigmoid(self.gate_net(gate_features).squeeze(-1)) * has_last
		adaptive_base = gate * last_value + (1.0 - gate) * candidate_base
		return {
			"adaptive_base": adaptive_base,
			"candidate_base": candidate_base,
			"gate": gate,
		}


AgeAwareAdaptiveBaseline = FreshnessAwareAdaptiveBaseline
