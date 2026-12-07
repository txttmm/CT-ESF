from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class EventTokenizer(nn.Module):
	"""Convert one causal filtering event into a token for event memory."""

	def __init__(
		self,
		input_dim: int,
		latent_dim: int,
		token_dim: int,
		hidden_dim: Optional[int] = None,
		max_dt: float = 1e4,
		time_embedding_dim: int = 40,
		use_variable_age: bool = False,
		tokenizer_branch_mode: str = "obs_state_time",
	) -> None:
		super().__init__()
		if input_dim <= 0:
			raise ValueError("input_dim must be positive")
		if latent_dim <= 0:
			raise ValueError("latent_dim must be positive")
		if token_dim <= 0:
			raise ValueError("token_dim must be positive")
		if max_dt <= 0:
			raise ValueError("max_dt must be positive")
		if time_embedding_dim <= 0:
			raise ValueError("time_embedding_dim must be positive")
		if tokenizer_branch_mode not in {"obs", "obs_time", "obs_state", "obs_state_time"}:
			raise ValueError(
				"tokenizer_branch_mode must be one of "
				"'obs', 'obs_time', 'obs_state', or 'obs_state_time'"
			)

		self.input_dim = input_dim
		self.latent_dim = latent_dim
		self.token_dim = token_dim
		self.max_dt = float(max_dt)
		self.time_embedding_dim = int(time_embedding_dim)
		self.use_variable_age = bool(use_variable_age)
		self.tokenizer_branch_mode = tokenizer_branch_mode
		self.use_state_branch = tokenizer_branch_mode in {"obs_state", "obs_state_time"}
		self.use_time_branch = tokenizer_branch_mode in {"obs_time", "obs_state_time"}

		branch_hidden_dim = hidden_dim or max(token_dim, input_dim, latent_dim, 8)
		self.branch_hidden_dim = int(branch_hidden_dim)
		obs_dim = (6 if self.use_variable_age else 5) * input_dim
		state_dim = 7 * latent_dim
		time_dim = 1 + self.time_embedding_dim
		self.obs_branch = nn.Sequential(
			nn.Linear(obs_dim, branch_hidden_dim),
			nn.SiLU(),
			nn.Linear(branch_hidden_dim, branch_hidden_dim),
			nn.SiLU(),
		)
		if self.use_state_branch:
			self.state_branch = nn.Sequential(
				nn.Linear(state_dim, branch_hidden_dim),
				nn.SiLU(),
				nn.Linear(branch_hidden_dim, branch_hidden_dim),
				nn.SiLU(),
			)
		if self.use_time_branch:
			self.time_branch = nn.Sequential(
				nn.Linear(time_dim, branch_hidden_dim),
				nn.SiLU(),
				nn.Linear(branch_hidden_dim, branch_hidden_dim),
				nn.SiLU(),
			)
		enabled_branch_count = 1 + int(self.use_state_branch) + int(self.use_time_branch)
		self.fuse_net = nn.Sequential(
			nn.Linear(enabled_branch_count * branch_hidden_dim, branch_hidden_dim),
			nn.SiLU(),
			nn.Linear(branch_hidden_dim, token_dim),
		)

	def _sanitize_dt(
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
		return dt.clamp(min=0.0, max=self.max_dt)

	def _sanitize_time_embedding(
		self,
		event_time_embedding: torch.Tensor,
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if event_time_embedding.shape != (batch_size, self.time_embedding_dim):
			raise ValueError("event_time_embedding must have shape [B, time_embedding_dim]")
		embedding = event_time_embedding.to(device=reference.device, dtype=reference.dtype)
		return torch.nan_to_num(embedding, nan=0.0, posinf=0.0, neginf=0.0)

	def _sanitize_like(
		self,
		value: Optional[torch.Tensor],
		reference: torch.Tensor,
		name: str,
		min_value: Optional[float] = None,
		max_value: Optional[float] = None,
	) -> torch.Tensor:
		if value is None:
			return torch.zeros_like(reference)
		if value.shape != reference.shape:
			raise ValueError(f"{name} must have shape {list(reference.shape)}")
		value = value.to(device=reference.device, dtype=reference.dtype)
		value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
		if min_value is not None or max_value is not None:
			value = value.clamp(min=min_value, max=max_value)
		return value

	def _time_features(self, dt_col: torch.Tensor, event_time_embedding: torch.Tensor) -> torch.Tensor:
		return torch.cat([torch.log1p(dt_col), event_time_embedding], dim=-1)

	def forward(
		self,
		x: torch.Tensor,
		mask: torch.Tensor,
		dt: torch.Tensor,
		z_pred: torch.Tensor,
		z_post: torch.Tensor,
		innovation: torch.Tensor,
		gain: torch.Tensor,
		event_time_embedding: torch.Tensor,
		logvar_pred: Optional[torch.Tensor] = None,
		logvar_post: Optional[torch.Tensor] = None,
		x_pred: Optional[torch.Tensor] = None,
		obs_gain: Optional[torch.Tensor] = None,
		age_since_observed: Optional[torch.Tensor] = None,
	) -> torch.Tensor:
		"""Return an event token with shape [B, token_dim]."""

		if x.dim() != 2 or x.shape[-1] != self.input_dim:
			raise ValueError("x must have shape [B, input_dim]")
		if mask.shape != x.shape:
			raise ValueError("mask must have the same shape as x")
		if innovation.shape != x.shape:
			raise ValueError("innovation must have shape [B, input_dim]")
		if z_pred.dim() != 2 or z_pred.shape[-1] != self.latent_dim:
			raise ValueError("z_pred must have shape [B, latent_dim]")
		if z_post.shape != z_pred.shape:
			raise ValueError("z_post must have shape [B, latent_dim]")
		if gain.shape != z_pred.shape:
			raise ValueError("gain must have shape [B, latent_dim]")
		if z_pred.shape[0] != x.shape[0]:
			raise ValueError("all inputs must have the same batch size")

		batch_size = x.shape[0]
		x_safe = torch.nan_to_num(
			x.to(device=z_pred.device, dtype=z_pred.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		mask_safe = mask.to(device=z_pred.device, dtype=z_pred.dtype)
		mask_safe = torch.nan_to_num(mask_safe, nan=0.0, posinf=1.0, neginf=0.0)
		mask_safe = mask_safe.clamp(min=0.0, max=1.0)
		x_pred_safe = self._sanitize_like(x_pred, x_safe, "x_pred")
		innovation_safe = torch.nan_to_num(
			innovation.to(device=z_pred.device, dtype=z_pred.dtype),
			nan=0.0,
			posinf=0.0,
			neginf=0.0,
		)
		obs_gain_safe = self._sanitize_like(
			obs_gain,
			x_safe,
			"obs_gain",
			min_value=0.0,
			max_value=1.0,
		)
		age_safe = None
		if self.use_variable_age:
			age_safe = self._sanitize_like(
				age_since_observed,
				x_safe,
				"age_since_observed",
				min_value=0.0,
				max_value=self.max_dt,
			)

		obs_parts = [
			x_safe,
			mask_safe,
			x_pred_safe,
			innovation_safe,
			obs_gain_safe,
		]
		if age_safe is not None:
			obs_parts.append(torch.log1p(age_safe))
		obs_features = torch.cat(obs_parts, dim=-1)

		embeddings = [self.obs_branch(obs_features)]
		if self.use_state_branch:
			z_pred_safe = torch.nan_to_num(z_pred, nan=0.0, posinf=0.0, neginf=0.0)
			z_post_safe = torch.nan_to_num(z_post, nan=0.0, posinf=0.0, neginf=0.0)
			delta_z = z_post_safe - z_pred_safe
			gain_safe = torch.nan_to_num(
				gain.to(device=z_pred.device, dtype=z_pred.dtype),
				nan=0.0,
				posinf=1.0,
				neginf=0.0,
			).clamp(min=0.0, max=1.0)
			logvar_pred_safe = self._sanitize_like(logvar_pred, z_pred_safe, "logvar_pred")
			logvar_post_safe = self._sanitize_like(logvar_post, z_pred_safe, "logvar_post")
			var_pred = torch.exp(logvar_pred_safe.clamp(min=-20.0, max=20.0))
			var_post = torch.exp(logvar_post_safe.clamp(min=-20.0, max=20.0))
			var_reduction = torch.nan_to_num(
				var_pred - var_post,
				nan=0.0,
				posinf=1e6,
				neginf=-1e6,
			).clamp(min=-1e6, max=1e6)
			state_features = torch.cat(
				[
					z_pred_safe,
					z_post_safe,
					delta_z,
					logvar_pred_safe,
					logvar_post_safe,
					var_reduction,
					gain_safe,
				],
				dim=-1,
			)
			embeddings.append(self.state_branch(state_features))
		if self.use_time_branch:
			dt_col = self._sanitize_dt(dt, batch_size, z_pred)
			time_embedding = self._sanitize_time_embedding(event_time_embedding, batch_size, z_pred)
			time_features = self._time_features(dt_col=dt_col, event_time_embedding=time_embedding)
			embeddings.append(self.time_branch(time_features))
		return self.fuse_net(torch.cat(embeddings, dim=-1))
