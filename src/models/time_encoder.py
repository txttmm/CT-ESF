from __future__ import annotations

import math

import torch
from torch import nn


class LearnableTimeEncoder(nn.Module):
	"""Encode local and global scaled time with learnable gated periods."""

	def __init__(
		self,
		num_periods: int = 8,
		trend_dim: int = 8,
		trend_hidden_dim: int = 16,
		min_scaled_period: float = 1e-2,
		max_scaled_period: float = 1e3,
	) -> None:
		super().__init__()
		if num_periods <= 0:
			raise ValueError("num_periods must be positive")
		if trend_dim <= 0 or trend_hidden_dim <= 0:
			raise ValueError("trend dimensions must be positive")
		if min_scaled_period <= 0.0 or max_scaled_period <= min_scaled_period:
			raise ValueError("scaled period bounds must satisfy 0 < min < max")
		self.num_periods = int(num_periods)
		self.trend_dim = int(trend_dim)
		self.min_scaled_period = float(min_scaled_period)
		self.max_scaled_period = float(max_scaled_period)
		self.output_dim = self.trend_dim + 4 * self.num_periods

		self.trend_net = nn.Sequential(
			nn.Linear(2, trend_hidden_dim),
			nn.SiLU(),
			nn.Linear(trend_hidden_dim, trend_dim),
		)
		epsilon = 1e-4
		positions = torch.linspace(epsilon, 1.0 - epsilon, steps=num_periods)
		self.raw_scaled_periods = nn.Parameter(torch.logit(positions))
		self.raw_local_gates = nn.Parameter(torch.full((num_periods,), -1.0))
		self.raw_global_gates = nn.Parameter(torch.full((num_periods,), -1.0))

	@property
	def scaled_periods(self) -> torch.Tensor:
		log_min = math.log(self.min_scaled_period)
		log_max = math.log(self.max_scaled_period)
		log_periods = log_min + torch.sigmoid(self.raw_scaled_periods) * (log_max - log_min)
		return torch.exp(log_periods)

	@property
	def local_gates(self) -> torch.Tensor:
		return torch.sigmoid(self.raw_local_gates)

	@property
	def global_gates(self) -> torch.Tensor:
		return torch.sigmoid(self.raw_global_gates)

	def gate_regularization(self) -> torch.Tensor:
		return torch.cat([self.local_gates, self.global_gates]).abs().mean()

	@torch.no_grad()
	def project_parameters_(self) -> None:
		for parameter in (
			self.raw_scaled_periods,
			self.raw_local_gates,
			self.raw_global_gates,
		):
			parameter.nan_to_num_(nan=0.0, posinf=20.0, neginf=-20.0)
			parameter.clamp_(min=-20.0, max=20.0)

	def _sanitize_time(self, value: torch.Tensor, name: str) -> torch.Tensor:
		if not torch.is_tensor(value):
			raise ValueError(f"{name} must be a tensor")
		if value.dim() not in {2, 3} or value.shape[-1] != 1:
			raise ValueError(f"{name} must have shape [B, 1], [B, T, 1], or [B, Q, 1]")
		value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
		return value.clamp(min=-1e6, max=1e6)

	def forward(
		self,
		local_time: torch.Tensor,
		global_time: torch.Tensor,
	) -> torch.Tensor:
		if local_time.shape != global_time.shape:
			raise ValueError("local_time and global_time must have the same shape")
		local = self._sanitize_time(local_time, "local_time")
		global_ = self._sanitize_time(global_time, "global_time")
		global_ = global_.to(device=local.device, dtype=local.dtype)
		trend_input = torch.cat(
			[
				torch.sign(local) * torch.log1p(local.abs()),
				torch.sign(global_) * torch.log1p(global_.abs()),
			],
			dim=-1,
		)
		trend = self.trend_net(trend_input)
		periods = self.scaled_periods.to(device=local.device, dtype=local.dtype)
		angle_scale = (2.0 * math.pi / periods).view(*([1] * (local.dim() - 1)), -1)
		local_angle = local * angle_scale
		global_angle = global_ * angle_scale
		local_gate = self.local_gates.to(device=local.device, dtype=local.dtype)
		global_gate = self.global_gates.to(device=local.device, dtype=local.dtype)
		periodic = torch.cat(
			[
				torch.sin(local_angle) * local_gate,
				torch.cos(local_angle) * local_gate,
				torch.sin(global_angle) * global_gate,
				torch.cos(global_angle) * global_gate,
			],
			dim=-1,
		)
		return torch.cat([trend, periodic], dim=-1)
