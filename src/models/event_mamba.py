from __future__ import annotations

from typing import Dict, Optional, Tuple
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange

try:
	from mamba_ssm import Mamba2
except Exception as exc:  # pragma: no cover - exercised only without dependency.
	Mamba2 = None
	_MAMBA_IMPORT_ERROR = exc
else:
	_MAMBA_IMPORT_ERROR = None

try:
	from causal_conv1d import causal_conv1d_fn
	from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except Exception:  # pragma: no cover - exercised only without optional kernels.
	causal_conv1d_fn = None
	mamba_chunk_scan_combined = None


MEMORY_BACKENDS = ("mamba2", "gru", "token_only")


class EventMemory(nn.Module):
	"""Event-driven memory block with pluggable causal content backends.

	The training path consumes a full event-token sequence with shape
	``[B, T, token_dim]``. The online path consumes one event at a time using
	a backend-specific memory cache.
	"""

	def __init__(
		self,
		token_dim: int,
		memory_dim: int,
		backend: str = "mamba2",
		max_dt: float = 1e4,
		mamba_d_state: int = 64,
		mamba_d_conv: int = 4,
		mamba_expand: int = 2,
		mamba_headdim: Optional[int] = None,
		mamba_chunk_size: int = 256,
		mamba_use_mem_eff_path: bool = True,
	) -> None:
		super().__init__()
		if token_dim <= 0:
			raise ValueError("token_dim must be positive")
		if memory_dim <= 0:
			raise ValueError("memory_dim must be positive")
		if backend not in MEMORY_BACKENDS:
			raise ValueError(f"backend must be one of: {', '.join(MEMORY_BACKENDS)}")
		if max_dt <= 0:
			raise ValueError("max_dt must be positive")
		self.token_dim = token_dim
		self.memory_dim = memory_dim
		self.backend = backend
		self.max_dt = float(max_dt)
		if backend == "gru":
			self.gru = nn.GRU(
				input_size=token_dim,
				hidden_size=memory_dim,
				batch_first=True,
			)
			return
		if backend == "token_only":
			self.token_proj = nn.Linear(token_dim, memory_dim)
			return

		if Mamba2 is None:
			raise ImportError(
				"EventMemory backend='mamba2' requires the external mamba_ssm "
				"package to be installed."
			) from _MAMBA_IMPORT_ERROR
		if mamba_d_state <= 0:
			raise ValueError("mamba_d_state must be positive")
		if mamba_d_conv <= 0:
			raise ValueError("mamba_d_conv must be positive")
		if mamba_expand <= 0:
			raise ValueError("mamba_expand must be positive")
		if mamba_chunk_size <= 0:
			raise ValueError("mamba_chunk_size must be positive")

		self.mamba_expand = int(mamba_expand)
		self.mamba_dim, self.mamba_headdim = self._choose_mamba_shape(
			memory_dim=memory_dim,
			expand=mamba_expand,
			d_state=mamba_d_state,
			requested=mamba_headdim,
		)

		self.token_proj = nn.Linear(token_dim, self.mamba_dim)
		self.mamba = Mamba2(
			d_model=self.mamba_dim,
			d_state=mamba_d_state,
			d_conv=mamba_d_conv,
			expand=mamba_expand,
			headdim=self.mamba_headdim,
			chunk_size=mamba_chunk_size,
			use_mem_eff_path=mamba_use_mem_eff_path,
		)
		if self.mamba_dim == memory_dim:
			self.output_proj = nn.Identity()
		else:
			self.output_proj = nn.Linear(self.mamba_dim, memory_dim)
		self._chunk_fallback_warned = False

	@staticmethod
	def _mamba_stride_aligned(
		mamba_dim: int,
		expand: int,
		d_state: int,
		headdim: int,
	) -> bool:
		d_inner = mamba_dim * expand
		if d_inner % headdim != 0:
			return False
		nheads = d_inner // headdim
		d_in_proj = 2 * d_inner + 2 * d_state + nheads
		return d_in_proj % 8 == 0

	@classmethod
	def _choose_mamba_shape(
		cls,
		memory_dim: int,
		expand: int,
		d_state: int,
		requested: Optional[int],
	) -> Tuple[int, int]:
		min_mamba_dim = max(memory_dim, 32)
		if requested is not None:
			if requested <= 0:
				raise ValueError("mamba_headdim must be positive")
			for mamba_dim in range(min_mamba_dim, min_mamba_dim + 1025):
				if cls._mamba_stride_aligned(mamba_dim, expand, d_state, requested):
					return mamba_dim, int(requested)
			raise ValueError("could not find a stride-aligned Mamba2 shape for mamba_headdim")

		for mamba_dim in range(min_mamba_dim, min_mamba_dim + 1025):
			d_inner = mamba_dim * expand
			for headdim in (64, 48, 32, 24, 16, 8, 4, 2, 1):
				if headdim <= d_inner and cls._mamba_stride_aligned(
					mamba_dim,
					expand,
					d_state,
					headdim,
				):
					return mamba_dim, headdim
		raise ValueError("could not find a stride-aligned Mamba2 shape")

	def _require_cuda(self, reference: torch.Tensor) -> None:
		if not reference.is_cuda:
			raise RuntimeError(
				"EventMemory backend='mamba2' requires CUDA tensors. Move the "
				"model and inputs to CUDA, for example with --device cuda."
			)

	def init_state(
		self,
		batch_size: int,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = None,
	) -> torch.Tensor:
		"""Return a zero memory summary with shape ``[B, memory_dim]``."""

		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		param = next(self.parameters())
		state_device = device if device is not None else param.device
		state_dtype = dtype if dtype is not None else param.dtype
		return torch.zeros(
			batch_size,
			self.memory_dim,
			device=state_device,
			dtype=state_dtype,
		)

	def init_cache(
		self,
		batch_size: int,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = None,
	) -> Dict[str, torch.Tensor]:
		"""Allocate backend-specific online inference cache tensors."""

		if batch_size <= 0:
			raise ValueError("batch_size must be positive")
		param = next(self.parameters())
		cache_device = device if device is not None else param.device
		cache_dtype = dtype if dtype is not None else param.dtype
		if self.backend == "gru":
			return {
				"hidden": torch.zeros(
					1,
					batch_size,
					self.memory_dim,
					device=cache_device,
					dtype=cache_dtype,
				)
			}
		if self.backend == "token_only":
			return {}
		conv_state, ssm_state = self.mamba.allocate_inference_cache(
			batch_size=batch_size,
			max_seqlen=1,
			dtype=cache_dtype,
		)
		return {
			"conv_state": conv_state.to(device=cache_device, dtype=cache_dtype),
			"ssm_state": ssm_state.to(device=cache_device, dtype=cache_dtype),
		}

	def _check_cache(
		self,
		memory_cache: Dict[str, torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
	) -> Tuple[torch.Tensor, torch.Tensor]:
		if "conv_state" not in memory_cache or "ssm_state" not in memory_cache:
			raise ValueError("memory_cache must contain 'conv_state' and 'ssm_state'")
		conv_state = memory_cache["conv_state"]
		ssm_state = memory_cache["ssm_state"]
		expected_conv_shape = (
			batch_size,
			self.mamba.conv1d.weight.shape[0],
			self.mamba.d_conv,
		)
		expected_ssm_shape = (
			batch_size,
			self.mamba.nheads,
			self.mamba.headdim,
			self.mamba.d_state,
		)
		if tuple(conv_state.shape) != expected_conv_shape:
			raise ValueError("memory_cache['conv_state'] has an unexpected shape")
		if tuple(ssm_state.shape) != expected_ssm_shape:
			raise ValueError("memory_cache['ssm_state'] has an unexpected shape")
		return (
			conv_state.to(device=reference.device, dtype=reference.dtype).clone(),
			ssm_state.to(device=reference.device, dtype=reference.dtype).clone(),
		)

	def _check_gru_cache(
		self,
		memory_cache: Dict[str, torch.Tensor],
		batch_size: int,
		reference: torch.Tensor,
	) -> torch.Tensor:
		if not isinstance(memory_cache, dict) or "hidden" not in memory_cache:
			raise ValueError("memory_cache must contain 'hidden'")
		hidden = memory_cache["hidden"]
		if tuple(hidden.shape) != (1, batch_size, self.memory_dim):
			raise ValueError("memory_cache['hidden'] has an unexpected shape")
		return hidden.to(device=reference.device, dtype=reference.dtype).contiguous()

	def forward_sequence(self, token_seq: torch.Tensor) -> torch.Tensor:
		"""Run the memory backend over an event-token sequence.

		Args:
			token_seq: Tensor with shape ``[B, T, token_dim]``.

		Returns:
			Memory states with shape ``[B, T, memory_dim]``.
		"""

		if token_seq.dim() != 3 or token_seq.shape[-1] != self.token_dim:
			raise ValueError("token_seq must have shape [B, T, token_dim]")
		if self.backend == "gru":
			output, _ = self.gru(token_seq)
			return output
		if self.backend == "token_only":
			return self.token_proj(token_seq)
		self._require_cuda(token_seq)
		projected = self.token_proj(token_seq)
		memory = self.mamba(projected)
		return self.output_proj(memory)

	def _stateful_chunk_unavailable_reason(self, token_seq: torch.Tensor) -> Optional[str]:
		if not token_seq.is_cuda:
			return "token_seq is not on CUDA"
		if causal_conv1d_fn is None:
			return "causal_conv1d_fn is unavailable"
		if mamba_chunk_scan_combined is None:
			return "mamba_chunk_scan_combined is unavailable"
		if getattr(self.mamba, "process_group", None) is not None:
			return "distributed process_group is unsupported"
		if int(getattr(self.mamba, "ngroups", 1)) != 1:
			return "ngroups other than 1 are unsupported"
		if bool(getattr(self.mamba, "D_has_hdim", False)):
			return "D_has_hdim=True is unsupported"
		if not bool(getattr(self.mamba, "rmsnorm", False)):
			return "rmsnorm=False is unsupported"
		if bool(getattr(self.mamba, "norm_before_gate", False)):
			return "norm_before_gate=True is unsupported"
		if int(getattr(self.mamba, "d_conv", 0)) < 2:
			return "d_conv must be at least 2"
		if getattr(self.mamba, "activation", None) not in {"silu", "swish"}:
			return "activation must be silu or swish"
		return None

	def _warn_chunk_fallback_once(self, reason: str) -> None:
		if self._chunk_fallback_warned:
			return
		warnings.warn(
			"回退回逐 token memory.step() 循环：stateful Mamba chunk scan "
			f"不可用（原因：{reason}）",
			RuntimeWarning,
			stacklevel=2,
		)
		self._chunk_fallback_warned = True

	def _forward_chunk_step_loop(
		self,
		token_seq: torch.Tensor,
		memory_cache: Dict[str, torch.Tensor],
	) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		memory_states = []
		current_cache = memory_cache
		for index in range(token_seq.shape[1]):
			h_new, current_cache = self.step(
				token=token_seq[:, index],
				memory_cache=current_cache,
			)
			memory_states.append(h_new)
		return torch.stack(memory_states, dim=1), current_cache

	def _forward_chunk_fast(
		self,
		token_seq: torch.Tensor,
		conv_state: torch.Tensor,
		ssm_state: torch.Tensor,
	) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		projected = self.token_proj(token_seq)
		zxbcdt = self.mamba.in_proj(projected)
		d_mlp = (
			zxbcdt.shape[-1]
			- 2 * self.mamba.d_ssm
			- 2 * self.mamba.ngroups * self.mamba.d_state
			- self.mamba.nheads
		) // 2
		z0, x0, z, raw_xbc, dt = torch.split(
			zxbcdt,
			[
				d_mlp,
				d_mlp,
				self.mamba.d_ssm,
				self.mamba.d_ssm + 2 * self.mamba.ngroups * self.mamba.d_state,
				self.mamba.nheads,
			],
			dim=-1,
		)
		conv_weight = rearrange(self.mamba.conv1d.weight, "d 1 w -> d w")
		conv_initial = (
			conv_state[:, :, 1:]
			.transpose(1, 2)
			.contiguous()
			.transpose(1, 2)
		)
		xbc_conv, _ = causal_conv1d_fn(
			raw_xbc.transpose(1, 2),
			conv_weight,
			self.mamba.conv1d.bias,
			initial_states=conv_initial,
			return_final_states=True,
			activation=self.mamba.activation,
		)
		xbc_conv = xbc_conv.transpose(1, 2)
		x, b, c = torch.split(
			xbc_conv,
			[
				self.mamba.d_ssm,
				self.mamba.ngroups * self.mamba.d_state,
				self.mamba.ngroups * self.mamba.d_state,
			],
			dim=-1,
		)
		a_matrix = -torch.exp(self.mamba.A_log.float())
		dt_limit_kwargs = (
			{}
			if self.mamba.dt_limit == (0.0, float("inf"))
			else {"dt_limit": self.mamba.dt_limit}
		)
		scan_output = mamba_chunk_scan_combined(
			rearrange(x, "batch length (heads dim) -> batch length heads dim", dim=self.mamba.headdim),
			dt,
			a_matrix,
			rearrange(b, "batch length (groups state) -> batch length groups state", groups=self.mamba.ngroups),
			rearrange(c, "batch length (groups state) -> batch length groups state", groups=self.mamba.ngroups),
			chunk_size=self.mamba.chunk_size,
			D=self.mamba.D,
			z=None,
			dt_bias=self.mamba.dt_bias,
			initial_states=ssm_state,
			dt_softplus=True,
			return_final_states=True,
			**dt_limit_kwargs,
		)
		y, final_ssm_state = scan_output
		y = rearrange(y, "batch length heads dim -> batch length (heads dim)")
		y = self.mamba.norm(y, z)
		if d_mlp > 0:
			y = torch.cat([F.silu(z0) * x0, y], dim=-1)
		output = self.mamba.out_proj(y)
		raw_xbc_t = raw_xbc.transpose(1, 2)
		final_conv_state = torch.cat([conv_state, raw_xbc_t], dim=-1)[
			:, :, -self.mamba.d_conv :
		].contiguous()
		return self.output_proj(output), {
			"conv_state": final_conv_state,
			"ssm_state": final_ssm_state,
		}

	def forward_chunk(
		self,
		token_seq: torch.Tensor,
		memory_cache: Dict[str, torch.Tensor],
	) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		"""Run the memory backend over a token chunk starting from an online cache."""

		if token_seq.dim() != 3 or token_seq.shape[-1] != self.token_dim:
			raise ValueError("token_seq must have shape [B, T, token_dim]")
		if self.backend == "gru":
			hidden = self._check_gru_cache(
				memory_cache=memory_cache,
				batch_size=token_seq.shape[0],
				reference=token_seq,
			)
			output, hidden = self.gru(token_seq, hidden)
			return output, {"hidden": hidden}
		if self.backend == "token_only":
			if not isinstance(memory_cache, dict):
				raise ValueError("memory_cache must be a dict")
			return self.token_proj(token_seq), memory_cache
		conv_state, ssm_state = self._check_cache(
			memory_cache=memory_cache,
			batch_size=token_seq.shape[0],
			reference=token_seq,
		)
		normalized_cache = {
			"conv_state": conv_state,
			"ssm_state": ssm_state,
		}
		reason = self._stateful_chunk_unavailable_reason(token_seq)
		if reason is not None:
			self._warn_chunk_fallback_once(reason)
			return self._forward_chunk_step_loop(token_seq, normalized_cache)
		return self._forward_chunk_fast(token_seq, conv_state, ssm_state)

	def step(
		self,
		token: torch.Tensor,
		memory_cache: Dict[str, torch.Tensor],
	) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		"""Update backend-specific online cache from one event token."""

		if token.dim() != 2 or token.shape[-1] != self.token_dim:
			raise ValueError("token must have shape [B, token_dim]")
		if self.backend == "gru":
			hidden = self._check_gru_cache(
				memory_cache=memory_cache,
				batch_size=token.shape[0],
				reference=token,
			)
			output, hidden = self.gru(token.unsqueeze(1), hidden)
			return output[:, 0], {"hidden": hidden}
		if self.backend == "token_only":
			if not isinstance(memory_cache, dict):
				raise ValueError("memory_cache must be a dict")
			return self.token_proj(token), memory_cache
		self._require_cuda(token)
		conv_state, ssm_state = self._check_cache(
			memory_cache=memory_cache,
			batch_size=token.shape[0],
			reference=token,
		)
		projected = self.token_proj(token).unsqueeze(1)
		output, conv_state, ssm_state = self.mamba.step(
			projected,
			conv_state,
			ssm_state,
		)
		return self.output_proj(output.squeeze(1)), {
			"conv_state": conv_state,
			"ssm_state": ssm_state,
		}

	def cache_from_sequence(
		self,
		token_seq: torch.Tensor,
	) -> Dict[str, torch.Tensor]:
		"""Build an online cache equivalent to replaying ``token_seq`` left-to-right."""

		if token_seq.dim() != 3 or token_seq.shape[-1] != self.token_dim:
			raise ValueError("token_seq must have shape [B, T, token_dim]")
		if self.backend == "gru":
			cache = self.init_cache(
				batch_size=token_seq.shape[0],
				device=token_seq.device,
				dtype=token_seq.dtype,
			)
			with torch.no_grad():
				_, cache = self.forward_chunk(token_seq.detach(), cache)
			return {key: value.detach() for key, value in cache.items()}
		if self.backend == "token_only":
			return {}
		self._require_cuda(token_seq)
		cache = self.init_cache(
			batch_size=token_seq.shape[0],
			device=token_seq.device,
			dtype=token_seq.dtype,
		)
		with torch.no_grad():
			_, cache = self.forward_chunk(token_seq.detach(), cache)
		return cache
