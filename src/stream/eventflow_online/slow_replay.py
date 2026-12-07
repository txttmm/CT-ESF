from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch import nn

from ..online_continual import OnlineContinualLearner, SlowCausalReplaySample


DEFAULT_SLOW_GATE_REG_WEIGHT = 1e-4


@dataclass(frozen=True)
class StudentSlowReplayOptions:
	gate_reg_weight: float = DEFAULT_SLOW_GATE_REG_WEIGHT
	grad_clip_norm: float = 1.0
	check_named_gradients: bool = False
	check_clipped_named_gradients: bool = False
	check_named_parameters_after_step: bool = False
	project_parameters: bool = True
	bad_update_prefix: str = "slow"


def masked_mse_per_sample(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
	if prediction.shape != target.shape or prediction.shape != mask.shape:
		raise ValueError("prediction, target, and mask must have the same shape")
	flat_error = (prediction - target).square().reshape(prediction.shape[0], -1)
	flat_mask = mask.reshape(mask.shape[0], -1)
	counts = flat_mask.sum(dim=1)
	losses = (flat_error * flat_mask).sum(dim=1) / counts.clamp_min(1.0)
	return losses, counts > 0.0


def parameter_anchor_loss(learner: OnlineContinualLearner) -> torch.Tensor:
	loss = torch.zeros((), device=learner.device)
	count = 0
	for name, parameter in learner.model.named_parameters():
		anchor = learner.anchor_parameters.get(name)
		if anchor is None:
			continue
		anchor = anchor.to(device=parameter.device, dtype=parameter.dtype)
		current_finite = torch.isfinite(parameter).all()
		anchor_finite = torch.isfinite(anchor).all()
		if not current_finite or not anchor_finite:
			current_bad_count = int((~torch.isfinite(parameter)).sum().item())
			anchor_bad_count = int((~torch.isfinite(anchor)).sum().item())
			raise RuntimeError(
				f"NaN/Inf in anchor parameter pair during anchor loss: {name}, "
				f"current_bad_count={current_bad_count}, "
				f"anchor_bad_count={anchor_bad_count}, "
				f"global_step={learner.global_step}, "
				f"model_version={learner.model_version}"
			)
		diff = parameter - anchor
		if not torch.isfinite(diff).all():
			bad_count = int((~torch.isfinite(diff)).sum().item())
			raise RuntimeError(
				f"NaN/Inf in anchor diff during anchor loss: {name}, "
				f"bad_count={bad_count}, global_step={learner.global_step}, "
				f"model_version={learner.model_version}"
			)
		term = torch.square(diff).mean()
		if not torch.isfinite(term):
			raise RuntimeError(
				f"NaN/Inf anchor loss term: {name}, "
				f"global_step={learner.global_step}, model_version={learner.model_version}"
			)
		loss = loss + term
		count += 1
	return loss / max(count, 1)


def project_model_parameters(model: nn.Module) -> None:
	for module in model.modules():
		project = getattr(module, "project_parameters_", None)
		if callable(project):
			project()


def finite_optimizer_gradients(
	model: nn.Module,
	optimizer: torch.optim.Optimizer,
) -> Tuple[bool, str, int]:
	name_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
	for group in optimizer.param_groups:
		for parameter in group["params"]:
			if parameter.grad is None:
				continue
			if not torch.isfinite(parameter.grad).all():
				bad_count = int((~torch.isfinite(parameter.grad)).sum().item())
				return False, name_by_id.get(id(parameter), "<unnamed>"), bad_count
	return True, "", 0


def assert_finite_named_parameters(model: nn.Module, context: str) -> None:
	for name, parameter in model.named_parameters():
		if not torch.isfinite(parameter).all():
			bad_count = int((~torch.isfinite(parameter)).sum().item())
			raise RuntimeError(
				f"NaN/Inf parameter detected {context}: {name}, bad_count={bad_count}"
			)


def _optimizer_parameters(optimizer: torch.optim.Optimizer) -> list[nn.Parameter]:
	return [
		parameter
		for group in optimizer.param_groups
		for parameter in group["params"]
	]


def _cat_time_padded_tensors(
	tensors: Sequence[torch.Tensor],
	*,
	pad_value: float,
) -> torch.Tensor:
	if not tensors:
		raise ValueError("tensors must not be empty")
	reference = tensors[0]
	if all(tensor.shape[1:] == reference.shape[1:] for tensor in tensors):
		return torch.cat(list(tensors), dim=0)
	if reference.dim() < 3:
		return torch.cat(list(tensors), dim=0)
	tail_shape = reference.shape[2:]
	if any(tensor.dim() != reference.dim() or tensor.shape[2:] != tail_shape for tensor in tensors):
		return torch.cat(list(tensors), dim=0)
	max_len = max(int(tensor.shape[1]) for tensor in tensors)
	padded: list[torch.Tensor] = []
	for tensor in tensors:
		pad_len = max_len - int(tensor.shape[1])
		if pad_len > 0:
			padding = tensor.new_full((tensor.shape[0], pad_len, *tensor.shape[2:]), pad_value)
			tensor = torch.cat([tensor, padding], dim=1)
		padded.append(tensor)
	return torch.cat(padded, dim=0)


def student_short_burnin_slow_update(
	learner: OnlineContinualLearner,
	samples: Sequence[SlowCausalReplaySample],
	*,
	options: StudentSlowReplayOptions,
) -> Optional[float]:
	if learner.slow_optimizer is None:
		return None
	learner.model.train()
	learner.slow_optimizer.zero_grad(set_to_none=True)
	supervised_total = torch.zeros((), device=learner.device)
	anchor_total = torch.zeros((), device=learner.device)
	gate_total = torch.zeros((), device=learner.device)
	with learner.timing.measure("profile_slow_student_replay_seconds"):
		student = learner.model.replay_short_burnin_batch_from_causal_snapshots(samples)
	learner.timing.increment(
		"profile_short_burnin_batch_fallback_count",
		float(student.get("_short_burnin_batch_fallback_count", 0)),
	)
	with learner.timing.measure("profile_slow_loss_seconds"):
		target_tensors = [
			sample.y_true.to(learner.device, dtype=torch.float32)
			for sample in samples
		]
		target = _cat_time_padded_tensors(target_tensors, pad_value=0.0)
		masks = [
			sample.target_mask.to(learner.device, dtype=torch.float32)
			if sample.target_mask is not None
			else torch.ones_like(sample.y_true, device=learner.device, dtype=torch.float32)
			for sample in samples
		]
		mask = _cat_time_padded_tensors(masks, pad_value=0.0)
		sample_losses, valid_samples = masked_mse_per_sample(
			student["prediction"],
			target,
			mask,
		)
		if not bool(valid_samples.any().item()):
			return None
		loss = sample_losses[valid_samples].mean()
		supervised_total = loss.detach()
	with learner.timing.measure("profile_slow_loss_seconds"):
		if learner.config.slow_tokenizer_lr > 0.0:
			gate_total = learner.model.time_encoder.gate_regularization()
			loss = loss + options.gate_reg_weight * gate_total
		if learner.config.lambda_anchor > 0.0:
			anchor_total = parameter_anchor_loss(learner)
			loss = loss + learner.config.lambda_anchor * anchor_total
		if not torch.isfinite(loss):
			learner.slow_optimizer.zero_grad(set_to_none=True)
			return learner._bad_update(f"non-finite {options.bad_update_prefix} loss")
	with learner.timing.measure("profile_slow_backward_seconds"):
		loss.backward()
	with learner.timing.measure("profile_slow_optimizer_seconds"):
		parameters = _optimizer_parameters(learner.slow_optimizer)
		if options.check_named_gradients:
			gradients_finite, bad_gradient_name, bad_gradient_count = finite_optimizer_gradients(
				learner.model,
				learner.slow_optimizer,
			)
			if not gradients_finite:
				learner.slow_optimizer.zero_grad(set_to_none=True)
				return learner._bad_update(
					f"non-finite {options.bad_update_prefix} gradient: "
					f"{bad_gradient_name} ({bad_gradient_count})"
				)
		elif not learner._gradients_finite(parameters):
			learner.slow_optimizer.zero_grad(set_to_none=True)
			return learner._bad_update(f"non-finite {options.bad_update_prefix} gradients")
		torch.nn.utils.clip_grad_norm_(parameters, max_norm=options.grad_clip_norm)
		if options.check_clipped_named_gradients:
			gradients_finite, bad_gradient_name, bad_gradient_count = finite_optimizer_gradients(
				learner.model,
				learner.slow_optimizer,
			)
			if not gradients_finite:
				learner.slow_optimizer.zero_grad(set_to_none=True)
				return learner._bad_update(
					f"non-finite {options.bad_update_prefix} clipped gradient: "
					f"{bad_gradient_name} ({bad_gradient_count})"
				)
		learner.slow_optimizer.step()
		if options.project_parameters:
			project_model_parameters(learner.model)
		if options.check_named_parameters_after_step:
			assert_finite_named_parameters(
				learner.model,
				context=f"after slow update global_step={learner.global_step}",
			)
	learner.last_slow_loss_terms = {
		"slow_supervised_loss": float(supervised_total.detach().cpu().item()),
		"slow_anchor_loss": float(anchor_total.detach().cpu().item()),
		"slow_gate_regularization": float(gate_total.detach().cpu().item()),
	}
	learner._consecutive_bad_updates = 0
	return float(loss.detach().cpu().item())
