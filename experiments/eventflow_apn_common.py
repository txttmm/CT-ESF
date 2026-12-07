from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.models import EventFlowModel
from src.models.event_mamba import MEMORY_BACKENDS

ResultRow = Dict[str, Union[float, int, str]]
ValidationMetricFn = Callable[[EventFlowModel], Dict[str, Union[float, int]]]
OBSERVER_MODES = ("ct", "no_ct")
DEFAULT_GATE_REG_WEIGHT = 1e-4
PREDICTION_DIAGNOSTIC_FIELDS = (
	"baseline_gate_mean",
	"prediction_delta_abs_mean",
	"candidate_base_abs_mean",
)
GRAD_DIAGNOSTIC_MODULES = (
	("observer", "observer"),
	("tokenizer", "tokenizer"),
	("memory", "memory"),
	("time_encoder", "time_encoder"),
	("adaptive_baseline", "adaptive_baseline"),
	("prediction_head", "prediction_head"),
)
DIAGNOSTICS_FIELDNAMES = [
	"seed",
	"epoch",
	"updates",
	"gate_init_bias",
	"output_init_scale",
	"train_loss",
	"val_mse",
	"val_mae",
	"train_baseline_gate_mean",
	"train_prediction_delta_abs_mean",
	"train_candidate_base_abs_mean",
	"val_baseline_gate_mean",
	"val_prediction_delta_abs_mean",
	"val_candidate_base_abs_mean",
	"train_observer_grad_norm",
	"train_tokenizer_grad_norm",
	"train_memory_grad_norm",
	"train_time_encoder_grad_norm",
	"train_adaptive_baseline_grad_norm",
	"train_prediction_head_grad_norm",
]


def _resolve_device(device: str) -> torch.device:
	if device == "auto":
		return torch.device("cuda" if torch.cuda.is_available() else "cpu")
	resolved = torch.device(device)
	if resolved.type == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
	return resolved


def _set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
	return {
		key: value.to(device=device) if torch.is_tensor(value) else value
		for key, value in batch.items()
	}


def _gather_time_indexed(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
	if sequence.dim() < 2:
		raise ValueError("sequence must have at least [B, T] dimensions")
	if sequence.shape[0] != indices.shape[0]:
		raise ValueError("indices batch size must match sequence")
	gather_shape = [indices.shape[0], 1] + [1] * (sequence.dim() - 2)
	expanded = indices.view(*gather_shape).expand(-1, 1, *sequence.shape[2:])
	return sequence.gather(dim=1, index=expanded).squeeze(1)


def masked_mse_loss(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: torch.Tensor,
) -> torch.Tensor:
	if prediction.shape != target.shape or mask.shape != target.shape:
		raise ValueError("prediction, target, and mask must have the same shape")
	mask = torch.nan_to_num(mask.to(device=target.device, dtype=target.dtype), nan=0.0).clamp(0.0, 1.0)
	residual = (prediction - target) * mask
	denominator = mask.sum().clamp_min(1.0)
	return torch.square(residual).sum() / denominator


def masked_metric_sums(
	prediction: torch.Tensor,
	target: torch.Tensor,
	mask: torch.Tensor,
) -> tuple[float, float, int]:
	if prediction.shape != target.shape or mask.shape != target.shape:
		raise ValueError("prediction, target, and mask must have the same shape")
	mask = torch.nan_to_num(mask.to(device=target.device, dtype=target.dtype), nan=0.0).clamp(0.0, 1.0)
	residual = (prediction - target) * mask
	return (
		float(torch.square(residual).sum().item()),
		float(torch.abs(residual).sum().item()),
		int(mask.sum().item()),
	)


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor) -> float:
	if tensor.shape != mask.shape:
		raise ValueError("tensor and mask must have the same shape")
	mask = torch.nan_to_num(mask.to(device=tensor.device, dtype=tensor.dtype), nan=0.0).clamp(0.0, 1.0)
	denominator = mask.sum().clamp_min(1.0)
	values = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
	return float((values * mask).sum().detach().cpu().item() / denominator.detach().cpu().item())


def masked_abs_mean(tensor: torch.Tensor, mask: torch.Tensor) -> float:
	if tensor.shape != mask.shape:
		raise ValueError("tensor and mask must have the same shape")
	return masked_mean(torch.abs(tensor), mask)


def module_grad_norm(module: Optional[torch.nn.Module]) -> float:
	if module is None:
		return 0.0
	total = 0.0
	for parameter in module.parameters():
		if parameter.grad is None:
			continue
		grad = torch.nan_to_num(parameter.grad.detach(), nan=0.0, posinf=0.0, neginf=0.0)
		total += float(torch.square(grad).sum().detach().cpu().item())
	return float(total ** 0.5)


def _empty_prediction_diagnostic_totals() -> Dict[str, float]:
	totals: Dict[str, float] = {}
	for field in PREDICTION_DIAGNOSTIC_FIELDS:
		totals[f"{field}_sum"] = 0.0
		totals[f"{field}_count"] = 0.0
	return totals


def _accumulate_prediction_diagnostics(
	totals: Dict[str, float],
	output: Dict[str, torch.Tensor],
	effective_mask: torch.Tensor,
) -> None:
	key_map = {
		"baseline_gate_mean": ("baseline_gate_seq", False),
		"prediction_delta_abs_mean": ("prediction_delta_seq", True),
		"candidate_base_abs_mean": ("candidate_base_seq", True),
	}
	for field, (output_key, use_abs) in key_map.items():
		tensor = output[output_key]
		if tensor.shape != effective_mask.shape:
			raise ValueError(f"{output_key} must have the same shape as effective_mask")
		mask = torch.nan_to_num(
			effective_mask.to(device=tensor.device, dtype=tensor.dtype),
			nan=0.0,
		).clamp(0.0, 1.0)
		values = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
		if use_abs:
			values = torch.abs(values)
		count = float(mask.sum().detach().cpu().item())
		if count <= 0.0:
			continue
		totals[f"{field}_sum"] += float((values * mask).sum().detach().cpu().item())
		totals[f"{field}_count"] += count


def _finalize_prediction_diagnostics(totals: Dict[str, float]) -> Dict[str, float]:
	return {
		field: totals[f"{field}_sum"] / totals[f"{field}_count"]
		if totals[f"{field}_count"] > 0.0
		else 0.0
		for field in PREDICTION_DIAGNOSTIC_FIELDS
	}


def collect_prediction_diagnostics(
	output: Dict[str, torch.Tensor],
	effective_mask: torch.Tensor,
) -> Dict[str, float]:
	totals = _empty_prediction_diagnostic_totals()
	_accumulate_prediction_diagnostics(totals, output, effective_mask)
	return _finalize_prediction_diagnostics(totals)


def _append_diagnostics_row(path: str | Path, row: Dict[str, float | int | str]) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	write_header = not path.exists()
	with path.open("a", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=DIAGNOSTICS_FIELDNAMES)
		if write_header:
			writer.writeheader()
		writer.writerow(row)


def eventflow_future_window_prediction(
	model: EventFlowModel,
	batch: Dict[str, torch.Tensor],
	return_output: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
	output = model.predict_future_from_history(
		x=batch["x"],
		mask=batch["mask"],
		times=batch["times"],
		local_times=batch["local_times"],
		global_times=batch["global_times"],
		history_length=batch["history_length"],
		target_times=batch["target_times"],
		target_local_times=batch["target_local_times"],
		target_global_times=batch["target_global_times"],
		dt=batch.get("dt"),
		age_since_observed=batch.get("age_since_observed"),
		target_age_since_observed=batch.get("target_age_since_observed"),
	)
	if return_output:
		return output
	return output["prediction_seq"]


def evaluate_eventflow(
	model: EventFlowModel,
	loader: DataLoader,
	device: torch.device,
	description: str = "eval",
	show_progress: bool = True,
	collect_diagnostics: bool = False,
) -> Dict[str, float | int]:
	model.eval()
	mse_sum = 0.0
	mae_sum = 0.0
	count = 0
	diagnostic_totals = _empty_prediction_diagnostic_totals()
	with torch.no_grad():
		batches = tqdm(
			loader,
			total=len(loader),
			desc=description,
			unit="batch",
			dynamic_ncols=True,
			leave=False,
			disable=not show_progress,
		)
		for batch in batches:
			batch = _to_device(batch, device)
			output = eventflow_future_window_prediction(
				model,
				batch,
				return_output=collect_diagnostics,
			)
			prediction = output["prediction_seq"] if collect_diagnostics else output
			if not torch.is_tensor(prediction):
				raise TypeError("expected prediction tensor")
			effective_mask = batch["target_mask"] * batch["target_valid_mask"].unsqueeze(-1)
			batch_mse, batch_mae, batch_count = masked_metric_sums(
				prediction=prediction,
				target=batch["target"],
				mask=effective_mask,
			)
			if collect_diagnostics:
				if not isinstance(output, dict):
					raise TypeError("expected detailed prediction output")
				_accumulate_prediction_diagnostics(diagnostic_totals, output, effective_mask)
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
	denominator = max(count, 1)
	result: Dict[str, float | int] = {
		"mse": mse_sum / denominator,
		"mae": mae_sum / denominator,
		"num_eval": count,
	}
	if collect_diagnostics:
		result.update(_finalize_prediction_diagnostics(diagnostic_totals))
	return result


def _build_eventflow_model(
	input_dim: int,
	latent_dim: int,
	token_dim: int,
	memory_dim: int,
	observer_hidden_dim: int,
	tokenizer_hidden_dim: int,
	head_hidden_dim: int,
	observer_dt_scale: float,
	use_variable_age: bool,
	adaptive_baseline_gate_init_bias: float = 5.0,
	prediction_output_init_scale: float = 0.0,
	observer_mode: str = "ct",
	memory_backend: str = "mamba2",
	tokenizer_branch_mode: str = "obs_state_time",
	baseline_mode: str = "adaptive",
	disable_event_memory: bool = False,
) -> EventFlowModel:
	return EventFlowModel(
		input_dim=input_dim,
		latent_dim=latent_dim,
		token_dim=token_dim,
		memory_dim=memory_dim,
		output_dim=input_dim,
		observer_hidden_dim=observer_hidden_dim,
		tokenizer_hidden_dim=tokenizer_hidden_dim,
		head_hidden_dim=head_hidden_dim,
		observer_dt_scale=observer_dt_scale,
		use_variable_age=use_variable_age,
		adaptive_baseline_gate_init_bias=adaptive_baseline_gate_init_bias,
		prediction_output_init_scale=prediction_output_init_scale,
		observer_mode=observer_mode,
		memory_backend=memory_backend,
		tokenizer_branch_mode=tokenizer_branch_mode,
		baseline_mode=baseline_mode,
		disable_event_memory=disable_event_memory,
	)


def _project_model_parameters(model: torch.nn.Module) -> None:
	for module in model.modules():
		project = getattr(module, "project_parameters_", None)
		if callable(project):
			project()


def _finite_gradients(model: torch.nn.Module) -> tuple[bool, str, int]:
	for name, parameter in model.named_parameters():
		if parameter.grad is None:
			continue
		if not torch.isfinite(parameter.grad).all():
			return False, name, int((~torch.isfinite(parameter.grad)).sum().item())
	return True, "", 0


def _sanitize_gradients(model: torch.nn.Module) -> tuple[int, str]:
	total_bad = 0
	first_bad_name = ""
	for name, parameter in model.named_parameters():
		if parameter.grad is None:
			continue
		finite = torch.isfinite(parameter.grad)
		if finite.all():
			continue
		bad_count = int((~finite).sum().item())
		total_bad += bad_count
		if not first_bad_name:
			first_bad_name = name
		parameter.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
	return total_bad, first_bad_name


def train_eventflow(
	model: EventFlowModel,
	train_loader: DataLoader,
	val_loader: DataLoader,
	device: torch.device,
	epochs: int,
	patience: Optional[int],
	learning_rate: float,
	train_steps: Optional[int],
	log_interval: int,
	show_progress: bool = True,
	diagnostics_csv: Optional[str | Path] = None,
	seed: Optional[int] = None,
	adaptive_baseline_gate_init_bias: float = 5.0,
	prediction_output_init_scale: float = 0.0,
	validation_metric_fn: Optional[ValidationMetricFn] = None,
) -> Dict[str, float | int]:
	if epochs <= 0:
		raise ValueError("epochs must be positive")
	if patience is not None and patience < 0:
		patience = None
	if learning_rate <= 0.0:
		raise ValueError("learning_rate must be positive")
	if train_steps is not None and train_steps <= 0:
		raise ValueError("train_steps must be positive when provided")

	optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
	best_state = None
	best_val_mse = float("inf")
	stale_epochs = 0
	updates = 0
	epochs_trained = 0
	total_updates = len(train_loader) * epochs
	if train_steps is not None:
		total_updates = min(total_updates, train_steps)
	progress = tqdm(
		total=total_updates,
		desc="train",
		unit="batch",
		dynamic_ncols=True,
		disable=not show_progress,
	)

	try:
		for epoch in range(1, epochs + 1):
			model.train()
			epoch_loss = 0.0
			epoch_updates = 0
			train_diagnostic_totals = _empty_prediction_diagnostic_totals()
			grad_norm_totals = {
				f"train_{module_name}_grad_norm": 0.0
				for module_name, _ in GRAD_DIAGNOSTIC_MODULES
			}
			for batch in train_loader:
				if train_steps is not None and updates >= train_steps:
					break
				batch = _to_device(batch, device)
				effective_mask = batch["target_mask"] * batch["target_valid_mask"].unsqueeze(-1)
				if effective_mask.sum().item() == 0:
					continue
				optimizer.zero_grad(set_to_none=True)
				output = eventflow_future_window_prediction(
					model,
					batch,
					return_output=diagnostics_csv is not None,
				)
				prediction = output["prediction_seq"] if diagnostics_csv is not None else output
				if not torch.is_tensor(prediction):
					raise TypeError("expected prediction tensor")
				prediction_loss = masked_mse_loss(
					prediction=prediction,
					target=batch["target"],
					mask=effective_mask,
				)
				loss = prediction_loss + DEFAULT_GATE_REG_WEIGHT * model.time_encoder.gate_regularization()
				if not torch.isfinite(loss):
					optimizer.zero_grad(set_to_none=True)
					continue
				loss.backward()
				_sanitize_gradients(model)
				if diagnostics_csv is not None:
					if not isinstance(output, dict):
						raise TypeError("expected detailed prediction output")
					_accumulate_prediction_diagnostics(
						train_diagnostic_totals,
						output,
						effective_mask,
					)
					for module_name, attribute_name in GRAD_DIAGNOSTIC_MODULES:
						grad_norm_totals[f"train_{module_name}_grad_norm"] += module_grad_norm(
							getattr(model, attribute_name, None)
						)
				torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
				_sanitize_gradients(model)
				optimizer.step()
				_project_model_parameters(model)
				updates += 1
				epoch_updates += 1
				loss_value = float(prediction_loss.detach().cpu().item())
				epoch_loss += loss_value
				progress.update(1)
				progress.set_postfix(
					{
						"epoch": f"{epoch}/{epochs}",
						"loss": f"{loss_value:.4f}",
					}
				)

			epochs_trained = epoch
			if validation_metric_fn is None:
				val_metrics = evaluate_eventflow(
					model,
					val_loader,
					device,
					description=f"val seed epoch {epoch}",
					show_progress=False,
					collect_diagnostics=diagnostics_csv is not None,
				)
			else:
				val_metrics = validation_metric_fn(model)
				if "mse" not in val_metrics or "mae" not in val_metrics:
					raise ValueError("validation_metric_fn must return at least 'mse' and 'mae'")
				if int(val_metrics.get("num_eval", 0)) <= 0:
					raise ValueError("validation_metric_fn produced no valid targets")
			val_mse = float(val_metrics["mse"])
			progress.set_postfix(
				{
					"epoch": f"{epoch}/{epochs}",
					"val_mse": f"{val_mse:.4f}",
				}
			)
			if val_mse < best_val_mse:
				best_val_mse = val_mse
				best_state = {
					key: value.detach().cpu().clone()
					for key, value in model.state_dict().items()
				}
				stale_epochs = 0
			else:
				stale_epochs += 1

			if log_interval > 0 and (epoch == 1 or epoch % log_interval == 0):
				mean_loss = epoch_loss / max(epoch_updates, 1)
				message = (
					f"epoch={epoch}/{epochs} updates={updates} "
					f"train_loss={mean_loss:.6f} val_mse={val_mse:.6f} "
					f"val_mae={val_metrics['mae']:.6f}"
				)
				if show_progress:
					progress.write(message)
				else:
					print(message, flush=True)

			if diagnostics_csv is not None:
				mean_loss = epoch_loss / max(epoch_updates, 1)
				train_diagnostics = _finalize_prediction_diagnostics(train_diagnostic_totals)
				row: Dict[str, float | int | str] = {
					"seed": "" if seed is None else int(seed),
					"epoch": epoch,
					"updates": updates,
					"gate_init_bias": float(adaptive_baseline_gate_init_bias),
					"output_init_scale": float(prediction_output_init_scale),
					"train_loss": mean_loss,
					"val_mse": val_mse,
					"val_mae": float(val_metrics["mae"]),
					"train_baseline_gate_mean": train_diagnostics["baseline_gate_mean"],
					"train_prediction_delta_abs_mean": train_diagnostics["prediction_delta_abs_mean"],
					"train_candidate_base_abs_mean": train_diagnostics["candidate_base_abs_mean"],
					"val_baseline_gate_mean": float(val_metrics["baseline_gate_mean"]),
					"val_prediction_delta_abs_mean": float(val_metrics["prediction_delta_abs_mean"]),
					"val_candidate_base_abs_mean": float(val_metrics["candidate_base_abs_mean"]),
				}
				for key, value in grad_norm_totals.items():
					row[key] = value / max(epoch_updates, 1)
				_append_diagnostics_row(diagnostics_csv, row)

			if patience is not None and stale_epochs >= patience:
				break
			if train_steps is not None and updates >= train_steps:
				break
	finally:
		progress.close()

	if best_state is not None:
		model.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})

	return {
		"epochs_trained": epochs_trained,
		"updates": updates,
		"best_val_mse": best_val_mse,
	}
