from __future__ import annotations

import importlib.util
import hashlib
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import nn
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
ODESTREAM_ROOT = REPO_ROOT / "refercode" / "ODEStream"
ODESTREAM_OFFICIAL_COMMIT = "10f857075fbe740a0f56392bf8449a6b26006676"
ODESTREAM_ADAPTER_PROTOCOL = "odestream_retained_events_multiquery_v1"
ODESTREAM_METHOD = "ODEStream-online"

ODESTREAM_INPUT_DIM = 7
ODESTREAM_HIDDEN_DIM = 64
ODESTREAM_LATENT_DIM = 64
ODESTREAM_TIL_LAYERS = 2
ODESTREAM_EULER_MAX_STEP = 0.05
ODESTREAM_KL_WEIGHT = 1.0
ODESTREAM_L1_WEIGHT = 0.01


@dataclass(frozen=True)
class ODEStreamCoreClasses:
	ODEVAE: type[nn.Module]
	RNNEncoder: type[nn.Module]
	NeuralODEDecoder: type[nn.Module]
	LSTMModel: type[nn.Module]
	ConcatenationLayer: type[nn.Module]
	CombinedModel: type[nn.Module]


_CORE_CLASS_CACHE: Optional[ODEStreamCoreClasses] = None


def _load_module(module_name: str, path: Path) -> types.ModuleType:
	spec = importlib.util.spec_from_file_location(module_name, path)
	if spec is None or spec.loader is None:
		raise ImportError(f"cannot load ODEStream module from {path}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	spec.loader.exec_module(module)
	return module


def _pipeline_disabled(*args, **kwargs):
	raise RuntimeError("ODEStream official data/training pipeline is disabled in the unified ETT runner")


def load_odestream_core_classes() -> ODEStreamCoreClasses:
	global _CORE_CLASS_CACHE
	if _CORE_CLASS_CACHE is not None:
		return _CORE_CLASS_CACHE
	for filename in ("NeuralODE.py", "ODEVAE.py", "TIL.py"):
		path = ODESTREAM_ROOT / filename
		if not path.is_file():
			raise FileNotFoundError(f"missing ODEStream official source: {path}")

	module_names = ("NeuralODE", "data", "memory_profiler", "seaborn")
	previous = {name: sys.modules.get(name) for name in module_names}
	loaded_names = ("_clmamba_odestream_neuralode", "_clmamba_odestream_odevae", "_clmamba_odestream_til")
	try:
		seaborn_stub = types.ModuleType("seaborn")
		seaborn_stub.color_palette = lambda *args, **kwargs: None
		sys.modules["seaborn"] = seaborn_stub

		data_stub = types.ModuleType("data")
		data_stub.get_data = _pipeline_disabled
		data_stub.gen_batch = _pipeline_disabled
		sys.modules["data"] = data_stub

		memory_profiler_stub = types.ModuleType("memory_profiler")
		memory_profiler_stub.profile = lambda function: function
		sys.modules["memory_profiler"] = memory_profiler_stub

		neural_ode = _load_module(loaded_names[0], ODESTREAM_ROOT / "NeuralODE.py")
		sys.modules["NeuralODE"] = neural_ode
		ode_vae = _load_module(loaded_names[1], ODESTREAM_ROOT / "ODEVAE.py")
		til = _load_module(loaded_names[2], ODESTREAM_ROOT / "TIL.py")
		_CORE_CLASS_CACHE = ODEStreamCoreClasses(
			ODEVAE=ode_vae.ODEVAE,
			RNNEncoder=ode_vae.RNNEncoder,
			NeuralODEDecoder=ode_vae.NeuralODEDecoder,
			LSTMModel=til.LSTMModel,
			ConcatenationLayer=til.ConcatenationLayer,
			CombinedModel=til.CombinedModel,
		)
	finally:
		for name, module in previous.items():
			if module is None:
				sys.modules.pop(name, None)
			else:
				sys.modules[name] = module
		if _CORE_CLASS_CACHE is None:
			for name in loaded_names:
				sys.modules.pop(name, None)
	if _CORE_CLASS_CACHE is None:
		raise RuntimeError("failed to load ODEStream core classes")
	return _CORE_CLASS_CACHE


def _as_time_matrix(value: torch.Tensor, name: str) -> torch.Tensor:
	if value.ndim == 3 and value.shape[-1] == 1:
		value = value[..., 0]
	if value.ndim != 2:
		raise ValueError(f"{name} must have shape [B,T] or [B,T,1], got {tuple(value.shape)}")
	return value


def _validate_batch(
	batch: Dict[str, torch.Tensor],
	input_dim: int,
	pred_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	for key in ("x", "times", "history_length", "target", "target_times", "target_mask", "target_valid_mask"):
		if key not in batch:
			raise KeyError(f"ODEStream batch missing {key}")
	x = torch.nan_to_num(batch["x"])
	times = _as_time_matrix(batch["times"], "times")
	target_times = _as_time_matrix(batch["target_times"], "target_times")
	history_length = batch["history_length"].long()
	if x.ndim != 3 or x.shape[-1] != input_dim:
		raise ValueError(f"x must have shape [B,T,{input_dim}], got {tuple(x.shape)}")
	if times.shape != x.shape[:2]:
		raise ValueError("times must match x batch and history dimensions")
	if history_length.shape != (x.shape[0],):
		raise ValueError("history_length must have shape [B]")
	if bool((history_length <= 0).any()) or bool((history_length > x.shape[1]).any()):
		raise ValueError("history_length must be within [1,T]")
	if batch["target"].ndim != 3 or batch["target"].shape[0] != x.shape[0] or batch["target"].shape[2] != input_dim:
		raise ValueError(f"target must have shape [B,Q,{input_dim}]")
	query_width = int(batch["target"].shape[1])
	if query_width <= 0 or query_width > pred_len:
		raise ValueError(f"target query width must be within [1,{pred_len}]")
	if target_times.shape != (x.shape[0], query_width):
		raise ValueError("target_times must match target batch and query dimensions")
	target_valid = batch["target_valid_mask"]
	if target_valid.shape != (x.shape[0], query_width):
		raise ValueError("target_valid_mask must match target batch and query dimensions")
	valid_binary = target_valid > 0
	query_length = valid_binary.sum(dim=1).long()
	if bool((query_length <= 0).any()):
		raise ValueError("each ODEStream sample requires at least one valid target query")
	positions = torch.arange(query_width, device=query_length.device).unsqueeze(0)
	expected_valid = positions < query_length.unsqueeze(1)
	if not torch.equal(valid_binary, expected_valid):
		raise ValueError("target_valid_mask must be a contiguous valid prefix")
	return x, times, history_length, target_times, query_length


def _sample_latent(vae: nn.Module, x: torch.Tensor, times: torch.Tensor):
	z_mean, z_log_var = vae.encoder(x.transpose(0, 1), times.transpose(0, 1).unsqueeze(-1))
	z = z_mean + torch.randn_like(z_mean) * torch.exp(0.5 * z_log_var)
	return z, z_mean, z_log_var


def _decode_queries(vae: nn.Module, z: torch.Tensor, query_times: torch.Tensor) -> torch.Tensor:
	zero = torch.zeros(1, query_times.shape[0], 1, device=query_times.device, dtype=query_times.dtype)
	ode_times = torch.cat((zero, query_times.transpose(0, 1).unsqueeze(-1)), dim=0)
	latent_sequence = vae.decoder.ode(z, ode_times, return_whole_sequence=True)[1:]
	decoded = vae.decoder.h2o(vae.decoder.l2h(latent_sequence))
	return decoded.transpose(0, 1)


def _forward_grouped(
	vae: nn.Module,
	x: torch.Tensor,
	times: torch.Tensor,
	history_length: torch.Tensor,
	target_times: torch.Tensor,
	query_length: torch.Tensor,
	til: Optional[nn.Module] = None,
	fusion: Optional[nn.Module] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	batch_size, _, input_dim = x.shape
	query_width = target_times.shape[1]
	pred = x.new_zeros(batch_size, query_width, input_dim)
	z_all = x.new_zeros(batch_size, ODESTREAM_LATENT_DIM)
	z_mean_all = x.new_zeros(batch_size, ODESTREAM_LATENT_DIM)
	z_log_var_all = x.new_zeros(batch_size, ODESTREAM_LATENT_DIM)
	group_keys = torch.stack((history_length, query_length), dim=1)
	for group_key in torch.unique(group_keys, dim=0, sorted=True):
		length = int(group_key[0].item())
		valid_queries = int(group_key[1].item())
		indices = torch.where((history_length == length) & (query_length == valid_queries))[0]
		group_x = x.index_select(0, indices)[:, :length]
		group_times = times.index_select(0, indices)[:, :length]
		origin = group_times[:, :1]
		relative_history_times = group_times - origin
		relative_query_times = target_times.index_select(0, indices)[:, :valid_queries] - origin
		if bool((relative_history_times[:, 1:] < relative_history_times[:, :-1]).any()):
			raise ValueError("history times must be non-decreasing")
		if bool((relative_query_times[:, 0] <= relative_history_times[:, -1]).any()):
			raise ValueError("target query times must be after the last history time")
		if bool((relative_query_times[:, 1:] <= relative_query_times[:, :-1]).any()):
			raise ValueError("target query times must be strictly increasing")
		z, z_mean, z_log_var = _sample_latent(vae, group_x, relative_history_times)
		ode_pred = _decode_queries(vae, z, relative_query_times)
		if til is not None:
			if fusion is None:
				raise ValueError("fusion is required when TIL is enabled")
			til_pred = til(group_x.transpose(0, 1)).unsqueeze(1).expand(-1, valid_queries, -1)
			group_pred = fusion(torch.cat((ode_pred, til_pred), dim=-1))
		else:
			group_pred = ode_pred
		padded_group_pred = x.new_zeros(indices.numel(), query_width, input_dim)
		padded_group_pred[:, :valid_queries] = group_pred
		pred = pred.index_copy(0, indices, padded_group_pred)
		z_all = z_all.index_copy(0, indices, z)
		z_mean_all = z_mean_all.index_copy(0, indices, z_mean)
		z_log_var_all = z_log_var_all.index_copy(0, indices, z_log_var)
	for name, value in (
		("prediction", pred),
		("latent sample", z_all),
		("latent mean", z_mean_all),
		("latent log variance", z_log_var_all),
	):
		if not bool(torch.isfinite(value).all()):
			raise FloatingPointError(f"ODEStream produced non-finite {name}")
	return pred, z_all, z_mean_all, z_log_var_all


def _output_dict(
	batch: Dict[str, torch.Tensor],
	pred: torch.Tensor,
	z: torch.Tensor,
	z_mean: torch.Tensor,
	z_log_var: torch.Tensor,
) -> Dict[str, torch.Tensor]:
	target_valid = batch["target_valid_mask"].to(dtype=pred.dtype)
	mask = torch.nan_to_num(batch["target_mask"].to(dtype=pred.dtype)) * target_valid.unsqueeze(-1)
	return {
		"pred": pred,
		"true": batch["target"],
		"mask": mask,
		"z": z,
		"z_mean": z_mean,
		"z_log_var": z_log_var,
	}


class ODEStreamSourceAdapter(nn.Module):
	method = ODESTREAM_METHOD

	def __init__(self, input_dim: int = ODESTREAM_INPUT_DIM, pred_len: int = 24) -> None:
		super().__init__()
		if input_dim != ODESTREAM_INPUT_DIM:
			raise ValueError(f"ODEStream ETT input_dim must be {ODESTREAM_INPUT_DIM}, got {input_dim}")
		if pred_len != 24:
			raise ValueError(f"ODEStream ETT pred_len must be 24, got {pred_len}")
		classes = load_odestream_core_classes()
		self.input_dim = int(input_dim)
		self.pred_len = int(pred_len)
		self.vae = classes.ODEVAE(
			output_dim=input_dim,
			hidden_dim=ODESTREAM_HIDDEN_DIM,
			latent_dim=ODESTREAM_LATENT_DIM,
			input_dim=input_dim,
		)

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		x, times, history_length, target_times, query_length = _validate_batch(batch, self.input_dim, self.pred_len)
		pred, z, z_mean, z_log_var = _forward_grouped(
			self.vae, x, times, history_length, target_times, query_length
		)
		return _output_dict(batch, pred, z, z_mean, z_log_var)


class ODEStreamOnlineAdapter(nn.Module):
	method = ODESTREAM_METHOD

	def __init__(
		self,
		source_state: Dict[str, torch.Tensor],
		input_dim: int = ODESTREAM_INPUT_DIM,
		pred_len: int = 24,
	) -> None:
		super().__init__()
		if input_dim != ODESTREAM_INPUT_DIM:
			raise ValueError(f"ODEStream ETT input_dim must be {ODESTREAM_INPUT_DIM}, got {input_dim}")
		if pred_len != 24:
			raise ValueError(f"ODEStream ETT pred_len must be 24, got {pred_len}")
		classes = load_odestream_core_classes()
		vae = classes.ODEVAE(input_dim, ODESTREAM_HIDDEN_DIM, ODESTREAM_LATENT_DIM, input_dim)
		til = classes.LSTMModel(input_dim, ODESTREAM_HIDDEN_DIM, ODESTREAM_TIL_LAYERS, input_dim, pred_len)
		self.combined = classes.CombinedModel(
			vae,
			til,
			classes.ConcatenationLayer(),
			input_dim,
			input_dim,
		)
		vae_state = {
			key.removeprefix("vae."): value
			for key, value in source_state.items()
			if key.startswith("vae.")
		}
		if not vae_state:
			raise ValueError("ODEStream source_state does not contain vae parameters")
		self.combined.model1.load_state_dict(vae_state, strict=True)
		self.input_dim = int(input_dim)
		self.pred_len = int(pred_len)

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		x, times, history_length, target_times, query_length = _validate_batch(batch, self.input_dim, self.pred_len)
		pred, z, z_mean, z_log_var = _forward_grouped(
			self.combined.model1,
			x,
			times,
			history_length,
			target_times,
			query_length,
			til=self.combined.model2,
			fusion=self.combined.final_layer,
		)
		return _output_dict(batch, pred, z, z_mean, z_log_var)


def odestream_objective(
	output: Dict[str, torch.Tensor],
	mask: torch.Tensor,
	*,
	online: bool,
) -> torch.Tensor:
	mask = torch.nan_to_num(mask.to(device=output["pred"].device, dtype=output["pred"].dtype)).clamp(0.0, 1.0)
	if float(mask.sum().detach().item()) <= 0.0:
		raise ValueError("ODEStream objective requires at least one observed target")
	true = output["true"].to(device=output["pred"].device, dtype=output["pred"].dtype)
	residual = torch.nan_to_num((output["pred"] - true) * mask)
	mse = residual.square().sum() / mask.sum()
	z_mean = output["z_mean"]
	z_log_var = output["z_log_var"]
	kl = -0.5 * (1.0 + z_log_var - z_mean.square() - torch.exp(z_log_var))
	kl = kl.sum(dim=-1).mean()
	latent_for_l1 = output["z"] if online else z_mean
	l1 = latent_for_l1.abs().mean()
	loss = mse + ODESTREAM_KL_WEIGHT * kl + ODESTREAM_L1_WEIGHT * l1
	if not bool(torch.isfinite(loss)):
		raise FloatingPointError("ODEStream produced non-finite objective")
	return loss


def evaluate_odestream_source(
	adapter: ODEStreamSourceAdapter,
	loader: Iterable[Dict[str, torch.Tensor]],
	device: torch.device,
	*,
	description: str = "eval ODEStream source",
	show_progress: bool = True,
) -> Dict[str, float | int]:
	adapter.to(device)
	adapter.eval()
	mse_sum = 0.0
	mae_sum = 0.0
	count = 0
	with torch.no_grad():
		for batch in tqdm(loader, desc=description, unit="batch", leave=False, disable=not show_progress):
			output = adapter(_batch_to_device(batch, device))
			batch_mse, batch_mae, batch_count = _metric_sums(
				output["pred"], output["true"], output["mask"]
			)
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
	if count <= 0:
		raise RuntimeError("ODEStream validation produced no evaluable targets")
	return {"mse": mse_sum / count, "mae": mae_sum / count, "num_eval": count}


def train_odestream_source(
	adapter: ODEStreamSourceAdapter,
	train_loader: Iterable[Dict[str, torch.Tensor]],
	val_loader: Iterable[Dict[str, torch.Tensor]],
	device: torch.device,
	epochs: int,
	patience: Optional[int],
	learning_rate: float,
	train_steps: Optional[int],
	show_progress: bool = True,
) -> Dict[str, float | int]:
	if epochs <= 0:
		raise ValueError("epochs must be positive")
	if learning_rate <= 0.0:
		raise ValueError("learning_rate must be positive")
	if train_steps is not None and train_steps <= 0:
		raise ValueError("train_steps must be positive when provided")
	if patience is not None and patience < 0:
		patience = None
	adapter.to(device)
	optimizer = torch.optim.Adam(
		adapter.vae.parameters(),
		lr=float(learning_rate),
		betas=(0.9, 0.999),
		weight_decay=0.0,
	)
	try:
		loader_length = len(train_loader)  # type: ignore[arg-type]
	except TypeError:
		loader_length = 0
	total_updates = loader_length * epochs
	if train_steps is not None:
		total_updates = min(total_updates, train_steps) if total_updates else train_steps
	progress = tqdm(
		total=total_updates or None,
		desc="train ODEStream source",
		unit="batch",
		leave=False,
		disable=not show_progress,
	)
	best_state: Optional[Dict[str, torch.Tensor]] = None
	best_val_mse = float("inf")
	stale_epochs = 0
	updates = 0
	epochs_trained = 0
	try:
		for epoch in range(1, epochs + 1):
			adapter.train()
			for batch in train_loader:
				if train_steps is not None and updates >= train_steps:
					break
				device_batch = _batch_to_device(batch, device)
				optimizer.zero_grad(set_to_none=True)
				output = adapter(device_batch)
				loss = odestream_objective(output, output["mask"], online=False)
				loss.backward()
				for name, parameter in adapter.vae.named_parameters():
					if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
						raise FloatingPointError(
							f"ODEStream source produced non-finite gradient in {name}"
						)
				optimizer.step()
				for name, parameter in adapter.vae.named_parameters():
					if not bool(torch.isfinite(parameter).all()):
						raise FloatingPointError(
							f"ODEStream source produced non-finite parameter in {name}"
						)
				updates += 1
				progress.update(1)
			epochs_trained = epoch
			val_metrics = evaluate_odestream_source(
				adapter,
				val_loader,
				device,
				description="val ODEStream source",
				show_progress=False,
			)
			val_mse = float(val_metrics["mse"])
			if not math.isfinite(val_mse):
				raise FloatingPointError("ODEStream source produced non-finite validation MSE")
			if val_mse < best_val_mse:
				best_val_mse = val_mse
				best_state = {
					key: value.detach().cpu().clone()
					for key, value in adapter.state_dict().items()
				}
				stale_epochs = 0
			else:
				stale_epochs += 1
			if patience is not None and stale_epochs >= patience:
				break
			if train_steps is not None and updates >= train_steps:
				break
	finally:
		progress.close()
	if best_state is None:
		raise RuntimeError("ODEStream source did not produce a valid best validation state")
	adapter.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
	return {
		"epochs_trained": epochs_trained,
		"updates": updates,
		"best_val_mse": best_val_mse,
	}


def state_dict_fingerprint(state_dict: Dict[str, torch.Tensor]) -> str:
	digest = hashlib.sha256()
	for key in sorted(state_dict):
		value = state_dict[key].detach().cpu().contiguous()
		digest.update(key.encode("utf-8"))
		digest.update(str(value.dtype).encode("ascii"))
		digest.update(str(tuple(value.shape)).encode("ascii"))
		digest.update(value.numpy().tobytes())
	return digest.hexdigest()


def validate_odestream_checkpoint(
	payload: Dict[str, object],
	expected: Dict[str, object],
) -> None:
	for key, expected_value in expected.items():
		if key not in payload:
			raise ValueError(f"ODEStream checkpoint missing {key}")
		if payload[key] != expected_value:
			raise ValueError(
				f"ODEStream checkpoint {key} mismatch: expected {expected_value!r}, got {payload[key]!r}"
			)


def _clone_batch_cpu(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
	return {key: value.detach().cpu().clone() for key, value in batch.items()}


def _batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
	return {key: value.to(device=device) for key, value in batch.items()}


def _metric_sums(
	pred: torch.Tensor,
	true: torch.Tensor,
	mask: torch.Tensor,
) -> tuple[float, float, int]:
	mask = torch.nan_to_num(mask).to(dtype=pred.dtype).clamp(0.0, 1.0)
	residual = torch.nan_to_num((pred - true) * mask)
	return (
		float(residual.square().sum().item()),
		float(residual.abs().sum().item()),
		int(mask.sum().item()),
	)


@dataclass
class _PendingODEStreamTarget:
	prediction_id: str
	label_available_time: float
	prediction: torch.Tensor
	true: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	batch: Dict[str, torch.Tensor]


class ODEStreamStreamingEvaluator:
	def __init__(
		self,
		adapter: ODEStreamOnlineAdapter,
		device: torch.device,
		online_lr: float,
	) -> None:
		if online_lr <= 0.0:
			raise ValueError("ODEStream online_lr must be positive")
		self.adapter = adapter.to(device)
		self.device = device
		self.optimizer = torch.optim.Adam(
			self.adapter.parameters(),
			lr=float(online_lr),
			betas=(0.9, 0.999),
			weight_decay=0.0,
		)
		self.pending: List[_PendingODEStreamTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _record_feedback(self, record: _PendingODEStreamTarget, allow_updates: bool) -> None:
		mse_sum, mae_sum, count = _metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += mse_sum
		self.mae_sum += mae_sum
		self.count += count
		self.feedback_steps += 1
		if not allow_updates or float(record.replay_mask.sum().item()) <= 0.0:
			return
		self.adapter.train()
		batch = _batch_to_device(record.batch, self.device)
		replay_mask = record.replay_mask.to(device=self.device)
		self.optimizer.zero_grad(set_to_none=True)
		output = self.adapter(batch)
		loss = odestream_objective(output, replay_mask, online=True)
		loss.backward()
		for name, parameter in self.adapter.named_parameters():
			if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
				raise FloatingPointError(f"ODEStream online update produced non-finite gradient in {name}")
		self.optimizer.step()
		for name, parameter in self.adapter.named_parameters():
			if not bool(torch.isfinite(parameter).all()):
				raise FloatingPointError(f"ODEStream online update produced non-finite parameter in {name}")
		self.online_updates += 1

	def _reveal(self, current_time: float, allow_updates: bool) -> None:
		revealed = [item for item in self.pending if item.label_available_time <= current_time]
		self.pending = [item for item in self.pending if item.label_available_time > current_time]
		revealed.sort(key=lambda item: item.label_available_time)
		for item in revealed:
			self._record_feedback(item, allow_updates=allow_updates)

	def process_batch(
		self,
		batch: Dict[str, torch.Tensor],
		prediction_id: str,
		label_delay_time: float,
	) -> None:
		if batch["x"].shape[0] != 1:
			raise ValueError("ODEStream strict streaming requires batch_size=1")
		device_batch = _batch_to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output = self.adapter(device_batch)
		target_valid = device_batch["target_valid_mask"].detach().cpu()
		query_length = int(target_valid[0].sum().item())
		if query_length <= 0:
			return
		current_time = float(device_batch["last_observed_time"][0].detach().cpu().item())
		target_end_time = float(device_batch["target_times"][0, query_length - 1].detach().cpu().item())
		metric_mask = output["mask"].detach().cpu()
		retained_query = device_batch["target_retained_mask"].detach().cpu().unsqueeze(-1)
		replay_mask = metric_mask * retained_query
		self.pending.append(
			_PendingODEStreamTarget(
				prediction_id=str(prediction_id),
				label_available_time=target_end_time + float(label_delay_time),
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=metric_mask,
				replay_mask=replay_mask,
				batch=_clone_batch_cpu(device_batch),
			)
		)
		self.prediction_steps += 1
		self._reveal(current_time=current_time, allow_updates=True)

	def flush(self) -> None:
		if not self.pending:
			return
		final_time = max(item.label_available_time for item in self.pending)
		self._reveal(current_time=final_time, allow_updates=False)

	def result(self) -> Dict[str, float | int]:
		denominator = max(self.count, 1)
		return {
			"mse": self.mse_sum / denominator,
			"mae": self.mae_sum / denominator,
			"num_eval": self.count,
			"prediction_steps": self.prediction_steps,
			"feedback_steps": self.feedback_steps,
			"online_updates": self.online_updates,
		}


def evaluate_odestream_stream(
	adapter: ODEStreamOnlineAdapter,
	protocol: Any,
	*,
	split: str,
	keep_prob: float,
	history_span_hours: float,
	pred_len: int,
	label_delay_time: float,
	online_lr: float,
	device: torch.device,
	max_timepoints: Optional[int],
	show_progress: bool,
) -> Dict[str, float | int]:
	from src.datasets import collate_ett_online

	dataset = protocol.make_dataset(split, keep_prob, history_span_hours, pred_len)
	limit = len(dataset) if max_timepoints is None else min(len(dataset), int(max_timepoints))
	if limit <= 0:
		raise RuntimeError(f"ODEStream {split} stream has no prediction anchors")
	evaluator = ODEStreamStreamingEvaluator(adapter, device, online_lr=online_lr)
	indices = tqdm(
		range(limit),
		desc=f"ODEStream {split} keep={keep_prob}",
		unit="anchor",
		leave=False,
		disable=not show_progress,
	)
	for index in indices:
		batch = collate_ett_online([dataset[index]])
		evaluator.process_batch(
			batch,
			prediction_id=f"{split}:{index}",
			label_delay_time=label_delay_time,
		)
	evaluator.flush()
	return evaluator.result()


def odestream_hyperparams(*, offline_batch_size: int, online_batch_size: int = 1) -> Dict[str, object]:
	return {
		"official_commit": ODESTREAM_OFFICIAL_COMMIT,
		"adapter_protocol": ODESTREAM_ADAPTER_PROTOCOL,
		"input_dim": ODESTREAM_INPUT_DIM,
		"encoder_input_dim_with_time": ODESTREAM_INPUT_DIM + 1,
		"hidden_dim": ODESTREAM_HIDDEN_DIM,
		"latent_dim": ODESTREAM_LATENT_DIM,
		"ode_mlp_dims": [64, 64, 64, 64],
		"decoder_dims": [64, 64, 7],
		"til_layers": ODESTREAM_TIL_LAYERS,
		"til_hidden_dim": ODESTREAM_HIDDEN_DIM,
		"fusion_dims": [14, 7],
		"ode_time_invariant": True,
		"euler_max_step": ODESTREAM_EULER_MAX_STEP,
		"official_lookback_events": 24,
		"official_offline_batch_size": 64,
		"official_online_batch_size": 1,
		"offline_batch_size": int(offline_batch_size),
		"online_batch_size": int(online_batch_size),
		"optimizer": "Adam",
		"optimizer_betas": [0.9, 0.999],
		"weight_decay": 0.0,
		"kl_weight": ODESTREAM_KL_WEIGHT,
		"latent_l1_weight": ODESTREAM_L1_WEIGHT,
		"offline_objective": "full_grid_mse_plus_kl_plus_latent_mean_l1",
		"online_objective": "retained_label_mse_plus_kl_plus_latent_sample_l1",
		"latent_inference_mode": "single_posterior_sample",
		"mc_samples": 1,
		"official_map_flag": False,
		"protocol_adaptation": "24_query_full_grid_forecasting",
		"history_time_origin": "first_retained_event_zero",
		"history_rule": "all_retained_events_within_96_physical_hours",
		"query_time_rule": "window_relative_raw_physical_hours",
		"til_state_rule": "zero_hidden_and_cell_per_anchor",
		"cross_anchor_state": "parameters_and_adam_only",
		"uses_replay": False,
		"gradient_clipping": None,
	}
