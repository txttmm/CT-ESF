from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eventflow_apn_common import (
	_build_eventflow_model,
	_resolve_device,
	_set_seed,
	_to_device,
	evaluate_eventflow,
	masked_metric_sums,
	masked_mse_loss,
	train_eventflow,
)
from experiments.irregular_online_baseline_common import (
	IrregularReferenceSpec,
	_pack_tpatch_physical_history,
	_query_schedule_mask,
)
from src.datasets import PhysionetP12EventFlowProtocol, load_physionet_p12_eventflow_protocol


DATA_PROTOCOL = "physionet_p12_eventflow_v1"
PROTOCOL = "physionet_p12_offline_unified_v1"
METHOD_ORDER = ("GRU_D", "CRU", "GraFITi", "tPatchGNN", "APN", "EventFlow")
BASELINE_METHODS = ("GRU_D", "CRU", "GraFITi", "tPatchGNN", "APN")
DEFAULT_LR_SEARCH = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
DEFAULT_SAVE_RESULTS = "outputs/tables/physionet_p12_baselines_lrsearch_seed2024_v1.csv"
APN_ROOT = REPO_ROOT / "refercode" / "APN"

CSV_FIELDNAMES = [
	"row_type",
	"method",
	"seed",
	"learning_rate",
	"is_best",
	"val_mse",
	"test_mse",
	"test_mae",
	"num_eval",
	"epochs_trained",
	"best_val_mse",
	"batch_size",
	"seq_len",
	"pred_len",
	"protocol",
	"data_protocol",
	"normalization",
	"history_rule",
	"query_rule",
	"feature_names",
	"input_dim",
	"parameter_count",
	"trainable_parameter_count",
	"model_hyperparams",
	"error_message",
]


def _count_parameters(model: nn.Module) -> tuple[int, int]:
	total = sum(parameter.numel() for parameter in model.parameters())
	trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
	return int(total), int(trainable)


def _lr_key(learning_rate: float) -> str:
	return f"{float(learning_rate):.12g}"


def _json_dumps(value: object) -> str:
	return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _metadata_row(
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	seed: int,
	learning_rate: float,
	batch_size: int,
	seq_len: int,
	pred_len: int,
	model_hyperparams: Dict[str, object],
	parameter_count: int | str = "",
	trainable_parameter_count: int | str = "",
) -> Dict[str, object]:
	return {
		"method": method,
		"seed": int(seed),
		"learning_rate": _lr_key(learning_rate),
		"batch_size": int(batch_size),
		"seq_len": int(seq_len),
		"pred_len": int(pred_len),
		"protocol": PROTOCOL,
		"data_protocol": DATA_PROTOCOL,
		"normalization": "train_patient_zscore",
		"history_rule": f"event_time_lt_{int(seq_len)}h",
		"query_rule": f"first_observed_events_after_{int(seq_len)}h_up_to_pred_len",
		"feature_names": json.dumps(protocol.feature_names),
		"input_dim": int(protocol.input_dim),
		"parameter_count": parameter_count,
		"trainable_parameter_count": trainable_parameter_count,
		"model_hyperparams": _json_dumps(model_hyperparams),
		"error_message": "",
	}


def _completed_candidate_keys(rows: Iterable[Dict[str, str]]) -> set[tuple[str, int, str]]:
	keys: set[tuple[str, int, str]] = set()
	for row in rows:
		if row.get("row_type") != "lr_candidate":
			continue
		try:
			keys.add((row["method"], int(row["seed"]), _lr_key(float(row["learning_rate"]))))
		except (KeyError, TypeError, ValueError):
			continue
	return keys


def _read_rows(path: Path) -> List[Dict[str, str]]:
	if not path.exists():
		return []
	with path.open("r", newline="", encoding="utf-8") as handle:
		return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
		writer.writeheader()
		for row in rows:
			writer.writerow({field: row.get(field, "") for field in CSV_FIELDNAMES})


def _append_row(path: Path, row: Dict[str, object]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	write_header = not path.exists()
	with path.open("a", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
		if write_header:
			writer.writeheader()
		writer.writerow({field: row.get(field, "") for field in CSV_FIELDNAMES})


def _select_best_candidate(rows: Iterable[Dict[str, object]], method: str, seed: int) -> Optional[Dict[str, object]]:
	candidates: List[Dict[str, object]] = []
	for index, row in enumerate(rows):
		if row.get("row_type") != "lr_candidate":
			continue
		if row.get("method") != method:
			continue
		try:
			if int(row.get("seed", -1)) != int(seed):
				continue
			val_mse = float(row["val_mse"])
			learning_rate = float(row["learning_rate"])
		except (TypeError, ValueError, KeyError):
			continue
		if not math.isfinite(val_mse):
			continue
		candidates.append(
			{
				"index": index,
				"val_mse": val_mse,
				"learning_rate": learning_rate,
				"row": row,
			}
		)
	if not candidates:
		return None
	return min(candidates, key=lambda item: (item["val_mse"], item["learning_rate"], item["index"]))["row"]


def _is_best_row_for(row: Dict[str, object], method: str, seed: int) -> bool:
	if row.get("row_type") != "best" or row.get("method") != method:
		return False
	try:
		return int(row.get("seed", -1)) == int(seed)
	except (TypeError, ValueError):
		return False


def _rewrite_best_row(path: Path, method: str, seed: int) -> None:
	rows: List[Dict[str, object]] = _read_rows(path)
	best = _select_best_candidate(rows, method=method, seed=seed)
	if best is None:
		return
	rows = [row for row in rows if not _is_best_row_for(row, method=method, seed=seed)]
	best_row = dict(best)
	best_row["row_type"] = "best"
	best_row["is_best"] = 1
	best_row["error_message"] = ""
	rows.append(best_row)
	_write_rows(path, rows)


def _parse_learning_rates(text: str) -> List[float]:
	values = []
	for part in text.split(","):
		part = part.strip()
		if not part:
			continue
		value = float(part)
		if value <= 0.0:
			raise ValueError("learning rates must be positive")
		values.append(value)
	if not values:
		raise ValueError("at least one learning rate must be provided")
	return values


def _resolve_methods(model_name: str) -> List[str]:
	if model_name == "all":
		return list(METHOD_ORDER)
	if model_name not in METHOD_ORDER:
		raise ValueError(f"model_name must be one of all,{','.join(METHOD_ORDER)}")
	return [model_name]


def _make_loader(
	protocol: PhysionetP12EventFlowProtocol,
	split: str,
	batch_size: int,
	shuffle: bool,
	drop_last: bool,
	seed: int,
	num_workers: int,
) -> DataLoader:
	generator = torch.Generator()
	generator.manual_seed(seed)
	return DataLoader(
		protocol.get_dataset(split),
		batch_size=batch_size,
		shuffle=shuffle,
		drop_last=drop_last,
		num_workers=num_workers,
		generator=generator,
		collate_fn=protocol.make_collate_fn(),
		pin_memory=torch.cuda.is_available(),
	)


def _install_apn_import_stubs() -> None:
	utils_module = sys.modules.get("utils")
	if utils_module is None:
		utils_module = types.ModuleType("utils")
		utils_module.__path__ = []
		sys.modules["utils"] = utils_module

	exp_configs_module = types.ModuleType("utils.ExpConfigs")

	class ExpConfigs:
		pass

	exp_configs_module.ExpConfigs = ExpConfigs
	sys.modules["utils.ExpConfigs"] = exp_configs_module
	setattr(utils_module, "ExpConfigs", exp_configs_module)

	globals_module = types.ModuleType("utils.globals")
	globals_module.logger = logging.getLogger("apn_reference")
	sys.modules["utils.globals"] = globals_module
	setattr(utils_module, "globals", globals_module)


def _import_apn_model_class(method: str):
	if not APN_ROOT.exists():
		raise FileNotFoundError(f"APN reference repository not found: {APN_ROOT}")
	if str(APN_ROOT) not in sys.path:
		sys.path.insert(0, str(APN_ROOT))
	_install_apn_import_stubs()
	module_names = {
		"GRU_D": "models.GRU_D",
		"CRU": "models.CRU",
		"GraFITi": "models.GraFITi",
		"tPatchGNN": "models.tPatchGNN",
		"APN": "models.APN",
	}
	module = importlib.import_module(module_names[method])
	return module.Model


@contextmanager
def _cpu_safe_tpatch_cuda_init(enabled: bool):
	if not enabled:
		yield
		return
	original_cuda = torch.Tensor.cuda

	def _no_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
		return self

	torch.Tensor.cuda = _no_cuda
	try:
		yield
	finally:
		torch.Tensor.cuda = original_cuda


def _next_multiple(value: int, divisor: int) -> int:
	if divisor <= 0:
		raise ValueError("divisor must be positive")
	return int(math.ceil(value / divisor) * divisor)


def _baseline_hyperparams(
	method: str,
	input_dim: int,
	seq_len_max_irr: int,
	pred_len: int,
	pred_len_max_irr: int,
	batch_size: int,
	learning_rate: float,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> Dict[str, object]:
	common: Dict[str, object] = {
		"task_name": "short_term_forecast",
		"model_name": method,
		"features": "M",
		"seq_len": int(seq_len_max_irr),
		"label_len": 0,
		"pred_len": int(pred_len),
		"seq_len_max_irr": int(seq_len_max_irr),
		"pred_len_max_irr": int(pred_len_max_irr),
		"enc_in": int(input_dim),
		"dec_in": int(input_dim),
		"c_out": int(input_dim),
		"batch_size": int(batch_size),
		"learning_rate": float(learning_rate),
		"n_classes": 2,
		"d_model": 512,
		"n_heads": 8,
		"n_layers": 1,
		"dropout": 0.05,
		"patch_len": 12,
		"node_dim": 10,
		"tpatchgnn_te_dim": 10,
		"cru_num_basis": 15,
		"cru_bandwidth": 3,
		"cru_ts": 1.0,
		"apn_te_dim": 32,
		"apn_npatch": 16,
		"apn_patch_size": 16.0,
		"apn_nlayer": 2,
		"apn_attn_heads": 8,
	}
	if reference_spec is not None:
		common.update(reference_spec.as_hyperparams())
	if method == "APN":
		common.update(
			{
				"d_model": 24,
				"dropout": 0.1,
				"apn_npatch": 20,
				"apn_te_dim": 8,
				"apn_nlayer": 2,
				"apn_attn_heads": 8,
			}
		)
	elif method == "CRU":
		common.update(
			{
				"d_model": 20,
				"cru_num_basis": 20,
				"cru_bandwidth": 10,
				"cru_ts": 0.2,
			}
		)
	elif method == "GraFITi":
		common.update(
			{
				"d_model": 128,
				"n_layers": 2,
				"n_heads": 4,
			}
		)
	elif method == "tPatchGNN":
		if reference_spec is not None and reference_spec.tpatch_physical_patch_width is not None:
			patch_len = int(round(float(reference_spec.tpatch_physical_patch_width)))
			packed_len = int(reference_spec.tpatch_history_patch_count) * int(reference_spec.tpatch_event_capacity)
			common.update(
				{
					"patch_len": patch_len,
					"seq_len": int(round(float(reference_spec.history_span))),
					"seq_len_max_irr": packed_len,
					"n_patch": int(reference_spec.tpatch_history_patch_count),
					"n_heads": 1,
					"tpatchgnn_te_dim": 10,
					"node_dim": 10,
				}
			)
		else:
			patch_len = 6
			common.update(
				{
					"patch_len": patch_len,
					"seq_len": _next_multiple(seq_len_max_irr, patch_len),
					"seq_len_max_irr": _next_multiple(seq_len_max_irr, patch_len),
					"n_heads": 1,
					"tpatchgnn_te_dim": 10,
					"node_dim": 10,
				}
			)
	elif method == "GRU_D":
		common.update({"seq_len": int(seq_len_max_irr), "seq_len_max_irr": int(seq_len_max_irr)})
	else:
		raise ValueError(f"unsupported baseline method: {method}")
	return common


def _config_from_hyperparams(hyperparams: Dict[str, object]) -> SimpleNamespace:
	return SimpleNamespace(**hyperparams)


def _pad_time_history(
	x: torch.Tensor,
	x_mark: torch.Tensor,
	x_mask: torch.Tensor,
	target_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	current_len = x.shape[1]
	if current_len > target_len:
		raise ValueError(f"history length {current_len} exceeds configured target length {target_len}")
	if current_len == target_len:
		return x, x_mark, x_mask
	pad_len = target_len - current_len
	x = torch.cat([x, torch.zeros(x.shape[0], pad_len, x.shape[2], device=x.device, dtype=x.dtype)], dim=1)
	x_mark = torch.cat([x_mark, torch.zeros(x_mark.shape[0], pad_len, 1, device=x_mark.device, dtype=x_mark.dtype)], dim=1)
	x_mask = torch.cat([x_mask, torch.zeros(x_mask.shape[0], pad_len, x_mask.shape[2], device=x_mask.device, dtype=x_mask.dtype)], dim=1)
	return x, x_mark, x_mask


def _effective_target_mask(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
	return batch["target_mask"] * batch["target_valid_mask"].unsqueeze(-1)


def _carry_forward_time_marks(
	time_mark: torch.Tensor,
	valid_mask: torch.Tensor,
	fallback: Optional[torch.Tensor] = None,
) -> torch.Tensor:
	if time_mark.dim() != 3 or time_mark.shape[-1] != 1:
		raise ValueError("time_mark must have shape [B,T,1]")
	if valid_mask.dim() == 3:
		if valid_mask.shape[:2] != time_mark.shape[:2]:
			raise ValueError("valid_mask time shape must match time_mark")
		valid = valid_mask.amax(dim=-1) > 0.0
	elif valid_mask.dim() == 2:
		if valid_mask.shape != time_mark.shape[:2]:
			raise ValueError("valid_mask time shape must match time_mark")
		valid = valid_mask > 0.0
	else:
		raise ValueError("valid_mask must have shape [B,T] or [B,T,D]")
	if fallback is None:
		last = torch.zeros(time_mark.shape[0], 1, device=time_mark.device, dtype=time_mark.dtype)
	else:
		if fallback.shape != (time_mark.shape[0], 1):
			raise ValueError("fallback must have shape [B,1]")
		last = fallback.to(device=time_mark.device, dtype=time_mark.dtype)
	filled = torch.empty_like(time_mark)
	for index in range(time_mark.shape[1]):
		current = time_mark[:, index, :]
		current_valid = valid[:, index].unsqueeze(-1)
		last = torch.where(current_valid, current, last)
		filled[:, index, :] = last
	return filled


def _sanitize_cru_time_marks(
	x_mark: torch.Tensor,
	y_mark: torch.Tensor,
	x_mask: torch.Tensor,
	target_valid_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
	x_time_valid = x_mask.amax(dim=-1)
	x_mark = _carry_forward_time_marks(x_mark, x_time_valid)
	y_time_valid = (
		target_valid_mask.to(device=y_mark.device, dtype=y_mark.dtype)
		if target_valid_mask is not None
		else torch.ones(y_mark.shape[:2], device=y_mark.device, dtype=y_mark.dtype)
	)
	y_mark = _carry_forward_time_marks(y_mark, y_time_valid, fallback=x_mark[:, -1, :])
	return x_mark, y_mark


def _time_since_last_observed(times: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
	if times.dim() != 2 or observed_mask.dim() != 3:
		raise ValueError("times must be [B,T] and observed_mask must be [B,T,D]")
	if observed_mask.shape[:2] != times.shape:
		raise ValueError("observed_mask time shape must match times")
	deltas = torch.zeros_like(observed_mask)
	if times.shape[1] <= 1:
		return deltas
	step_dt = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
	for index in range(1, times.shape[1]):
		previous_seen = observed_mask[:, index - 1]
		deltas[:, index] = step_dt[:, index - 1].unsqueeze(-1) + (1.0 - previous_seen) * deltas[:, index - 1]
	return deltas


def _locf_from_history_only(x: torch.Tensor, observed_mask: torch.Tensor, empirical_mean: torch.Tensor) -> torch.Tensor:
	filled = torch.zeros_like(x)
	last_value = empirical_mean
	for index in range(x.shape[1]):
		current_observed = observed_mask[:, index]
		last_value = torch.where(current_observed > 0.0, x[:, index], last_value)
		filled[:, index] = last_value
	return filled


class PhysionetBaselineAdapter(nn.Module):
	def __init__(self, method: str, model: nn.Module, config: SimpleNamespace) -> None:
		super().__init__()
		self.method = method
		self.model = model
		self.config = config

	def _canonical_inputs(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		x = torch.nan_to_num(batch["x"]).float()
		x_mask = torch.nan_to_num(batch["x_mask"]).float().clamp(0.0, 1.0)
		y = torch.nan_to_num(batch["target"]).float()
		x_mark = torch.nan_to_num(batch["x_mark"]).float() / 48.0
		y_mark = torch.nan_to_num(batch["y_mark"]).float() / 48.0
		true = torch.nan_to_num(batch["target"]).float()
		return x, x_mark, x_mask, y, y_mark, true

	def _forward_grud(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y_dummy = torch.zeros_like(y)
		x_padding = torch.zeros_like(y_dummy)
		X = torch.cat([x, x_padding], dim=1)
		observed_mask = torch.cat([x_mask, torch.zeros_like(y_dummy)], dim=1)
		times = torch.cat([x_mark[:, :, 0], y_mark[:, :, 0]], dim=1)
		deltas = _time_since_last_observed(times, observed_mask)
		counts = x_mask.sum(dim=1).clamp_min(1.0)
		empirical_mean = (x * x_mask).sum(dim=1) / counts
		empirical_mean = torch.nan_to_num(empirical_mean, nan=0.0, posinf=0.0, neginf=0.0)
		filled = _locf_from_history_only(X, observed_mask, empirical_mean)
		representation, _ = self.model.backbone(X, observed_mask, deltas, empirical_mean, filled)
		reconstruction = self.model.output_projection(representation)
		return reconstruction[:, -y.shape[1]:, :]

	def _forward_reference_model(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y_dummy = torch.zeros_like(y)
		if self.method == "tPatchGNN":
			physical_patch_width = getattr(self.config, "tpatch_physical_patch_width", None)
			if physical_patch_width is not None:
				prediction_span = getattr(self.config, "reference_prediction_span", None)
				x, x_mark, x_mask = _pack_tpatch_physical_history(
					batch=batch,
					x=x,
					x_mark=x_mark,
					x_mask=x_mask,
					history_span=float(self.config.reference_history_span),
					prediction_span=None if prediction_span is None else float(prediction_span),
					patch_width=float(physical_patch_width),
					patch_count=int(self.config.tpatch_history_patch_count),
					event_capacity=int(self.config.tpatch_event_capacity),
					anchor_time_key=str(getattr(self.config, "reference_anchor_time_key", "anchor_time_ms")),
					alignment_mode=str(getattr(self.config, "tpatch_alignment_mode", "anchor_relative")),
					time_origin=getattr(self.config, "tpatch_time_origin", None),
					mark_denominator=getattr(self.config, "tpatch_mark_denominator", None),
					history_endpoint=str(getattr(self.config, "tpatch_history_endpoint", "inclusive")),
					require_monotonic_input=bool(
						getattr(self.config, "tpatch_require_monotonic_input", False)
					),
				)
				if x.shape[1] != int(self.config.seq_len_max_irr):
					raise ValueError("tPatch packed history length does not match seq_len_max_irr")
			else:
				x, x_mark, x_mask = _pad_time_history(
					x=x,
					x_mark=x_mark,
					x_mask=x_mask,
					target_len=int(self.config.seq_len),
				)
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		elif self.method == "CRU":
			x_mark, y_mark = _sanitize_cru_time_marks(
				x_mark=x_mark,
				y_mark=y_mark,
				x_mask=x_mask,
				target_valid_mask=batch.get("target_valid_mask"),
			)
			time_observed = x_mask.amax(dim=-1, keepdim=True).expand_as(x_mask)
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=time_observed,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		elif self.method == "GraFITi":
			if bool(getattr(self.config, "use_query_schedule_mask", False)):
				query_mask = _query_schedule_mask(batch, y_dummy)
			else:
				query_mask = torch.ones_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=query_mask,
				exp_stage="test",
			)
		else:
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				y=y_dummy,
				y_mark=y_mark,
				y_mask=y_mask_for_forward,
			)
		if not isinstance(output, dict) or "pred" not in output:
			raise TypeError(f"{self.method} forward must return a dict containing pred")
		return output["pred"]

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		true = torch.nan_to_num(batch["target"]).float()
		mask = torch.nan_to_num(_effective_target_mask(batch)).float().clamp(0.0, 1.0)
		if self.method == "GRU_D":
			pred = self._forward_grud(batch)
		else:
			pred = self._forward_reference_model(batch)
		pred = torch.nan_to_num(pred.float(), nan=0.0, posinf=0.0, neginf=0.0)
		if pred.shape != true.shape:
			raise ValueError(f"{self.method} pred shape {tuple(pred.shape)} does not match target shape {tuple(true.shape)}")
		if mask.shape != true.shape:
			raise ValueError(f"{self.method} mask shape {tuple(mask.shape)} does not match target shape {tuple(true.shape)}")
		return {"pred": pred, "true": true, "mask": mask}


def build_baseline_adapter(
	method: str,
	input_dim: int,
	seq_len_max_irr: int,
	pred_len: int,
	pred_len_max_irr: int,
	batch_size: int,
	learning_rate: float,
	device: torch.device,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> tuple[PhysionetBaselineAdapter, Dict[str, object]]:
	if method not in BASELINE_METHODS:
		raise ValueError(f"unsupported baseline method: {method}")
	hyperparams = _baseline_hyperparams(
		method=method,
		input_dim=input_dim,
		seq_len_max_irr=seq_len_max_irr,
		pred_len=pred_len,
		pred_len_max_irr=pred_len_max_irr,
		batch_size=batch_size,
		learning_rate=learning_rate,
		reference_spec=reference_spec,
	)
	config = _config_from_hyperparams(hyperparams)
	model_class = _import_apn_model_class(method)
	with _cpu_safe_tpatch_cuda_init(enabled=method == "tPatchGNN" and device.type == "cpu"):
		model = model_class(config)
	adapter = PhysionetBaselineAdapter(method=method, model=model, config=config).to(device=device)
	return adapter, hyperparams


def evaluate_baseline(
	adapter: PhysionetBaselineAdapter,
	loader: DataLoader,
	device: torch.device,
	description: str = "eval",
	show_progress: bool = True,
) -> Dict[str, float | int]:
	adapter.eval()
	mse_sum = 0.0
	mae_sum = 0.0
	count = 0
	with torch.no_grad():
		for batch in tqdm(
			loader,
			total=len(loader),
			desc=description,
			unit="batch",
			dynamic_ncols=True,
			leave=False,
			disable=not show_progress,
		):
			batch = _to_device(batch, device)
			output = adapter(batch)
			batch_mse, batch_mae, batch_count = masked_metric_sums(
				prediction=output["pred"],
				target=output["true"],
				mask=output["mask"],
			)
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
	denominator = max(count, 1)
	return {"mse": mse_sum / denominator, "mae": mae_sum / denominator, "num_eval": count}


def train_baseline(
	adapter: PhysionetBaselineAdapter,
	train_loader: DataLoader,
	val_loader: DataLoader,
	device: torch.device,
	epochs: int,
	patience: Optional[int],
	learning_rate: float,
	train_steps: Optional[int],
	show_progress: bool = True,
) -> Dict[str, float | int]:
	if epochs <= 0:
		raise ValueError("epochs must be positive")
	if patience is not None and patience < 0:
		patience = None
	if learning_rate <= 0.0:
		raise ValueError("learning_rate must be positive")
	if train_steps is not None and train_steps <= 0:
		raise ValueError("train_steps must be positive when provided")
	optimizer = torch.optim.Adam(adapter.parameters(), lr=learning_rate)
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
		desc=f"train {adapter.method}",
		unit="batch",
		dynamic_ncols=True,
		disable=not show_progress,
		leave=False,
	)
	try:
		for epoch in range(1, epochs + 1):
			adapter.train()
			for batch in train_loader:
				if train_steps is not None and updates >= train_steps:
					break
				batch = _to_device(batch, device)
				optimizer.zero_grad(set_to_none=True)
				output = adapter(batch)
				if output["mask"].sum().item() <= 0:
					continue
				loss = masked_mse_loss(output["pred"], output["true"], output["mask"])
				if not torch.isfinite(loss):
					raise FloatingPointError(f"{adapter.method} produced non-finite training loss")
				loss.backward()
				for name, parameter in adapter.named_parameters():
					if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
						raise FloatingPointError(f"{adapter.method} produced non-finite gradient in {name}")
				optimizer.step()
				updates += 1
				progress.update(1)
				progress.set_postfix({"epoch": f"{epoch}/{epochs}", "loss": f"{float(loss.detach().cpu()):.4f}"})

			epochs_trained = epoch
			val_metrics = evaluate_baseline(
				adapter=adapter,
				loader=val_loader,
				device=device,
				description=f"val {adapter.method} epoch {epoch}",
				show_progress=False,
			)
			val_mse = float(val_metrics["mse"])
			if not math.isfinite(val_mse):
				raise FloatingPointError(f"{adapter.method} produced non-finite validation MSE")
			if val_mse < best_val_mse:
				best_val_mse = val_mse
				best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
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
		raise RuntimeError(f"{adapter.method} did not produce a valid best validation state")
	adapter.load_state_dict({key: value.to(device=device) for key, value in best_state.items()})
	return {"epochs_trained": epochs_trained, "updates": updates, "best_val_mse": best_val_mse}


def _eventflow_hyperparams() -> Dict[str, object]:
	return {
		"latent_dim": 24,
		"token_dim": 24,
		"memory_dim": 24,
		"observer_hidden_dim": 48,
		"tokenizer_hidden_dim": 64,
		"head_hidden_dim": 48,
			"observer_dt_scale": 1.0,
			"use_variable_age": True,
			"observer_mode": "ct",
			"adaptive_baseline_gate_init_bias": 5.0,
			"prediction_output_init_scale": 0.0,
	}


def _run_eventflow_candidate(
	protocol: PhysionetP12EventFlowProtocol,
	train_loader: DataLoader,
	val_loader: DataLoader,
	test_loader: DataLoader,
	device: torch.device,
	seed: int,
	learning_rate: float,
	epochs: int,
	patience: Optional[int],
	train_steps: Optional[int],
	show_progress: bool,
	log_interval: int,
) -> tuple[Dict[str, float | int], Dict[str, float | int], Dict[str, float | int], Dict[str, object], int, int]:
	if device.type != "cuda":
		raise RuntimeError("EventFlow requires CUDA because it uses the Mamba2-backed EventMemory")
	hyperparams = _eventflow_hyperparams()
	model = _build_eventflow_model(
		input_dim=protocol.input_dim,
		latent_dim=int(hyperparams["latent_dim"]),
		token_dim=int(hyperparams["token_dim"]),
		memory_dim=int(hyperparams["memory_dim"]),
		observer_hidden_dim=int(hyperparams["observer_hidden_dim"]),
		tokenizer_hidden_dim=int(hyperparams["tokenizer_hidden_dim"]),
		head_hidden_dim=int(hyperparams["head_hidden_dim"]),
		observer_dt_scale=float(hyperparams["observer_dt_scale"]),
		use_variable_age=bool(hyperparams["use_variable_age"]),
			adaptive_baseline_gate_init_bias=float(hyperparams["adaptive_baseline_gate_init_bias"]),
			prediction_output_init_scale=float(hyperparams["prediction_output_init_scale"]),
			observer_mode=str(hyperparams["observer_mode"]),
		).to(device=device)
	parameter_count, trainable_parameter_count = _count_parameters(model)
	train_info = train_eventflow(
		model=model,
		train_loader=train_loader,
		val_loader=val_loader,
		device=device,
		epochs=epochs,
		patience=patience,
		learning_rate=learning_rate,
		train_steps=train_steps,
		log_interval=log_interval,
		show_progress=show_progress,
		seed=seed,
	)
	val_metrics = evaluate_eventflow(model, val_loader, device, description="val EventFlow", show_progress=show_progress)
	test_metrics = evaluate_eventflow(model, test_loader, device, description="test EventFlow", show_progress=show_progress)
	return train_info, val_metrics, test_metrics, hyperparams, parameter_count, trainable_parameter_count


def _run_baseline_candidate(
	method: str,
	protocol: PhysionetP12EventFlowProtocol,
	train_loader: DataLoader,
	val_loader: DataLoader,
	test_loader: DataLoader,
	device: torch.device,
	learning_rate: float,
	epochs: int,
	patience: Optional[int],
	train_steps: Optional[int],
	show_progress: bool,
	batch_size: int,
) -> tuple[Dict[str, float | int], Dict[str, float | int], Dict[str, float | int], Dict[str, object], int, int]:
	adapter, hyperparams = build_baseline_adapter(
		method=method,
		input_dim=protocol.input_dim,
		seq_len_max_irr=protocol.seq_len_max_irr,
		pred_len=protocol.pred_len,
		pred_len_max_irr=protocol.pred_len_max_irr,
		batch_size=batch_size,
		learning_rate=learning_rate,
		device=device,
	)
	parameter_count, trainable_parameter_count = _count_parameters(adapter)
	train_info = train_baseline(
		adapter=adapter,
		train_loader=train_loader,
		val_loader=val_loader,
		device=device,
		epochs=epochs,
		patience=patience,
		learning_rate=learning_rate,
		train_steps=train_steps,
		show_progress=show_progress,
	)
	val_metrics = evaluate_baseline(adapter, val_loader, device, description=f"val {method}", show_progress=show_progress)
	test_metrics = evaluate_baseline(adapter, test_loader, device, description=f"test {method}", show_progress=show_progress)
	return train_info, val_metrics, test_metrics, hyperparams, parameter_count, trainable_parameter_count


def _candidate_success_row(
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	seed: int,
	learning_rate: float,
	batch_size: int,
	seq_len: int,
	pred_len: int,
	train_info: Dict[str, float | int],
	val_metrics: Dict[str, float | int],
	test_metrics: Dict[str, float | int],
	hyperparams: Dict[str, object],
	parameter_count: int,
	trainable_parameter_count: int,
) -> Dict[str, object]:
	row = _metadata_row(
		protocol=protocol,
		method=method,
		seed=seed,
		learning_rate=learning_rate,
		batch_size=batch_size,
		seq_len=seq_len,
		pred_len=pred_len,
		model_hyperparams=hyperparams,
		parameter_count=parameter_count,
		trainable_parameter_count=trainable_parameter_count,
	)
	row.update(
		{
			"row_type": "lr_candidate",
			"is_best": 0,
			"val_mse": float(val_metrics["mse"]),
			"test_mse": float(test_metrics["mse"]),
			"test_mae": float(test_metrics["mae"]),
			"num_eval": int(test_metrics["num_eval"]),
			"epochs_trained": int(train_info["epochs_trained"]),
			"best_val_mse": float(train_info["best_val_mse"]),
		}
	)
	return row


def _require_finite_candidate(
	method: str,
	train_info: Dict[str, float | int],
	val_metrics: Dict[str, float | int],
	test_metrics: Dict[str, float | int],
) -> None:
	values = {
		"best_val_mse": float(train_info["best_val_mse"]),
		"val_mse": float(val_metrics["mse"]),
		"test_mse": float(test_metrics["mse"]),
		"test_mae": float(test_metrics["mae"]),
	}
	for name, value in values.items():
		if not math.isfinite(value):
			raise FloatingPointError(f"{method} produced non-finite {name}: {value}")


def _candidate_error_row(
	protocol: PhysionetP12EventFlowProtocol,
	method: str,
	seed: int,
	learning_rate: float,
	batch_size: int,
	seq_len: int,
	pred_len: int,
	error: BaseException,
) -> Dict[str, object]:
	try:
		hyperparams = (
			_eventflow_hyperparams()
			if method == "EventFlow"
			else _baseline_hyperparams(
				method=method,
				input_dim=protocol.input_dim,
				seq_len_max_irr=protocol.seq_len_max_irr,
				pred_len=protocol.pred_len,
				pred_len_max_irr=protocol.pred_len_max_irr,
				batch_size=batch_size,
				learning_rate=learning_rate,
			)
		)
	except Exception:
		hyperparams = {}
	row = _metadata_row(
		protocol=protocol,
		method=method,
		seed=seed,
		learning_rate=learning_rate,
		batch_size=batch_size,
		seq_len=seq_len,
		pred_len=pred_len,
		model_hyperparams=hyperparams,
	)
	row.update(
		{
			"row_type": "error",
			"is_best": 0,
			"val_mse": "",
			"test_mse": "",
			"test_mae": "",
			"num_eval": "",
			"epochs_trained": "",
			"best_val_mse": "",
			"error_message": f"{type(error).__name__}: {str(error)}"[:1000],
		}
	)
	return row


def run_physionet_p12_baseline_lrsearch(
	raw_root: str | Path,
	model_name: str = "all",
	seq_len: int = 36,
	pred_len: int = 3,
	batch_size: int = 32,
	epochs: int = 200,
	patience: Optional[int] = 10,
	num_seeds: int = 1,
	seed_start: int = 2024,
	learning_rates: Sequence[float] = DEFAULT_LR_SEARCH,
	device: str = "auto",
	save_results: str | Path = DEFAULT_SAVE_RESULTS,
	resume: bool = False,
	continue_on_error: bool = False,
	train_steps: Optional[int] = None,
	num_workers: int = 0,
	expected_feature_dim: Optional[int] = 36,
	show_progress: bool = True,
	log_interval: int = 10,
) -> List[Dict[str, object]]:
	device_obj = _resolve_device(device)
	methods = _resolve_methods(model_name)
	save_path = Path(save_results)
	if save_path.exists() and not resume:
		raise FileExistsError(f"result file already exists; pass --resume to append/update: {save_path}")
	protocol = load_physionet_p12_eventflow_protocol(
		raw_root=raw_root,
		seq_len=seq_len,
		pred_len=pred_len,
		expected_feature_dim=expected_feature_dim,
	)
	print(
		f"Loaded P12 protocol: train={len(protocol.train_ids)} val={len(protocol.val_ids)} "
		f"test={len(protocol.test_ids)} input_dim={protocol.input_dim} "
		f"seq_len_max_irr={protocol.seq_len_max_irr} pred_len_max_irr={protocol.pred_len_max_irr}",
		flush=True,
	)

	existing_rows = _read_rows(save_path) if resume else []
	completed = _completed_candidate_keys(existing_rows)

	for seed in range(seed_start, seed_start + num_seeds):
		_set_seed(seed)
		train_loader = _make_loader(protocol, "train", batch_size, True, True, seed, num_workers)
		val_loader = _make_loader(protocol, "val", batch_size, True, True, seed + 1, num_workers)
		test_loader = _make_loader(protocol, "test", batch_size, False, False, seed + 2, num_workers)
		if len(train_loader) == 0:
			raise ValueError("train loader is empty; reduce batch_size or disable drop_last behavior")
		if len(val_loader) == 0:
			raise ValueError("val loader is empty; reduce batch_size or disable drop_last behavior")
		for method in methods:
			for learning_rate in learning_rates:
				candidate_key = (method, seed, _lr_key(learning_rate))
				if resume and candidate_key in completed:
					print(f"Skipping completed candidate method={method} seed={seed} lr={_lr_key(learning_rate)}", flush=True)
					continue
				print(f"Running method={method} seed={seed} lr={_lr_key(learning_rate)}", flush=True)
				_set_seed(seed)
				try:
					if method == "EventFlow":
						train_info, val_metrics, test_metrics, hyperparams, parameter_count, trainable_parameter_count = _run_eventflow_candidate(
							protocol=protocol,
							train_loader=train_loader,
							val_loader=val_loader,
							test_loader=test_loader,
							device=device_obj,
							seed=seed,
							learning_rate=learning_rate,
							epochs=epochs,
							patience=patience,
							train_steps=train_steps,
							show_progress=show_progress,
							log_interval=log_interval,
						)
					else:
						train_info, val_metrics, test_metrics, hyperparams, parameter_count, trainable_parameter_count = _run_baseline_candidate(
							method=method,
							protocol=protocol,
							train_loader=train_loader,
							val_loader=val_loader,
							test_loader=test_loader,
							device=device_obj,
							learning_rate=learning_rate,
							epochs=epochs,
							patience=patience,
							train_steps=train_steps,
							show_progress=show_progress,
							batch_size=batch_size,
						)
					_require_finite_candidate(
						method=method,
						train_info=train_info,
						val_metrics=val_metrics,
						test_metrics=test_metrics,
					)
					row = _candidate_success_row(
						protocol=protocol,
						method=method,
						seed=seed,
						learning_rate=learning_rate,
						batch_size=batch_size,
						seq_len=seq_len,
						pred_len=pred_len,
						train_info=train_info,
						val_metrics=val_metrics,
						test_metrics=test_metrics,
						hyperparams=hyperparams,
						parameter_count=parameter_count,
						trainable_parameter_count=trainable_parameter_count,
					)
					_append_row(save_path, row)
					completed.add(candidate_key)
				except Exception as exc:
					if not continue_on_error:
						raise
					print(f"Candidate failed method={method} seed={seed} lr={_lr_key(learning_rate)}: {exc}", flush=True)
					_append_row(
						save_path,
						_candidate_error_row(
							protocol=protocol,
							method=method,
							seed=seed,
							learning_rate=learning_rate,
							batch_size=batch_size,
							seq_len=seq_len,
							pred_len=pred_len,
							error=exc,
						),
					)
			_rewrite_best_row(save_path, method=method, seed=seed)
	print(f"Saved results to {save_path}", flush=True)
	return _read_rows(save_path)


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Unified PhysioNet P12 offline LR search for EventFlow and APN baselines.")
	parser.add_argument("--raw-root", type=str, default="data/raw/physionet/files/challenge-2012/1.0.0")
	parser.add_argument("--model-name", type=str, default="all", choices=("all", *METHOD_ORDER))
	parser.add_argument("--seq-len", type=int, default=36)
	parser.add_argument("--pred-len", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10, help="Use -1 to disable early stopping.")
	parser.add_argument("--num-seeds", type=int, default=1)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument(
		"--learning-rates",
		type=str,
		default=",".join(_lr_key(value) for value in DEFAULT_LR_SEARCH),
		help="Comma-separated LR candidates.",
	)
	parser.add_argument("--device", type=str, default="auto")
	parser.add_argument("--save-results", type=str, default=DEFAULT_SAVE_RESULTS)
	parser.add_argument("--resume", action="store_true")
	parser.add_argument("--continue-on-error", action="store_true")
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--expected-feature-dim", type=int, default=36)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--no-progress", action="store_true")
	return parser.parse_args()


def main() -> None:
	args = _parse_args()
	patience = None if args.patience < 0 else args.patience
	run_physionet_p12_baseline_lrsearch(
		raw_root=args.raw_root,
		model_name=args.model_name,
		seq_len=args.seq_len,
		pred_len=args.pred_len,
		batch_size=args.batch_size,
		epochs=args.epochs,
		patience=patience,
		num_seeds=args.num_seeds,
		seed_start=args.seed_start,
		learning_rates=_parse_learning_rates(args.learning_rates),
		device=args.device,
		save_results=args.save_results,
		resume=args.resume,
		continue_on_error=args.continue_on_error,
		train_steps=args.train_steps,
		num_workers=args.num_workers,
		expected_feature_dim=args.expected_feature_dim,
		show_progress=not args.no_progress,
		log_interval=args.log_interval,
	)


if __name__ == "__main__":
	main()
