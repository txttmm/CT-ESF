from __future__ import annotations

import importlib
import builtins
import hashlib
import json
import logging
import math
import os
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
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

from experiments.eventflow_apn_common import masked_metric_sums, masked_mse_loss


IRREGULAR_METHODS = ("GRU_D", "CRU", "GraFITi", "tPatchGNN", "APN")
UNDER_CALI_IRREGULAR_METHODS = ("UnderCali-GRU_D", "UnderCali-GraFITi", "UnderCali-tPatchGNN")
METHOD_ORDER = IRREGULAR_METHODS + UNDER_CALI_IRREGULAR_METHODS + ("EventFlow",)
IRREGULAR_ADAPTER_PROTOCOL = "retained_events_padding_v1"
UNDER_CALI_ADAPTER_PROTOCOL = "under_cali_irregular_source_calibration_v1"
UNDER_CALI_UPDATE_PROTOCOL = "prediction_route_delayed_feedback_v1"
APN_ROOT = REPO_ROOT / "refercode" / "APN"
UNDER_CALI_ROOT = REPO_ROOT / "refercode" / "Under-Cali"

_APN_MODEL_CACHE: Dict[str, type[nn.Module]] = {}
_UNDER_CALI_CLASS_CACHE: Optional[Dict[str, type[nn.Module]]] = None
_CRU_REFERENCE_ASSERTION_PRINTS = {
	"---- ASSERTION M1 and exp_A are not identical ----",
	"---- ASSERTION ncs not identical ----",
}


@dataclass(frozen=True)
class IrregularReferenceSpec:
	protocol_id: str
	reference_time_mode: str
	history_span: float
	prediction_span: Optional[float]
	tpatch_physical_patch_width: Optional[float] = None
	tpatch_history_patch_count: Optional[int] = None
	tpatch_event_capacity: Optional[int] = None
	use_query_schedule_mask: bool = False
	reference_anchor_time_key: str = "anchor_time_ms"
	tpatch_alignment_mode: str = "anchor_relative"
	tpatch_time_origin: Optional[float] = None
	tpatch_mark_denominator: Optional[float] = None
	tpatch_history_endpoint: str = "inclusive"
	tpatch_require_monotonic_input: bool = False

	def __post_init__(self) -> None:
		if not self.protocol_id:
			raise ValueError("reference protocol_id must not be empty")
		if not self.reference_time_mode:
			raise ValueError("reference_time_mode must not be empty")
		if not self.reference_anchor_time_key:
			raise ValueError("reference_anchor_time_key must not be empty")
		if self.history_span <= 0.0:
			raise ValueError("reference history_span must be positive")
		if self.prediction_span is not None and self.prediction_span <= 0.0:
			raise ValueError("reference prediction_span must be positive when provided")
		if self.tpatch_alignment_mode not in {"anchor_relative", "fixed_origin"}:
			raise ValueError("unsupported tPatch alignment mode")
		if self.tpatch_history_endpoint not in {"inclusive", "exclusive"}:
			raise ValueError("unsupported tPatch history endpoint policy")
		if self.tpatch_alignment_mode == "anchor_relative":
			if self.prediction_span is None:
				raise ValueError("anchor-relative reference time requires prediction_span")
			if self.tpatch_time_origin is not None:
				raise ValueError("anchor-relative tPatch alignment cannot set a fixed time origin")
		else:
			if self.tpatch_time_origin is None or not math.isfinite(float(self.tpatch_time_origin)):
				raise ValueError("fixed-origin tPatch alignment requires a finite time origin")
			if self.tpatch_mark_denominator is None or float(self.tpatch_mark_denominator) <= 0.0:
				raise ValueError("fixed-origin tPatch alignment requires a positive mark denominator")
		tpatch_values = (
			self.tpatch_physical_patch_width,
			self.tpatch_history_patch_count,
			self.tpatch_event_capacity,
		)
		if any(value is not None for value in tpatch_values):
			if any(value is None for value in tpatch_values):
				raise ValueError("all tPatch physical packing fields must be provided together")
			if float(self.tpatch_physical_patch_width) <= 0.0:
				raise ValueError("tpatch_physical_patch_width must be positive")
			if int(self.tpatch_history_patch_count) <= 0 or int(self.tpatch_event_capacity) <= 0:
				raise ValueError("tPatch patch count and event capacity must be positive")
			expected_span = float(self.tpatch_physical_patch_width) * int(self.tpatch_history_patch_count)
			if not math.isclose(expected_span, float(self.history_span), rel_tol=0.0, abs_tol=1e-8):
				raise ValueError("tPatch physical patch width times patch count must equal history_span")

	def as_hyperparams(self) -> Dict[str, object]:
		hyperparams: Dict[str, object] = {
			"reference_protocol_id": self.protocol_id,
			"reference_time_mode": self.reference_time_mode,
			"reference_history_span": float(self.history_span),
			"reference_prediction_span": (
				None if self.prediction_span is None else float(self.prediction_span)
			),
			"tpatch_physical_patch_width": self.tpatch_physical_patch_width,
			"tpatch_history_patch_count": self.tpatch_history_patch_count,
			"tpatch_event_capacity": self.tpatch_event_capacity,
			"use_query_schedule_mask": bool(self.use_query_schedule_mask),
			"reference_anchor_time_key": self.reference_anchor_time_key,
		}
		if self.tpatch_alignment_mode != "anchor_relative":
			hyperparams.update(
				{
					"tpatch_alignment_mode": self.tpatch_alignment_mode,
					"tpatch_time_origin": float(self.tpatch_time_origin),
					"tpatch_mark_denominator": float(self.tpatch_mark_denominator),
					"tpatch_history_endpoint": self.tpatch_history_endpoint,
					"tpatch_require_monotonic_input": bool(self.tpatch_require_monotonic_input),
				}
			)
		return hyperparams


def _to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
	return {
		key: value.to(device=device) if torch.is_tensor(value) else value
		for key, value in batch.items()
	}


@contextmanager
def _suppress_cru_reference_assertion_prints(enabled: bool):
	if not enabled:
		yield
		return
	original_print = builtins.print

	def filtered_print(*args, **kwargs):
		text = " ".join(str(arg) for arg in args)
		if text in _CRU_REFERENCE_ASSERTION_PRINTS:
			return None
		return original_print(*args, **kwargs)

	builtins.print = filtered_print
	try:
		yield
	finally:
		builtins.print = original_print


def _lr_key(value: float | str | None) -> str:
	if value in {"", None}:
		return ""
	return f"{float(value):.12g}"


def _count_parameters(model: nn.Module) -> tuple[int, int]:
	total = sum(parameter.numel() for parameter in model.parameters())
	trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
	return int(total), int(trainable)


def evaluation_manifest_hashes(
	manifest: Sequence[Dict[str, object]],
) -> tuple[str, str]:
	anchor_schedule = [
		{
			"record_id": entry["record_id"],
			"anchor_id": entry["anchor_id"],
			"anchor_stream_time": float(entry["anchor_stream_time"]),
		}
		for entry in manifest
	]
	target_schedule = [
		{
			"anchor_id": entry["anchor_id"],
			"target_times": [float(value) for value in entry["target_times"]],
			"target_valid_length": int(entry["target_valid_length"]),
			"target_observed_mask_count": int(entry["target_observed_mask_count"]),
		}
		for entry in manifest
	]
	def digest(value: object) -> str:
		payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
		return hashlib.sha256(payload).hexdigest()
	return digest(anchor_schedule), digest(target_schedule)


def _resolve_irregular_methods(model_name: str, skip_eventflow: bool = False) -> List[str]:
	if model_name == "all":
		methods = list(METHOD_ORDER)
	else:
		methods = [part.strip() for part in model_name.split(",") if part.strip()]
		if not methods:
			raise ValueError("model_name must not be empty")
	unknown = [method for method in methods if method not in METHOD_ORDER]
	if unknown:
		raise ValueError(f"model_name must be one of all,{','.join(METHOD_ORDER)}; got {','.join(unknown)}")
	if skip_eventflow:
		methods = [method for method in methods if method != "EventFlow"]
	return methods


def candidate_rows(rows: Iterable[Dict[str, object]], row_type: str, method: str, seed: int) -> List[Dict[str, object]]:
	output: List[Dict[str, object]] = []
	for index, row in enumerate(rows):
		if row.get("row_type") != row_type or row.get("method") != method:
			continue
		if row.get("error_message"):
			continue
		try:
			if int(row.get("seed", -1)) != int(seed):
				continue
			val_mse = float(row["val_mse"])
		except (TypeError, ValueError, KeyError):
			continue
		if not math.isfinite(val_mse):
			continue
		item = dict(row)
		item["_candidate_index"] = index
		output.append(item)
	return output


def select_best_candidate(
	rows: Iterable[Dict[str, object]],
	row_type: str,
	method: str,
	seed: int,
	lr_field: str,
) -> Optional[Dict[str, object]]:
	candidates = candidate_rows(rows, row_type=row_type, method=method, seed=seed)
	if not candidates:
		return None
	return min(
		candidates,
		key=lambda row: (
			float(row["val_mse"]),
			float(row[lr_field]),
			int(row.get("_candidate_index", 0)),
		),
	)


def select_best_lr(rows: Iterable[Dict[str, object]], row_type: str, method: str, seed: int, lr_field: str) -> Optional[float]:
	best = select_best_candidate(rows, row_type=row_type, method=method, seed=seed, lr_field=lr_field)
	if best is None:
		return None
	return float(best[lr_field])


def success_row_exists(
	rows: Iterable[Dict[str, object]],
	row_type: str,
	method: str,
	seed: int,
	offline_lr: float | str | None = "",
	online_lr: float | str | None = "",
	keep_prob: float | str | None = "",
	online_mode: str = "",
) -> bool:
	for row in rows:
		if row.get("row_type") != row_type or row.get("method") != method:
			continue
		if row.get("error_message"):
			continue
		try:
			if int(row.get("seed", -1)) != int(seed):
				continue
		except (TypeError, ValueError):
			continue
		if _lr_key(offline_lr) and _lr_key(row.get("offline_lr")) != _lr_key(offline_lr):
			continue
		if _lr_key(online_lr) and _lr_key(row.get("online_lr")) != _lr_key(online_lr):
			continue
		if keep_prob not in {"", None} and str(row.get("keep_prob", "")) != str(keep_prob):
			continue
		if online_mode and row.get("online_mode") != online_mode:
			continue
		return True
	return False


def _install_under_cali_import_stubs() -> None:
	os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
	if "accelerate" not in sys.modules:
		accelerate_module = types.ModuleType("accelerate")

		def load_checkpoint_in_model(*args, **kwargs):
			return None

		accelerate_module.load_checkpoint_in_model = load_checkpoint_in_model
		sys.modules["accelerate"] = accelerate_module
	if "accelerate.utils" not in sys.modules:
		accelerate_utils = types.ModuleType("accelerate.utils")

		class DistributedDataParallelKwargs:
			def __init__(self, *args, **kwargs):
				pass

		class ProjectConfiguration:
			def __init__(self, *args, **kwargs):
				pass

		accelerate_utils.DistributedDataParallelKwargs = DistributedDataParallelKwargs
		accelerate_utils.ProjectConfiguration = ProjectConfiguration
		sys.modules["accelerate.utils"] = accelerate_utils

	data_module = types.ModuleType("data")
	data_provider_module = types.ModuleType("data.data_provider")
	data_factory_module = types.ModuleType("data.data_provider.data_factory")

	def data_provider(*args, **kwargs):
		raise RuntimeError("Under-Cali data_provider is disabled in the unified online runner")

	data_factory_module.data_provider = data_provider
	sys.modules["data"] = data_module
	sys.modules["data.data_provider"] = data_provider_module
	sys.modules["data.data_provider.data_factory"] = data_factory_module

	exp_module = types.ModuleType("exp")
	exp_basic_module = types.ModuleType("exp.exp_basic")

	class Exp_Basic:
		def __init__(self, *args, **kwargs):
			pass

	exp_basic_module.Exp_Basic = Exp_Basic
	sys.modules["exp"] = exp_module
	sys.modules["exp.exp_basic"] = exp_basic_module

	utils_module = types.ModuleType("utils")
	tools_module = types.ModuleType("utils.tools")

	class EarlyStopping:
		def __init__(self, *args, **kwargs):
			pass

	def _disabled_tool(*args, **kwargs):
		return None

	tools_module.EarlyStopping = EarlyStopping
	tools_module.test_params_flop = _disabled_tool
	tools_module.test_train_time = _disabled_tool
	tools_module.test_gpu_memory = _disabled_tool
	metrics_module = types.ModuleType("utils.metrics")
	metrics_module.metric = _disabled_tool
	globals_module = types.ModuleType("utils.globals")
	globals_module.logger = logging.getLogger("under_cali_reference")

	class _AcceleratorStub:
		is_main_process = True
		device = torch.device("cpu")

		def backward(self, loss):
			loss.backward()

		def prepare(self, *args):
			return args if len(args) != 1 else args[0]

	globals_module.accelerator = _AcceleratorStub()
	exp_configs_module = types.ModuleType("utils.ExpConfigs")

	class ExpConfigs:
		pass

	exp_configs_module.ExpConfigs = ExpConfigs
	sys.modules["utils"] = utils_module
	sys.modules["utils.tools"] = tools_module
	sys.modules["utils.metrics"] = metrics_module
	sys.modules["utils.globals"] = globals_module
	sys.modules["utils.ExpConfigs"] = exp_configs_module


def import_under_cali_classes() -> Dict[str, type[nn.Module]]:
	global _UNDER_CALI_CLASS_CACHE
	if _UNDER_CALI_CLASS_CACHE is not None:
		return _UNDER_CALI_CLASS_CACHE
	module_path = UNDER_CALI_ROOT / "exp" / "under_cali.py"
	if not module_path.exists():
		raise FileNotFoundError(f"Under-Cali reference file not found: {module_path}")
	_install_under_cali_import_stubs()
	module_name = "_under_cali_reference"
	spec = importlib.util.spec_from_file_location(module_name, module_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"cannot import Under-Cali module from {module_path}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	spec.loader.exec_module(module)
	_UNDER_CALI_CLASS_CACHE = {
		"OfflineUncertaintyEstimator": module.OfflineUncertaintyEstimator,
		"AdaptiveGDC_Calibration": module.AdaptiveGDC_Calibration,
		"Calibration": module.Calibration,
		"GCM": module.GCM,
	}
	return _UNDER_CALI_CLASS_CACHE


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


def import_apn_model_class(method: str) -> type[nn.Module]:
	if method not in IRREGULAR_METHODS:
		raise ValueError(f"unsupported APN reference model: {method}")
	if method in _APN_MODEL_CACHE:
		return _APN_MODEL_CACHE[method]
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
	model_class = module.Model
	_APN_MODEL_CACHE[method] = model_class
	return model_class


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


def _seq_len_from_protocol(protocol: object, history_span_hours: Optional[float], seq_len_max_irr: Optional[int]) -> int:
	if seq_len_max_irr is not None:
		return int(seq_len_max_irr)
	if hasattr(protocol, "seq_len_max_irr"):
		return int(getattr(protocol, "seq_len_max_irr"))
	if history_span_hours is None:
		raise ValueError("history_span_hours or seq_len_max_irr is required")
	interval = float(getattr(protocol, "expected_interval_hours"))
	if history_span_hours <= 0.0 or interval <= 0.0:
		raise ValueError("history span and interval must be positive")
	return int(math.floor(float(history_span_hours) / interval + 1e-9)) + 1


def _effective_target_mask(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
	return batch["target_mask"] * batch["target_valid_mask"].unsqueeze(-1)


def _batch_mark(batch: Dict[str, torch.Tensor], mark_key: str, time_key: str, scale: float) -> torch.Tensor:
	if mark_key in batch:
		value = torch.nan_to_num(batch[mark_key]).float()
		if value.dim() == 2:
			value = value.unsqueeze(-1)
		return value
	value = torch.nan_to_num(batch[time_key]).float().unsqueeze(-1)
	return value / float(scale)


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


def _pack_tpatch_physical_history(
	batch: Dict[str, torch.Tensor],
	x: torch.Tensor,
	x_mark: torch.Tensor,
	x_mask: torch.Tensor,
	history_span: float,
	prediction_span: Optional[float],
	patch_width: float,
	patch_count: int,
	event_capacity: int,
	anchor_time_key: str = "anchor_time_ms",
	alignment_mode: str = "anchor_relative",
	time_origin: Optional[float] = None,
	mark_denominator: Optional[float] = None,
	history_endpoint: str = "inclusive",
	require_monotonic_input: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	if x.dim() != 3 or x_mask.shape != x.shape:
		raise ValueError("tPatch x and x_mask must have matching [B,T,D] shapes")
	if x_mark.dim() != 3 or x_mark.shape[:2] != x.shape[:2] or x_mark.shape[-1] != 1:
		raise ValueError("tPatch reference_x_mark must have shape [B,T,1]")
	if patch_count <= 0 or event_capacity <= 0 or patch_width <= 0.0:
		raise ValueError("tPatch physical packing dimensions must be positive")
	if not math.isclose(float(patch_width) * int(patch_count), float(history_span), rel_tol=0.0, abs_tol=1e-8):
		raise ValueError("tPatch physical patch layout does not cover the configured history span")
	if alignment_mode not in {"anchor_relative", "fixed_origin"}:
		raise ValueError("unsupported tPatch physical alignment mode")
	if history_endpoint not in {"inclusive", "exclusive"}:
		raise ValueError("unsupported tPatch physical history endpoint policy")
	if alignment_mode == "anchor_relative":
		if not anchor_time_key:
			raise ValueError("tPatch anchor_time_key must not be empty")
		if prediction_span is None or float(prediction_span) <= 0.0:
			raise ValueError("anchor-relative tPatch packing requires a positive prediction span")
		required_keys = ("times", "history_length", anchor_time_key)
	else:
		if time_origin is None or not math.isfinite(float(time_origin)):
			raise ValueError("fixed-origin tPatch packing requires a finite time origin")
		if mark_denominator is None or float(mark_denominator) <= 0.0:
			raise ValueError("fixed-origin tPatch packing requires a positive mark denominator")
		required_keys = ("times", "history_length")
	for key in required_keys:
		if key not in batch:
			raise KeyError(f"tPatch physical packing requires batch[{key!r}]")
	times = batch["times"]
	history_length = batch["history_length"].long()
	if times.dim() != 2 or times.shape[:2] != x.shape[:2]:
		raise ValueError("tPatch times must match the [B,T] history shape")
	if history_length.shape != (x.shape[0],):
		raise ValueError("tPatch history_length must have shape [B]")
	anchor_time: Optional[torch.Tensor] = None
	if alignment_mode == "anchor_relative":
		anchor_time = batch[anchor_time_key].float()
		if anchor_time.shape != (x.shape[0],):
			raise ValueError(f"tPatch {anchor_time_key} must have shape [B]")
	if bool(((history_length <= 0) | (history_length > x.shape[1])).any().item()):
		raise ValueError(f"tPatch history_length values must be inside [1, {int(x.shape[1])}]")
	batch_size, source_len, input_dim = x.shape
	source_position = torch.arange(source_len, device=times.device).unsqueeze(0)
	valid_source = source_position < history_length.to(device=times.device).unsqueeze(1)
	if not bool(torch.isfinite(times[valid_source]).all().item()):
		raise ValueError("tPatch history times contain non-finite values")
	pair_valid_source = source_position[:, 1:] < history_length.to(device=times.device).unsqueeze(1)
	if require_monotonic_input and bool(
		((times[:, 1:] <= times[:, :-1]) & pair_valid_source).any().item()
	):
		raise ValueError("tPatch history times must be strictly increasing")
	sort_values = torch.where(valid_source, times, torch.full_like(times, torch.inf))
	source_order = torch.argsort(sort_values, dim=1)
	sorted_times = torch.gather(times, 1, source_order)
	sorted_x = torch.gather(x, 1, source_order.to(device=x.device).unsqueeze(-1).expand(-1, -1, input_dim))
	sorted_mark = torch.gather(
		x_mark,
		1,
		source_order.to(device=x_mark.device).unsqueeze(-1).expand(-1, -1, 1),
	)
	sorted_mask = torch.gather(
		x_mask,
		1,
		source_order.to(device=x_mask.device).unsqueeze(-1).expand(-1, -1, input_dim),
	)
	valid_sorted = source_position < history_length.to(device=times.device).unsqueeze(1)
	pair_valid = source_position[:, 1:] < history_length.to(device=times.device).unsqueeze(1)
	if bool(((sorted_times[:, 1:] <= sorted_times[:, :-1]) & pair_valid).any().item()):
		raise ValueError("tPatch timestamp rows must be distinct")
	tolerance = max(1e-5, abs(float(history_span)) * 1e-7)
	if alignment_mode == "anchor_relative":
		assert anchor_time is not None
		window_start = anchor_time.to(device=sorted_times.device).unsqueeze(1) - float(history_span)
		effective_mark_denominator = (
			float(mark_denominator)
			if mark_denominator is not None
			else float(history_span) + float(prediction_span)
		)
	else:
		window_start = torch.full_like(sorted_times, float(time_origin))
		effective_mark_denominator = float(mark_denominator)
	relative_time = sorted_times - window_start
	if history_endpoint == "inclusive":
		outside_upper = relative_time > float(history_span) + tolerance
	else:
		outside_upper = relative_time >= float(history_span)
	outside_lower = relative_time < (0.0 if alignment_mode == "fixed_origin" else -tolerance)
	out_of_range = (outside_lower | outside_upper) & valid_sorted
	if bool(out_of_range.any().item()):
		bad_batch, bad_time = torch.where(out_of_range)
		batch_index = int(bad_batch[0].item())
		time_value = float(sorted_times[batch_index, int(bad_time[0].item())].item())
		raise ValueError(f"tPatch history timestamp {time_value:.12g} is outside the fixed history window")
	patch_index = torch.floor(relative_time.clamp_min(0.0) / float(patch_width)).long()
	if history_endpoint == "inclusive":
		patch_index = torch.where(
			relative_time >= float(history_span) - tolerance,
			torch.full_like(patch_index, int(patch_count) - 1),
			patch_index,
		)
	invalid_patch = ((patch_index < 0) | (patch_index >= int(patch_count))) & valid_sorted
	if bool(invalid_patch.any().item()):
		raise ValueError("tPatch physical packing produced an invalid patch index")
	expected_mark = relative_time / effective_mark_denominator
	mark_mismatch = (~torch.isclose(sorted_mark[:, :, 0], expected_mark, rtol=1e-5, atol=1e-5)) & valid_sorted
	if bool(mark_mismatch.any().item()):
		raise ValueError("tPatch reference_x_mark does not match fixed-window time")
	packed_len = int(patch_count) * int(event_capacity)
	packed_x = torch.zeros(batch_size, packed_len, input_dim, device=x.device, dtype=x.dtype)
	packed_mark = torch.zeros(batch_size, packed_len, 1, device=x_mark.device, dtype=x_mark.dtype)
	packed_mask = torch.zeros(batch_size, packed_len, input_dim, device=x_mask.device, dtype=x_mask.dtype)
	patch_counts = torch.zeros(batch_size, int(patch_count), device=patch_index.device, dtype=torch.long)
	patch_counts.scatter_add_(1, patch_index.clamp(0, int(patch_count) - 1), valid_sorted.long())
	capacity_overflow = patch_counts > int(event_capacity)
	if bool(capacity_overflow.any().item()):
		bad_batch, bad_patch = torch.where(capacity_overflow)
		raise ValueError(
			f"tPatch batch item {int(bad_batch[0].item())} patch {int(bad_patch[0].item())} "
			f"exceeds configured event capacity {int(event_capacity)}"
		)
	assigned = torch.zeros_like(valid_sorted)
	for current_patch in range(int(patch_count)):
		in_patch = valid_sorted & (patch_index == current_patch)
		position_in_patch = torch.cumsum(in_patch.long(), dim=1) - 1
		batch_indices, time_indices = torch.where(in_patch)
		if batch_indices.numel() == 0:
			continue
		destination = current_patch * int(event_capacity) + position_in_patch[batch_indices, time_indices]
		packed_x[batch_indices.to(x.device), destination.to(x.device)] = sorted_x[
			batch_indices.to(x.device), time_indices.to(x.device)
		]
		packed_mark[batch_indices.to(x_mark.device), destination.to(x_mark.device)] = sorted_mark[
			batch_indices.to(x_mark.device), time_indices.to(x_mark.device)
		]
		packed_mask[batch_indices.to(x_mask.device), destination.to(x_mask.device)] = sorted_mask[
			batch_indices.to(x_mask.device), time_indices.to(x_mask.device)
		]
		assigned |= in_patch
	if not bool(torch.equal(assigned, valid_sorted)):
		raise RuntimeError("tPatch physical packing did not assign every timestamp row exactly once")
	return packed_x, packed_mark, packed_mask


def _query_schedule_mask(batch: Dict[str, torch.Tensor], y_dummy: torch.Tensor) -> torch.Tensor:
	if "target_valid_mask" not in batch:
		raise KeyError("query schedule masking requires batch['target_valid_mask']")
	valid = torch.nan_to_num(batch["target_valid_mask"]).float().clamp(0.0, 1.0)
	if valid.dim() != 2 or valid.shape[0] != y_dummy.shape[0]:
		raise ValueError("target_valid_mask must have shape [B,Q]")
	if valid.shape[1] > y_dummy.shape[1]:
		raise ValueError("target_valid_mask is longer than the configured query tensor")
	if valid.shape[1] < y_dummy.shape[1]:
		valid = torch.cat(
			[
				valid,
				torch.zeros(
					valid.shape[0], y_dummy.shape[1] - valid.shape[1], device=valid.device, dtype=valid.dtype
				),
			],
			dim=1,
		)
	return valid.to(device=y_dummy.device, dtype=y_dummy.dtype).unsqueeze(-1).expand_as(y_dummy)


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


def irregular_hyperparams(
	method: str,
	input_dim: int,
	seq_len_max_irr: int,
	pred_len: int,
	batch_size: int,
	learning_rate: float,
	time_mark_scale: float = 24.0,
	tiny: bool = False,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> Dict[str, object]:
	d_model = 16 if tiny else 128
	common: Dict[str, object] = {
		"task_name": "short_term_forecast",
		"model_name": method,
		"features": "M",
		"seq_len": int(seq_len_max_irr),
		"label_len": 0,
		"pred_len": int(pred_len),
		"seq_len_max_irr": int(seq_len_max_irr),
		"pred_len_max_irr": int(pred_len),
		"enc_in": int(input_dim),
		"dec_in": int(input_dim),
		"c_out": int(input_dim),
		"batch_size": int(batch_size),
		"learning_rate": float(learning_rate),
		"time_mark_scale": float(time_mark_scale),
		"n_classes": 2,
		"d_model": d_model,
		"n_heads": 2 if tiny else 8,
		"n_layers": 1,
		"dropout": 0.05,
		"patch_len": 4 if tiny else 12,
		"node_dim": 4 if tiny else 10,
		"tpatchgnn_te_dim": 4 if tiny else 10,
		"cru_num_basis": 4 if tiny else 15,
		"cru_bandwidth": 3,
		"cru_ts": 1.0,
		"apn_te_dim": 4 if tiny else 32,
		"apn_npatch": 4 if tiny else 16,
		"apn_patch_size": 4.0 if tiny else 16.0,
		"apn_nlayer": 1 if tiny else 2,
		"apn_attn_heads": 2 if tiny else 8,
	}
	if reference_spec is not None:
		common.update(reference_spec.as_hyperparams())
	if method == "APN":
		common.update(
			{
				"d_model": 12 if tiny else 24,
				"dropout": 0.1,
				"apn_npatch": 4 if tiny else 20,
				"apn_te_dim": 4 if tiny else 8,
				"apn_nlayer": 1 if tiny else 2,
				"apn_attn_heads": 2 if tiny else 8,
			}
		)
	elif method == "CRU":
		common.update({"d_model": 8 if tiny else 20, "cru_num_basis": 4 if tiny else 20, "cru_bandwidth": 3 if tiny else 10, "cru_ts": 0.2})
	elif method == "GraFITi":
		common.update({"d_model": 16 if tiny else 128, "n_layers": 1 if tiny else 2, "n_heads": 2 if tiny else 4})
	elif method == "tPatchGNN":
		if reference_spec is not None and reference_spec.tpatch_physical_patch_width is not None:
			legacy_patch_len = 2 if tiny else 6
			patch_len = int(round(float(reference_spec.tpatch_physical_patch_width)))
			physical_seq_len = int(round(float(reference_spec.history_span)))
			packed_seq_len = int(reference_spec.tpatch_history_patch_count) * int(reference_spec.tpatch_event_capacity)
			common.update(
				{
					"patch_len": patch_len,
					"seq_len": physical_seq_len,
					"seq_len_max_irr": packed_seq_len,
					"n_patch": int(reference_spec.tpatch_history_patch_count),
					"tpatch_history_order_protocol": "physical_time_ascending_v1",
					"tpatch_parameterization_changed": True,
					"tpatch_legacy_event_count_patch_len": legacy_patch_len,
					"tpatch_legacy_event_count_patch_count": (
						_next_multiple(seq_len_max_irr, legacy_patch_len) // legacy_patch_len
					),
					"n_heads": 1,
					"tpatchgnn_te_dim": 4 if tiny else 10,
					"node_dim": 4 if tiny else 10,
				}
			)
		else:
			patch_len = 2 if tiny else 6
			common.update(
				{
					"patch_len": patch_len,
					"seq_len": _next_multiple(seq_len_max_irr, patch_len),
					"seq_len_max_irr": _next_multiple(seq_len_max_irr, patch_len),
					"n_heads": 1,
					"tpatchgnn_te_dim": 4 if tiny else 10,
					"node_dim": 4 if tiny else 10,
				}
			)
	elif method == "GRU_D":
		common.update({"seq_len": int(seq_len_max_irr), "seq_len_max_irr": int(seq_len_max_irr)})
	else:
		raise ValueError(f"unsupported irregular method: {method}")
	return common


class IrregularBackboneAdapter(nn.Module):
	def __init__(self, method: str, model: nn.Module, config: SimpleNamespace) -> None:
		super().__init__()
		if method not in IRREGULAR_METHODS:
			raise ValueError(f"unsupported irregular method: {method}")
		self.method = method
		self.model = model
		self.config = config

	def _canonical_inputs(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		x = torch.nan_to_num(batch["x"]).float()
		mask_key = "mask" if "mask" in batch else "x_mask"
		x_mask = torch.nan_to_num(batch[mask_key]).float().clamp(0.0, 1.0)
		y = torch.nan_to_num(batch["target"]).float()
		scale = float(getattr(self.config, "time_mark_scale", 24.0))
		use_reference_time = bool(getattr(self.config, "reference_time_mode", ""))
		if use_reference_time:
			for key in ("reference_x_mark", "reference_y_mark"):
				if key not in batch:
					raise KeyError(f"{self.method} reference adapter requires batch[{key!r}]")
			x_mark = _batch_mark(batch, "reference_x_mark", "times", scale)
			y_mark = _batch_mark(batch, "reference_y_mark", "target_times", scale)
		else:
			x_mark = _batch_mark(batch, "x_mark", "times", scale)
			y_mark = _batch_mark(batch, "y_mark", "target_times", scale)
		target_len = int(self.config.seq_len_max_irr)
		physical_patch_width = getattr(self.config, "tpatch_physical_patch_width", None)
		if self.method == "tPatchGNN" and physical_patch_width is not None:
			prediction_span_value = getattr(self.config, "reference_prediction_span", None)
			x, x_mark, x_mask = _pack_tpatch_physical_history(
				batch=batch,
				x=x,
				x_mark=x_mark,
				x_mask=x_mask,
				history_span=float(self.config.reference_history_span),
				prediction_span=(
					None if prediction_span_value is None else float(prediction_span_value)
				),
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
			if x.shape[1] != target_len:
				raise ValueError("tPatch packed history length does not match seq_len_max_irr")
		else:
			x, x_mark, x_mask = _pad_time_history(x, x_mark, x_mask, target_len=target_len)
		true = torch.nan_to_num(batch["target"]).float()
		return x, x_mark, x_mask, y, y_mark, true

	def _pad_future_queries(
		self,
		y: torch.Tensor,
		y_mark: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor, int]:
		query_len = int(y.shape[1])
		target_len = int(getattr(self.config, "pred_len_max_irr", None) or getattr(self.config, "pred_len", query_len))
		if query_len > target_len:
			raise ValueError(f"{self.method} query length {query_len} exceeds configured pred_len {target_len}")
		if query_len == target_len:
			return y, y_mark, query_len
		pad_len = target_len - query_len
		y = torch.cat([y, torch.zeros(y.shape[0], pad_len, y.shape[2], device=y.device, dtype=y.dtype)], dim=1)
		y_mark = torch.cat([y_mark, torch.zeros(y_mark.shape[0], pad_len, y_mark.shape[2], device=y_mark.device, dtype=y_mark.dtype)], dim=1)
		return y, y_mark, query_len

	def _forward_grud(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y, y_mark, query_len = self._pad_future_queries(y, y_mark)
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
		target_start = int(x.shape[1])
		return reconstruction[:, target_start : target_start + query_len, :]

	def _forward_reference_model(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		x, x_mark, x_mask, y, y_mark, _ = self._canonical_inputs(batch)
		y, y_mark, query_len = self._pad_future_queries(y, y_mark)
		y_dummy = torch.zeros_like(y)
		if self.method == "tPatchGNN":
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(x=x, x_mark=x_mark, x_mask=x_mask, y=y_dummy, y_mark=y_mark, y_mask=y_mask_for_forward)
		elif self.method == "CRU":
			time_observed = x_mask.amax(dim=-1, keepdim=True).expand_as(x_mask)
			y_mask_for_forward = torch.zeros_like(y_dummy)
			with _suppress_cru_reference_assertion_prints(True):
				output = self.model(x=x, x_mark=x_mark, x_mask=time_observed, y=y_dummy, y_mark=y_mark, y_mask=y_mask_for_forward)
		elif self.method == "GraFITi":
			if bool(getattr(self.config, "use_query_schedule_mask", False)):
				query_mask = _query_schedule_mask(batch, y_dummy)
			else:
				query_mask = torch.ones_like(y_dummy)
			output = self.model(x=x, x_mark=x_mark, x_mask=x_mask, y=y_dummy, y_mark=y_mark, y_mask=query_mask, exp_stage="test")
		else:
			y_mask_for_forward = torch.zeros_like(y_dummy)
			output = self.model(x=x, x_mark=x_mark, x_mask=x_mask, y=y_dummy, y_mark=y_mark, y_mask=y_mask_for_forward)
		if not isinstance(output, dict) or "pred" not in output:
			raise TypeError(f"{self.method} forward must return a dict containing pred")
		pred = torch.nan_to_num(output["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
		if pred.dim() != 3 or pred.shape[1] < query_len:
			raise ValueError(f"{self.method} pred must have shape [B, >=Q, D]")
		return pred[:, :query_len, :]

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
		return {"pred": pred, "true": true, "mask": mask}


def build_irregular_adapter(
	method: str,
	protocol: Optional[object] = None,
	history_span_hours: Optional[float] = None,
	pred_len: Optional[int] = None,
	batch_size: int = 32,
	learning_rate: float = 1e-3,
	device: torch.device = torch.device("cpu"),
	tiny: bool = False,
	input_dim: Optional[int] = None,
	seq_len_max_irr: Optional[int] = None,
	time_mark_scale: Optional[float] = None,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> tuple[IrregularBackboneAdapter, Dict[str, object]]:
	if protocol is None and input_dim is None:
		raise ValueError("protocol or input_dim is required")
	if input_dim is None:
		input_dim = int(getattr(protocol, "input_dim"))
	if pred_len is None:
		if protocol is None or not hasattr(protocol, "pred_len_max_irr"):
			raise ValueError("pred_len is required")
		pred_len = int(getattr(protocol, "pred_len_max_irr"))
	seq_len = _seq_len_from_protocol(protocol, history_span_hours, seq_len_max_irr)
	if time_mark_scale is None:
		time_mark_scale = float(getattr(protocol, "time_scale", getattr(protocol, "time_scale_ms", 24.0))) if protocol is not None else 24.0
	hyperparams = irregular_hyperparams(
		method=method,
		input_dim=int(input_dim),
		seq_len_max_irr=seq_len,
		pred_len=int(pred_len),
		batch_size=batch_size,
		learning_rate=learning_rate,
		time_mark_scale=float(time_mark_scale),
		tiny=tiny,
		reference_spec=reference_spec,
	)
	config = SimpleNamespace(**hyperparams)
	model_class = import_apn_model_class(method)
	with _cpu_safe_tpatch_cuda_init(enabled=method == "tPatchGNN" and device.type == "cpu"):
		model = model_class(config)
	adapter = IrregularBackboneAdapter(method=method, model=model, config=config).to(device=device)
	return adapter, hyperparams


def _per_sample_masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
	residual = (prediction - target) * mask
	numerator = residual.square().sum(dim=(1, 2))
	denominator = mask.sum(dim=(1, 2)).clamp_min(1.0)
	return numerator / denominator


def _compute_source_prediction_error(
	prediction: torch.Tensor,
	target: torch.Tensor,
	target_mask: torch.Tensor,
	target_valid_mask: torch.Tensor,
) -> torch.Tensor:
	effective_mask = torch.nan_to_num(target_mask * target_valid_mask.unsqueeze(-1)).float().clamp(0.0, 1.0)
	return _per_sample_masked_mse(
		torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0),
		torch.nan_to_num(target.float(), nan=0.0, posinf=0.0, neginf=0.0),
		effective_mask,
	)


def _pad_tensor_right(value: torch.Tensor, target_len: int) -> torch.Tensor:
	current_len = value.shape[1]
	if current_len > target_len:
		raise ValueError(f"history length {current_len} exceeds configured seq_len {target_len}")
	if current_len == target_len:
		return value.clone()
	pad_shape = list(value.shape)
	pad_shape[1] = target_len - current_len
	padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
	return torch.cat([value, padding], dim=1)


def _adapter_batch_for_under_cali(batch: Dict[str, torch.Tensor], seq_len: int) -> Dict[str, torch.Tensor]:
	if seq_len <= 0:
		raise ValueError("seq_len must be positive")
	history_length = batch["history_length"].long()
	if int(history_length.max().item()) > int(seq_len):
		raise ValueError(f"history_length exceeds configured seq_len {seq_len}")
	output: Dict[str, torch.Tensor] = {}
	history_keys = {
		"x",
		"mask",
		"x_mask",
		"age_since_observed",
		"dt",
		"times",
		"x_mark",
		"reference_x_mark",
		"local_times",
		"global_times",
	}
	for key, value in batch.items():
		if not isinstance(value, torch.Tensor):
			continue
		if key in history_keys:
			output[key] = _pad_tensor_right(value, seq_len)
		else:
			output[key] = value.clone()
	valid = torch.arange(seq_len, device=history_length.device).unsqueeze(0) < history_length.unsqueeze(1)
	for key in ("x", "mask", "x_mask", "age_since_observed", "x_mark", "reference_x_mark"):
		if key in output:
			valid_typed = valid.to(device=output[key].device, dtype=output[key].dtype).unsqueeze(-1)
			output[key] = torch.nan_to_num(output[key]).float() * valid_typed
	for key in ("dt", "times", "local_times", "global_times"):
		if key in output:
			valid_typed = valid.to(device=output[key].device, dtype=output[key].dtype)
			output[key] = torch.nan_to_num(output[key]).float() * valid_typed
	for key in ("mask", "x_mask"):
		if key in output:
			output[key] = output[key].clamp(0.0, 1.0)
	return output


def _pad_future_tensor(value: torch.Tensor, target_len: int) -> torch.Tensor:
	current_len = value.shape[1]
	if current_len > target_len:
		raise ValueError(f"future length {current_len} exceeds configured pred_len {target_len}")
	if current_len == target_len:
		return value.clone()
	pad_shape = list(value.shape)
	pad_shape[1] = target_len - current_len
	padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
	return torch.cat([value, padding], dim=1)


class UnderCaliIrregularAdapter(nn.Module):
	def __init__(
		self,
		method: str,
		source: IrregularBackboneAdapter,
		uncertainty_estimator: nn.Module,
		calibration: nn.Module,
		config: SimpleNamespace,
		device: torch.device,
	) -> None:
		super().__init__()
		if method not in UNDER_CALI_IRREGULAR_METHODS:
			raise ValueError(f"unsupported Under-Cali irregular method: {method}")
		self.method = method
		self.backbone = method.replace("UnderCali-", "")
		if self.backbone not in {"GRU_D", "GraFITi", "tPatchGNN"}:
			raise ValueError(f"unsupported Under-Cali source: {self.backbone}")
		self.source = source
		self.uncertainty_estimator = uncertainty_estimator
		self.adaptive_GDC_calibration = calibration
		self.config = config
		self.device = device
		for parameter in self.source.parameters():
			parameter.requires_grad_(False)
		self.source.eval()
		self.reliable_expert_optimizer = torch.optim.Adam(self.adaptive_GDC_calibration.expert_reliable.parameters(), lr=float(config.adapt_lr))
		self.unreliable_expert_optimizer = torch.optim.Adam(self.adaptive_GDC_calibration.expert_unreliable.parameters(), lr=float(config.adapt_lr) * 0.5)
		self.ue_optimizer = torch.optim.Adam(self.uncertainty_estimator.parameters(), lr=float(config.ue_adapt_lr))
		self._trg_ema_alpha = float(getattr(config, "_ema_alpha_trigger", 0.25))
		self._trg_std_k = float(getattr(config, "_std_k_trigger", 0.75))
		self._trg_ema_mean: Optional[float] = None
		self._trg_ema_var: Optional[float] = None
		self.online_updates = 0

	def _prepare_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		return _adapter_batch_for_under_cali(batch, int(self.config.seq_len))

	def _history_valid_mask(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
		seq_len = batch["x"].shape[1]
		history_length = batch["history_length"].long().to(device=batch["x"].device)
		valid = torch.arange(seq_len, device=batch["x"].device).unsqueeze(0) < history_length.unsqueeze(1)
		return valid.to(dtype=batch["x"].dtype).unsqueeze(-1)

	def _calibrated_batch(self, batch: Dict[str, torch.Tensor], uncertainty: torch.Tensor) -> Dict[str, torch.Tensor]:
		calibrated_x, _, _ = self.adaptive_GDC_calibration.input_calibration(batch["x"], uncertainty)
		valid = self._history_valid_mask(batch)
		calibrated_x = torch.where(valid > 0.0, calibrated_x, torch.zeros_like(calibrated_x))
		calibrated_batch = dict(batch)
		calibrated_batch["x"] = calibrated_x
		return calibrated_batch

	def _source_output(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		self.source.eval()
		output = self.source(batch)
		if not isinstance(output, dict) or "pred" not in output:
			raise TypeError("Under-Cali source must return a dict containing pred")
		return output

	def _pad_prediction_for_output_calibration(self, prediction: torch.Tensor) -> tuple[torch.Tensor, int]:
		query_len = int(prediction.shape[1])
		padded = _pad_future_tensor(torch.nan_to_num(prediction.float(), nan=0.0, posinf=0.0, neginf=0.0), int(self.config.pred_len))
		return padded, query_len

	def _calibrate_expert_output(self, expert: nn.Module, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		padded, query_len = self._pad_prediction_for_output_calibration(prediction)
		calibrated_padded = torch.nan_to_num(expert.output_calibration(padded).float(), nan=0.0, posinf=0.0, neginf=0.0)
		return calibrated_padded[:, :query_len], calibrated_padded

	def _calibrate_adaptive_output(self, prediction: torch.Tensor, uncertainty: torch.Tensor) -> tuple[torch.Tensor, float]:
		padded, query_len = self._pad_prediction_for_output_calibration(prediction)
		calibrated_padded, threshold = self.adaptive_GDC_calibration.output_calibration(padded, uncertainty)
		calibrated_padded = torch.nan_to_num(calibrated_padded.float(), nan=0.0, posinf=0.0, neginf=0.0)
		return calibrated_padded[:, :query_len], threshold

	def _predict_with_uncertainty(self, batch: Dict[str, torch.Tensor]) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
		batch = self._prepare_batch(batch)
		with torch.no_grad():
			reliable_batch = dict(batch)
			reliable_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(batch["x"])
			reliable_x = torch.where(self._history_valid_mask(batch) > 0.0, reliable_x, torch.zeros_like(reliable_x))
			reliable_batch["x"] = reliable_x
			reliable_output = self._source_output(reliable_batch)
			_, reliable_pred_padded = self._calibrate_expert_output(self.adaptive_GDC_calibration.expert_reliable, reliable_output["pred"])
			uncertainty = self.uncertainty_estimator(batch["x"], reliable_pred_padded)
		calibrated_batch = self._calibrated_batch(batch, uncertainty)
		source_output = self._source_output(calibrated_batch)
		pred, _ = self._calibrate_adaptive_output(source_output["pred"], uncertainty)
		return {"pred": pred, "true": source_output["true"], "mask": source_output["mask"]}, uncertainty.detach()

	def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		output, _ = self._predict_with_uncertainty(batch)
		return output

	def predict_for_stream(
		self,
		batch: Dict[str, torch.Tensor],
	) -> tuple[Dict[str, torch.Tensor], "UnderCaliRoutingDecision"]:
		output, uncertainty = self._predict_with_uncertainty(batch)
		adaptation_trigger = self._should_trigger_adaptation(uncertainty)
		allocation_threshold = float(self.adaptive_GDC_calibration.get_adaptive_threshold())
		reliable_mask = (uncertainty < allocation_threshold).detach().cpu().bool().clone()
		decision = UnderCaliRoutingDecision(
			uncertainty=uncertainty.detach().cpu().clone(),
			reliable_mask=reliable_mask,
			adaptation_trigger=bool(adaptation_trigger),
			allocation_threshold=allocation_threshold,
		)
		return output, decision

	def _should_trigger_adaptation(self, uncertainty_scores: torch.Tensor) -> bool:
		u = uncertainty_scores.detach().cpu().flatten()
		avg = u.mean().item()
		var = u.var(unbiased=False).item()
		if self._trg_ema_mean is None:
			self._trg_ema_mean = avg
			self._trg_ema_var = var
		else:
			alpha = self._trg_ema_alpha
			self._trg_ema_mean = (1 - alpha) * self._trg_ema_mean + alpha * avg
			self._trg_ema_var = (1 - alpha) * float(self._trg_ema_var) + alpha * var
		ema_std = math.sqrt(max(float(self._trg_ema_var), 1e-12))
		threshold = float(self._trg_ema_mean) + self._trg_std_k * ema_std
		return (avg > threshold) or (u.max().item() > threshold)

	def _update_expert(self, expert: nn.Module, optimizer: torch.optim.Optimizer, batch: Dict[str, torch.Tensor], replay_mask: torch.Tensor) -> Optional[float]:
		if float(replay_mask.sum().item()) <= 0.0:
			return None
		batch = self._prepare_batch(_to_device(batch, self.device))
		replay_mask = replay_mask.to(device=self.device)
		expert.train()
		total = 0.0
		for _ in range(int(self.config.adapt_inner_steps)):
			optimizer.zero_grad(set_to_none=True)
			calibrated_x = expert.input_calibration(batch["x"])
			calibrated_x = torch.where(self._history_valid_mask(batch) > 0.0, calibrated_x, torch.zeros_like(calibrated_x))
			calibrated_batch = dict(batch)
			calibrated_batch["x"] = calibrated_x
			source_output = self._source_output(calibrated_batch)
			calibrated_pred, _ = self._calibrate_expert_output(expert, source_output["pred"])
			loss = masked_mse_loss(calibrated_pred, source_output["true"], replay_mask)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali expert update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(expert.parameters(), max_norm=1.0)
			optimizer.step()
			total += float(loss.detach().cpu().item())
		expert.eval()
		return total / float(self.config.adapt_inner_steps)

	def _update_uncertainty_estimator(self, batch: Dict[str, torch.Tensor], replay_mask: torch.Tensor) -> Optional[float]:
		if float(replay_mask.sum().item()) <= 0.0:
			return None
		batch = self._prepare_batch(_to_device(batch, self.device))
		replay_mask = replay_mask.to(device=self.device)
		total = 0.0
		self.uncertainty_estimator.train()
		for _ in range(int(self.config.adapt_inner_steps)):
			self.ue_optimizer.zero_grad(set_to_none=True)
			with torch.no_grad():
				reliable_batch = dict(batch)
				reliable_x = self.adaptive_GDC_calibration.expert_reliable.input_calibration(batch["x"])
				reliable_x = torch.where(self._history_valid_mask(batch) > 0.0, reliable_x, torch.zeros_like(reliable_x))
				reliable_batch["x"] = reliable_x
				source_output = self._source_output(reliable_batch)
				calibrated_pred, calibrated_pred_padded = self._calibrate_expert_output(self.adaptive_GDC_calibration.expert_reliable, source_output["pred"])
				true_errors = _per_sample_masked_mse(calibrated_pred, source_output["true"], replay_mask)
				denom = (self.uncertainty_estimator.error_max - self.uncertainty_estimator.error_min).clamp_min(1e-8)
				true_errors = ((true_errors - self.uncertainty_estimator.error_min) / denom).clamp(0.0, 1.0)
			estimated = self.uncertainty_estimator(batch["x"].detach(), calibrated_pred_padded.detach())
			loss = torch.nn.functional.l1_loss(estimated, true_errors)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali UE update produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(self.uncertainty_estimator.parameters(), max_norm=1.0)
			self.ue_optimizer.step()
			total += float(loss.detach().cpu().item())
		self.uncertainty_estimator.eval()
		return total / float(self.config.adapt_inner_steps)

	def adapt_with_routing_decision(
		self,
		batch: Dict[str, torch.Tensor],
		replay_mask: torch.Tensor,
		decision: "UnderCaliRoutingDecision",
	) -> bool:
		if not isinstance(decision, UnderCaliRoutingDecision):
			raise TypeError("decision must be an UnderCaliRoutingDecision")
		if not decision.adaptation_trigger:
			return False
		if decision.reliable_mask.numel() != 1:
			raise ValueError("strict streaming Under-Cali requires one routing decision per feedback")
		batch = _to_device(batch, self.device)
		replay_mask = replay_mask.to(device=self.device)
		use_reliable = bool(decision.reliable_mask.flatten()[0].item())
		if use_reliable:
			self._update_expert(self.adaptive_GDC_calibration.expert_reliable, self.reliable_expert_optimizer, batch, replay_mask)
			self._update_uncertainty_estimator(batch, replay_mask)
		else:
			self._update_expert(self.adaptive_GDC_calibration.expert_unreliable, self.unreliable_expert_optimizer, batch, replay_mask)
		self.online_updates += 1
		return True

def build_under_cali_irregular_adapter(
	method: str,
	source_state: Dict[str, torch.Tensor],
	ue_state: Dict[str, torch.Tensor],
	device: torch.device,
	adapt_lr: float,
	protocol: Optional[object] = None,
	history_span_hours: Optional[float] = None,
	pred_len: Optional[int] = None,
	input_dim: Optional[int] = None,
	seq_len_max_irr: Optional[int] = None,
	time_mark_scale: Optional[float] = None,
	tiny: bool = False,
	reference_spec: Optional[IrregularReferenceSpec] = None,
) -> tuple[UnderCaliIrregularAdapter, Dict[str, object]]:
	if method not in UNDER_CALI_IRREGULAR_METHODS:
		raise ValueError(f"unsupported Under-Cali irregular method: {method}")
	source_method = method.replace("UnderCali-", "")
	source, _ = build_irregular_adapter(
		method=source_method,
		protocol=protocol,
		history_span_hours=history_span_hours,
		pred_len=pred_len,
		batch_size=1,
		learning_rate=adapt_lr,
		device=device,
		tiny=tiny,
		input_dim=input_dim,
		seq_len_max_irr=seq_len_max_irr,
		time_mark_scale=time_mark_scale,
		reference_spec=reference_spec,
	)
	source.load_state_dict({key: value.to(device=device) for key, value in source_state.items()})
	classes = import_under_cali_classes()
	seq_len = int(source.config.seq_len_max_irr)
	input_dim_value = int(source.config.enc_in)
	pred_len_value = int(pred_len if pred_len is not None else source.config.pred_len_max_irr)
	config = SimpleNamespace(
		seq_len=seq_len,
		seq_len_max_irr=seq_len,
		pred_len=pred_len_value,
		pred_len_max_irr=pred_len_value,
		enc_in=input_dim_value,
		cali_hidden_dim=16 if tiny else 64,
		uncertainty_hidden_dim=16 if tiny else 128,
		cali_var_wise=True,
		adapt_lr=float(adapt_lr),
		ue_adapt_lr=float(adapt_lr) * 0.1,
		adapt_inner_steps=5,
		use_multi_gpu=False,
		_ema_alpha_trigger=0.25,
		_std_k_trigger=0.75,
		_ema_alpha_alloc=0.75,
		_std_k_alloc=0.25,
	)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=seq_len,
		pred_len=pred_len_value,
		enc_in=input_dim_value,
		hidden_dim=int(config.uncertainty_hidden_dim),
	).to(device=device)
	uncertainty_estimator.load_state_dict({key: value.to(device=device) for key, value in ue_state.items()})
	calibration = classes["AdaptiveGDC_Calibration"](
		seq_len=seq_len,
		pred_len=pred_len_value,
		n_var=input_dim_value,
		configs=config,
		hidden_dim=int(config.cali_hidden_dim),
		var_wise=True,
	).to(device=device)
	adapter = UnderCaliIrregularAdapter(
		method=method,
		source=source,
		uncertainty_estimator=uncertainty_estimator,
		calibration=calibration,
		config=config,
		device=device,
	).to(device=device)
	hyperparams = {
		"source": source_method,
		"calibrator": "Under-Cali AdaptiveGDC",
		"cali_hidden_dim": config.cali_hidden_dim,
		"uncertainty_hidden_dim": config.uncertainty_hidden_dim,
		"cali_var_wise": config.cali_var_wise,
		"adapt_inner_steps": config.adapt_inner_steps,
		"adapt_lr": float(adapt_lr),
		"ue_adapt_lr": float(config.ue_adapt_lr),
	}
	if reference_spec is not None:
		hyperparams["reference_adapter"] = reference_spec.as_hyperparams()
	return adapter, hyperparams


def evaluate_regular(
	adapter: nn.Module,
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
		for batch in tqdm(loader, desc=description, unit="batch", leave=False, disable=not show_progress):
			batch = _to_device(batch, device)
			output = adapter(batch)
			batch_mse, batch_mae, batch_count = masked_metric_sums(output["pred"], output["true"], output["mask"])
			mse_sum += batch_mse
			mae_sum += batch_mae
			count += batch_count
	denominator = max(count, 1)
	return {"mse": mse_sum / denominator, "mae": mae_sum / denominator, "num_eval": count}


def train_regular(
	adapter: nn.Module,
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
	optimizer = torch.optim.Adam(adapter.parameters(), lr=learning_rate)
	best_state = None
	best_val_mse = float("inf")
	stale_epochs = 0
	updates = 0
	epochs_trained = 0
	total_updates = len(train_loader) * epochs
	if train_steps is not None:
		total_updates = min(total_updates, train_steps)
	progress = tqdm(total=total_updates, desc=f"train {adapter.method}", unit="batch", leave=False, disable=not show_progress)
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
				torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
				optimizer.step()
				updates += 1
				progress.update(1)
			epochs_trained = epoch
			val_metrics = evaluate_regular(adapter, val_loader, device, description=f"val {adapter.method}", show_progress=False)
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


def collect_under_cali_ue_data(
	source: IrregularBackboneAdapter,
	loader: DataLoader,
	device: torch.device,
	seq_len: int,
	pred_len: int,
	max_batches: Optional[int],
	show_progress: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	source.eval()
	inputs: List[torch.Tensor] = []
	preds: List[torch.Tensor] = []
	errors: List[torch.Tensor] = []
	with torch.no_grad():
		for batch_index, batch in enumerate(tqdm(loader, desc=f"collect {source.method} Under-Cali UE", unit="batch", leave=False, disable=not show_progress)):
			if max_batches is not None and batch_index >= max_batches:
				break
			batch = _to_device(batch, device)
			padded = _adapter_batch_for_under_cali(batch, seq_len)
			output = source(padded)
			pred = torch.nan_to_num(output["pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
			inputs.append(padded["x"].detach().cpu())
			preds.append(_pad_future_tensor(pred, pred_len).detach().cpu())
			errors.append(_compute_source_prediction_error(pred, padded["target"], padded["target_mask"], padded["target_valid_mask"]).detach().cpu())
	if not inputs:
		raise RuntimeError("no data collected for Under-Cali uncertainty estimator")
	return torch.cat(inputs, dim=0), torch.cat(preds, dim=0), torch.cat(errors, dim=0)


def train_under_cali_uncertainty_estimator_from_loaders(
	source: IrregularBackboneAdapter,
	train_loader: DataLoader,
	val_loader: DataLoader,
	device: torch.device,
	seq_len: int,
	pred_len: int,
	input_dim: int,
	batch_size: int,
	uncertainty_lr: float,
	uncertainty_hidden_dim: int,
	epochs: int,
	patience: Optional[int],
	train_steps: Optional[int],
	show_progress: bool = True,
) -> tuple[Dict[str, torch.Tensor], Dict[str, object], int, int, float, int]:
	classes = import_under_cali_classes()
	for parameter in source.parameters():
		parameter.requires_grad_(False)
	source.eval()
	max_batches = train_steps if train_steps is not None else None
	train_x, train_pred, train_error = collect_under_cali_ue_data(source, train_loader, device, seq_len, pred_len, max_batches, show_progress)
	val_x, val_pred, val_error = collect_under_cali_ue_data(source, val_loader, device, seq_len, pred_len, max_batches, show_progress)
	error_min = train_error.min()
	error_max = train_error.max()
	train_error = ((train_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	val_error = ((val_error - error_min) / (error_max - error_min + 1e-8)).clamp(0.0, 1.0)
	uncertainty_estimator = classes["OfflineUncertaintyEstimator"](
		seq_len=seq_len,
		pred_len=pred_len,
		enc_in=input_dim,
		hidden_dim=uncertainty_hidden_dim,
	).to(device=device)
	uncertainty_estimator.error_min.data = error_min.to(device=device)
	uncertainty_estimator.error_max.data = error_max.to(device=device)
	parameter_count, trainable_parameter_count = _count_parameters(uncertainty_estimator)
	optimizer = torch.optim.Adam(uncertainty_estimator.parameters(), lr=uncertainty_lr)
	train_tensor_loader = DataLoader(torch.utils.data.TensorDataset(train_x, train_pred, train_error), batch_size=batch_size, shuffle=True)
	val_tensor_loader = DataLoader(torch.utils.data.TensorDataset(val_x, val_pred, val_error), batch_size=batch_size, shuffle=False)
	best_state: Optional[Dict[str, torch.Tensor]] = None
	best_val_loss = float("inf")
	stale_epochs = 0
	epochs_trained = 0
	for epoch in range(1, int(epochs) + 1):
		uncertainty_estimator.train()
		for x_batch, pred_batch, error_batch in train_tensor_loader:
			x_batch = x_batch.to(device=device)
			pred_batch = pred_batch.to(device=device)
			error_batch = error_batch.to(device=device)
			optimizer.zero_grad(set_to_none=True)
			estimated = uncertainty_estimator(x_batch, pred_batch)
			loss = torch.nn.functional.l1_loss(estimated, error_batch)
			if not torch.isfinite(loss):
				raise FloatingPointError("Under-Cali UE offline training produced non-finite loss")
			loss.backward()
			torch.nn.utils.clip_grad_norm_(uncertainty_estimator.parameters(), max_norm=1.0)
			optimizer.step()
		epochs_trained = epoch
		uncertainty_estimator.eval()
		val_loss_sum = 0.0
		val_count = 0
		with torch.no_grad():
			for x_batch, pred_batch, error_batch in val_tensor_loader:
				x_batch = x_batch.to(device=device)
				pred_batch = pred_batch.to(device=device)
				error_batch = error_batch.to(device=device)
				estimated = uncertainty_estimator(x_batch, pred_batch)
				val_loss = torch.nn.functional.l1_loss(estimated, error_batch, reduction="sum")
				val_loss_sum += float(val_loss.detach().cpu().item())
				val_count += int(error_batch.numel())
		val_loss_mean = val_loss_sum / max(val_count, 1)
		if val_loss_mean < best_val_loss:
			best_val_loss = val_loss_mean
			best_state = {key: value.detach().cpu().clone() for key, value in uncertainty_estimator.state_dict().items()}
			stale_epochs = 0
		else:
			stale_epochs += 1
		if patience is not None and patience >= 0 and stale_epochs >= patience:
			break
	if best_state is None:
		raise RuntimeError("Under-Cali UE did not produce a valid best state")
	hyperparams = {
		"uncertainty_lr": float(uncertainty_lr),
		"uncertainty_hidden_dim": int(uncertainty_hidden_dim),
		"uncertainty_epochs": int(epochs),
		"uncertainty_patience": "" if patience is None else int(patience),
		"seq_len": int(seq_len),
		"pred_len": int(pred_len),
		"input_dim": int(input_dim),
		"error_target": "observed_target_masked_mse",
	}
	return best_state, hyperparams, parameter_count, trainable_parameter_count, float(best_val_loss), int(epochs_trained)


def _clone_batch_cpu(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
	return {key: value.detach().cpu().clone() for key, value in batch.items() if isinstance(value, torch.Tensor)}


@dataclass(frozen=True)
class UnderCaliRoutingDecision:
	uncertainty: torch.Tensor
	reliable_mask: torch.Tensor
	adaptation_trigger: bool
	allocation_threshold: float


@dataclass
class PendingRegularTarget:
	prediction_id: str
	label_available_time: float
	prediction: torch.Tensor
	true: torch.Tensor
	metric_mask: torch.Tensor
	replay_mask: torch.Tensor
	batch: Dict[str, torch.Tensor]
	routing_decision: Optional[UnderCaliRoutingDecision] = None


class RegularStreamingEvaluator:
	def __init__(self, adapter: nn.Module, device: torch.device, online_lr: Optional[float] = None) -> None:
		self.adapter = adapter
		self.device = device
		self.online_lr = online_lr
		self.optimizer = torch.optim.Adam(adapter.parameters(), lr=online_lr) if online_lr is not None else None
		self.pending: List[PendingRegularTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _record_feedback(self, record: PendingRegularTarget, allow_updates: bool) -> None:
		batch_mse, batch_mae, batch_count = masked_metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += batch_mse
		self.mae_sum += batch_mae
		self.count += batch_count
		self.feedback_steps += 1
		if not allow_updates or self.optimizer is None or record.replay_mask.sum().item() <= 0:
			return
		self.adapter.train()
		batch = _to_device(record.batch, self.device)
		replay_mask = record.replay_mask.to(device=self.device)
		self.optimizer.zero_grad(set_to_none=True)
		output = self.adapter(batch)
		loss = masked_mse_loss(output["pred"], output["true"], replay_mask)
		if not torch.isfinite(loss):
			raise FloatingPointError("online update produced non-finite loss")
		loss.backward()
		for name, parameter in self.adapter.named_parameters():
			if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
				raise FloatingPointError(f"online update produced non-finite gradient in {name}")
		torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=1.0)
		self.optimizer.step()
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
		reveal_feedback: bool = True,
	) -> None:
		batch = _to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output = self.adapter(batch)
		target_valid = batch["target_valid_mask"].detach().cpu()
		query_len = int(target_valid.sum(dim=1).max().item())
		if query_len <= 0:
			return
		current_time_tensor = batch.get("stream_time", batch["last_observed_time"])
		current_time = float(current_time_tensor[0].detach().cpu().item())
		target_times = batch["target_times"].detach().cpu()
		target_end_time = float(target_times[0, query_len - 1].item())
		if "label_available_stream_time" in batch:
			label_available_time = float(batch["label_available_stream_time"][0].detach().cpu().item())
		else:
			label_available_time = target_end_time + float(label_delay_time)
		metric_mask = output["mask"].detach().cpu()
		retained_query_mask = batch.get("target_retained_mask", target_valid).detach().cpu().unsqueeze(-1)
		replay_mask = metric_mask * retained_query_mask
		self.pending.append(
			PendingRegularTarget(
				prediction_id=prediction_id,
				label_available_time=label_available_time,
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=metric_mask,
				replay_mask=replay_mask,
				batch=_clone_batch_cpu(batch),
			)
		)
		self.prediction_steps += 1
		if reveal_feedback:
			self._reveal(current_time=current_time, allow_updates=True)

	def advance_time(self, current_time: float, allow_updates: bool = True) -> None:
		self._reveal(current_time=float(current_time), allow_updates=allow_updates)

	def end_stream(self, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending:
			raise RuntimeError(f"stream ended with {len(self.pending)} pending target(s)")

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


class UnderCaliStreamingEvaluator:
	def __init__(
		self,
		adapter: UnderCaliIrregularAdapter,
		device: torch.device,
		*,
		update_protocol: str,
	) -> None:
		if update_protocol != UNDER_CALI_UPDATE_PROTOCOL:
			raise ValueError("unsupported Under-Cali update protocol")
		self.adapter = adapter
		self.device = device
		self.update_protocol = update_protocol
		self.pending: List[PendingRegularTarget] = []
		self.mse_sum = 0.0
		self.mae_sum = 0.0
		self.count = 0
		self.prediction_steps = 0
		self.feedback_steps = 0
		self.online_updates = 0

	def _record_feedback(self, record: PendingRegularTarget, allow_updates: bool) -> None:
		batch_mse, batch_mae, batch_count = masked_metric_sums(record.prediction, record.true, record.metric_mask)
		self.mse_sum += batch_mse
		self.mae_sum += batch_mae
		self.count += batch_count
		self.feedback_steps += 1
		if not allow_updates or record.replay_mask.sum().item() <= 0:
			return
		if record.routing_decision is None:
			raise RuntimeError("delayed-feedback Under-Cali record is missing its prediction-time route")
		updated = self.adapter.adapt_with_routing_decision(
			record.batch,
			record.replay_mask,
			record.routing_decision,
		)
		if updated:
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
		reveal_feedback: bool = True,
	) -> None:
		batch = _to_device(batch, self.device)
		self.adapter.eval()
		with torch.no_grad():
			output, routing_decision = self.adapter.predict_for_stream(batch)
		target_valid = batch["target_valid_mask"].detach().cpu()
		query_len = int(target_valid.sum(dim=1).max().item())
		if query_len <= 0:
			return
		current_time_tensor = batch.get("stream_time", batch["last_observed_time"])
		current_time = float(current_time_tensor[0].detach().cpu().item())
		target_times = batch["target_times"].detach().cpu()
		target_end_time = float(target_times[0, query_len - 1].item())
		if "label_available_stream_time" in batch:
			label_available_time = float(batch["label_available_stream_time"][0].detach().cpu().item())
		else:
			label_available_time = target_end_time + float(label_delay_time)
		metric_mask = output["mask"].detach().cpu()
		retained_query_mask = batch.get("target_retained_mask", target_valid).detach().cpu().unsqueeze(-1)
		replay_mask = metric_mask * retained_query_mask
		self.pending.append(
			PendingRegularTarget(
				prediction_id=prediction_id,
				label_available_time=label_available_time,
				prediction=output["pred"].detach().cpu(),
				true=output["true"].detach().cpu(),
				metric_mask=metric_mask,
				replay_mask=replay_mask,
				batch=_clone_batch_cpu(batch),
				routing_decision=routing_decision,
			)
		)
		self.prediction_steps += 1
		if reveal_feedback:
			self._reveal(current_time=current_time, allow_updates=True)

	def advance_time(self, current_time: float, allow_updates: bool = True) -> None:
		self._reveal(current_time=float(current_time), allow_updates=allow_updates)

	def end_stream(self, require_pending_empty: bool = False) -> None:
		if require_pending_empty and self.pending:
			raise RuntimeError(f"stream ended with {len(self.pending)} pending target(s)")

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
