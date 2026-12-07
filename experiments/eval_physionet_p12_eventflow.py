from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from experiments.eventflow_apn_common import (
	OBSERVER_MODES,
	ResultRow,
	_build_eventflow_model,
	_finite_gradients,
	_gather_time_indexed,
	_project_model_parameters,
	_resolve_device,
	_sanitize_gradients,
	_set_seed,
	_to_device,
	evaluate_eventflow,
	eventflow_future_window_prediction as eventflow_p12_prediction,
	masked_metric_sums,
	masked_mse_loss,
	train_eventflow,
	DEFAULT_GATE_REG_WEIGHT,
)
from src.datasets import PhysionetP12EventFlowProtocol, load_physionet_p12_eventflow_protocol

DEFAULT_OBSERVER_DT_SCALE = 1.0
PROTOCOL_NAME = "physionet_p12_eventflow_v1"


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


def _aggregate_rows(rows: List[ResultRow]) -> List[ResultRow]:
	aggregates: List[ResultRow] = []
	for split in ("val", "test"):
		split_rows = [row for row in rows if row["row_type"] == "seed" and row["split"] == split]
		if not split_rows:
			continue
		for stat_name, reducer in (("mean", np.mean), ("std", np.std)):
			aggregates.append(
				{
					"row_type": stat_name,
					"method": "eventflow",
					"split": split,
					"seed": "",
					"mse": float(reducer([float(row["mse"]) for row in split_rows])),
					"mae": float(reducer([float(row["mae"]) for row in split_rows])),
					"num_eval": int(sum(int(row["num_eval"]) for row in split_rows)),
					"epochs_trained": "",
					"updates": "",
					"best_val_mse": "",
					"seq_len": split_rows[0]["seq_len"],
					"pred_len": split_rows[0]["pred_len"],
					"batch_size": split_rows[0]["batch_size"],
					"learning_rate": split_rows[0]["learning_rate"],
					"observer_dt_scale": split_rows[0]["observer_dt_scale"],
					"use_variable_age": split_rows[0]["use_variable_age"],
					"memory_context_mode": "last_state",
					"model_variant": "eventflow_last_memory",
					"observer_mode": split_rows[0]["observer_mode"],
				}
			)
	return aggregates


def _write_rows(path: str | Path, rows: Iterable[ResultRow]) -> None:
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = [
		"row_type",
		"method",
		"split",
		"seed",
		"mse",
		"mae",
		"num_eval",
		"epochs_trained",
		"updates",
		"best_val_mse",
		"seq_len",
		"pred_len",
		"batch_size",
		"learning_rate",
		"observer_dt_scale",
		"use_variable_age",
		"memory_context_mode",
		"model_variant",
		"observer_mode",
		"protocol",
		"time_adapter",
		"normalization",
		"history_rule",
		"query_rule",
		"hourly_aggregation",
		"value_filter",
		"feature_names",
		"input_dim",
		"time_encoder_scaled_periods",
		"time_encoder_period_hours",
		"time_encoder_local_gates",
		"time_encoder_global_gates",
		"time_encoder_gate_regularization",
		"gate_reg_weight",
		"adaptive_baseline_gate_init_bias",
		"prediction_output_init_scale",
		"diagnostics_csv",
	]
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def run_physionet_p12_eventflow_eval(
	raw_root: str | Path,
	seq_len: int = 36,
	pred_len: int = 3,
	batch_size: int = 32,
	epochs: int = 200,
	patience: Optional[int] = 10,
	num_seeds: int = 5,
	seed_start: int = 2024,
	learning_rate: float = 1e-3,
	device: str = "auto",
	save_results: str | Path = "outputs/tables/physionet_p12_eventflow_offline_v1_last_memory.csv",
	train_steps: Optional[int] = None,
	num_workers: int = 0,
	log_interval: int = 10,
	latent_dim: int = 24,
	token_dim: int = 24,
	memory_dim: int = 24,
	observer_hidden_dim: int = 48,
	tokenizer_hidden_dim: int = 64,
	head_hidden_dim: int = 48,
	expected_feature_dim: Optional[int] = None,
	observer_dt_scale: float = DEFAULT_OBSERVER_DT_SCALE,
	use_variable_age: bool = True,
	observer_mode: str = "ct",
	show_progress: bool = True,
	adaptive_baseline_gate_init_bias: float = 5.0,
	prediction_output_init_scale: float = 0.0,
	diagnostics_csv: Optional[str | Path] = None,
) -> List[ResultRow]:
	device_obj = _resolve_device(device)
	if device_obj.type != "cuda":
		raise RuntimeError(
			"EventFlow uses the Mamba2-backed EventMemory and requires CUDA. "
			"Run with --device cuda on a machine where torch.cuda.is_available() is true."
		)
	if observer_dt_scale <= 0.0:
		raise ValueError("observer_dt_scale must be positive")
	if observer_mode not in OBSERVER_MODES:
		raise ValueError(f"observer_mode must be one of: {', '.join(OBSERVER_MODES)}")
	if diagnostics_csv is not None:
		diagnostics_path = Path(diagnostics_csv)
		if diagnostics_path.exists():
			diagnostics_path.unlink()
	protocol = load_physionet_p12_eventflow_protocol(
		raw_root=raw_root,
		seq_len=seq_len,
		pred_len=pred_len,
		expected_feature_dim=expected_feature_dim,
	)
	print(
		f"Loaded EventFlow P12 protocol: train={len(protocol.train_ids)} val={len(protocol.val_ids)} "
		f"test={len(protocol.test_ids)} input_dim={protocol.input_dim} "
		f"seq_len_max_irr={protocol.seq_len_max_irr} pred_len_max_irr={protocol.pred_len_max_irr}",
		flush=True,
	)

	rows: List[ResultRow] = []
	seed_iter = tqdm(
		range(seed_start, seed_start + num_seeds),
		desc="seeds",
		unit="seed",
		dynamic_ncols=True,
		disable=not show_progress,
	)
	for seed in seed_iter:
		print(f"Starting seed={seed}", flush=True)
		_set_seed(seed)
		train_loader = _make_loader(
			protocol=protocol,
			split="train",
			batch_size=batch_size,
			shuffle=True,
			drop_last=True,
			seed=seed,
			num_workers=num_workers,
		)
		val_loader = _make_loader(
			protocol=protocol,
			split="val",
			batch_size=batch_size,
			shuffle=True,
			drop_last=True,
			seed=seed + 1,
			num_workers=num_workers,
		)
		test_loader = _make_loader(
			protocol=protocol,
			split="test",
			batch_size=batch_size,
			shuffle=False,
			drop_last=False,
			seed=seed + 2,
			num_workers=num_workers,
		)
		if len(train_loader) == 0:
			raise ValueError("train loader is empty; reduce batch_size or disable drop_last behavior")
		if len(val_loader) == 0:
			raise ValueError("val loader is empty; reduce batch_size or disable drop_last behavior")

		model = _build_eventflow_model(
			input_dim=protocol.input_dim,
			latent_dim=latent_dim,
			token_dim=token_dim,
			memory_dim=memory_dim,
			observer_hidden_dim=observer_hidden_dim,
			tokenizer_hidden_dim=tokenizer_hidden_dim,
			head_hidden_dim=head_hidden_dim,
			observer_dt_scale=observer_dt_scale,
			use_variable_age=use_variable_age,
			adaptive_baseline_gate_init_bias=adaptive_baseline_gate_init_bias,
			prediction_output_init_scale=prediction_output_init_scale,
			observer_mode=observer_mode,
		).to(device_obj)
		train_info = train_eventflow(
			model=model,
			train_loader=train_loader,
			val_loader=val_loader,
			device=device_obj,
			epochs=epochs,
			patience=patience,
			learning_rate=learning_rate,
			train_steps=train_steps,
			log_interval=log_interval,
			show_progress=show_progress,
			diagnostics_csv=diagnostics_csv,
			seed=seed,
			adaptive_baseline_gate_init_bias=adaptive_baseline_gate_init_bias,
			prediction_output_init_scale=prediction_output_init_scale,
		)
		for split, loader in (("val", val_loader), ("test", test_loader)):
			metrics = evaluate_eventflow(
				model,
				loader,
				device_obj,
				description=f"{split} seed={seed}",
				show_progress=show_progress,
			)
			row: ResultRow = {
				"row_type": "seed",
				"method": "eventflow",
				"split": split,
				"seed": seed,
				"mse": metrics["mse"],
				"mae": metrics["mae"],
				"num_eval": metrics["num_eval"],
				"epochs_trained": train_info["epochs_trained"],
				"updates": train_info["updates"],
				"best_val_mse": train_info["best_val_mse"],
				"seq_len": seq_len,
				"pred_len": pred_len,
				"batch_size": batch_size,
				"learning_rate": learning_rate,
				"observer_dt_scale": observer_dt_scale,
				"use_variable_age": int(use_variable_age),
				"memory_context_mode": model.memory_context_mode,
				"model_variant": model.model_variant,
				"observer_mode": observer_mode,
				"protocol": PROTOCOL_NAME,
				"time_adapter": "hours_since_admission_div_48",
				"normalization": "train_patient_zscore",
				"history_rule": "event_time_lt_seq_len_hours",
				"query_rule": "scheduled_future_observation_times_up_to_pred_len",
				"hourly_aggregation": "mean_with_final_bucket",
				"value_filter": "train_zscore_open_interval_neg5_pos5",
				"feature_names": json.dumps(protocol.feature_names),
				"input_dim": protocol.input_dim,
				"time_encoder_scaled_periods": json.dumps(model.time_encoder.scaled_periods.detach().cpu().tolist()),
				"time_encoder_period_hours": json.dumps((48.0 * model.time_encoder.scaled_periods).detach().cpu().tolist()),
				"time_encoder_local_gates": json.dumps(model.time_encoder.local_gates.detach().cpu().tolist()),
				"time_encoder_global_gates": json.dumps(model.time_encoder.global_gates.detach().cpu().tolist()),
				"time_encoder_gate_regularization": float(model.time_encoder.gate_regularization().detach().cpu()),
				"gate_reg_weight": DEFAULT_GATE_REG_WEIGHT,
				"adaptive_baseline_gate_init_bias": adaptive_baseline_gate_init_bias,
				"prediction_output_init_scale": prediction_output_init_scale,
				"diagnostics_csv": "" if diagnostics_csv is None else str(diagnostics_csv),
			}
			rows.append(row)
			print(
				f"seed={seed} split={split} mse={float(metrics['mse']):.6f} "
				f"mae={float(metrics['mae']):.6f} num_eval={int(metrics['num_eval'])}",
				flush=True,
			)

	all_rows = rows + _aggregate_rows(rows)
	_write_rows(save_results, all_rows)
	print(f"Saved results to {save_results}", flush=True)
	return all_rows


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Evaluate EventFlow on PhysioNet P12.")
	parser.add_argument("--raw-root", type=str, default="data/raw/physionet/files/challenge-2012/1.0.0")
	parser.add_argument("--seq-len", type=int, default=36)
	parser.add_argument("--pred-len", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--epochs", type=int, default=200)
	parser.add_argument("--patience", type=int, default=10, help="Use -1 to disable early stopping.")
	parser.add_argument("--num-seeds", type=int, default=5)
	parser.add_argument("--seed-start", type=int, default=2024)
	parser.add_argument("--learning-rate", type=float, default=1e-3)
	parser.add_argument("--device", type=str, default="auto")
	parser.add_argument(
		"--save-results",
		type=str,
		default="outputs/tables/physionet_p12_eventflow_offline_v1_last_memory.csv",
	)
	parser.add_argument("--diagnostics-csv", type=str, default=None)
	parser.add_argument("--train-steps", type=int, default=None)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--log-interval", type=int, default=10)
	parser.add_argument("--latent-dim", type=int, default=24)
	parser.add_argument("--token-dim", type=int, default=24)
	parser.add_argument("--memory-dim", type=int, default=24)
	parser.add_argument("--observer-hidden-dim", type=int, default=48)
	parser.add_argument("--tokenizer-hidden-dim", type=int, default=64)
	parser.add_argument("--head-hidden-dim", type=int, default=48)
	parser.add_argument("--expected-feature-dim", type=int, default=None)
	parser.add_argument("--adaptive-baseline-gate-init-bias", type=float, default=5.0)
	parser.add_argument("--prediction-output-init-scale", type=float, default=0.0)
	parser.add_argument(
		"--observer-dt-scale",
		type=float,
		default=DEFAULT_OBSERVER_DT_SCALE,
		help="Scale used by the CTSSM observer before applying continuous-time dynamics.",
	)
	parser.set_defaults(use_variable_age=True)
	parser.add_argument(
		"--use-variable-age",
		dest="use_variable_age",
		action="store_true",
		help="Use per-variable time-since-last-observed features.",
	)
	parser.add_argument(
		"--no-variable-age",
		dest="use_variable_age",
		action="store_false",
		help="Disable per-variable time-since-last-observed features.",
	)
	parser.add_argument(
		"--observer-mode",
		type=str,
		default="ct",
		choices=OBSERVER_MODES,
		help="Use full CT filtering ('ct') or no-CT observer ablation ('no_ct').",
	)
	parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
	return parser.parse_args()


def main() -> None:
	args = _parse_args()
	patience = None if args.patience < 0 else args.patience
	run_physionet_p12_eventflow_eval(
		raw_root=args.raw_root,
		seq_len=args.seq_len,
		pred_len=args.pred_len,
		batch_size=args.batch_size,
		epochs=args.epochs,
		patience=patience,
		num_seeds=args.num_seeds,
		seed_start=args.seed_start,
		learning_rate=args.learning_rate,
		device=args.device,
		save_results=args.save_results,
		train_steps=args.train_steps,
		num_workers=args.num_workers,
		log_interval=args.log_interval,
		latent_dim=args.latent_dim,
		token_dim=args.token_dim,
		memory_dim=args.memory_dim,
		observer_hidden_dim=args.observer_hidden_dim,
		tokenizer_hidden_dim=args.tokenizer_hidden_dim,
		head_hidden_dim=args.head_hidden_dim,
		expected_feature_dim=args.expected_feature_dim,
		observer_dt_scale=args.observer_dt_scale,
		use_variable_age=args.use_variable_age,
		observer_mode=args.observer_mode,
		show_progress=not args.no_progress,
		adaptive_baseline_gate_init_bias=args.adaptive_baseline_gate_init_bias,
		prediction_output_init_scale=args.prediction_output_init_scale,
		diagnostics_csv=args.diagnostics_csv,
	)


if __name__ == "__main__":
	main()
