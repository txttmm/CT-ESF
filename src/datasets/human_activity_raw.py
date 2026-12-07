from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch


HUMAN_ACTIVITY_TAG_IDS: Sequence[str] = (
	"010-000-024-033",
	"010-000-030-096",
	"020-000-033-111",
	"020-000-032-221",
)


@dataclass
class HumanActivityRecord:
	record_id: str
	times: torch.Tensor
	values: torch.Tensor
	masks: torch.Tensor


def _empty_value_row(dtype: torch.dtype) -> torch.Tensor:
	return torch.zeros(len(HUMAN_ACTIVITY_TAG_IDS), 3, dtype=dtype)


def _empty_mask_row() -> torch.Tensor:
	return torch.zeros(len(HUMAN_ACTIVITY_TAG_IDS), 3, dtype=torch.bool)


def read_human_activity_records(
	raw_path: str | Path,
	dtype: torch.dtype = torch.float32,
) -> List[HumanActivityRecord]:
	path = Path(raw_path)
	if not path.exists():
		raise FileNotFoundError(f"HumanActivity raw file not found: {path}")

	tag_to_index = {tag_id: index for index, tag_id in enumerate(HUMAN_ACTIVITY_TAG_IDS)}
	records: List[HumanActivityRecord] = []
	current_record_id = ""
	first_timestamp = 0.0
	previous_time = -1
	times: List[int] = []
	values: List[torch.Tensor] = []
	masks: List[torch.Tensor] = []
	counts: List[torch.Tensor] = []

	def save_record() -> None:
		if not current_record_id:
			return
		records.append(
			HumanActivityRecord(
				record_id=current_record_id,
				times=torch.tensor(times, dtype=dtype),
				values=torch.stack(values).reshape(len(values), -1),
				masks=torch.stack(masks).reshape(len(masks), -1),
			)
		)

	with path.open(newline="", encoding="utf-8") as handle:
		for line_number, row in enumerate(csv.reader(handle), start=1):
			if len(row) != 8:
				raise ValueError(f"invalid HumanActivity row {line_number}: expected 8 columns, found {len(row)}")
			record_id, tag_id, timestamp_text, _, value_1, value_2, value_3, _ = row
			try:
				timestamp = float(timestamp_text)
				value = torch.tensor((float(value_1), float(value_2), float(value_3)), dtype=dtype)
			except ValueError as exc:
				raise ValueError(f"invalid numeric value in HumanActivity row {line_number}") from exc

			if record_id != current_record_id:
				save_record()
				current_record_id = record_id
				first_timestamp = timestamp
				previous_time = 0
				times = [0]
				values = [_empty_value_row(dtype)]
				masks = [_empty_mask_row()]
				counts = [torch.zeros(len(HUMAN_ACTIVITY_TAG_IDS), dtype=torch.long)]

			time = round((timestamp - first_timestamp) / 10**4)
			if time != previous_time:
				times.append(time)
				values.append(_empty_value_row(dtype))
				masks.append(_empty_mask_row())
				counts.append(torch.zeros(len(HUMAN_ACTIVITY_TAG_IDS), dtype=torch.long))
				previous_time = time

			if tag_id not in tag_to_index:
				raise ValueError(f"unexpected HumanActivity tag id in row {line_number}: {tag_id!r}")
			tag_index = tag_to_index[tag_id]
			count = int(counts[-1][tag_index].item())
			if count > 0:
				values[-1][tag_index] = (values[-1][tag_index] * count + value) / (count + 1)
			else:
				values[-1][tag_index] = value
			masks[-1][tag_index] = True
			counts[-1][tag_index] += 1

	save_record()
	if not records:
		raise ValueError(f"no HumanActivity records were loaded from {path}")
	return records
