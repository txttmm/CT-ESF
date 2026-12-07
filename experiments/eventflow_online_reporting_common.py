from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, MutableMapping, Sequence

from src.stream import PROFILE_FIELDS


def ordered_row(row: Mapping[str, object], fieldnames: Sequence[str]) -> dict[str, object]:
	return {field: row.get(field, "") for field in fieldnames}


def write_csv_rows(
	path: str | Path,
	rows: Iterable[Mapping[str, object]],
	fieldnames: Sequence[str],
) -> None:
	output_path = Path(path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
		writer.writeheader()
		for row in rows:
			writer.writerow(ordered_row(row, fieldnames))


def append_csv_row(
	path: str | Path,
	row: Mapping[str, object],
	fieldnames: Sequence[str],
) -> None:
	output_path = Path(path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	write_header = not output_path.exists()
	with output_path.open("a", newline="", encoding="utf-8") as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
		if write_header:
			writer.writeheader()
		writer.writerow(ordered_row(row, fieldnames))


def profile_field_values(source: Mapping[str, object]) -> dict[str, object]:
	return {field: source.get(field, "") for field in PROFILE_FIELDS}


def copy_profile_fields(
	row: MutableMapping[str, object],
	source: Mapping[str, object],
) -> MutableMapping[str, object]:
	row.update(profile_field_values(source))
	return row
