"""Append chatbot token and cost records to a CSV file."""

import csv
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Union


USAGE_FIELDS = (
    "session_id",
    "turn",
    "request_type",
    "timestamp_utc",
    "model",
    "estimated_input_tokens",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
    "total_tokens",
    "input_cost_usd",
    "cached_input_cost_usd",
    "cache_write_cost_usd",
    "output_cost_usd",
    "turn_cost_usd",
    "session_input_tokens",
    "session_output_tokens",
    "session_total_tokens",
    "session_cost_usd",
)

LEGACY_USAGE_FIELDS = tuple(
    field for field in USAGE_FIELDS if field != "request_type"
)


class UsageCsvLogger:
    """Write one usage row per API request."""

    def __init__(self, path: Optional[Union[str, Path]] = None) -> None:
        self.path = Path(path or os.getenv("USAGE_CSV_PATH", "usage.csv"))

    def append_turn(self, row: Dict[str, str]) -> None:
        missing_fields = set(USAGE_FIELDS) - row.keys()
        if missing_fields:
            raise ValueError(
                "Usage row is missing fields: " + ", ".join(sorted(missing_fields))
            )
        extra_fields = row.keys() - set(USAGE_FIELDS)
        if extra_fields:
            raise ValueError(
                "Usage row has unexpected fields: " + ", ".join(sorted(extra_fields))
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        if not write_header:
            with self.path.open(newline="", encoding="utf-8") as csv_file:
                existing_fields = csv.DictReader(csv_file).fieldnames
            if existing_fields == list(LEGACY_USAGE_FIELDS):
                self._upgrade_legacy_file()
            elif existing_fields != list(USAGE_FIELDS):
                raise ValueError(
                    f"Usage CSV at {self.path} has an unsupported header."
                )
        with self.path.open("a", newline="", encoding="utf-8") as csv_file:
            fieldnames: List[str] = list(USAGE_FIELDS)
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _upgrade_legacy_file(self) -> None:
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                newline="",
                encoding="utf-8",
                dir=self.path.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                fieldnames: List[str] = list(USAGE_FIELDS)
                writer = csv.DictWriter(temporary_file, fieldnames=fieldnames)
                writer.writeheader()
                with self.path.open(newline="", encoding="utf-8") as csv_file:
                    for row in csv.DictReader(csv_file):
                        legacy_row: Dict[str, str] = {
                            field: str(row.get(field) or "")
                            for field in LEGACY_USAGE_FIELDS
                        }
                        legacy_row["request_type"] = "chat"
                        writer.writerow(legacy_row)
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
