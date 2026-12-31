"""Append chatbot token and cost records to a CSV file."""

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Union


USAGE_FIELDS = (
    "session_id",
    "turn",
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


class UsageCsvLogger:
    """Write one usage row per successful chatbot turn."""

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
        with self.path.open("a", newline="", encoding="utf-8") as csv_file:
            fieldnames: List[str] = list(USAGE_FIELDS)
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
