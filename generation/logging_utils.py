"""Structured request logging for observability."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.settings import settings


class RequestLogger:
    def __init__(self, logs_dir: Path | None = None):
        self.logs_dir = logs_dir or settings.logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.logs_dir / "requests.jsonl"

    def log(self, record: dict[str, Any]) -> None:
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


class TimedOperation:
    def __init__(self):
        self.timings: dict[str, float] = {}
        self._starts: dict[str, float] = {}

    def start(self, name: str) -> None:
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> None:
        if name in self._starts:
            self.timings[name] = round((time.perf_counter() - self._starts[name]) * 1000, 2)
