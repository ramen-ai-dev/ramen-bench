"""Run directories and owner-only JSONL and text files.

Every run writes to ``<out>/<run_id>/``. The directory is created 0700 and every
file 0600. Known secret values are removed from every record before it is written.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..scrub import remove_secrets

RESULTS_FILE = "results.jsonl"
REPORT_JSONL = "report.jsonl"
REPORT_MD = "report.md"
MANIFEST_FILE = "manifest.json"


def new_run_id() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def _write_private(path: Path, data: str, *, append: bool) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to write through symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "a" if append else "w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        if hasattr(os, "fchmod"):
            with contextlib.suppress(OSError):
                os.fchmod(handle.fileno(), 0o600)
    if not hasattr(os, "fchmod"):
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)


class RunDir:
    """One run's output directory."""

    def __init__(self, path: Path, secrets: Iterable[str | None] = ()) -> None:
        self.path = path
        self._secrets = tuple(s for s in secrets if s)
        self._lock = threading.Lock()

    @classmethod
    def create(cls, out: str | os.PathLike[str], run_id: str, secrets: Iterable[str | None] = ()) -> RunDir:
        base = Path(out)
        if base.is_symlink():
            raise OSError(f"refusing to write run directory through symlink: {base}")
        base.mkdir(parents=True, exist_ok=True)
        path = base / run_id
        path.mkdir(mode=0o700)  # fails if the run id already exists
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700)
        return cls(path, secrets)

    def _clean(self, record: Mapping[str, Any]) -> Any:
        return remove_secrets(dict(record), self._secrets)

    def append_jsonl(self, name: str, record: Mapping[str, Any]) -> None:
        line = json.dumps(self._clean(record), sort_keys=True, default=str, ensure_ascii=False) + "\n"
        with self._lock:
            _write_private(self.path / name, line, append=True)

    def write_jsonl(self, name: str, records: Iterable[Mapping[str, Any]]) -> None:
        lines = "".join(
            json.dumps(self._clean(r), sort_keys=True, default=str, ensure_ascii=False) + "\n"
            for r in records
        )
        _write_private(self.path / name, lines, append=False)

    def write_json(self, name: str, document: Mapping[str, Any]) -> None:
        text = (
            json.dumps(self._clean(document), indent=2, sort_keys=True, default=str, ensure_ascii=False)
            + "\n"
        )
        _write_private(self.path / name, text, append=False)

    def write_text(self, name: str, text: str) -> None:
        cleaned = remove_secrets(text, self._secrets)
        _write_private(self.path / name, str(cleaned), append=False)


def read_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield every JSON object line; raise ``ValueError`` naming the first bad line."""
    with open(path, encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except ValueError as error:
                raise ValueError(f"line {number}: not valid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"line {number}: not a JSON object")
            yield value
