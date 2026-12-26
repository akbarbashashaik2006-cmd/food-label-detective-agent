"""
Agent-step logger for the Food Label Detective Agent.

Writes structured JSONL logs to ``data/logs/agent_log.jsonl`` — one
JSON object per line, one line per pipeline step.  This is a required
deliverable per the project brief.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.models import AgentStep


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_DIR = _PROJECT_ROOT / "data" / "logs"
_DEFAULT_LOG_FILE = _DEFAULT_LOG_DIR / "agent_log.jsonl"


# ─────────────────────────────────────────────
#  Logger
# ─────────────────────────────────────────────

class AgentLogger:
    """
    Append-only JSONL logger for agent pipeline steps.

    Usage::

        logger = AgentLogger()
        logger.log_step("lookup", input_data="barcode=123", output_data="found")
        logger.log_step("llm", input_data="...", output_data="...", model="llama3.1")
    """

    def __init__(self, log_file: Optional[str | Path] = None) -> None:
        self.log_file = Path(log_file) if log_file else _DEFAULT_LOG_FILE
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._steps: list[AgentStep] = []

    # ── public api ──────────────────────────

    def log_step(
        self,
        step: str,
        *,
        input_data: str = "",
        output_data: str = "",
        duration_ms: float = 0.0,
        model: str = "",
        confidence: float = 0.0,
        error: Optional[str] = None,
    ) -> AgentStep:
        """Create an ``AgentStep``, append it to memory, and flush to disk."""
        entry = AgentStep(
            timestamp=datetime.now().isoformat(),
            step=step,
            input_data=_truncate(input_data, 2000),
            output_data=_truncate(output_data, 2000),
            duration_ms=round(duration_ms, 2),
            model=model,
            confidence=confidence,
            error=error,
        )
        self._steps.append(entry)
        self._flush(entry)
        return entry

    def get_steps(self) -> list[AgentStep]:
        """Return all steps logged in this session (in-memory)."""
        return list(self._steps)

    def clear(self) -> None:
        """Reset in-memory step buffer (does **not** truncate the file)."""
        self._steps.clear()

    @property
    def step_count(self) -> int:
        return len(self._steps)

    # ── internals ───────────────────────────

    def _flush(self, entry: AgentStep) -> None:
        """Append a single JSONL line to the log file."""
        try:
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(entry.to_json() + "\n")
        except OSError:
            # Logging must never crash the pipeline
            pass


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def _truncate(text: str, max_len: int = 2000) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def read_log(log_file: Optional[str | Path] = None) -> list[dict]:
    """Read and parse the JSONL log file — useful for the eval harness."""
    path = Path(log_file) if log_file else _DEFAULT_LOG_FILE
    if not path.exists():
        return []
    entries: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries
