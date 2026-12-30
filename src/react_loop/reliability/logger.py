"""
Structured JSONL Evidence Logger for Evo-Agent.

Persists reliability estimation results, controller decisions, paired regression
checks, and automated rollback events to `<output_dir>/reliability_records.jsonl`.
"""

import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, List


class EvidenceLogger:
    """Thread-safe JSONL audit logger for reliability & regression gate decisions."""

    DEFAULT_FILENAME = "reliability_records.jsonl"

    def __init__(self, output_dir: str, filename: str = DEFAULT_FILENAME):
        self.output_dir = output_dir
        self.log_path = os.path.join(output_dir, filename)
        self._lock = threading.Lock()

    def log_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Append one structured JSONL event record."""
        record = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            **payload,
        }
        try:
            with self._lock:
                os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def read_records(self) -> List[Dict[str, Any]]:
        """Read all logged JSONL records."""
        if not os.path.isfile(self.log_path):
            return []
        records: List[Dict[str, Any]] = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    records.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        return records

    def summarize(self) -> Dict[str, Any]:
        """Compute aggregate counts over reliability/controller/regression events."""
        records = self.read_records()
        counts: Dict[str, int] = {}
        decisions: Dict[str, int] = {}
        accepted = 0
        vetoed = 0
        rollbacks = 0

        for rec in records:
            et = rec.get("event_type", "unknown")
            counts[et] = counts.get(et, 0) + 1
            if et == "controller_decision":
                dec = rec.get("decision", "unknown")
                decisions[dec] = decisions.get(dec, 0) + 1
            elif et == "regression_gate":
                if rec.get("accepted"):
                    accepted += 1
                else:
                    vetoed += 1
                if rec.get("rollback_triggered"):
                    rollbacks += 1

        return {
            "total_records": len(records),
            "event_counts": counts,
            "controller_decisions": decisions,
            "regression_accepted": accepted,
            "regression_vetoed": vetoed,
            "rollbacks_triggered": rollbacks,
            "log_path": self.log_path,
        }
