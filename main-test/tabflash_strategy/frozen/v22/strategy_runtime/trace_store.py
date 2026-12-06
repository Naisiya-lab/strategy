"""Append-only event snapshots and content-addressed request evidence per sample."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import uuid

from .storage import Objects, atomic_json, digest, immutable_json, read, safe_id, native_path


class TraceStore:
    def __init__(self, sample_dir):
        self.root = Path(sample_dir) / "evidence"
        self.objects = Objects(self.root / "objects")

    def pack(self, value):
        """Keep large data URLs once; preserve exact URL bytes for reconstruction."""
        if isinstance(value, dict):
            return {k: self.pack(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.pack(v) for v in value]
        if isinstance(value, str) and value.startswith("data:"):
            return {"__evidence_data_url__": self.objects.put(value)}
        return value

    def unpack(self, value):
        if isinstance(value, dict):
            if set(value) == {"__evidence_data_url__"}:
                return self.objects.get(value["__evidence_data_url__"])
            return {k: self.unpack(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.unpack(v) for v in value]
        return value

    def save_request(self, request):
        return self.objects.put(self.pack(request))

    def request(self, ref):
        return self.unpack(self.objects.get(ref))

    def record(self, kind, stage, role, data, *, logical_id=None, parents=(), event_id=None):
        payload = self.objects.put(data)
        # Repeated persistence of one attempt/status is idempotent, new attempts remain distinct.
        identity = {"kind": kind, "stage": stage, "role": role,
                    "logical_id": logical_id or uuid.uuid4().hex, "payload": payload,
                    "parents": sorted(set(parents))}
        eid = safe_id(event_id) if event_id else digest(identity)
        event = dict(identity, event_id=eid)
        path = Path(native_path(self.root / "events" / (eid + ".json")))
        if path.exists():
            existing = read(path)
            if any(existing.get(key) != value for key, value in event.items()):
                raise ValueError("Event identity conflict: " + eid)
            return eid
        event["recorded_at"] = datetime.now(timezone.utc).isoformat()
        immutable_json(path, event)
        # Derived navigation only: original events stay immutable.
        atomic_json(self.root / "latest.json", {"event_id": eid, "stage": stage})
        return eid

    def latest(self):
        path = self.root / "latest.json"
        return read(path)["event_id"] if path.exists() else None

    def attempt(self, record):
        return self.record("model_attempt", record["stage"], record["role"], record,
                           logical_id=record["attempt_id"], parents=record.get("input_event_ids", []))


def trace_enabled(cfg):
    return cfg.get("evidence", {}).get("enabled", True)
