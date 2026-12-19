"""Fail-closed provenance registry; loading a source does not grant any rights."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(frozen=True)
class Source:
    source_id: str
    name: str
    url: str
    declared_terms: str
    status: str
    attribution: str
    revision: str | None
    reviewed_by: str | None
    approved_scope: str | None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Source":
        fields = set(cls.__dataclass_fields__)
        if set(raw) != fields:
            raise ValueError("Registry record has missing or unexpected fields")
        for key in ("source_id", "name", "url", "declared_terms", "status", "attribution"):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f"Invalid source field: {key}")
        if not raw["url"].startswith("https://"):
            raise ValueError("Source URL must use HTTPS")
        if raw["status"] not in {"candidate", "blocked", "reviewed"}:
            raise ValueError("Invalid source status")
        for key in ("revision", "reviewed_by", "approved_scope"):
            if raw[key] is not None and (not isinstance(raw[key], str) or not raw[key].strip()):
                raise ValueError(f"Invalid review field: {key}")
        if raw["status"] == "reviewed" and not all(raw[k] for k in ("revision", "reviewed_by", "approved_scope")):
            raise ValueError("Reviewed sources require revision, reviewer and approved scope")
        return cls(**raw)

    @property
    def is_reviewed(self) -> bool:
        return self.status == "reviewed"


def load_sources(path: Path) -> dict[str, Source]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Source registry must contain a list")
    result = {}
    for record in raw:
        if not isinstance(record, dict):
            raise ValueError("Source record must be an object")
        source = Source.from_dict(record)
        if source.source_id in result:
            raise ValueError(f"Duplicate source ID: {source.source_id}")
        result[source.source_id] = source
    return result
