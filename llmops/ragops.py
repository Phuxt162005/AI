
"""RAG operations management for ProjectAI."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


INDEX_STATUSES = {"building", "ready", "failed", "archived"}
SEARCH_STRATEGIES = {"similarity", "hybrid"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


@dataclass(frozen=True)
class EmbeddingConfiguration:
    model_name: str
    dimension: int
    provider: str = "local"
    model_version: str = "1"

    def validate(self) -> None:
        _validate_text(self.model_name, "model_name")
        _validate_text(self.provider, "provider")
        _validate_text(self.model_version, "model_version")
        if not isinstance(self.dimension, int) or isinstance(self.dimension, bool) or self.dimension <= 0:
            raise ValueError("dimension must be a positive integer.")


@dataclass(frozen=True)
class RetrievalConfiguration:
    top_k: int = 5
    similarity_threshold: float = 0.0
    search_strategy: str = "similarity"
    metadata_filter: dict[str, Any] | None = None

    def validate(self) -> None:
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if (
            not isinstance(self.similarity_threshold, (int, float))
            or isinstance(self.similarity_threshold, bool)
            or not 0.0 <= self.similarity_threshold <= 1.0
        ):
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if self.search_strategy not in SEARCH_STRATEGIES:
            raise ValueError(f"Unsupported search strategy: {self.search_strategy}")
        if self.metadata_filter is not None and not isinstance(self.metadata_filter, dict):
            raise TypeError("metadata_filter must be a dictionary or None.")


@dataclass(frozen=True)
class RAGIndexVersion:
    index_id: str
    version: int
    dataset_name: str
    dataset_version: str
    embedding_configuration: dict[str, Any]
    status: str
    created_at: str
    updated_at: str
    record_count: int = 0
    error: str | None = None
    metadata: dict[str, Any] | None = None


class RAGOpsRegistry:
    """Track RAG index versions and their lifecycle."""

    def __init__(self, path: str | Path = "llmops/rag_registry.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"schema_version": 1, "indexes": {}})

    def _read(self) -> dict[str, Any]:
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("indexes"), dict):
            raise ValueError("Invalid RAG registry format.")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(data, file, indent=2, ensure_ascii=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _convert(record: dict[str, Any]) -> RAGIndexVersion:
        return RAGIndexVersion(**record)

    def create_index_version(
        self,
        *,
        index_id: str,
        dataset_name: str,
        dataset_version: str,
        embedding_configuration: EmbeddingConfiguration,
        metadata: dict[str, Any] | None = None,
    ) -> RAGIndexVersion:
        _validate_text(index_id, "index_id")
        _validate_text(dataset_name, "dataset_name")
        _validate_text(dataset_version, "dataset_version")
        if not isinstance(embedding_configuration, EmbeddingConfiguration):
            raise TypeError("embedding_configuration must be an EmbeddingConfiguration.")
        embedding_configuration.validate()
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None.")

        data = self._read()
        versions = data["indexes"].setdefault(index_id, {})
        version = max((int(item) for item in versions), default=0) + 1
        now = _utc_now()
        record = RAGIndexVersion(
            index_id=index_id,
            version=version,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            embedding_configuration=asdict(embedding_configuration),
            status="building",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        versions[str(version)] = asdict(record)
        self._write(data)
        return record

    def update_index_status(
        self,
        index_id: str,
        version: int,
        status: str,
        *,
        record_count: int | None = None,
        error: str | None = None,
    ) -> RAGIndexVersion:
        if status not in INDEX_STATUSES:
            raise ValueError(f"Invalid index status: {status}")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError("version must be a positive integer.")
        if record_count is not None and (
            not isinstance(record_count, int) or isinstance(record_count, bool) or record_count < 0
        ):
            raise ValueError("record_count must be a non-negative integer.")
        if error is not None:
            _validate_text(error, "error")

        data = self._read()
        record = data["indexes"].get(index_id, {}).get(str(version))
        if record is None:
            raise KeyError(f"Unknown RAG index: {index_id}@{version}")
        if record["status"] in {"failed", "archived"}:
            raise ValueError("Failed or archived index versions cannot be updated.")
        if record["status"] == "ready" and status == "building":
            raise ValueError("A ready index cannot return to building.")

        record["status"] = status
        record["updated_at"] = _utc_now()
        if record_count is not None:
            record["record_count"] = record_count
        if error is not None:
            record["error"] = error
        self._write(data)
        return self._convert(record)

    def get_index_version(self, index_id: str, version: int) -> RAGIndexVersion:
        record = self._read()["indexes"].get(index_id, {}).get(str(version))
        if record is None:
            raise KeyError(f"Unknown RAG index: {index_id}@{version}")
        return self._convert(record)

    def list_index_versions(self, index_id: str) -> list[RAGIndexVersion]:
        versions = self._read()["indexes"].get(index_id)
        if versions is None:
            raise KeyError(f"Unknown RAG index: {index_id}")
        return [
            self._convert(versions[key])
            for key in sorted(versions, key=int)
        ]
