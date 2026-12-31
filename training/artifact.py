
"""Shared model artifact representation for ProjectAI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from self_built.model import Model

@dataclass
class ModelArtifact:
    """Bundle a trained model with its version and inference metadata."""

    model: Model
    model_version: str
    checkpoint_path: Path
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.model, Model):
            raise TypeError("model must be a ProjectAI Model.")

        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string.")

        if not isinstance(self.checkpoint_path, Path):
            raise TypeError("checkpoint_path must be a Path.")

        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary.")

    @property
    def task(self) -> str | None:
        """Return the task associated with this model, if available."""
        value = self.metadata.get("task")
        return value if isinstance(value, str) else None
