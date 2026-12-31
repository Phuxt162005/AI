
"""Version management for LLM prompts."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VARIABLE_PATTERN = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


@dataclass(frozen=True)
class PromptVersion:
    """Immutable record of a prompt version."""

    prompt_id: str
    name: str
    version: int
    template: str
    variables: tuple[str, ...]
    created_at: str
    metadata: dict[str, Any]


class PromptVersionRegistry:
    """Store and retrieve immutable prompt versions."""

    def __init__(
        self,
        path: str | Path = "llmops/prompt_registry.json",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"schema_version": 1, "prompts": {}})

    def _read(self) -> dict[str, Any]:
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict) or not isinstance(data.get("prompts"), dict):
            raise ValueError("Invalid prompt registry format.")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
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
    def _extract_variables(template: str) -> tuple[str, ...]:
        if not isinstance(template, str) or not template.strip():
            raise ValueError("template must be a non-empty string.")
        return tuple(dict.fromkeys(VARIABLE_PATTERN.findall(template)))

    @staticmethod
    def _to_prompt_version(record: dict[str, Any]) -> PromptVersion:
        record = dict(record)
        record["variables"] = tuple(record["variables"])
        return PromptVersion(**record)

    def create_version(
        self,
        prompt_id: str,
        name: str,
        template: str,
        *,
        variables: list[str] | tuple[str, ...] | None = None,
        metadata: dict[str, Any] | None = None,
        activate: bool = True,
    ) -> PromptVersion:
        """Create a new immutable version of an existing or new prompt."""
        _validate_text(prompt_id, "prompt_id")
        _validate_text(name, "name")
        if not isinstance(activate, bool):
            raise TypeError("activate must be a boolean.")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None.")

        detected = self._extract_variables(template)
        if variables is not None:
            if not isinstance(variables, (list, tuple)):
                raise TypeError("variables must be a list, tuple or None.")
            if any(not isinstance(item, str) or not item.strip() for item in variables):
                raise ValueError("Every variable must be a non-empty string.")
            declared = tuple(dict.fromkeys(item.strip() for item in variables))
            if set(declared) != set(detected):
                raise ValueError(
                    "Declared variables must exactly match template variables."
                )
            detected = declared

        data = self._read()
        prompt = data["prompts"].get(prompt_id)
        if prompt is None:
            prompt = {
                "name": name.strip(),
                "versions": {},
                "active_version": None,
            }
            data["prompts"][prompt_id] = prompt
        elif prompt["name"] != name.strip():
            raise ValueError("Prompt name cannot change between versions.")

        version = max(
            (int(value) for value in prompt["versions"]),
            default=0,
        ) + 1
        record = PromptVersion(
            prompt_id=prompt_id,
            name=name.strip(),
            version=version,
            template=template,
            variables=detected,
            created_at=_utc_now(),
            metadata={} if metadata is None else metadata,
        )
        prompt["versions"][str(version)] = asdict(record)
        if activate:
            prompt["active_version"] = version
        self._write(data)
        return record

    def get_version(self, prompt_id: str, version: int) -> PromptVersion:
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError("version must be a positive integer.")
        prompt = self._read()["prompts"].get(prompt_id)
        if prompt is None or str(version) not in prompt["versions"]:
            raise KeyError(f"Unknown prompt version: {prompt_id}@{version}")
        return self._to_prompt_version(prompt["versions"][str(version)])

    def get_active_version(self, prompt_id: str) -> PromptVersion:
        prompt = self._read()["prompts"].get(prompt_id)
        if prompt is None:
            raise KeyError(f"Unknown prompt: {prompt_id}")
        version = prompt["active_version"]
        if version is None:
            raise ValueError(f"Prompt has no active version: {prompt_id}")
        return self.get_version(prompt_id, version)

    def set_active_version(self, prompt_id: str, version: int) -> PromptVersion:
        """Change the active version without modifying version contents."""
        selected = self.get_version(prompt_id, version)
        data = self._read()
        data["prompts"][prompt_id]["active_version"] = version
        self._write(data)
        return selected

    def list_versions(self, prompt_id: str) -> list[PromptVersion]:
        prompt = self._read()["prompts"].get(prompt_id)
        if prompt is None:
            raise KeyError(f"Unknown prompt: {prompt_id}")
        versions = [
            self._to_prompt_version(record)
            for record in prompt["versions"].values()
        ]
        return sorted(versions, key=lambda item: item.version)

    def render(
        self,
        prompt_id: str,
        values: dict[str, Any],
        *,
        version: int | None = None,
    ) -> str:
        """Render a selected or active prompt using explicit variable values."""
        if not isinstance(values, dict):
            raise TypeError("values must be a dictionary.")

        prompt = (
            self.get_active_version(prompt_id)
            if version is None
            else self.get_version(prompt_id, version)
        )
        expected = set(prompt.variables)
        supplied = set(values)
        missing = expected - supplied
        extra = supplied - expected
        if missing:
            raise ValueError(f"Missing prompt variables: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected prompt variables: {sorted(extra)}")

        return VARIABLE_PATTERN.sub(
            lambda match: str(values[match.group(1)]),
            prompt.template,
        )
