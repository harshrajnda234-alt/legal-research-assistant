"""Typed access to settings.yaml.

Paths are resolved relative to the settings file so the application behaves
the same whether it is started from the project root or elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any

import yaml

ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str
    batch_size: int
    chunk_tokens: int
    chars_per_token: int


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    temperature: float
    timeout_seconds: float
    api_key_env: str | None = None


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int
    candidate_k: int
    rrf_k: int
    min_score: float
    min_similarity: float


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    database: Path
    reports_dir: Path
    registry: Path
    host: str
    port: int
    embeddings: EmbeddingSettings
    llm: LLMSettings
    retrieval: RetrievalSettings
    allow_registration: bool = False


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"settings.yaml: missing '{name}' section")
    return value


ALLOWED_TOP_LEVEL = {"app", "corpus", "embeddings", "llm", "retrieval"}
ALLOWED_FIELDS = {
    "app": {"database", "reports_dir", "host", "port", "allow_registration"},
    "corpus": {"registry"},
    "embeddings": {"model", "batch_size", "chunk_tokens", "chars_per_token"},
    "llm": {
        "base_url",
        "api_key",
        "model",
        "temperature",
        "timeout_seconds",
    },
    "retrieval": {"top_k", "candidate_k", "rrf_k", "min_score", "min_similarity"},
}


def _reject_unknown(raw: dict[str, Any]) -> None:
    unknown = sorted(set(raw) - ALLOWED_TOP_LEVEL)
    if unknown:
        raise ValueError(
            "settings.yaml: unknown top-level field(s): " + ", ".join(unknown)
        )
    for section_name, allowed in ALLOWED_FIELDS.items():
        section = raw.get(section_name)
        if not isinstance(section, dict):
            continue
        extra = sorted(set(section) - allowed)
        if extra:
            raise ValueError(
                "settings.yaml: unknown field(s) in "
                f"'{section_name}': " + ", ".join(extra)
            )


def _validate_url(value: str) -> str:
    if not re.match(r"^https?://[^\s/]+", value):
        raise ValueError(
            "settings.yaml: llm.base_url must be an http:// or https:// URL, "
            f"got {value!r}"
        )
    return value


def _positive(section: dict[str, Any], name: str, where: str) -> int:
    value = int(_required(section, name, where))
    if value <= 0:
        raise ValueError(
            f"settings.yaml: {where}.{name} must be greater than 0, got {value}"
        )
    return value


def _required(section: dict[str, Any], name: str, where: str) -> Any:
    if name not in section:
        raise ValueError(f"settings.yaml: missing '{where}.{name}'")
    return section[name]


def _expand_env(value: str) -> str:
    missing: list[str] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            missing.append(name)
            return ""
        return os.environ[name]

    expanded = ENV_VAR.sub(replace, value)
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise ValueError(f"settings.yaml references unset environment variable(s): {names}")
    return expanded


def _build_retrieval_settings(section: dict[str, Any]) -> RetrievalSettings:
    top_k = int(_required(section, "top_k", "retrieval"))
    candidate_k = int(_required(section, "candidate_k", "retrieval"))
    rrf_k = int(_required(section, "rrf_k", "retrieval"))
    min_score = float(_required(section, "min_score", "retrieval"))
    min_similarity = float(_required(section, "min_similarity", "retrieval"))
    for name, value in (("min_score", min_score), ("min_similarity", min_similarity)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"settings.yaml: retrieval.{name} must be between 0 and 1, got {value}"
            )
    return RetrievalSettings(
        top_k=top_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        min_score=min_score,
        min_similarity=min_similarity,
    )


def load_settings(path: Path | str = "settings.yaml") -> AppSettings:
    settings_path = Path(path).expanduser().resolve()
    if not settings_path.is_file():
        raise FileNotFoundError(
            f"{settings_path} not found; copy the supplied settings.yaml or pass --settings"
        )
    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("settings.yaml must contain a YAML mapping")

    root = settings_path.parent
    app = _section(raw, "app")
    corpus = _section(raw, "corpus")
    embeddings = _section(raw, "embeddings")
    llm = _section(raw, "llm")
    retrieval = _section(raw, "retrieval")
    _reject_unknown(raw)

    raw_api_key = str(_required(llm, "api_key", "llm"))
    key_env = ENV_VAR.findall(raw_api_key)
    llm_settings = LLMSettings(
        base_url=_validate_url(str(_required(llm, "base_url", "llm"))),
        api_key=_expand_env(raw_api_key),
        model=str(_required(llm, "model", "llm")),
        temperature=float(_required(llm, "temperature", "llm")),
        timeout_seconds=float(_required(llm, "timeout_seconds", "llm")),
        api_key_env=", ".join(sorted(set(key_env))) or None,
    )
    if llm_settings.temperature != 0:
        raise ValueError("settings.yaml: llm.temperature must be 0")
    if llm_settings.timeout_seconds <= 0:
        raise ValueError("settings.yaml: llm.timeout_seconds must be greater than 0")

    port = int(_required(app, "port", "app"))
    if not 1 <= port <= 65535:
        raise ValueError(f"settings.yaml: app.port must be 1-65535, got {port}")

    embedding_settings = EmbeddingSettings(
        model=str(_required(embeddings, "model", "embeddings")),
        batch_size=_positive(embeddings, "batch_size", "embeddings"),
        chunk_tokens=_positive(embeddings, "chunk_tokens", "embeddings"),
        chars_per_token=_positive(embeddings, "chars_per_token", "embeddings"),
    )
    retrieval_settings = _build_retrieval_settings(retrieval)
    for name in ("top_k", "candidate_k", "rrf_k"):
        if int(getattr(retrieval_settings, name)) <= 0:
            raise ValueError(
                f"settings.yaml: retrieval.{name} must be greater than 0"
            )
    if retrieval_settings.top_k > retrieval_settings.candidate_k:
        raise ValueError(
            "settings.yaml: retrieval.top_k must not exceed retrieval.candidate_k"
        )

    return AppSettings(
        project_root=root,
        database=(root / str(_required(app, "database", "app"))).resolve(),
        reports_dir=(root / str(_required(app, "reports_dir", "app"))).resolve(),
        registry=(root / str(_required(corpus, "registry", "corpus"))).resolve(),
        host=str(_required(app, "host", "app")),
        port=port,
        embeddings=embedding_settings,
        llm=llm_settings,
        retrieval=retrieval_settings,
        allow_registration=bool(app.get("allow_registration", False)),
    )
