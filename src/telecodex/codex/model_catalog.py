"""OpenRouter model metadata for Codex app-server custom model slugs."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import aiohttp

from telecodex.codex.types import CodexModel

MODEL_CATALOG_CACHE_SECONDS = 60 * 60
MODEL_CATALOG_SCHEMA_VERSION = 2
_BASE_MODEL_SLUG = "gpt-6-luna"
_MISSING = object()
_GATEWAY_REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
_REASONING_EFFORT_DESCRIPTIONS = {
    "max": "Maximum reasoning depth",
    "xhigh": "Extra high reasoning depth",
    "high": "Greater reasoning depth",
    "medium": "Balanced reasoning depth",
    "low": "Lighter reasoning",
    "minimal": "Minimal reasoning",
    "none": "Disable reasoning",
}


class OpenRouterModelCatalogError(RuntimeError):
    """The selected OpenRouter model has no usable context metadata."""


async def openrouter_model_catalog_path(
    *,
    codex_bin: str,
    base_url: str,
    model_slug: str,
    additional_model_slugs: tuple[str, ...] = (),
    cache_dir: Path,
) -> Path | None:
    """Return a Codex catalog containing aliases for the selected OpenRouter models."""
    slugs = tuple(dict.fromkeys(
        slug.strip()
        for slug in (model_slug, *additional_model_slugs)
        if isinstance(slug, str) and slug.strip()
    ))
    if not slugs:
        raise OpenRouterModelCatalogError("OpenRouter returned an empty model slug")

    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache_dir.chmod(0o700)
    executable = Path(codex_bin).expanduser().resolve()
    try:
        executable_stat = executable.stat()
        executable_fingerprint = f"{executable}:{executable_stat.st_size}:{executable_stat.st_mtime_ns}"
    except OSError:
        executable_fingerprint = str(executable)
    key_material = "\0".join((base_url.rstrip("/"), executable_fingerprint, *sorted(slugs)))
    key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]
    catalog_path = cache_dir / f"openrouter-{key}.json"
    metadata_path = cache_dir / f"openrouter-{key}.meta.json"
    if _catalog_cache_is_fresh(catalog_path, metadata_path):
        return catalog_path

    catalog = await asyncio.to_thread(_load_bundled_catalog, codex_bin)
    catalog_models = catalog.get("models")
    if not isinstance(catalog_models, list):
        raise OpenRouterModelCatalogError("Codex returned an invalid bundled model catalog")
    known_slugs = {
        model.get("slug")
        for model in catalog_models
        if isinstance(model, dict) and isinstance(model.get("slug"), str)
    }
    unknown_slugs = tuple(slug for slug in slugs if slug not in known_slugs)
    if not unknown_slugs:
        return None

    metadata_by_slug = await _fetch_openrouter_models(base_url, unknown_slugs)
    aliases: list[dict[str, Any]] = []
    for slug in unknown_slugs:
        metadata = metadata_by_slug.get(slug)
        if metadata is None:
            raise OpenRouterModelCatalogError(
                f"OpenRouter does not list the selected model {slug}"
            )
        context_window = _positive_int(metadata.get("context_length"))
        if context_window is None:
            raise OpenRouterModelCatalogError(
                f"OpenRouter did not report a context window for model {slug}"
            )
        aliases.append(_openrouter_model_alias(catalog, metadata, slug, context_window))
    if not aliases:
        return None
    catalog["models"] = [
        model for model in catalog_models
        if not isinstance(model, dict)
        or model.get("slug") not in {alias["slug"] for alias in aliases}
    ] + aliases

    _write_json_atomically(catalog_path, catalog)
    _write_json_atomically(
        metadata_path,
        {
            "catalog_version": MODEL_CATALOG_SCHEMA_VERSION,
            "model_slugs": list(slugs),
            "fetched_at": int(time.time()),
            "context_windows": {
                alias["slug"]: alias["context_window"] for alias in aliases
            },
        },
    )
    return catalog_path


def _catalog_cache_is_fresh(catalog_path: Path, metadata_path: Path) -> bool:
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        fetched_at = metadata.get("fetched_at")
        return (
            catalog_path.is_file()
            and metadata.get("catalog_version") == MODEL_CATALOG_SCHEMA_VERSION
            and isinstance(fetched_at, int)
            and time.time() - fetched_at < MODEL_CATALOG_CACHE_SECONDS
        )
    except (OSError, json.JSONDecodeError):
        return False


async def _fetch_openrouter_models(
    base_url: str,
    model_slugs: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    endpoint = f"{base_url.rstrip('/')}/models"
    timeout = aiohttp.ClientTimeout(total=20)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.get(endpoint) as response:
                response.raise_for_status()
                payload = await response.json(content_type=None)
    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
        raise OpenRouterModelCatalogError(
            f"Could not load the OpenRouter model catalog ({type(exc).__name__})"
        ) from exc

    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise OpenRouterModelCatalogError("OpenRouter returned an invalid model catalog")
    selected = set(model_slugs)
    return {
        model["id"]: model
        for model in models
        if isinstance(model, dict)
        and isinstance(model.get("id"), str)
        and model["id"] in selected
    }


def _load_bundled_catalog(codex_bin: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [codex_bin, "debug", "models", "--bundled"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        catalog = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise OpenRouterModelCatalogError(
            f"Could not load Codex's bundled model catalog ({type(exc).__name__})"
        ) from exc
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), list):
        raise OpenRouterModelCatalogError("Codex returned an invalid bundled model catalog")
    return catalog


def _openrouter_model_alias(
    catalog: dict[str, Any],
    metadata: dict[str, Any],
    model_slug: str,
    context_window: int,
) -> dict[str, Any]:
    models = catalog.get("models")
    base_model = next(
        (
            model
            for model in models or []
            if isinstance(model, dict) and model.get("slug") == _BASE_MODEL_SLUG
        ),
        None,
    )
    if base_model is None:
        base_model = next(
            (model for model in models or [] if isinstance(model, dict)),
            None,
        )
    if base_model is None:
        raise OpenRouterModelCatalogError("Codex's model catalog is empty")

    alias = copy.deepcopy(base_model)
    architecture = metadata.get("architecture")
    raw_modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    if isinstance(raw_modalities, list):
        modalities = [
            modality for modality in raw_modalities
            if modality in {"text", "image", "audio"}
        ]
        if "text" not in modalities:
            modalities.insert(0, "text")
        alias["input_modalities"] = modalities

    reasoning = metadata.get("reasoning")
    reasoning = reasoning if isinstance(reasoning, dict) else {}
    supported_efforts = reasoning.get("supported_efforts", _MISSING)
    has_supported_efforts = supported_efforts is not _MISSING
    if supported_efforts is None:
        efforts = list(_GATEWAY_REASONING_EFFORTS)
        supports_effort_updates = True
    elif isinstance(supported_efforts, list):
        efforts = list(dict.fromkeys(
            effort.strip()
            for effort in supported_efforts
            if isinstance(effort, str) and effort.strip()
        ))
        supports_effort_updates = bool(efforts)
    else:
        efforts = []
        supports_effort_updates = False

    mandatory_reasoning = reasoning.get("mandatory") is True
    if mandatory_reasoning:
        efforts = [effort for effort in efforts if effort != "none"]
    supports_effort_updates = supports_effort_updates and bool(efforts)
    default_effort = reasoning.get("default_effort")
    if (
        not isinstance(default_effort, str)
        or not default_effort
        or (has_supported_efforts and default_effort not in efforts)
        or (mandatory_reasoning and default_effort == "none")
    ):
        default_effort = None

    display_name = metadata.get("name")
    alias.update(
        {
            "slug": model_slug,
            "display_name": display_name if isinstance(display_name, str) and display_name else model_slug,
            "description": metadata.get("description")
            if isinstance(metadata.get("description"), str)
            else alias.get("description", ""),
            "context_window": context_window,
            "max_context_window": context_window,
            "effective_context_window_percent": 95,
            "auto_compact_token_limit": None,
            "comp_hash": hashlib.sha256(
                f"openrouter:{model_slug}:{context_window}".encode("utf-8")
            ).hexdigest()[:16],
            "default_service_tier": None,
            "service_tiers": [],
            "additional_speed_tiers": [],
            "upgrade": None,
            "supported_reasoning_levels": [
                {
                    "effort": effort,
                    "description": _REASONING_EFFORT_DESCRIPTIONS.get(effort, ""),
                }
                for effort in efforts
            ],
            "default_reasoning_level": default_effort,
            "supports_reasoning_effort_updates": supports_effort_updates,
            "supports_search_tool": False,
            "experimental_supported_tools": [],
            "use_responses_lite": False,
            # The picker routes built-in catalog choices to OpenAI. Keep the
            # provider alias available to Codex without exposing it as an
            # OpenAI model button; users select it through OpenRouter slug input.
            "visibility": "hide",
            "supported_in_api": True,
        }
    )
    return alias


def _positive_int(value: Any) -> int | None:
    if type(value) is int and value > 0:
        return value
    return None


def openrouter_catalog_model(catalog_path: Path | None, model_slug: str) -> CodexModel | None:
    """Read a hidden OpenRouter alias as a model-picker entry."""
    entry = _catalog_entry(catalog_path, model_slug)
    if entry is None:
        return None
    raw_levels = entry.get("supported_reasoning_levels")
    efforts = tuple(
        dict.fromkeys(
            level["effort"].strip()
            for level in raw_levels
            if isinstance(level, dict)
            and isinstance(level.get("effort"), str)
            and level["effort"].strip()
        )
    ) if isinstance(raw_levels, list) else ()
    display_name = entry.get("display_name")
    default_effort = entry.get("default_reasoning_level")
    return CodexModel(
        model=model_slug,
        display_name=display_name if isinstance(display_name, str) and display_name else model_slug,
        is_default=entry.get("is_default") is True,
        supported_reasoning_efforts=efforts,
        default_reasoning_effort=(
            default_effort if isinstance(default_effort, str) and default_effort else None
        ),
    )


def openrouter_catalog_context_window(catalog_path: Path | None, model_slug: str) -> int | None:
    """Return the model's maximum context window from its Codex alias entry."""
    entry = _catalog_entry(catalog_path, model_slug)
    if entry is None:
        return None
    return _positive_int(entry.get("max_context_window")) or _positive_int(
        entry.get("context_window")
    )


def openrouter_catalog_effective_context_window(
    catalog_path: Path | None,
    model_slug: str,
) -> int | None:
    """Return the usable context window Codex reports for an OpenRouter alias."""
    entry = _catalog_entry(catalog_path, model_slug)
    if entry is None:
        return None
    context_window = _positive_int(entry.get("max_context_window")) or _positive_int(
        entry.get("context_window")
    )
    if context_window is None:
        return None
    percent = entry.get("effective_context_window_percent")
    if type(percent) is int and 0 < percent <= 100:
        return context_window * percent // 100
    return context_window


def _catalog_entry(catalog_path: Path | None, model_slug: str) -> dict[str, Any] | None:
    if catalog_path is None:
        return None
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    models = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(models, list):
        return None
    return next(
        (
            model
            for model in models
            if isinstance(model, dict) and model.get("slug") == model_slug
        ),
        None,
    )


def _write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, separators=(",", ":"))
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary_path.chmod(0o600)
        os.replace(temporary_path, path)
        path.chmod(0o600)
    finally:
        temporary_path.unlink(missing_ok=True)
