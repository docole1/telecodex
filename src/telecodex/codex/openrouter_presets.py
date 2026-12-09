"""Read-only access to OpenRouter workspace presets."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import aiohttp


PRESETS_PAGE_SIZE = 100


class OpenRouterPresetsError(RuntimeError):
    """OpenRouter preset discovery or lookup failed."""


@dataclass(frozen=True)
class OpenRouterPreset:
    slug: str
    name: str
    description: str | None = None


@dataclass(frozen=True)
class OpenRouterPresetDetails:
    slug: str
    name: str
    description: str | None
    version_id: str
    config: dict[str, Any]


async def list_openrouter_presets(
    *,
    base_url: str,
    management_key: str,
) -> list[OpenRouterPreset]:
    """List active presets for the management key's workspace."""
    offset = 0
    presets: list[OpenRouterPreset] = []
    while True:
        payload = await _request_json(
            f"{base_url.rstrip('/')}/presets",
            management_key=management_key,
            params={"limit": PRESETS_PAGE_SIZE, "offset": offset},
        )
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise OpenRouterPresetsError("OpenRouter returned an invalid presets list")
        for item in data:
            if not isinstance(item, dict) or item.get("status", "active") != "active":
                continue
            slug = item.get("slug")
            if not isinstance(slug, str) or not slug.strip():
                continue
            name = item.get("name")
            description = item.get("description")
            presets.append(
                OpenRouterPreset(
                    slug=slug,
                    name=name.strip() if isinstance(name, str) and name.strip() else slug,
                    description=description if isinstance(description, str) else None,
                )
            )
        total_count = payload.get("total_count") if isinstance(payload, dict) else None
        offset += len(data)
        if not data or len(data) < PRESETS_PAGE_SIZE:
            break
        if isinstance(total_count, int) and offset >= total_count:
            break
    return presets


async def get_openrouter_preset(
    *,
    base_url: str,
    management_key: str,
    slug: str,
) -> OpenRouterPresetDetails:
    """Read the active version and config of a preset."""
    payload = await _request_json(
        f"{base_url.rstrip('/')}/presets/{quote(slug, safe='')}",
        management_key=management_key,
    )
    preset = payload.get("data") if isinstance(payload, dict) else None
    version = preset.get("designated_version") if isinstance(preset, dict) else None
    config = version.get("config") if isinstance(version, dict) else None
    if not isinstance(preset, dict) or not isinstance(version, dict) or not isinstance(config, dict):
        raise OpenRouterPresetsError("OpenRouter returned incomplete preset metadata")
    resolved_slug = preset.get("slug")
    name = preset.get("name")
    version_id = version.get("id") or preset.get("designated_version_id")
    description = preset.get("description")
    if not isinstance(resolved_slug, str) or not resolved_slug:
        raise OpenRouterPresetsError("OpenRouter returned a preset without a slug")
    if not isinstance(version_id, str) or not version_id:
        raise OpenRouterPresetsError("OpenRouter returned a preset without a version id")
    return OpenRouterPresetDetails(
        slug=resolved_slug,
        name=name.strip() if isinstance(name, str) and name.strip() else resolved_slug,
        description=description if isinstance(description, str) else None,
        version_id=version_id,
        config=config,
    )


async def _request_json(
    url: str,
    *,
    management_key: str,
    params: dict[str, int] | None = None,
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=20)
    headers = {"Authorization": f"Bearer {management_key}"}
    try:
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.get(url, headers=headers, params=params) as response:
                if response.status in {401, 403}:
                    raise OpenRouterPresetsError(
                        "OpenRouter denied preset access; check the Management API key, "
                        "Presets read permission, and workspace"
                    )
                response.raise_for_status()
                payload = await response.json(content_type=None)
    except OpenRouterPresetsError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        raise OpenRouterPresetsError(
            f"Could not load OpenRouter presets ({type(exc).__name__})"
        ) from exc
    if not isinstance(payload, dict):
        raise OpenRouterPresetsError("OpenRouter returned an invalid preset response")
    return payload
