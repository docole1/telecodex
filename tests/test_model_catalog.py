from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from telecodex.codex.model_catalog import (
    OpenRouterModelCatalogError,
    _openrouter_model_alias,
    openrouter_catalog_context_window,
    openrouter_catalog_effective_context_window,
    openrouter_catalog_model,
    openrouter_model_catalog_path,
)


class OpenRouterModelCatalogTests(unittest.IsolatedAsyncioTestCase):
    def _bundled_catalog(self) -> dict[str, object]:
        return {
            "models": [
                {
                    "slug": "gpt-6-luna",
                    "display_name": "GPT-6-Luna",
                    "context_window": 272_000,
                    "max_context_window": 872_000,
                    "effective_context_window_percent": 95,
                    "base_instructions": "Codex coding instructions",
                    "supported_reasoning_levels": ["low", "medium", "high"],
                    "service_tiers": [{"id": "fast"}],
                    "default_service_tier": "fast",
                    "truncation_policy": {"mode": "tokens", "limit": 10_000},
                },
                {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1-Sol"},
            ]
        }

    def _deepseek_metadata(self, slug: str) -> dict[str, object]:
        return {
            "id": slug,
            "name": "DeepSeek V4.1 Flash 1017",
            "description": "DeepSeek coding model",
            "context_length": 1_048_576,
            "architecture": {"input_modalities": ["text", "image"]},
            "reasoning": {
                "supported_efforts": ["max", "high", "low", "none"],
                "default_effort": "high",
                "mandatory": False,
            },
        }

    async def test_writes_hidden_alias_with_openrouter_context_window(self) -> None:
        slug = "deepseek/deepseek-v4.1-flash-1017"
        metadata = self._deepseek_metadata(slug)
        bundled = self._bundled_catalog()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "telecodex.codex.model_catalog._load_bundled_catalog",
                    return_value=bundled,
                ),
                patch(
                    "telecodex.codex.model_catalog._fetch_openrouter_models",
                    new=AsyncMock(return_value={slug: metadata}),
                ) as fetch,
            ):
                catalog_path = await openrouter_model_catalog_path(
                    codex_bin="/nonexistent/codex",
                    base_url="https://openrouter.ai/api/v1",
                    model_slug=slug,
                    cache_dir=Path(temp_dir),
                )
                self.assertIsNotNone(catalog_path)
                catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
                alias = next(model for model in catalog["models"] if model["slug"] == slug)
                self.assertEqual(alias["display_name"], "DeepSeek V4.1 Flash 1017")
                self.assertEqual(alias["context_window"], 1_048_576)
                self.assertEqual(alias["max_context_window"], 1_048_576)
                self.assertEqual(alias["effective_context_window_percent"], 95)
                self.assertEqual(alias["input_modalities"], ["text", "image"])
                self.assertEqual(alias["visibility"], "hide")
                self.assertEqual(
                    [level["effort"] for level in alias["supported_reasoning_levels"]],
                    ["max", "high", "low", "none"],
                )
                self.assertEqual(alias["default_reasoning_level"], "high")
                self.assertTrue(alias["supports_reasoning_effort_updates"])
                self.assertEqual(alias["service_tiers"], [])
                self.assertIsNone(alias["default_service_tier"])
                self.assertEqual(
                    [model["slug"] for model in catalog["models"] if model["slug"].startswith("gpt-")],
                    ["gpt-6-luna", "gpt-6.1-sol"],
                )
                self.assertEqual(catalog_path.stat().st_mode & 0o777, 0o600)

                cached_path = await openrouter_model_catalog_path(
                    codex_bin="/nonexistent/codex",
                    base_url="https://openrouter.ai/api/v1",
                    model_slug=slug,
                    cache_dir=Path(temp_dir),
                )
                self.assertEqual(cached_path, catalog_path)
                fetch.assert_awaited_once()

    async def test_known_codex_model_does_not_get_an_openrouter_alias(self) -> None:
        fetch = AsyncMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "telecodex.codex.model_catalog._load_bundled_catalog",
                    return_value=self._bundled_catalog(),
                ),
                patch(
                    "telecodex.codex.model_catalog._fetch_openrouter_models",
                    new=fetch,
                ),
            ):
                path = await openrouter_model_catalog_path(
                    codex_bin="/nonexistent/codex",
                    base_url="https://openrouter.ai/api/v1",
                    model_slug="gpt-6-luna",
                    cache_dir=Path(temp_dir),
                )
        self.assertIsNone(path)
        fetch.assert_not_awaited()

    async def test_missing_openrouter_model_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "telecodex.codex.model_catalog._load_bundled_catalog",
                    return_value=self._bundled_catalog(),
                ),
                patch(
                    "telecodex.codex.model_catalog._fetch_openrouter_models",
                    new=AsyncMock(return_value={}),
                ),
            ):
                with self.assertRaisesRegex(OpenRouterModelCatalogError, "does not list"):
                    await openrouter_model_catalog_path(
                        codex_bin="/nonexistent/codex",
                        base_url="https://openrouter.ai/api/v1",
                        model_slug="deepseek/missing-model",
                        cache_dir=Path(temp_dir),
                    )

    def test_alias_builder_does_not_mutate_bundled_catalog(self) -> None:
        catalog = self._bundled_catalog()
        original = json.loads(json.dumps(catalog))
        alias = _openrouter_model_alias(
            catalog,
            self._deepseek_metadata("deepseek/deepseek-v4.1-flash-1017"),
            "deepseek/deepseek-v4.1-flash-1017",
            1_048_576,
        )
        self.assertEqual(catalog, original)
        self.assertEqual(alias["base_instructions"], "Codex coding instructions")

    def test_effort_metadata_keeps_model_specific_levels_and_obeys_mandatory(self) -> None:
        slug = "anthropic/claude-fable-5.2"
        metadata = {
            "id": slug,
            "name": "Claude Fable 5.2",
            "context_length": 1_000_000,
            "reasoning": {
                "supported_efforts": ["max", "xhigh", "high", "medium", "low", "none"],
                "default_effort": "high",
                "mandatory": True,
            },
        }

        alias = _openrouter_model_alias(self._bundled_catalog(), metadata, slug, 1_000_000)

        self.assertEqual(
            [level["effort"] for level in alias["supported_reasoning_levels"]],
            ["max", "xhigh", "high", "medium", "low"],
        )
        self.assertEqual(alias["default_reasoning_level"], "high")
        self.assertTrue(alias["supports_reasoning_effort_updates"])

    def test_null_supported_efforts_uses_gateway_values_but_missing_field_hides_effort_picker(self) -> None:
        base = self._bundled_catalog()
        null_efforts = self._deepseek_metadata("provider/null-efforts")
        null_efforts["reasoning"] = {
            "supported_efforts": None,
            "default_effort": "high",
            "mandatory": False,
        }
        null_alias = _openrouter_model_alias(base, null_efforts, "provider/null-efforts", 100_000)
        self.assertEqual(
            [level["effort"] for level in null_alias["supported_reasoning_levels"]],
            ["max", "xhigh", "high", "medium", "low", "minimal", "none"],
        )

        missing_efforts = self._deepseek_metadata("provider/missing-efforts")
        missing_efforts["reasoning"] = {"default_effort": "high", "mandatory": False}
        missing_alias = _openrouter_model_alias(
            base, missing_efforts, "provider/missing-efforts", 100_000
        )
        self.assertEqual(missing_alias["supported_reasoning_levels"], [])
        self.assertFalse(missing_alias["supports_reasoning_effort_updates"])
        self.assertEqual(missing_alias["default_reasoning_level"], "high")

        empty_efforts = self._deepseek_metadata("provider/empty-efforts")
        empty_efforts["reasoning"] = {
            "supported_efforts": [],
            "default_effort": "high",
            "mandatory": False,
        }
        empty_alias = _openrouter_model_alias(
            base, empty_efforts, "provider/empty-efforts", 100_000
        )
        self.assertEqual(empty_alias["supported_reasoning_levels"], [])
        self.assertIsNone(empty_alias["default_reasoning_level"])

    def test_catalog_alias_can_be_read_for_model_picker(self) -> None:
        slug = "deepseek/deepseek-v4.1-flash-1017"
        alias = _openrouter_model_alias(
            self._bundled_catalog(), self._deepseek_metadata(slug), slug, 1_048_576
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "catalog.json"
            path.write_text(json.dumps({"models": [alias]}), encoding="utf-8")
            model = openrouter_catalog_model(path, slug)
            context_window = openrouter_catalog_context_window(path, slug)
            effective_context_window = openrouter_catalog_effective_context_window(path, slug)

        self.assertIsNotNone(model)
        self.assertEqual(model.supported_reasoning_efforts, ("max", "high", "low", "none"))
        self.assertEqual(model.default_reasoning_effort, "high")
        self.assertEqual(context_window, 1_048_576)
        self.assertEqual(effective_context_window, 996_147)
