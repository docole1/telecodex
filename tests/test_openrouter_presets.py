from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from telecodex.codex.openrouter_presets import (
    OpenRouterPresetsError,
    get_openrouter_preset,
    list_openrouter_presets,
)


class OpenRouterPresetsApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_lists_presets_across_api_pages_and_ignores_archived_items(self) -> None:
        page_one = {
            "data": [
                {"slug": "codex-harness", "name": "Codex Harness", "status": "active"},
                {"slug": "old-preset", "name": "Old preset", "status": "archived"},
            ],
            "total_count": 3,
        }
        page_two = {
            "data": [{"slug": "deepseek-work", "name": "DeepSeek work", "status": "active"}],
            "total_count": 3,
        }
        with (
            patch("telecodex.codex.openrouter_presets.PRESETS_PAGE_SIZE", 2),
            patch(
                "telecodex.codex.openrouter_presets._request_json",
                new=AsyncMock(side_effect=[page_one, page_two]),
            ) as request,
        ):
            presets = await list_openrouter_presets(
                base_url="https://openrouter.ai/api/v1/",
                management_key="management-test-secret",
            )

        self.assertEqual(
            [(preset.slug, preset.name) for preset in presets],
            [("codex-harness", "Codex Harness"), ("deepseek-work", "DeepSeek work")],
        )
        self.assertEqual(request.await_count, 2)
        self.assertEqual(request.await_args_list[0].kwargs["params"]["offset"], 0)
        self.assertEqual(request.await_args_list[1].kwargs["params"]["offset"], 2)
        self.assertEqual(
            request.await_args_list[0].kwargs["management_key"],
            "management-test-secret",
        )

    async def test_reads_designated_preset_version_and_config(self) -> None:
        with patch(
            "telecodex.codex.openrouter_presets._request_json",
            new=AsyncMock(
                return_value={
                    "data": {
                        "slug": "codex-harness",
                        "name": "Codex Harness",
                        "description": "DeepSeek coding preset",
                        "designated_version": {
                            "id": "version-7",
                            "config": {
                                "model": "deepseek/deepseek-v4.1",
                                "provider": {"only": ["deepseek"]},
                            },
                        },
                    }
                }
            ),
        ) as request:
            preset = await get_openrouter_preset(
                base_url="https://openrouter.ai/api/v1",
                management_key="management-test-secret",
                slug="codex-harness",
            )

        self.assertEqual(preset.slug, "codex-harness")
        self.assertEqual(preset.name, "Codex Harness")
        self.assertEqual(preset.version_id, "version-7")
        self.assertEqual(preset.config["provider"], {"only": ["deepseek"]})
        self.assertEqual(
            request.await_args.args[0],
            "https://openrouter.ai/api/v1/presets/codex-harness",
        )

    async def test_rejects_incomplete_preset_response(self) -> None:
        with (
            patch(
                "telecodex.codex.openrouter_presets._request_json",
                new=AsyncMock(return_value={"data": {"slug": "missing-version"}}),
            ),
            self.assertRaisesRegex(OpenRouterPresetsError, "incomplete"),
        ):
            await get_openrouter_preset(
                base_url="https://openrouter.ai/api/v1",
                management_key="management-test-secret",
                slug="missing-version",
            )


if __name__ == "__main__":
    unittest.main()
