from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from telecodex.codex.app_server import (
    OPENROUTER_PROVIDER_ID,
    CodexAppServer,
    CodexAuthenticationError,
)


class FakeRpcProcess:
    def __init__(self, account_result: dict[str, object]) -> None:
        self.account_result = account_result
        self.requests: list[tuple[str, dict[str, object]]] = []
        self.notifications: list[tuple[str, dict[str, object]]] = []
        self.closed = False
        self.is_running = True

    async def request(
        self,
        method: str,
        params: dict[str, object] | None = None,
        timeout_seconds: float = 120,
    ) -> dict[str, object]:
        self.requests.append((method, params or {}))
        if method == "account/read":
            return self.account_result
        return {}

    async def notify(self, method: str, params: dict[str, object] | None = None) -> None:
        self.notifications.append((method, params or {}))

    async def close(self) -> None:
        self.closed = True
        self.is_running = False


class CodexAppServerProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_codex_command_name_resolves_to_path_for_sandbox_access(self) -> None:
        server = CodexAppServer(
            "codex",
            False,
            lambda _event: None,
            AsyncMock(),
        )
        with patch(
            "telecodex.codex.app_server.shutil.which",
            return_value="/opt/codex/bin/codex",
        ):
            filesystem = server._filesystem_profile_override()
            permission_profiles = server._permission_profile_overrides()

        executable_rule = '"/opt/codex/bin/codex" = "read"'
        self.assertIn(executable_rule, filesystem)
        filesystem_profiles = [
            profile for profile in permission_profiles if ".filesystem=" in profile
        ]
        self.assertEqual(len(filesystem_profiles), 2)
        self.assertTrue(all(executable_rule in profile for profile in filesystem_profiles))

    async def test_openrouter_provider_uses_ori_helper_without_openai_auth(self) -> None:
        rpc = FakeRpcProcess({"account": None, "requiresOpenaiAuth": False})
        with patch(
            "telecodex.codex.app_server.JsonRpcProcess.start",
            new=AsyncMock(return_value=rpc),
        ) as start:
            server = CodexAppServer(
                "/usr/bin/codex",
                False,
                lambda _event: None,
                AsyncMock(),
                provider_id=OPENROUTER_PROVIDER_ID,
                ori_bin="/usr/local/bin/ori",
            )
            await server.start()
            command = start.await_args.args[0]
            command_text = " ".join(command)
            self.assertIn('model_provider="ori_openrouter"', command_text)
            self.assertIn('base_url="https://openrouter.ai/api/v1"', command_text)
            self.assertIn('auth.command="/usr/local/bin/ori"', command_text)
            self.assertIn("--ori-harness-credential-helper", command_text)
            self.assertNotIn("OPENROUTER_API_KEY", command_text)
            self.assertIsNone(server.account)
            self.assertIn(("initialized", {}), rpc.notifications)
            await server.stop()

    async def test_openrouter_provider_loads_a_custom_model_catalog(self) -> None:
        rpc = FakeRpcProcess({"account": None, "requiresOpenaiAuth": False})
        with patch(
            "telecodex.codex.app_server.JsonRpcProcess.start",
            new=AsyncMock(return_value=rpc),
        ) as start:
            server = CodexAppServer(
                "/usr/bin/codex",
                False,
                lambda _event: None,
                AsyncMock(),
                provider_id=OPENROUTER_PROVIDER_ID,
                ori_bin="/usr/local/bin/ori",
            )
            server.model_catalog_json_path = Path("/tmp/openrouter-models.json")
            server.model_context_window_override = 1_048_576
            await server.start()
            command_text = " ".join(start.await_args.args[0])
            self.assertIn('model_catalog_json="/tmp/openrouter-models.json"', command_text)
            self.assertIn("model_context_window=1048576", command_text)
            await server.stop()

    async def test_openai_provider_still_requires_chatgpt_auth(self) -> None:
        rpc = FakeRpcProcess({"account": {"type": "apiKey"}, "requiresOpenaiAuth": False})
        with patch(
            "telecodex.codex.app_server.JsonRpcProcess.start",
            new=AsyncMock(return_value=rpc),
        ) as start:
            server = CodexAppServer(
                "/usr/bin/codex",
                False,
                lambda _event: None,
                AsyncMock(),
            )
            server.model_catalog_json_path = Path("/tmp/openrouter-models.json")
            server.model_context_window_override = 1_048_576
            with self.assertRaises(CodexAuthenticationError):
                await server.start()
            command_text = " ".join(start.await_args.args[0])
            self.assertNotIn("model_catalog_json", command_text)
            self.assertNotIn("model_context_window", command_text)
            self.assertTrue(rpc.closed)

    async def test_openrouter_provider_rejects_openai_auth_requirement(self) -> None:
        rpc = FakeRpcProcess({"account": None, "requiresOpenaiAuth": True})
        with patch(
            "telecodex.codex.app_server.JsonRpcProcess.start",
            new=AsyncMock(return_value=rpc),
        ):
            server = CodexAppServer(
                "/usr/bin/codex",
                False,
                lambda _event: None,
                AsyncMock(),
                provider_id=OPENROUTER_PROVIDER_ID,
                ori_bin="/usr/local/bin/ori",
            )
            with self.assertRaisesRegex(CodexAuthenticationError, "OpenAI authentication"):
                await server.start()
            self.assertTrue(rpc.closed)
