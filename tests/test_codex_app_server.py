from __future__ import annotations

import unittest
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

    async def test_openai_provider_still_requires_chatgpt_auth(self) -> None:
        rpc = FakeRpcProcess({"account": {"type": "apiKey"}, "requiresOpenaiAuth": False})
        with patch(
            "telecodex.codex.app_server.JsonRpcProcess.start",
            new=AsyncMock(return_value=rpc),
        ):
            server = CodexAppServer(
                "/usr/bin/codex",
                False,
                lambda _event: None,
                AsyncMock(),
            )
            with self.assertRaises(CodexAuthenticationError):
                await server.start()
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
