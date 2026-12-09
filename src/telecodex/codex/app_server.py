from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from telecodex import __version__
from telecodex.codex.mcp import is_protected_env_name
from telecodex.codex.permissions import (
    ASK_PERMISSION_PROFILE,
    READ_ONLY_PERMISSION_PROFILE,
    WORKSPACE_PERMISSION_PROFILE,
)
from telecodex.codex.rpc import EventHandler, JsonRpcProcess, ServerRequestHandler
from telecodex.logging_config import log_exception

logger = logging.getLogger(__name__)
OPENAI_PROVIDER_ID = "openai"
OPENROUTER_PROVIDER_ID = "ori_openrouter"


class CodexAuthenticationError(RuntimeError):
    """Codex app-server authentication or provider setup failed."""


class CodexAppServer:
    def __init__(
        self,
        codex_bin: str,
        network_access: bool,
        on_event: EventHandler,
        on_server_request: ServerRequestHandler,
        mcp_env_vars: tuple[str, ...] = (),
        provider_id: str = OPENAI_PROVIDER_ID,
        ori_bin: str | None = None,
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
    ) -> None:
        self.codex_bin = codex_bin
        self.network_access = network_access
        self.on_event = on_event
        self.on_server_request = on_server_request
        self.mcp_env_vars = mcp_env_vars
        self.provider_id = provider_id
        self.ori_bin = ori_bin
        self.openrouter_base_url = openrouter_base_url
        self.model_catalog_json_path: Path | None = None
        self.model_catalog_model_slugs: tuple[str, ...] = ()
        self.model_context_window_override: int | None = None
        self.rpc: JsonRpcProcess | None = None
        self.account: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self.rpc is not None and self.rpc.is_running

    async def start(self) -> JsonRpcProcess:
        if self.is_running:
            assert self.rpc is not None
            logger.debug(
                "Reusing running Codex app-server",
                extra={"event": "codex.app_server.reused"},
            )
            return self.rpc
        await self.stop()
        logger.info(
            "Starting Codex app-server",
            extra={
                "event": "codex.app_server.starting",
                "network_access": self.network_access,
            },
        )

        env = build_app_server_environment(os.environ, self.mcp_env_vars)
        command = [
            self.codex_bin,
            "app-server",
            "--listen",
            "stdio://",
            "-c",
            'shell_environment_policy.inherit="core"',
            "-c",
            "shell_environment_policy.ignore_default_excludes=false",
            "-c",
            "thread_unload_delay_secs=0",
            "-c",
            f'default_permissions="{WORKSPACE_PERMISSION_PROFILE}"',
            "-c",
            f'permissions.{WORKSPACE_PERMISSION_PROFILE}.extends=":workspace"',
            "-c",
            self._filesystem_profile_override(),
            "-c",
            f"permissions.{WORKSPACE_PERMISSION_PROFILE}.network.enabled={str(self.network_access).lower()}",
        ]
        if self.provider_id == OPENROUTER_PROVIDER_ID and self.model_catalog_json_path is not None:
            command.extend(
                [
                    "-c",
                    f"model_catalog_json={json.dumps(str(self.model_catalog_json_path))}",
                ]
            )
        if (
            self.provider_id == OPENROUTER_PROVIDER_ID
            and isinstance(self.model_context_window_override, int)
            and self.model_context_window_override > 0
        ):
            command.extend(["-c", f"model_context_window={self.model_context_window_override}"])
        for override in self._provider_config_overrides():
            command.extend(["-c", override])
        for override in self._permission_profile_overrides():
            command.extend(["-c", override])
        self.rpc = await JsonRpcProcess.start(
            command,
            env,
            on_event=self.on_event,
            on_server_request=self.on_server_request,
        )
        try:
            await self.rpc.request(
                "initialize",
                {
                    "clientInfo": {
                        "name": "telecodex",
                        "title": "TeleCodex",
                        "version": __version__,
                    },
                    "capabilities": {"experimentalApi": True},
                },
                timeout_seconds=60,
            )
            await self.rpc.notify("initialized", {})
            account_result = await self.rpc.request(
                "account/read",
                {"refreshToken": False},
                timeout_seconds=30,
            )
            account = account_result.get("account")
            account_type = account.get("type") if isinstance(account, dict) else None
            requires_openai_auth = account_result.get("requiresOpenaiAuth")
            if self.provider_id == OPENAI_PROVIDER_ID:
                if account_type == "apiKey":
                    raise CodexAuthenticationError(
                        "Codex is using an API key. TeleCodex requires ChatGPT sign-in to avoid API billing; "
                        "run `codex login` as the TeleCodex service user and choose ChatGPT sign-in."
                    )
                if account_type != "chatgpt":
                    raise CodexAuthenticationError(
                        "No ChatGPT sign-in is available to TeleCodex. Run `codex login status` and, if needed, "
                        "`codex login` as the same Unix user that runs TeleCodex."
                    )
                if requires_openai_auth is not True:
                    raise CodexAuthenticationError(
                        "The active Codex model provider is not using ChatGPT authentication. "
                        "Check the provider settings in the same user's Codex configuration."
                    )
            elif self.provider_id == OPENROUTER_PROVIDER_ID:
                if not self.ori_bin:
                    raise CodexAuthenticationError("The Ori CLI is required for OpenRouter conversations.")
                if requires_openai_auth is not False:
                    raise CodexAuthenticationError(
                        "The OpenRouter Codex provider did not disable OpenAI authentication."
                    )
            else:
                raise CodexAuthenticationError(f"Unsupported Codex model provider: {self.provider_id}")
            self.account = account if isinstance(account, dict) else None
        except Exception as exc:
            log_exception(
                logger,
                "Codex app-server initialization failed",
                exc,
                event="codex.app_server.initialize_failed",
            )
            await self.stop()
            raise
        logger.info(
            "Codex app-server initialized",
            extra={"event": "codex.app_server.initialized", "model_provider": self.provider_id},
        )
        return self.rpc

    def _provider_config_overrides(self) -> list[str]:
        if self.provider_id == OPENAI_PROVIDER_ID:
            return []
        if self.provider_id != OPENROUTER_PROVIDER_ID:
            raise CodexAuthenticationError(f"Unsupported Codex model provider: {self.provider_id}")
        if not self.ori_bin:
            raise CodexAuthenticationError("The Ori CLI is required for OpenRouter conversations.")
        return [
            f'model_provider="{OPENROUTER_PROVIDER_ID}"',
            f'model_providers.{OPENROUTER_PROVIDER_ID}.name="OpenRouter"',
            f"model_providers.{OPENROUTER_PROVIDER_ID}.base_url={json.dumps(self.openrouter_base_url)}",
            f'model_providers.{OPENROUTER_PROVIDER_ID}.wire_api="responses"',
            f'model_providers.{OPENROUTER_PROVIDER_ID}.supports_websockets=false',
            f'model_providers.{OPENROUTER_PROVIDER_ID}.auth.command={json.dumps(self.ori_bin)}',
            f'model_providers.{OPENROUTER_PROVIDER_ID}.auth.args=["--ori-harness-credential-helper","codex"]',
        ]

    def _filesystem_profile_override(self) -> str:
        executable = self._codex_executable_path()
        rules = {
            ":root": "deny",
            ":minimal": "read",
            executable: "read",
        }
        entries = ", ".join(f"{json.dumps(path)} = {json.dumps(access)}" for path, access in rules.items())
        return f"permissions.{WORKSPACE_PERMISSION_PROFILE}.filesystem={{ {entries} }}"

    def _codex_executable_path(self) -> str:
        executable = shutil.which(self.codex_bin) or self.codex_bin
        return str(Path(executable).expanduser().resolve())

    def _permission_profile_overrides(self) -> list[str]:
        executable = self._codex_executable_path()
        ask_rules = {
            ":root": "deny",
            ":minimal": "read",
            executable: "read",
        }
        read_only_rules = {
            ":root": "deny",
            ":minimal": "read",
            ":workspace": "read",
            ":tmpdir": "deny",
            ":slash_tmp": "deny",
            executable: "read",
        }
        ask_entries = ", ".join(
            f"{json.dumps(path)} = {json.dumps(access)}" for path, access in ask_rules.items()
        )
        read_only_entries = ", ".join(
            f"{json.dumps(path)} = {json.dumps(access)}" for path, access in read_only_rules.items()
        )
        return [
            f'permissions.{ASK_PERMISSION_PROFILE}.extends=":workspace"',
            f"permissions.{ASK_PERMISSION_PROFILE}.filesystem={{ {ask_entries} }}",
            f"permissions.{ASK_PERMISSION_PROFILE}.network.enabled={str(self.network_access).lower()}",
            f'permissions.{READ_ONLY_PERMISSION_PROFILE}.extends=":workspace"',
            f"permissions.{READ_ONLY_PERMISSION_PROFILE}.filesystem={{ {read_only_entries} }}",
            f"permissions.{READ_ONLY_PERMISSION_PROFILE}.network.enabled={str(self.network_access).lower()}",
        ]

    async def stop(self) -> None:
        rpc = self.rpc
        self.rpc = None
        self.account = None
        if rpc is not None:
            await rpc.close()

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout_seconds: float = 120,
        *,
        params_as_null: bool = False,
    ) -> dict[str, Any]:
        if not self.is_running or self.rpc is None:
            raise RuntimeError("Codex app-server has not been started")
        return await self.rpc.request(
            method,
            params,
            timeout_seconds=timeout_seconds,
            params_as_null=params_as_null,
        )


def build_app_server_environment(
    source: dict[str, str],
    allowed_mcp_env_vars: tuple[str, ...] = (),
) -> dict[str, str]:
    """Keep sensitive variables only when explicitly allowlisted for MCP use."""
    allowed = set(allowed_mcp_env_vars)
    env = dict(source)
    for variable in tuple(env):
        if is_protected_env_name(variable):
            env.pop(variable, None)
        elif any(
            marker in variable.upper()
            for marker in ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL")
        ):
            if variable not in allowed:
                env.pop(variable, None)
    return env
