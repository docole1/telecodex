from __future__ import annotations
from pathlib import Path
from typing import Any
from unittest.mock import patch
import tempfile
import unittest
from telecodex.codex.app_server import OPENAI_PROVIDER_ID, OPENROUTER_PROVIDER_ID
from telecodex.codex.openrouter_presets import OpenRouterPreset
from telecodex.codex.session import CodexBackgroundTerminal, CodexModel, CodexRecoverySnapshot, CodexSession
from telecodex.config import AppConfig
from telecodex.state import PendingTurnState, RuntimeState, RuntimeStateStore
from telecodex.telegram.pagination import navigation_row, page_count, two_column_rows
from telecodex.telegram.user_controller import TelegramUserController

from multi_user_test_support import (
    dispatch_user_update,
    callback_event,
    message_event,
    FakeAppServer,
    FakeCodex,
    FakeTelegram,
    _catalog_text,
    _plain_html,
)

class ThreadCommandHandlerTests(unittest.IsolatedAsyncioTestCase):
    def _controller(self, workspace: Path) -> tuple[TelegramUserController, FakeTelegram, FakeCodex]:
        config = AppConfig(
            telegram_bot_token="token",
            telegram_allowed_user_ids=(101,),
            workspace_root=workspace,
            codex_bin="codex",
            codex_model=None,
            network_access=False,
            approval_policy="on-request",
            shell_timeout_seconds=60,
            database_file=workspace / "state.sqlite3",
        )
        telegram = FakeTelegram()
        codex = FakeCodex()
        controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
        controller.bind_codex(codex)  # type: ignore[arg-type]
        return controller, telegram, codex

    async def test_permissions_picker_is_available_during_active_turn(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller, telegram, codex = self._controller(Path(temp_dir))
            codex.state.thread_id = "thread-active-permissions"
            codex.is_busy = True
            codex.permission_mode = "ask"

            await dispatch_user_update(controller,
                message_event(1, 83, 101, 101, "private", "/permissions")
            )

            self.assertEqual(len(telegram.messages), 1)
            self.assertIn("Текущая задача продолжит работу", telegram.messages[0][1])
            self.assertEqual(
                telegram.reply_markups[-1]["inline_keyboard"][0][0]["text"],
                "› Спрашивать при необходимости ‹",
            )
            self.assertTrue(telegram.reply_markups[-1]["inline_keyboard"])

    async def test_compact_command_does_not_send_redundant_acceptance_when_idle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller, telegram, codex = self._controller(Path(temp_dir))
            codex.state.thread_id = "idle-thread"

            await dispatch_user_update(controller,
                message_event(1, 84, 101, 101, "private", "/compact")
            )
            await controller._finish_typing()

            self.assertTrue(codex.compacted)
            self.assertEqual(telegram.messages, [])

    async def test_non_destructive_pickers_and_rename_are_available_during_active_turn(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            controller, telegram, codex = self._controller(workspace)
            codex.state.thread_id = "thread-active-pickers"
            codex.working_directory = workspace
            codex.is_busy = True
            codex.permission_mode = "ask"
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, ("medium",), "medium")]

            commands = (
                "/rename active-test",
                "/files",
                "/chats",
                "/model",
                "/fast",
                "/skills",
                "/memories",
                "/mcp",
                "/language",
                "/mode",
            )
            for update_id, command in enumerate(commands, start=1):
                await dispatch_user_update(controller,
                    message_event(update_id, 100 + update_id, 101, 101, "private", command)
                )

            self.assertEqual(codex.renamed_chat_name, "active-test")
            self.assertTrue(codex.fast_enabled)
            self.assertEqual(codex.state.thread_id, "thread-active-pickers")
            self.assertTrue(all("Дождись завершения" not in text for _, text in telegram.messages))
            self.assertEqual(len(telegram.messages), len(commands))

    async def test_fork_during_active_turn_waits_without_interrupting_it(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller, telegram, codex = self._controller(Path(temp_dir))
            codex.state.thread_id = "thread-fork-after-turn"
            codex.is_busy = True

            await dispatch_user_update(controller,
                message_event(1, 120, 101, 101, "private", "/fork")
            )

            self.assertFalse(codex.forked)
            self.assertTrue(codex.is_busy)
            self.assertIn("после завершения текущей задачи", telegram.messages[-1][1])
            task = controller._fork_after_turn_task
            self.assertIsNotNone(task)

            codex.is_busy = False
            await task  # type: ignore[arg-type]

            self.assertTrue(codex.forked)
            self.assertEqual(codex.state.thread_id, "thread-forked")
            self.assertIn("Копия диалога создана", _plain_html(telegram.messages[-1][1]))

    async def test_recover_cancel_leaves_session_untouched_and_resumes_queue(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller, telegram, codex = self._controller(Path(temp_dir))
            codex.state.thread_id = "thread-recover-confirm"
            codex.compaction_barrier_pending = True
            codex.compaction_barrier_event.clear()
            await controller._send_to_codex(101, "queued before recover", 79)

            await dispatch_user_update(controller,
                message_event(1, 80, 101, 101, "private", "/recover")
            )

            pending = controller.pending_chat_recovery
            self.assertIsNotNone(pending)
            self.assertTrue(codex.recovery_held)
            self.assertFalse(controller._recovery_ready.is_set())
            self.assertEqual(codex.recovery_inspections, 0)
            recovery_rows = telegram.reply_markups[-1]["inline_keyboard"]
            self.assertEqual([len(row) for row in recovery_rows], [1, 1])
            cancel_data = recovery_rows[1][0]["callback_data"]
            await dispatch_user_update(controller,
                callback_event(2, "cancel-recovery", 101, 101, pending.message_id, cancel_data)  # type: ignore[union-attr]
            )

            self.assertIsNone(controller.pending_chat_recovery)
            self.assertFalse(codex.recovery_held)
            self.assertTrue(controller._recovery_ready.is_set())
            self.assertEqual(codex.recovery_calls, [])
            self.assertIn("отменено", telegram.edits[-1][2].lower())
            self.assertEqual(len(controller._compaction_input_queue), 1)

            codex.compaction_barrier_pending = False
            codex.compaction_barrier_event.set()
            queue_task = controller._compaction_input_queue_task
            self.assertIsNotNone(queue_task)
            await queue_task  # type: ignore[arg-type]
            self.assertEqual(codex.messages, ["queued before recover"])

    async def test_recover_lists_and_requires_confirmation_for_active_work_and_terminals(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller, telegram, codex = self._controller(Path(temp_dir))
            codex.state.thread_id = "thread-recover-impact"
            codex.recovery_snapshot = CodexRecoverySnapshot(
                "thread-recover-impact",
                "active",
                "turn-recover-impact",
                (
                    CodexBackgroundTerminal(
                        "terminal-impact",
                        "python worker.py --token secret-value",
                        "/workspace",
                        9001,
                        0.0,
                        0,
                    ),
                ),
            )

            await dispatch_user_update(controller,
                message_event(1, 81, 101, 101, "private", "/recover")
            )
            pending = controller.pending_chat_recovery
            self.assertIsNotNone(pending)
            reset_data = telegram.reply_markups[-1]["inline_keyboard"][0][0]["callback_data"]
            await dispatch_user_update(controller,
                callback_event(2, "inspect-recovery", 101, 101, pending.message_id, reset_data)  # type: ignore[union-attr]
            )

            pending = controller.pending_chat_recovery
            self.assertIsNotNone(pending)
            self.assertEqual(pending.stage, "impact")  # type: ignore[union-attr]
            self.assertIn("python worker.py", telegram.edits[-1][2])
            self.assertNotIn("secret-value", telegram.edits[-1][2])
            await dispatch_user_update(controller,
                message_event(3, 82, 101, 101, "private", "send another task")
            )
            self.assertEqual(codex.messages, [])

            apply_data = telegram.edit_markups[-1]["inline_keyboard"][0][0]["callback_data"]
            await dispatch_user_update(controller,
                callback_event(4, "apply-recovery", 101, 101, pending.message_id, apply_data)  # type: ignore[union-attr]
            )

            self.assertIsNone(controller.pending_chat_recovery)
            self.assertEqual(
                codex.recovery_calls,
                [("thread-recover-impact", {"terminal-impact"}, True)],
            )
            self.assertIn("Codex перезапущен", telegram.edits[-1][2])

    async def test_recovered_result_replies_to_source_and_closes_old_prompt_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.state.pending_turn = PendingTurnState(
                thread_id="thread-recover",
                turn_id="turn-recover",
                prompt_message_id=55,
                started_at=123,
                phase="delivery_pending",
                result_status="interrupted",
                prompt_message_ids=[66],
            )
            controller = TelegramUserController(
                AppConfig(
                    telegram_bot_token="token",
                    telegram_allowed_user_ids=(101,),
                    workspace_root=Path(temp_dir),
                    codex_bin="codex",
                    codex_model=None,
                    network_access=False,
                    approval_policy="on-request",
                    shell_timeout_seconds=60,
                    database_file=Path(temp_dir) / "state.sqlite3",
                ),
                telegram,
                object(),
                101,
            )  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]
            controller._turn_prompt_message_id = 55

            await controller._on_codex_finished(
                {"status": "interrupted", "text": "partial output", "recovered": True}
            )

            self.assertEqual(telegram.replies, [55])
            self.assertIn(
                _catalog_text("recovery.label.interrupted", message="partial output"),
                telegram.messages[0][1],
            )
            self.assertEqual(telegram.edits[0][1], 66)
            self.assertEqual(telegram.edit_markups[0], {"inline_keyboard": []})
            self.assertIsNone(codex.state.pending_turn)

    async def test_delete_is_cancelable_and_requires_explicit_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.state.thread_id = "thread-to-delete"
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller,
                message_event(1, 1, 101, 101, "private", "/delete")
            )
            confirmation = controller.delete_confirmation
            self.assertIsNotNone(confirmation)
            self.assertIn("inline_keyboard", telegram.reply_markups[-1])
            self.assertIsNone(codex.deleted_thread)

            await dispatch_user_update(controller,
                callback_event(
                    2,
                    "cancel-delete",
                    101,
                    101,
                    confirmation.message_id,  # type: ignore[union-attr]
                    f"td:{confirmation.token}:cancel",  # type: ignore[union-attr]
                )
            )
            self.assertIsNone(codex.deleted_thread)
            self.assertEqual(telegram.edits[-1][2], _catalog_text("thread_commands.label.delete_cancelled"))

            codex.state.thread_id = "thread-to-delete"
            await dispatch_user_update(controller,
                message_event(3, 3, 101, 101, "private", "/delete")
            )
            confirmation = controller.delete_confirmation
            self.assertIsNotNone(confirmation)
            await dispatch_user_update(controller,
                callback_event(
                    4,
                    "confirm-delete",
                    101,
                    101,
                    confirmation.message_id,  # type: ignore[union-attr]
                    f"td:{confirmation.token}:confirm",  # type: ignore[union-attr]
                )
            )
            self.assertEqual(codex.deleted_thread, "thread-to-delete")
            self.assertEqual(telegram.edits[-1][2], _catalog_text("thread_commands.label.deleted"))


class ModelEffortSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_model_settings_use_active_thread_before_global_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=workspace,
                codex_bin="codex",
                codex_model="gpt-6.2-sol",
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=workspace / "state.sqlite3",
            )
            store = RuntimeStateStore(config.database_file).for_user(101)
            store.save(RuntimeState(thread_id="thread-existing", cwd=str(workspace)))
            app_server = FakeAppServer(missing_thread=False)
            app_server.responses["model/list"] = {
                "data": [
                    {
                        "model": "gpt-6.2-sol",
                        "displayName": "GPT-6.2-Sol",
                        "isDefault": True,
                    },
                    {
                        "model": "gpt6-luna",
                        "displayName": "GPT-6-Luna",
                        "isDefault": False,
                        "defaultReasoningEffort": "medium",
                    },
                ],
                "nextCursor": None,
            }
            app_server.responses["thread/read"] = {
                "thread": {
                    "id": "thread-existing",
                    "model": "gpt6-luna",
                    "reasoningEffort": "high",
                }
            }

            async def no_status(_text: str, _command: object = None, _item_id: str | None = None) -> None:
                return None

            async def no_prompt(_method: str, _params: dict[str, Any]) -> dict[str, Any]:
                return {}

            with patch("telecodex.codex.session.CodexAppServer", return_value=app_server):
                session = CodexSession(config, store, no_status, no_status, no_status, no_prompt)
                models = await session.list_models()
                model, effort = await session.current_model_settings(models)

            self.assertEqual(model, "gpt6-luna")
            self.assertEqual(effort, "high")
            self.assertIn(
                ("thread/read", {"threadId": "thread-existing"}),
                app_server.requests,
            )

            store.save(RuntimeState())
            model, effort = await session.current_model_settings(models)
            self.assertEqual(model, "gpt-6.2-sol")
            self.assertIsNone(effort)

    async def test_model_list_efforts_are_parsed_and_sent_on_turn_start(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=workspace,
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=workspace / "state.sqlite3",
            )
            store = RuntimeStateStore(config.database_file).for_user(101)
            app_server = FakeAppServer()
            app_server.responses["model/list"] = {
                "data": [
                    {
                        "model": "gpt-6-luna",
                        "displayName": "GPT-6-Luna",
                        "isDefault": True,
                        "defaultReasoningEffort": "medium",
                        "supportedReasoningEfforts": [
                            {"reasoningEffort": effort, "description": effort}
                            for effort in ("low", "medium", "high", "xhigh", "max")
                        ],
                    }
                ],
                "nextCursor": None,
            }
            app_server.responses["thread/start"] = {"thread": {"id": "thread-luna"}}
            app_server.responses["turn/start"] = {"turn": {"id": "turn-luna"}}

            async def no_status(_text: str, _command: object = None, _item_id: str | None = None) -> None:
                return None

            async def no_prompt(_method: str, _params: dict[str, Any]) -> dict[str, Any]:
                return {}

            with patch("telecodex.codex.session.CodexAppServer", return_value=app_server):
                session = CodexSession(config, store, no_status, no_status, no_status, no_prompt)
                models = await session.list_models()
                await session.select_model("gpt-6-luna", "high")
                outcome = await session.send_message("Say OK")

            self.assertEqual(models[0].supported_reasoning_efforts, ("low", "medium", "high", "xhigh", "max"))
            self.assertEqual(models[0].default_reasoning_effort, "medium")
            self.assertEqual(outcome, "started")
            turn_params = next(params for method, params in app_server.requests if method == "turn/start")
            self.assertEqual(turn_params["model"], "gpt-6-luna")
            self.assertEqual(turn_params["effort"], "high")
            self.assertEqual(store.load().selected_effort, "high")

    async def test_thread_settings_update_saves_selected_effort(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=workspace,
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=workspace / "state.sqlite3",
            )
            store = RuntimeStateStore(config.database_file).for_user(101)
            store.save(RuntimeState(thread_id="thread-existing", cwd=str(workspace)))
            app_server = FakeAppServer(missing_thread=False)

            async def no_status(_text: str, _command: object = None, _item_id: str | None = None) -> None:
                return None

            async def no_prompt(_method: str, _params: dict[str, Any]) -> dict[str, Any]:
                return {}

            with patch("telecodex.codex.session.CodexAppServer", return_value=app_server):
                session = CodexSession(config, store, no_status, no_status, no_status, no_prompt)
                await session.select_model("gpt-6-luna", "xhigh")

            setting_params = next(
                params for method, params in app_server.requests if method == "thread/settings/update"
            )
            self.assertEqual(setting_params["model"], "gpt-6-luna")
            self.assertEqual(setting_params["effort"], "xhigh")
            self.assertEqual(store.load().selected_effort, "xhigh")

    async def test_model_picker_uses_same_message_for_model_and_effort(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [
                CodexModel(
                    "gpt-6-luna",
                    "GPT-6-Luna",
                    True,
                    ("low", "medium", "high", "xhigh", "max"),
                    "medium",
                )
            ]
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller, message_event(1, 1, 101, 101, "private", "/model"))
            picker = controller.model_picker
            self.assertIsNotNone(picker)
            message_id = picker.message_id  # type: ignore[union-attr]
            token = picker.token  # type: ignore[union-attr]
            await dispatch_user_update(controller,
                callback_event(2, "choose-luna", 101, 101, message_id, f"m:{token}:s:0")
            )

            self.assertIsNone(codex.state.selected_model)
            self.assertEqual(
                telegram.edits[-1][2],
                _catalog_text(
                    "models.label.effort_prompt",
                    model="GPT-6-Luna",
                    default_effort=_catalog_text("models.buttons.effort_names.medium"),
                ),
            )
            effort_keyboard = telegram.edit_markups[-1]
            self.assertEqual(effort_keyboard["inline_keyboard"][0][0]["callback_data"], f"m:{token}:d")
            await dispatch_user_update(controller,
                callback_event(3, "choose-high", 101, 101, message_id, f"m:{token}:e:1")
            )

            self.assertEqual((codex.state.selected_model, codex.state.selected_effort), ("gpt-6-luna", "high"))
            self.assertEqual(telegram.edits[-1][1], message_id)

            await dispatch_user_update(controller,
                callback_event(4, "choose-luna-again", 101, 101, message_id, f"m:{token}:s:0")
            )
            await dispatch_user_update(controller,
                callback_event(5, "choose-default", 101, 101, message_id, f"m:{token}:d")
            )
            self.assertEqual((codex.state.selected_model, codex.state.selected_effort), ("gpt-6-luna", "medium"))

            await dispatch_user_update(controller,
                callback_event(6, "reset-model", 101, 101, message_id, f"m:{token}:r")
            )
            self.assertEqual((codex.state.selected_model, codex.state.selected_effort), (None, None))

    async def test_model_picker_uses_active_thread_model_before_global_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.state.thread_id = "thread-luna"
            codex.thread_model = "gpt6-luna"
            codex.thread_effort = "high"
            codex.models = [
                CodexModel("gpt-6.2-sol", "GPT-6.2-Sol", True, ("low",), "low"),
                CodexModel("gpt6-luna", "GPT-6-Luna", False, ("low", "high"), "low"),
            ]
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller,
                message_event(1, 1, 101, 101, "private", "/model")
            )

            text = telegram.messages[-1][1]
            self.assertIn("GPT-6-Luna", text)
            self.assertNotIn("GPT-6.2-Sol", text)
            self.assertIn("Высокий (high)", text)
            labels = [
                button["text"]
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
            ]
            self.assertIn("› GPT-6-Luna ‹", labels)

    async def test_model_picker_uses_shared_page_counter_and_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [
                CodexModel(f"model-{index}", f"Model {index}", index == 0, ("low",), "low")
                for index in range(9)
            ]
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller,
                message_event(1, 1, 101, 101, "private", "/model")
            )

            picker = controller.model_picker
            self.assertIsNotNone(picker)
            assert picker is not None
            self.assertNotIn("Страница 1/2", telegram.messages[-1][1])
            first_pager = telegram.reply_markups[-1]["inline_keyboard"][-1]
            self.assertEqual([button["text"] for button in first_pager], ["«", "1/2", "»"])
            self.assertEqual(first_pager[0]["callback_data"], f"m:{picker.token}:p:1")
            self.assertEqual(first_pager[2]["callback_data"], f"m:{picker.token}:p:1")

            await dispatch_user_update(controller,
                callback_event(
                    2,
                    "wrap-model-left",
                    101,
                    101,
                    picker.message_id or 0,
                    first_pager[0]["callback_data"],
                )
            )
            last_pager = telegram.edit_markups[-1]["inline_keyboard"][-1]
            self.assertEqual(picker.page, 1)
            self.assertEqual([button["text"] for button in last_pager], ["«", "2/2", "»"])
            self.assertEqual(last_pager[2]["callback_data"], f"m:{picker.token}:p:0")

            await dispatch_user_update(controller,
                callback_event(
                    3,
                    "wrap-model-right",
                    101,
                    101,
                    picker.message_id or 0,
                    last_pager[2]["callback_data"],
                )
            )
            first_pager = telegram.edit_markups[-1]["inline_keyboard"][-1]
            self.assertEqual(picker.page, 0)
            self.assertEqual([button["text"] for button in first_pager], ["«", "1/2", "»"])

            edit_count = len(telegram.edits)
            await dispatch_user_update(controller,
                callback_event(
                    4,
                    "current-model-page",
                    101,
                    101,
                    picker.message_id or 0,
                    first_pager[1]["callback_data"],
                )
            )
            self.assertEqual(picker.page, 0)
            self.assertEqual(len(telegram.edits), edit_count)

            await dispatch_user_update(controller,
                callback_event(
                    5,
                    "next-model-page",
                    101,
                    101,
                    picker.message_id or 0,
                    first_pager[2]["callback_data"],
                )
            )
            second_pager = telegram.edit_markups[-1]["inline_keyboard"][-1]
            self.assertEqual([button["text"] for button in second_pager], ["«", "2/2", "»"])
            self.assertEqual(second_pager[0]["callback_data"], f"m:{picker.token}:p:0")

            await dispatch_user_update(controller,
                callback_event(
                    6,
                    "previous-model-page",
                    101,
                    101,
                    picker.message_id or 0,
                    second_pager[0]["callback_data"],
                )
            )
            self.assertEqual(
                [button["text"] for button in telegram.edit_markups[-1]["inline_keyboard"][-1]],
                ["«", "1/2", "»"],
            )


class OpenRouterModelPickerTests(unittest.IsolatedAsyncioTestCase):
    async def test_preset_picker_paginates_and_commits_after_effort_choice(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, (), None)]
            codex.openrouter_presets = [
                OpenRouterPreset(f"preset-{index}", f"Preset {index}")
                for index in range(8)
            ]
            codex.openrouter_presets.append(
                OpenRouterPreset("codex-harness", "Codex Harness")
            )
            preset_model = "@preset/codex-harness"
            codex.openrouter_models[preset_model] = CodexModel(
                preset_model,
                "Codex Harness",
                False,
                ("high", "low"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(
                controller,
                message_event(1, 1, 101, 101, "private", "/model"),
            )
            picker = controller.model_picker
            assert picker is not None
            message_id = picker.message_id or 0
            openrouter_presets_button = next(
                button
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{picker.token}:q"
            )
            await dispatch_user_update(
                controller,
                callback_event(
                    2,
                    "openrouter-presets",
                    101,
                    101,
                    message_id,
                    openrouter_presets_button["callback_data"],
                ),
            )
            self.assertTrue(picker.showing_openrouter_presets)
            self.assertEqual(codex.openrouter_preset_list_calls, 1)
            first_page_buttons = [
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
            ]
            self.assertTrue(any(button["text"] == "Preset 0" for button in first_page_buttons))
            self.assertFalse(any(button["text"] == "Preset 8" for button in first_page_buttons))
            next_page = next(
                button
                for button in first_page_buttons
                if button["callback_data"] == f"m:{picker.token}:pp:p:1"
            )
            await dispatch_user_update(
                controller,
                callback_event(3, "next-presets", 101, 101, message_id, next_page["callback_data"]),
            )
            self.assertEqual(picker.openrouter_presets_page, 1)
            last_preset_button = next(
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{picker.token}:pv:8"
            )
            await dispatch_user_update(
                controller,
                callback_event(
                    4,
                    "choose-preset",
                    101,
                    101,
                    message_id,
                    last_preset_button["callback_data"],
                ),
            )

            self.assertFalse(picker.showing_openrouter_presets)
            self.assertEqual(picker.pending_openrouter_model_slug, "@preset/codex-harness")
            self.assertEqual(codex.provider_model_calls, [])
            self.assertEqual(
                codex.prepared_openrouter_model_calls,
                ["@preset/codex-harness"],
            )
            self.assertTrue(any("Выбери глубину рассуждений" in edit for _, _, edit in telegram.edits))
            low_button = next(
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
                if button["text"] == "Низкий (low)"
            )
            await dispatch_user_update(
                controller,
                callback_event(
                    5,
                    "select-preset-low",
                    101,
                    101,
                    message_id,
                    low_button["callback_data"],
                ),
            )

            self.assertEqual(
                codex.provider_model_calls,
                [(OPENROUTER_PROVIDER_ID, "@preset/codex-harness", "low")],
            )
            self.assertEqual(
                (picker.current_model, picker.current_effort),
                ("@preset/codex-harness", "low"),
            )
            self.assertIsNone(picker.pending_openrouter_model_slug)
            self.assertIn("Пресет OpenRouter выбран", telegram.messages[-1][1])

    async def test_back_from_preset_effort_returns_to_presets_without_changing_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, (), None)]
            codex.state.selected_model = "gpt-6-luna"
            codex.openrouter_presets = [OpenRouterPreset("codex-harness", "Codex Harness")]
            codex.openrouter_models["@preset/codex-harness"] = CodexModel(
                "@preset/codex-harness",
                "Codex Harness",
                False,
                ("high", "low"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(
                controller,
                message_event(1, 1, 101, 101, "private", "/model"),
            )
            picker = controller.model_picker
            assert picker is not None
            message_id = picker.message_id or 0
            await dispatch_user_update(
                controller,
                callback_event(2, "open-presets", 101, 101, message_id, f"m:{picker.token}:q"),
            )
            await dispatch_user_update(
                controller,
                callback_event(3, "choose-preset", 101, 101, message_id, f"m:{picker.token}:pv:0"),
            )
            await dispatch_user_update(
                controller,
                callback_event(4, "back-from-effort", 101, 101, message_id, f"m:{picker.token}:b"),
            )

            self.assertTrue(picker.showing_openrouter_presets)
            self.assertEqual(picker.current_model, "gpt-6-luna")
            self.assertEqual(codex.provider_model_calls, [])
            self.assertIsNone(picker.pending_openrouter_model_slug)

    async def test_preset_list_error_explains_management_key_setup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, (), None)]
            codex.openrouter_preset_error = RuntimeError("management key missing")
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(
                controller,
                message_event(1, 1, 101, 101, "private", "/model"),
            )
            picker = controller.model_picker
            assert picker is not None
            await dispatch_user_update(
                controller,
                callback_event(2, "open-presets", 101, 101, picker.message_id or 0, f"m:{picker.token}:q"),
            )

            self.assertIn("OPENROUTER_MANAGEMENT_KEY", telegram.messages[-1][1])

    async def test_openrouter_slug_shows_model_levels_and_saves_effort_to_openrouter(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, ("low",), "low")]
            slug = "deepseek/deepseek-v4.1-flash-1017"
            codex.openrouter_models[slug] = CodexModel(
                slug,
                "DeepSeek V4.1 Flash 1017",
                False,
                ("max", "high", "low", "none"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller, message_event(1, 1, 101, 101, "private", "/model"))
            picker = controller.model_picker
            assert picker is not None
            token = picker.token
            message_id = picker.message_id or 0
            openrouter_button = next(
                button
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{token}:o"
            )
            await dispatch_user_update(
                controller,
                callback_event(2, "openrouter", 101, 101, message_id, openrouter_button["callback_data"]),
            )
            await dispatch_user_update(
                controller,
                message_event(3, 2, 101, 101, "private", slug),
            )

            self.assertEqual(picker.current_model, "gpt-6-luna")
            self.assertEqual(picker.pending_openrouter_model_slug, slug)
            self.assertIn(slug, picker.openrouter_model_slugs)
            self.assertEqual(picker.models[picker.effort_model_index].model, slug)  # type: ignore[index]
            self.assertEqual(codex.provider_model_calls, [])
            self.assertEqual(codex.prepared_openrouter_model_calls, [slug])
            self.assertFalse(any("Модель OpenRouter выбрана" in text for _chat, text in telegram.messages))
            self.assertEqual(
                telegram.edit_markups[-1]["inline_keyboard"][0][0]["callback_data"],
                f"m:{token}:d",
            )
            effort_buttons = [
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
            ]
            self.assertFalse(any("Средний" in button["text"] for button in effort_buttons))
            low_button = next(button for button in effort_buttons if button["text"] == "Низкий (low)")
            await dispatch_user_update(
                controller,
                callback_event(4, "select-low", 101, 101, message_id, low_button["callback_data"]),
            )

            self.assertEqual(
                codex.provider_model_calls,
                [(OPENROUTER_PROVIDER_ID, slug, "low")],
            )
            self.assertEqual((picker.current_model, picker.current_effort), (slug, "low"))
            self.assertIsNone(picker.pending_openrouter_model_slug)
            self.assertIn("Модель OpenRouter выбрана", telegram.messages[-1][1])
            self.assertEqual(telegram.replies[-1], 2)

    async def test_back_from_pending_openrouter_effort_keeps_the_current_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, (), None)]
            slug = "deepseek/deepseek-v4.1-flash-1017"
            codex.openrouter_models[slug] = CodexModel(
                slug,
                "DeepSeek V4.1 Flash 1017",
                False,
                ("max", "high", "low", "none"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller, message_event(1, 1, 101, 101, "private", "/model"))
            picker = controller.model_picker
            assert picker is not None
            message_id = picker.message_id or 0
            openrouter_button = next(
                button
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{picker.token}:o"
            )
            await dispatch_user_update(
                controller,
                callback_event(2, "openrouter", 101, 101, message_id, openrouter_button["callback_data"]),
            )
            await dispatch_user_update(controller, message_event(3, 2, 101, 101, "private", slug))
            back_button = next(
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
                if button["text"] == "‹ К моделям"
            )
            await dispatch_user_update(
                controller,
                callback_event(4, "cancel-effort", 101, 101, message_id, back_button["callback_data"]),
            )

            self.assertEqual(codex.provider_model_calls, [])
            self.assertEqual(codex.model_provider, OPENAI_PROVIDER_ID)
            self.assertEqual(picker.current_model, "gpt-6-luna")
            self.assertIsNone(picker.pending_openrouter_model_slug)
            self.assertNotIn(slug, picker.openrouter_model_slugs)
            self.assertNotIn(slug, [model.model for model in picker.models])

    async def test_active_openrouter_slug_is_restored_into_model_picker(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            slug = "anthropic/claude-opus-5"
            codex.model_provider = OPENROUTER_PROVIDER_ID
            codex.state.selected_model = slug
            codex.openrouter_models[slug] = CodexModel(
                slug,
                "Claude Opus 5",
                False,
                ("max", "xhigh", "high", "medium", "low"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller, message_event(1, 1, 101, 101, "private", "/model"))

            picker = controller.model_picker
            assert picker is not None
            self.assertIn(slug, picker.openrouter_model_slugs)
            self.assertIn(slug, [model.model for model in picker.models])
            await dispatch_user_update(
                controller,
                callback_event(2, "choose-claude", 101, 101, picker.message_id or 0, f"m:{picker.token}:s:0"),
            )
            labels = [
                button["text"]
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
            ]
            self.assertTrue(any("Максимальный (max)" in label for label in labels))
            max_button = next(
                button
                for row in telegram.edit_markups[-1]["inline_keyboard"]
                for button in row
                if button["text"] == "Максимальный (max)"
            )
            await dispatch_user_update(
                controller,
                callback_event(3, "select-max", 101, 101, picker.message_id or 0, max_button["callback_data"]),
            )
            self.assertEqual(
                codex.provider_model_calls,
                [(OPENROUTER_PROVIDER_ID, slug, "max")],
            )

    async def test_slug_input_is_consumed_and_can_be_cancelled_by_a_command(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                telegram_bot_token="token",
                telegram_allowed_user_ids=(101,),
                workspace_root=Path(temp_dir),
                codex_bin="codex",
                codex_model=None,
                network_access=False,
                approval_policy="on-request",
                shell_timeout_seconds=60,
                database_file=Path(temp_dir) / "state.sqlite3",
                codex_openrouter_enabled=True,
            )
            telegram = FakeTelegram()
            codex = FakeCodex()
            codex.models = [CodexModel("gpt-6-luna", "GPT-6-Luna", True, ("low",), "low")]
            slug = "anthropic/claude-sonnet-4.6"
            codex.openrouter_models[slug] = CodexModel(
                slug,
                "Claude Sonnet 4.6",
                False,
                ("max", "high", "low"),
                "high",
            )
            controller = TelegramUserController(config, telegram, object(), 101)  # type: ignore[arg-type]
            controller.bind_codex(codex)  # type: ignore[arg-type]

            await dispatch_user_update(controller, message_event(1, 1, 101, 101, "private", "/model"))
            picker = controller.model_picker
            assert picker is not None
            openrouter_button = next(
                button
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{picker.token}:o"
            )
            self.assertEqual(openrouter_button["text"], "OpenRouter: ввести slug")

            await dispatch_user_update(
                controller,
                callback_event(2, "openrouter-model", 101, 101, picker.message_id or 0, openrouter_button["callback_data"]),
            )
            self.assertTrue(picker.awaiting_openrouter_model)
            self.assertIn("провайдер/модель", telegram.edits[-1][2])

            await dispatch_user_update(
                controller,
                message_event(3, 2, 101, 101, "private", "not-a-slug"),
            )
            self.assertEqual(codex.messages, [])
            self.assertIn("Неверный формат slug", telegram.messages[-1][1])
            self.assertTrue(picker.awaiting_openrouter_model)

            await dispatch_user_update(
                controller,
                message_event(4, 3, 101, 101, "private", "/help"),
            )
            self.assertFalse(picker.awaiting_openrouter_model)
            self.assertEqual(codex.messages, [])

            await dispatch_user_update(controller, message_event(5, 4, 101, 101, "private", "/model"))
            picker = controller.model_picker
            assert picker is not None
            openrouter_callback = next(
                button["callback_data"]
                for row in telegram.reply_markups[-1]["inline_keyboard"]
                for button in row
                if button["callback_data"] == f"m:{picker.token}:o"
            )
            await dispatch_user_update(
                controller,
                callback_event(6, "openrouter-model-again", 101, 101, picker.message_id or 0, openrouter_callback),
            )
            await dispatch_user_update(
                controller,
                message_event(7, 5, 101, 101, "private", slug),
            )

            self.assertEqual(codex.provider_model_calls, [])
            self.assertEqual(picker.pending_openrouter_model_slug, slug)
            self.assertTrue(
                "Выбери глубину рассуждений" in telegram.edits[-1][2]
            )
            self.assertEqual(codex.messages, [])
            self.assertFalse(picker.awaiting_openrouter_model)

            await dispatch_user_update(
                controller,
                callback_event(8, "confirm-default-effort", 101, 101, picker.message_id or 0, f"m:{picker.token}:d"),
            )
            self.assertEqual(codex.provider_model_calls, [(OPENROUTER_PROVIDER_ID, slug, "high")])
            self.assertIn("Модель OpenRouter выбрана", telegram.messages[-1][1])
            self.assertEqual(telegram.replies[-1], 5)


class PickerPaginationTests(unittest.TestCase):
    def test_two_column_pages_hold_ten_items_and_show_total(self) -> None:
        buttons = [
            {"text": f"item {index}", "callback_data": f"item:{index}"}
            for index in range(11)
        ]

        self.assertEqual(page_count(10), 1)
        self.assertEqual(page_count(11), 2)
        self.assertEqual([len(row) for row in two_column_rows(buttons, 0)], [2, 2, 2, 2, 2])
        self.assertEqual([len(row) for row in two_column_rows(buttons, 1)], [1])
        self.assertEqual(
            [button["text"] for button in navigation_row(0, 2, "<", "{current}/{total}", ">", "x")],
            ["<", "1/2", ">"],
        )

    def test_navigation_row_wraps_from_first_to_last_and_last_to_first(self) -> None:
        first_page = navigation_row(0, 3, "<", "{current}/{total}", ">", "x")
        last_page = navigation_row(2, 3, "<", "{current}/{total}", ">", "x")

        self.assertEqual(first_page[0]["callback_data"], "x:p:2")
        self.assertEqual(last_page[2]["callback_data"], "x:p:0")
