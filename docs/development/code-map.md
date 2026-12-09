# Code map

This map describes maintained files and where to begin when changing behavior.
It records responsibilities and stable entry points, not every helper or line
number. Re-check the source before relying on a description.

## Repository and deployment

| File | Purpose |
| --- | --- |
| `.env.example` | Environment variable template and short configuration notes. |
| `.gitignore` | Excludes secrets, local state, generated files, test-user data, and one-off plans. |
| `LICENSE` | MIT license text. |
| `pyproject.toml` | Package metadata, dependencies, console entry point, and tool configuration. |
| `deploy/telecodex.service` | systemd service template with replaceable user and installation paths. |
| `deploy/telecodex-watchdog.conf` | systemd watchdog drop-in example. |
| `docs/README.md` | Documentation entry point and links. |
| `docs/operations.md` | Linux service, logs, diagnostics, and state-export procedures. |
| `docs/architecture/runtime.md` | Runtime composition and module boundaries. |
| `docs/architecture/telegram.md` | Telegram routing, group policy, commands, and delivery behavior. |
| `docs/architecture/codex.md` | Codex turns, features, event handling, and MCP behavior. |
| `docs/architecture/state-and-recovery.md` | SQLite responsibilities and pending-turn recovery. |
| `docs/architecture/shell-files-and-attachments.md` | Host shell, workspace files, documents, and audio behavior. |
| `docs/architecture/security-and-logging.md` | Access, secret handling, and logging invariants. |
| `docs/development/code-map.md` | Per-file source and test inventory. |
| `docs/development/testing.md` | Test commands and code-change conventions. |

## Package and service

| File | Purpose and main entry point |
| --- | --- |
| `src/telecodex/__init__.py` | Package docstring and version. |
| `src/telecodex/__main__.py` | CLI entry point; `main()` dispatches `run` or `state export-json`. |
| `src/telecodex/config.py` | `AppConfig`, environment parsing/validation, proxy settings, and state paths; start at `load_config()`. |
| `src/telecodex/service.py` | `TeleCodexService`: dependency composition, Telegram polling, update correlation, and shutdown. |
| `src/telecodex/recovery_supervisor.py` | `RecoverySupervisor`: pending-turn reconciliation and quiet-turn recovery offers. |
| `src/telecodex/doctor.py` | `/doctor` report data and asynchronous Telegram/Codex health checks. |
| `src/telecodex/systemd.py` | `SystemdNotifier`: systemd READY/WATCHDOG datagrams. |
| `src/telecodex/group_triggers.py` | Trigger parsing, normalization, and removal from group messages. |
| `src/telecodex/workspace_files.py` | `WorkspaceFileBrowser`: bounded file listing, previews, downloads, and folder ZIP creation. |
| `src/telecodex/i18n.py` | `TextCatalog`: loads and renders the user-facing catalog. |
| `src/telecodex/texts/*.json` | Bot-visible Russian, English, and system text catalogs. |
| `src/telecodex/logging_config.py` | JSON logging, redaction, HMAC pseudonyms, exception formatting, and log-context propagation. |

## Codex integration

| File | Purpose and main entry point |
| --- | --- |
| `src/telecodex/codex/__init__.py` | Package marker for Codex app-server integration. |
| `src/telecodex/codex/app_server.py` | `CodexAppServer`: launches app-server over stdio, validates authentication, and builds its environment. |
| `src/telecodex/codex/model_catalog.py` | OpenRouter model metadata, hidden Codex aliases, context limits, and reasoning-effort options. |
| `src/telecodex/codex/openrouter_presets.py` | Read-only OpenRouter preset listing, version lookup, and metadata contracts. |
| `src/telecodex/codex/rpc.py` | `JsonRpcProcess`: JSON-RPC transport over subprocess stdio. |
| `src/telecodex/codex/session.py` | `CodexSession`: selected thread, turns, app-server events, recovery, and bot-exposed Codex features. |
| `src/telecodex/codex/settings.py` | Model, effort, service-tier, skill, memory, and collaboration-mode RPC settings. |
| `src/telecodex/codex/mcp_session.py` | MCP lifecycle and configuration reload for one Codex context. |
| `src/telecodex/codex/turn_history.py` | Thread history reads, assistant previews, and turn result lookup. |
| `src/telecodex/codex/types.py` | Shared Codex session, model, goal, skill, and terminal contracts. |
| `src/telecodex/codex/permissions.py` | Converts TeleCodex permission modes to app-server thread/turn parameters. |
| `src/telecodex/codex/mcp.py` | MCP server/tool contracts, config validation, and status parsing. |
| `src/telecodex/codex/command_prompts.py` | Internal prompt templates for `/recap`, `/init`, and Goal continuation fallback. |

## Telegram integration

| File | Purpose and main entry point |
| --- | --- |
| `src/telecodex/telegram/__init__.py` | Package marker for Bot API and update handling. |
| `src/telecodex/telegram/api.py` | Aiogram Bot creation, Bot API file transfer, optional proxy, and formatting fallback. |
| `src/telecodex/telegram/updates.py` | Incoming update contracts and pure parsing through `parse_update()` / `parse_command()`. |
| `src/telecodex/telegram/controller.py` | `TelegramController`: operator authorization, cross-context routing, and group setup. |
| `src/telecodex/telegram/routers.py` | Aiogram router registration for message and callback commands. |
| `src/telecodex/telegram/polling.py` | Aiogram polling middleware, durable update offsets, and update dispatch. |
| `src/telecodex/telegram/command_handlers.py` | Named Bot API command handlers routed to the user or group controller. |
| `src/telecodex/telegram/callback_handlers.py` | Callback-prefix routing for Telegram pickers and confirmations. |
| `src/telecodex/telegram/user_controller.py` | `TelegramUserController`: one context's commands, callbacks, prompts, messages, and shell/Codex interaction. |
| `src/telecodex/telegram/pickers.py` | Ephemeral picker state for model, directory, chats, permissions, MCP, and other menus. |
| `src/telecodex/telegram/user_settings.py` | Per-thread model/provider selection, language, mode, permissions, memory, and skills UI. |
| `src/telecodex/telegram/new_chat_defaults.py` | Private-operator defaults for newly created conversations. |
| `src/telecodex/telegram/user_files.py` | Workspace file picker, previews, file downloads, and folder ZIP delivery. |
| `src/telecodex/telegram/user_processes.py` | Background-terminal listing and termination UI. |
| `src/telecodex/telegram/user_shell.py` | Interactive and one-shot host shell controls for one context. |
| `src/telecodex/telegram/user_state.py` | In-memory pending approval/input, thread-switch, recovery, and queued-activity contracts. |
| `src/telecodex/telegram/markdown_input.py` | Markdown prompt and entity conversion for Telegram messages. |
| `src/telecodex/telegram/mcp.py` | `McpTelegramMixin`: MCP setup, OAuth, elicitation, and status UI. |
| `src/telecodex/telegram/media_groups.py` | `TelegramMediaGroupBuffer`: joins album updates before attachment processing. |
| `src/telecodex/telegram/activity.py` | Formats app-server activity into detailed-mode Telegram messages. |
| `src/telecodex/telegram/formatting.py` | Plain-text splitting/truncation and shell command display formatting. |
| `src/telecodex/telegram/reply_format.py` | `format_long_text()`: splits long assistant replies while preserving fences and tables. |
| `src/telecodex/telegram/pagination.py` | Inline-keyboard page counts, rows, and navigation layout. |

## State, shell, and input processing

| File | Purpose and main entry point |
| --- | --- |
| `src/telecodex/state/__init__.py` | Stable public re-exports of state models and scoped stores. |
| `src/telecodex/state/models.py` | In-memory runtime, thread, and pending-turn data contracts. |
| `src/telecodex/state/store.py` | `RuntimeStateStore` and scoped user/group facades; normalizes public state operations. |
| `src/telecodex/state/sqlite.py` | `SQLiteStateBackend`: schema, transactions, migration, serialization, and JSON export. |
| `src/telecodex/state/codec.py` | Converts between state models and their serialized SQLite/JSON forms. |
| `src/telecodex/state/legacy_json.py` | Reads an existing legacy JSON state file for one-time SQLite import. |
| `src/telecodex/shell/__init__.py` | Package marker separating host shell support from Codex conversations. |
| `src/telecodex/shell/runner.py` | `ShellRunner`: one-shot host command execution with timeout and output/environment controls. |
| `src/telecodex/shell/session.py` | `ShellSession`: persistent interactive Bash PTY, output capture, stop, and cleanup. |
| `src/telecodex/shell/pty_helper.py` | Starts Bash attached to the PTY as the session subprocess helper. |
| `src/telecodex/documents/__init__.py` | Package marker for Telegram attachment processing. |
| `src/telecodex/documents/models.py` | Telegram and prepared-attachment data contracts. |
| `src/telecodex/documents/processor.py` | Downloads and prepares documents, images, and attachment context files. |
| `src/telecodex/audio/__init__.py` | Package marker for local audio transcription. |
| `src/telecodex/audio/transcriber.py` | `LocalAudioTranscriber`: duration checks and local faster-whisper transcription. |
| `src/telecodex/update_checker.py` | Checks GitHub Releases and reports newer stable releases to Telegram contexts. |

## Tests

| File | Main coverage |
| --- | --- |
| `tests/multi_user_test_support.py` | Shared fake app-server, Telegram client, Codex session, and update-dispatch helpers. |
| `tests/test_audio_and_groups.py` | Local transcription, audio handling, group triggers, and all-messages mode. |
| `tests/test_codex_app_server.py` | Provider authentication, OpenRouter configuration, and app-server command construction. |
| `tests/test_codex_recovery.py` | Thread recovery, active writers, compaction state, and token-usage events. |
| `tests/test_codex_session.py` | Thread lifecycle, provider/model settings, turns, and session recovery. |
| `tests/test_i18n.py` | Catalog loading, language lookup, and formatting. |
| `tests/test_logging_config.py` | Structured output, redaction, exception traces, and log-context propagation. |
| `tests/test_mcp.py` | MCP validation, env filtering, config/OAuth flow, elicitation, and safe activity output. |
| `tests/test_model_catalog.py` | OpenRouter model/preset context, reasoning metadata, alias construction, and cache behavior. |
| `tests/test_openrouter_presets.py` | OpenRouter preset API pagination, active-version parsing, and invalid-response handling. |
| `tests/test_multi_user.py` | User/group context routing, shared state, and operator authorization. |
| `tests/test_nonideal_user_flows.py` | Workspace switching, shell/Codex separation, and chat-copy behavior. |
| `tests/test_recovery_supervisor.py` | Pending-turn reconciliation, quiet-turn offers, and systemd notifier behavior. |
| `tests/test_shell_and_files.py` | Shell controls, workspace browsing, previews, and downloads. |
| `tests/test_shell_runner.py` | One-shot shell execution, workspace cwd checks, timeout, and output constraints. |
| `tests/test_sqlite_state.py` | SQLite integrity, supported schema migration, facade, and JSON import/export. |
| `tests/test_telegram_activity.py` | Telegram commands for plans, goals, skills, memories, and Codex activity. |
| `tests/test_telegram_api.py` | Bot API request handling, file transfer, and formatting fallback. |
| `tests/test_telegram_conversations.py` | Thread commands, model/provider/effort pickers, and conversation UI. |
| `tests/test_telegram_markdown.py` | Telegram Markdown/HTML splitting and formatting. |
| `tests/test_telegram_polling.py` | Update routing, durable offsets, retry behavior, and polling health. |
| `tests/test_telegram_router.py` | Aiogram router registration and cross-context callback dispatch. |
| `tests/test_workspace_files.py` | Workspace file listing, preview, download, and path/symlink restrictions. |
