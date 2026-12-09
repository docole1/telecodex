# Runtime and module boundaries

## Runtime graph

```text
telecodex.__main__
  -> config.load_config()
  -> service.TeleCodexService
       -> telegram.api.create_telegram_bot (Aiogram Bot API client)
       -> telegram.routers.TelegramUpdateRouters (dispatcher and routes)
            -> telegram.polling middleware (durable offsets and context parsing)
       -> telegram.media_groups.TelegramMediaGroupBuffer
       -> telegram.controller.TelegramController (authorization and routing)
            -> one telegram.user_controller.TelegramUserController per
               authorized private user or attached group
                 -> codex.session.CodexSession
                      -> codex.app_server.CodexAppServer (local stdio)
                 -> shell.runner.ShellRunner (host Linux environment)
                     -> shell.session.ShellSession (interactive PTY, on demand)
       -> state.RuntimeStateStore -> state.sqlite.SQLiteStateBackend
       -> recovery_supervisor.RecoverySupervisor
```

`TeleCodexService` owns Aiogram polling, update-offset middleware,
media-group buffering, watchdog notifications, and resource shutdown.
Controllers must not start additional polling loops.

See the [code map](../development/code-map.md) for per-file responsibilities
and entry points. `.env.example` defines runtime settings; `deploy/` contains
systemd examples.

## Dependency direction

- `CodexSession` receives callbacks from `TelegramUserController`; it does not
  import Telegram modules.
- `TelegramController` applies cross-context authorization and dispatches to
  per-context controllers.
- `TelegramUserController` owns one private or group UI context and its active
  Codex and shell sessions.
- `RuntimeStateStore` is the public state facade; SQLite is the persistent
  backend.
- `TeleCodexService` is the composition and lifecycle root.

Keep protocol-specific Codex details in `codex/`, Telegram update and UI
behavior in `telegram/`, and persistent contracts in `state/`.
