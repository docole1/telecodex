# Security and logging

## Access boundaries

- Only IDs listed in `TELEGRAM_ALLOWED_USER_IDS` may operate private contexts
  or attached groups.
- Group trigger words decide which group messages are forwarded to Codex;
  they do not grant group members operator permissions.
- The opt-in all-messages group mode does not expand the `TELEGRAM_ALLOWED_USER_IDS`
  boundary. It forwards ordinary messages only from users who already have
  access to that attached group.
- `/shell` is host execution as the TeleCodex Linux user, not a sandbox.
- Workspace checks protect file browsing and initial shell working directory;
  they do not constrain arbitrary shell commands.
- MCP STDIO servers also run as the TeleCodex Unix user and are not isolated by
  Codex's command sandbox.
- MCP environment forwarding is restricted by `TELECODEX_MCP_ENV_VARS` and
  explicit variable references in server configuration. Protected
  `TELECODEX_*`, `TELEGRAM_*`, `CODEX_*`, and `OPENAI_*` variables, plus
  `OPENROUTER_MANAGEMENT_KEY`, are never forwarded.
- `OPENROUTER_MANAGEMENT_KEY` is used only for preset metadata requests. Shell,
  MCP, and Codex app-server subprocesses do not receive it.
- `CODEX_NETWORK_ACCESS=false` disables network access for Codex commands in
  the configured sandboxed permission profiles. It does not disable built-in
  web search, MCP server traffic, or Codex app-server service requests. The
  `/permissions` Full Access mode bypasses the command sandbox.

## Logging invariants

TeleCodex emits one JSON object per log line. `LOG_LEVEL` defaults to `INFO`;
`DEBUG` adds transport-stage metadata without RPC payloads. Every Telegram
update has a correlation ID. Telegram user and chat IDs are represented by
HMAC pseudonyms; `LOG_ID_SALT` can keep pseudonyms stable when the bot token
changes.

Never log user text, prompts, assistant answers, shell argv, attachment
contents, authorization headers, bot/API tokens, or device codes. Codex RPC
logs may include method, request ID, timeout, duration, and error code, but
not payloads. Exceptions and the bounded Codex stderr tail are redacted before
emission. URLs, query values, and authorization headers must not appear in
diagnostics.

Use `logging_config.bind_log_context`, `isolated_log_context`,
`log_identifier`, and `log_exception` to preserve correlation while avoiding
raw identifiers and secrets.
