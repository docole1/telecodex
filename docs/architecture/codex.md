# Codex app-server integration

## Process and RPC

TeleCodex starts the Codex app-server locally over stdio. With the `openai`
provider it requires ChatGPT sign-in. With `ori_openrouter` it uses the Ori
credential helper and requires OpenAI authentication to be disabled. It
forwards only allowlisted MCP environment values. RPC payloads are not logged.
Per-file entry points are listed in the
[code map](../development/code-map.md).

Codex sessions report status, completion, final results, and user prompts via
callbacks supplied by `TelegramUserController`. Codex code must not import
Telegram modules.

## Thread and turn behavior

- Turns are persisted as pending before they start and reconciled after a
  service restart; prompts are never automatically replayed.
- Confirmed switching interrupts once and reconciles the turn. If it remains
  active, only the affected context's app-server is stopped and the outcome is
  unknown.
- `/recover` uses a separate per-context recovery lock. After inspection, it
  requires a second confirmation for a non-idle or unknown thread, pending
  compaction, or background terminals. It restarts only that context's
  app-server, resumes the same `thread_id`, and verifies an idle thread with no
  background terminals before reopening prompt submission. It never replays an
  uncertain prompt.
- Active `commandExecution` items are tracked separately so a silent but
  long-running CLI command does not trigger quiet-turn recovery.
- Manual compaction is a turn-boundary barrier. It waits for the active turn's
  completion delivery, an idle `thread/read`, and no active `commandExecution`
  items before calling `thread/compact/start`. Existing background terminals
  remain running during and after compaction. Stale compaction state is cleared
  only after Codex confirms the thread is idle.
- Thread operation waits are bounded. A completion callback timeout does not
  cancel that callback or claim that the turn ended.
- Turn start and steering are serialized against `thread/unsubscribe` with a
  thread-use lock. Terminal events for a different turn are ignored and
  logged.
- App-server events can include nested turns; completion is correlated through
  `rootTurnId` where needed.
- Context-compaction notifications are shown only for the selected thread;
  compactions in child threads are excluded. The log records hashed event
  identifiers and the latest reported token count at each lifecycle event.

## Model providers and context windows

The provider is stored with each Codex thread. OpenAI subscription threads use
the bundled Codex model catalog and the service user's active Codex Home
configuration, including `model_context_window` and
`model_auto_compact_token_limit`.

`/model` accepts an OpenRouter slug such as `provider/model` and lists OpenRouter
presets when `OPENROUTER_MANAGEMENT_KEY` is configured. A preset is applied as
the OpenRouter model id `@preset/<slug>`, so its model, provider routing,
fallbacks, and other request settings remain managed in OpenRouter. The
management key needs `Presets → Read Only` access in the same workspace as Ori's
inference key. It is used only by TeleCodex for preset discovery and metadata;
it is not passed to Codex app-server or shell subprocesses.

For ordinary slugs, TeleCodex loads context length and reasoning settings from
OpenRouter's model catalog. For presets, it reads the active preset version,
then builds a hidden Codex catalog alias from its underlying model metadata.
The alias records model-specific reasoning efforts, its default, and whether
reasoning is mandatory. The picker uses `supported_efforts` from the model
entry; a `null` list expands to the documented gateway levels. If only
`default_effort` is reported, the picker offers that provider default but does
not invent alternatives. `none` is omitted when reasoning is mandatory. Alias
creation requires a positive `context_length`. A preset with fallback models
uses the smallest known context window and the effort levels common to all
fallback models. When the preset sets `reasoning.effort`, the picker uses that
as its default. OpenRouter aliases use direct local Codex tools rather than the
bundled model's Code Mode or multi-agent routing. Catalog cache entries include
the active preset version id.
An active session checks the preset catalog at most once per minute while
idle. An explicit model selection refreshes it immediately. Catalog changes
are deferred until the current turn or manual compaction finishes, because
installing a new catalog restarts that context's app-server.

The OpenRouter app-server receives `model_context_window` set to the selected
model's maximum context length. The alias applies Codex's effective-window
percentage, so `/status` reports the usable window rather than the raw provider
maximum. OpenAI app-servers receive no OpenRouter context override and continue
to use the Codex Home configuration. `/status` uses the selected OpenRouter
alias window to avoid retaining a stale denominator from an earlier model.
The used-token figure is the most recent usage estimate reported by Codex,
not the complete internal counter used for compaction decisions. That counter
can include additional history, so compaction may start while `/status` shows
space remaining. The app-server does not expose a reliable exact trigger count
to TeleCodex.

## Codex features exposed by the bot

- `/plan` uses `collaborationMode/list` and `thread/settings/update` to select
  the Plan or Default preset while preserving model and effort. Plan items are
  collected from event deltas and recovered through `thread/items/list`.
- `/goal` uses native `thread/goal/set`, `get`, and `clear` methods. Goal data
  stays on the Codex thread; automatic turns use the normal pending-turn
  recovery path. Active Goals keep their thread loaded. Resume and fork
  continuation behavior is coordinated with native turn-start events.
- `/ps` uses experimental `thread/backgroundTerminals/list` and
  `thread/backgroundTerminals/terminate` for terminals belonging to the
  selected thread. Do not substitute the experimental `process/*` API: it
  executes outside Codex's command sandbox.
- `/fast` uses the selected model's catalog-provided Fast tier and persists
  the default tier for the Telegram context's next thread.
- `/skills` validates the selected skill before use and arms a one-shot skill
  input. `Skill attached` activity is reported only after the app-server
  accepts the input.
- `/memories` changes the active thread's memory mode. TeleCodex mirrors it in
  SQLite because the app-server version in use has no read method for it.
  Memory-generation settings are shared through Codex Home and require a
  confirmation because they affect other contexts using that home.
- Review mode, image generation, subagent activity, and MCP tool activity are
  exposed as detailed activity. Review output becomes the final answer if the
  app-server provides no non-empty assistant final item.

## MCP configuration

MCP configuration is written to the shared Codex Home through
`config/batchWrite`; mutations trigger `config/mcpServer/reload` in every
running context without interrupting turns. `/mcp` reads server and tool status
with `toolsAndAuthOnly`; it does not load resources. OAuth uses the native
app-server flow only when its callback is remotely reachable. With the
loopback callback, the operator uses `codex mcp login <name> --no-browser` on
the Linux environment running TeleCodex; redirect URLs and codes are not sent
through Telegram.

`TELECODEX_MCP_ENV_VARS` is an allowlist of host environment variable names
that a configured MCP server may reference. `TELECODEX_*`, `TELEGRAM_*`,
`CODEX_*`, and `OPENAI_*` values are never forwarded. Local STDIO MCP servers
run as the TeleCodex Unix user and are not isolated by the Codex command
sandbox; the Telegram add flow identifies this and asks for confirmation.

MCP names and tool names may be shown to users. Raw tool arguments, results,
headers, tokens, resource URIs, and sensitive errors must remain out of
Telegram and ordinary logs.
