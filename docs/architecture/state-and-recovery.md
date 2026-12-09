# State and recovery

## SQLite is the runtime source of truth

SQLite is accessed through the state facade; do not add a second runtime JSON
store. The [code map](../development/code-map.md) lists the state package
entry points.

The current SQLite schema is version 10. It stores service state and metadata,
threads and their token usage, private and group context settings, per-operator
`/defaults`, group trigger words, pending turns and prompt message IDs, and
incomplete Telegram media groups. Context records include the model provider,
model, effort, service tier, memory mode, and an armed one-shot skill. Group
records also include attachment and opt-in all-messages forwarding settings.
Thread records include the model provider and the last memory mode set by
TeleCodex because the app-server has no read method for that value.

Follow-up prompts queued behind manual compaction are held in the controller's
memory queue, not SQLite. A process restart drops those queued prompts; it does
not change the selected thread or its persisted conversation history.

Group Telegram IDs are negative; user IDs are positive. SQLite uses WAL,
foreign-key checks, and restrictive database file permissions. State export
is available through `telecodex state export-json PATH`.

## Pending-turn recovery

Before a Codex turn starts, TeleCodex persists its pending state. On startup,
`RecoverySupervisor` reconciles pending turns with the app-server and
dispatches recoverable results without replaying the user's prompt. A turn
whose outcome cannot be established is surfaced as unknown rather than
silently rerun.

For a turn with no events for five minutes, the supervisor may offer the user
the choice to wait or stop and open a new chat. It does not interrupt based on
elapsed time alone. An active command, pending Codex approval, or pending
user/MCP input prevents the quiet-turn offer.

The confirmed switch flow first sends one interrupt and checks whether the
turn ended. If it did not, TeleCodex stops only the app-server for that
context, releases local busy state, and preserves the existing thread for
later inspection. See [Codex app-server](codex.md) for thread locking and
event correlation.

## Recovering one stuck chat

`/recover` is the explicit per-chat reset when local callbacks or compaction
state no longer match Codex. It requires an initial confirmation, then inspects
the selected thread, pending compaction, active turn, and background terminals.
It asks for a second confirmation if the thread is active or its status is
unknown, compaction is pending, or terminals are running. Only the confirmed
turn is interrupted and only the confirmed terminals are stopped. A result is
delivered only when Codex confirms it; otherwise the outcome is recorded as
unknown and the original prompt is never replayed.

Recovery stops and starts only that context's Codex app-server. It preserves
the selected thread ID, history, workspace, and stored thread/context settings,
then resumes the same thread. It verifies the thread is idle and no background
terminals remain before accepting new prompts. If shutdown, resume, or idle
state cannot be confirmed, the context remains blocked so a new turn cannot
race an uncertain writer. `/new` is a separate fallback. Queued follow-up
prompts stay in memory and resume in FIFO order after recovery succeeds; a
TeleCodex process restart loses that queue.

## Scope and isolation

Each authorized private user and attached group has separate context state and
Codex thread selection. Their Codex sessions still use the service user's
account and shared Codex Home. MCP configuration and some Codex Home settings
are therefore shared even though the Telegram conversations are separate.

Private-context and group-context views are scoped through
`RuntimeStateStore`; controller code should not manipulate SQLite rows
directly.
