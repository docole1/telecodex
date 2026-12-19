# Telegram interactions

## Update routing and contexts

Aiogram polling delivers updates through middleware that parses them into
message/callback contracts. The cross-context router then authorizes and
dispatches each update to the right context.

Only IDs in `TELEGRAM_ALLOWED_USER_IDS` may operate private contexts or attached
groups. Each private user and attached group has its own Codex thread, settings,
and shell session. An attached group preserves its thread and settings when
detached.

By default, group messages reach Codex only when they begin with one of that
group's configured trigger words or reply to the bot. `/group_mode` can opt an
attached group into forwarding every ordinary message and media item without a
trigger or reply. Bot commands keep their normal handling. The setting is per
group, off by default, and survives restart and detach/reattach. Group access
is not granted to arbitrary members: only IDs in `TELEGRAM_ALLOWED_USER_IDS`
are routed to the shared Codex context in either mode.

## Chat and UI state

`/new` selects a project directory and resets the active conversation context.
Codex starts the actual thread when the first prompt is sent. `/chats` shows a
thread detail card before resuming or copying it. Resuming preserves the
thread's provider. `/fork`, `/chats` copy, and `/new` use the OpenAI provider;
private chats also apply that operator's `/defaults` model and effort settings.
Group-created chats use the Codex default model. These flows can switch the
active Codex thread, so switching away from active work follows the
confirmation and recovery rules below.

`/defaults` is private-chat-only. It stores per-operator defaults for future
chats without changing the active thread. `/model` changes the active thread's
model. OpenAI catalog models stay on the ChatGPT provider. Entering an
OpenRouter slug loads that provider's model metadata and opens the effort
picker. The slug alone does not change the active model or provider. They are
applied only after the user chooses a reported effort or the provider default;
going back cancels the pending choice. When a thread is already active,
confirming a provider change creates a separate thread and keeps the original
unchanged. OpenRouter provider and model state are stored with the Codex thread,
so resuming it restores the same provider.

The picker also lists active OpenRouter presets when `OPENROUTER_MANAGEMENT_KEY`
is configured. It reads preset names and current versions from the same
OpenRouter workspace used by Ori. Preset selection opens the same effort picker
and applies only after confirmation. The slug entry also accepts
`@preset/<slug>`.

Permissions, output mode, memory mode, and language are selected through the
Telegram UI and stored at their relevant thread or context scope. Output mode
determines whether tool activity is delivered alongside assistant messages.
`/help` and `src/telecodex/texts/*.json` are the command and wording reference;
this page documents the cross-component behavior.

Telegram inline callback prefixes are a live protocol: old buttons may remain
in chat history, so preserve existing prefixes while those messages may still
be used.

## Message delivery

Private chats default to detailed output; groups default to answers-only.
Completed Codex `commentary` messages are sent as separate replies in both
modes. Detailed mode additionally sends tool, review, image, and subagent
activity. Long assistant answers use `format_long_text`; transcript messages
use `split_plain_text`. The practical Telegram message limit is 3900
characters. Assistant messages without a phase are buffered and sent as
progress when the turn starts another tool or assistant message; if the turn
ends first, the latest one is delivered as the final answer. Analysis items
are not sent.

The service aggregates Telegram album updates and persists incomplete album
state through SQLite. Document and audio preparation is described in
[shell, files, and attachments](shell-files-and-attachments.md).

## Steering and compaction barrier

An ordinary message received during an active Codex turn is sent immediately
as `turn/steer`. `/compact` instead creates a barrier: the current turn and its
completion delivery must finish, Codex must report the thread idle, active
`commandExecution` items must be gone before `thread/compact/start` is called.
Existing background terminals such as a development server keep running while
the history is compacted.

Ordinary messages received after the barrier is requested are acknowledged and
queued per Telegram context. They start one at a time in FIFO order after
compaction completes. `/status` and `/ps` remain available while the barrier
waits so the user can inspect or stop work that prevents compaction. `/stop`
cancels a pending barrier and discards its queued messages.

The follow-up queue is in memory rather than SQLite. A TeleCodex process
restart discards queued messages; turn state and conversation history use the
separate recovery mechanisms described in
[state and recovery](state-and-recovery.md).

## Busy turns and switching

An active turn keeps accepting ordinary messages as `turn/steer`. Chat tools,
project browsing, MCP and thread settings, output/language preferences, and the
interactive shell remain available. Model, Fast, memory, skill, mode, and
permission settings are updated for subsequent work while the current turn
continues. Permission changes apply only when Codex starts a new turn; messages
sent during an active turn are steered into that same turn and keep its current
permissions.
`/fork` waits for the turn and background terminals to finish before switching
to its copy. `/new` and `/chats` require confirmation before switching away
from active work. `/delete` remains unavailable until the turn is idle.

When `/new` or `/chats` would switch away from an active Codex turn, the bot
asks for confirmation. On confirmation it interrupts once and checks the
persisted turn status. If the turn remains active, only that context's
app-server is stopped; the result is marked unknown and the prompt is not
replayed. A successful `/new`, chat selection, or `/fork` closes the
interactive shell.

Quiet-turn recovery does not interrupt a turn automatically. A long-running
`commandExecution`, pending approval, or pending user/MCP input suppresses the
quiet-turn offer. Recovery details are in
[state and recovery](state-and-recovery.md).

## Per-chat app-server recovery

`/recover` confirms the reset before touching Codex, then inspects the selected
thread and its background terminals. A non-idle or unknown thread status,
pending compaction, or running terminal requires a second confirmation. The
bot shows the impact before interrupting the turn or terminating the listed
terminals. It then restarts only the selected Telegram context's app-server,
resumes the same thread, and requires `thread/read` to report `idle` with no
background terminals before accepting prompts. A result is delivered only
when confirmed; otherwise its outcome is recorded as unknown and the original
prompt is never replayed. Unconfirmed shutdown, resume, or idle state keeps the
context blocked until recovery succeeds. `/new` is a separate fallback and is
never selected automatically.

New prompts and the in-memory compaction follow-up queue are held while the
confirmation or reset is pending. The queue resumes in FIFO order only after
the same thread is verified idle. During the reset, `/status`, `/stop`, and
`/ps` return an immediate recovery status; approval and MCP elicitation buttons
remain usable. Canceling before the reset leaves the current thread and
app-server running.
