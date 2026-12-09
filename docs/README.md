# TeleCodex technical documentation

This is the technical entry point for the repository. Source code is the
authority when behavior and documentation differ. Read the architecture page
that matches the code being changed instead of loading every page.

## Architecture

- [Code map](development/code-map.md) — purpose and main entry points for
  maintained source, tests, configuration, and deployment files.
- [Runtime architecture](architecture/runtime.md) — process composition and
  boundaries between Telegram, Codex, and the host.
- [Telegram interactions](architecture/telegram.md) — routing, authorization,
  groups, commands, pickers, and message delivery.
- [Codex app-server](architecture/codex.md) — RPC, threads, turns, events,
  command integrations, and MCP.
- [State and recovery](architecture/state-and-recovery.md) — SQLite ownership,
  pending turns, and recovery behavior.
- [Shell, files, and attachments](architecture/shell-files-and-attachments.md)
  — workspace browsing, document processing, audio, and host shell behavior.
- [Security and logging](architecture/security-and-logging.md) — access
  boundaries, secret handling, and diagnostic logging.
- [Linux operations](operations.md) — systemd status/restart/log commands,
  bot diagnostics, and state export.
- [Testing and change rules](development/testing.md) — required checks and
  extension conventions.
