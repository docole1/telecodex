# Shell, files, and attachments

## Host shell

`/shell <command>` runs a one-shot command. `/shell` without arguments opens a
persistent Bash PTY; `/stop` interrupts its active command and `/exit` leaves
the shell.

The shell runs as the TeleCodex Linux user in the environment running the bot.
It is host access, not a Codex sandbox. Its initial working directory is
checked against the configured workspace root, but shell commands can change
directories independently. The interactive shell's `cd` does not change the
selected Codex project directory; `/new` and `/chats` do. A successful context
switch closes the PTY.

The one-shot runner applies a timeout, caps captured output at 64 KiB, and
filters secret environment variables. Do not treat workspace directory
validation as a security boundary around arbitrary shell commands.

## Workspace file browser

`/files` starts at the active Codex working directory and permits navigation
only within the configured workspace root. Symlinks and paths outside the
root are rejected. Previews are limited to 32 KiB and downloads to 50 MiB.
Folder ZIPs have a 50 MiB output limit, a 1 GiB source-byte limit, and a
10,000-entry limit. Only regular files and directories are included; symlinks
and special files are excluded.

## Documents and media

Each Telegram attachment is limited to 20 MiB. Supported documents are
converted with MarkItDown, and extracted Markdown is capped at 4 MiB. Images
are passed to Codex as local images. Original and prepared files are staged in
`.telecodex/attachments/<user_id>` under the selected project directory.
Never use an untrusted Telegram filename directly as a filesystem path.

Voice and audio attachments are transcribed locally with faster-whisper.
PyAV reads duration metadata, and the maximum duration defaults to 300 seconds
with an environment override. The model loads lazily and defaults to CPU/int8.
The original audio file is removed after transcription; the transcript is sent
to Codex and also returned to the Telegram chat.

Telegram albums may arrive as separate updates. The service buffers album
parts and persists incomplete group state in SQLite before passing the
combined attachments to the context controller. File entry points are in the
[code map](../development/code-map.md).
