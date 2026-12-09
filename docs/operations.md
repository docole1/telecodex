# Linux operations

The commands below use the example service name `telecodex` from
`deploy/telecodex.service`. Adjust the unit name and paths if the installation
uses different values. The example unit contains placeholders such as
`YOUR_LINUX_USER` that must be replaced before installation.

The systemd instructions apply to Linux environments that run systemd. If your
environment does not run systemd, keep the foreground process in `screen` or
`tmux` instead.

## Install and enable the service

First complete the [installation steps](../README.md#install), then sign Codex
CLI in to ChatGPT as the Linux user that will run the service. The unit must
use that same user so it can access the Codex login.

Copy the unit template and edit its user and installation paths:

```bash
sudo cp deploy/telecodex.service /etc/systemd/system/telecodex.service
sudoedit /etc/systemd/system/telecodex.service
```

Set `User` and `Group` to the Codex service user. Replace `/opt/telecodex` in
`WorkingDirectory` and `ExecStart` with the repository path. Keep
`EnvironmentFile=/etc/telecodex.env`, or change it to the location of the
service's environment file. Ensure the configured `CODEX_WORKSPACE_ROOT`
exists and the service user has the required read/write access.

Install the environment file with restricted permissions, then enable and
start the service:

```bash
sudo install -m 600 .env /etc/telecodex.env
sudo systemctl daemon-reload
sudo systemctl enable --now telecodex
sudo systemctl status telecodex --no-pager
```

If Codex CLI is not on systemd's default `PATH`, set `CODEX_BIN` in
`/etc/telecodex.env` to its absolute executable path.

## systemd service

```bash
sudo systemctl status telecodex --no-pager
sudo systemctl restart telecodex
sudo systemctl stop telecodex
sudo systemctl start telecodex
```

A restart stops active app-server processes. On startup, TeleCodex reconciles
pending turns but never replays their prompts. When possible, let active work
finish before restarting.

After changing the unit or a drop-in, reload systemd before restarting:

```bash
sudo systemctl daemon-reload
sudo systemctl restart telecodex
```

## Logs and diagnostics

```bash
sudo journalctl -u telecodex -n 100 --no-pager
sudo journalctl -u telecodex -f
```

Use `/doctor` in Telegram for runtime checks. Logs are structured JSON lines;
`LOG_LEVEL=DEBUG` adds transport-stage details without logging message bodies
or RPC payloads. Do not paste `.env` or `/etc/telecodex.env` contents into
diagnostic reports because they contain secrets.

## Running from a checkout

For a foreground run outside systemd, use the project's virtual environment
from the checkout directory so `.env` can be loaded:

```bash
.venv/bin/telecodex run
```

Do not run a second polling instance while the systemd service is active; both
instances would compete for Telegram updates.

## Exporting runtime state

The CLI can export the SQLite state to JSON:

```bash
.venv/bin/telecodex state export-json /path/to/private-state-export.json
```

Run the command as the service user and with the same
`TELECODEX_DATABASE_FILE` value as the service when that variable is set. The
export command does not restore state; retain the SQLite database itself for
normal operation.
