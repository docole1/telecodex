# Testing and change rules

## Required local checks

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m compileall -q src tests
.venv/bin/python -m pip check
git diff --check
```

## Extension rules

- Put new user-facing strings in `src/telecodex/texts/ru.json`, `en.json`, or
  `system.json`, not in source literals.
- For persistent state, update the model, store normalization, and SQLite
  serialization together; do not add another JSON state file.
- Put Telegram parsing in `telegram/updates.py`, cross-context policy in
  `telegram/controller.py`, command registration in `telegram/routers.py`, and
  one-context behavior in `telegram/user_controller.py` or its focused
  `user_*` controllers.
- Put app-server wire details in `codex/`, not Telegram modules.
- Keep OpenRouter model metadata and provider-specific app-server overrides in
  `codex/model_catalog.py`, `codex/app_server.py`, and `codex/session.py`.
  OpenAI subscription sessions must continue to use the service user's Codex
  Home configuration.
- Decide how long output is split or truncated before sending it to Telegram.
- Keep secrets and message bodies out of logs.
