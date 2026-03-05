# Telegram Hybrid Web Agent Bot

Telegram bot that can:
- read a page by URL and reply with what it sees;
- build CSV reports from parsed listing cards;
- run step-by-step browser navigation toward a user goal.

## Features

- URL -> concise page description
- URL + report request (`csv`, `report`, `собери`) -> CSV file
- `/agent <url> <goal>` -> browser automation workflow
- logging to console and file
- multi-backend agent routing:
  - `auto` (default): `browser-use` local first (free), then fallback to local Playwright agent
  - `browser_use_local`: force official `browser-use` local SDK (free)
  - `local`: custom local Playwright agent
  - `browser_use_cloud`: Browser Use Cloud API (paid)

## Project layout

- `run_bot.py` - start script
- `src/tgbot/bot.py` - Telegram handlers and routing
- `src/tgbot/analyzer.py` - page understanding and response generation
- `src/tgbot/page_collector.py` - DOM/snapshot/listing extraction
- `src/tgbot/reporting.py` - report filters and CSV generation
- `src/tgbot/browser_agent.py` - custom local step-by-step agent
- `src/tgbot/browser_use_local.py` - official `browser-use` local adapter
- `src/tgbot/browser_use_cloud.py` - Browser Use Cloud API v2 client

## Setup

1. Install dependencies:
```bash
python -m pip install -r requirements.txt
python -m playwright install chromium
```

2. Create `.env`:
```bash
copy .env.example .env
```

3. Fill required vars:
- `TELEGRAM_BOT_TOKEN`
- one of: `ZHIPU_API_KEY` or `LLM_API_KEY`

4. Run bot:
```bash
python run_bot.py
```

## Agent backend config

Use `AGENT_BACKEND` in `.env`:
- `auto` (recommended)
- `browser_use_local`
- `local`
- `browser_use_cloud`

Cloud mode also requires `BROWSER_USE_API_KEY`.

## Notes about free/paid usage

- `browser_use_local` and `local` are local/free modes.
- `browser_use_cloud` is cloud mode and billed by provider.
- On Python 3.14, `browser-use` local SDK can be unstable in some environments.
  The bot will automatically fallback to the local Playwright agent if `browser-use` fails.

## Logging

Configure:
- `LOG_LEVEL`
- `LOG_FILE`

Logs go to console and to file.
