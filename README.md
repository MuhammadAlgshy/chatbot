# AI Terminal Chatbot

A small, conversational terminal chatbot built with Python and the OpenAI API. It keeps context during a session and saves token usage and cost estimates to CSV without adding them to assistant replies.

## Features

- Multi-turn conversation with a configurable history limit
- Configurable OpenAI model
- Per-turn and cumulative token counts recorded in CSV
- Local message-content token estimates using `tiktoken`
- Per-turn and per-session USD cost estimates recorded in CSV
- `/new`, `/help`, and `/quit` commands
- Configurable system message
- Append-only CSV usage tracking by session and turn
- API-key configuration through environment variables
- Unit tests that run without making API calls

## Requirements

- Python 3.9 or newer
- An OpenAI API key with API access and billing enabled

## Setup

```bash
git clone <your-repository-url>
cd <your-repository-name>
python3 -m venv aieng
source aieng/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY` to your key. Never commit `.env` or publish your API key.
Set `OPENAI_SYSTEM_MESSAGE` to customize the assistant's behavior. The chatbot keeps the latest 10 exchanges by default; set `OPENAI_MAX_HISTORY_TURNS` to a different positive integer. Older exchanges are dropped from the active conversation. Usage records are appended to `usage.csv` by default; set `USAGE_CSV_PATH` to choose another path.

## Run

```bash
python chat_bot.py
```

Type `/help` to see the available commands. Type `/new` to reset the current conversation and its token totals, or `/quit` to exit.

Each successful turn is also recorded in the usage CSV with a session ID, timestamp, token counts, and cost breakdown. The CSV does not contain prompts or replies and is ignored by Git by default.
The API receives the system message, the latest prior exchanges up to the configured history limit, and the current message. Older messages are discarded from memory once the limit is reached.

The default model is `gpt-6-luna`. To use a different model supported by your OpenAI account, set `OPENAI_MODEL` in `.env`.

Before each request, the app estimates tokens in the system prompt and message content using `tiktoken`. It excludes chat-formatting overhead, so it is only an estimate; the API-reported token usage remains authoritative. If `tiktoken` does not recognize the selected model, the app uses `o200k_base` as an approximate fallback. Set `OPENAI_TOKEN_ENCODING` in `.env` to choose an encoding explicitly.

## Cost report

The default `gpt-6-luna` rates are USD per million tokens: `$0.10` input, `$0.01` cached input, `$0.125` cache writes, and `$0.50` output. The app uses API-reported usage and separates cached tokens when the API reports them. Cost estimates are saved per turn and cumulatively per session in the CSV; `/new` starts a new session ID.

These are estimates using standard short-context pricing and the default cache-write rate. Long-context, regional, service-tier, or future pricing changes may make actual billing differ. See [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna). If you change `OPENAI_MODEL`, set all of these in `.env` to that model's current rates (USD per million tokens): `OPENAI_INPUT_USD_PER_MILLION`, `OPENAI_CACHED_INPUT_USD_PER_MILLION`, `OPENAI_CACHE_WRITE_USD_PER_MILLION`, and `OPENAI_OUTPUT_USD_PER_MILLION`. Without known rates, the chatbot reports cost as unavailable instead of guessing.

## Run tests

```bash
python -m unittest discover -s tests -v
```

The tests use a mocked API client, so they do not require a key and do not incur API charges.

## Token usage and privacy

Token counts come from the API response. Each request includes the system prompt and up to the configured number of recent exchanges, keeping input usage bounded as the session continues. Messages are held in memory for the running process and are not saved to disk by this app. Requests are sent to OpenAI and are subject to its API terms and privacy practices.
# chatbot
