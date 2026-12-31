# AI Terminal Chatbot

A small, conversational terminal chatbot built with Python and the OpenAI API. It keeps context during a session and saves token usage and cost estimates to CSV.

## Features

- Multi-turn conversation with summarization of older exchanges
- Configurable OpenAI model
- Per-request and cumulative token counts recorded in CSV
- Local message-content token estimates using `tiktoken`
- Per-request and per-session USD cost estimates recorded in CSV
- `/new`, `/help`, and `/quit` commands
- Configurable system message
- Append-only CSV usage tracking by session, turn, and request type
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
Set `OPENAI_SYSTEM_MESSAGE` to customize the assistant's behavior. The chatbot keeps up to 10 exchanges verbatim by default. Set `OPENAI_MAX_HISTORY_TURNS` to another positive integer to change this limit.

When the active history reaches the limit, the next message triggers a summary of the oldest half of the exchanges (five exchanges with the default limit). The updated summary is retained alongside the remaining recent messages. This reduces how much raw history is sent in later reply requests, but summarization requires extra model requests and may add API cost.

Usage records are appended to `usage.csv` by default; set `USAGE_CSV_PATH` to choose another path.

## Run

```bash
python chat_bot.py
```

Type `/help` to see the available commands. Type `/new` to reset the current conversation and its token totals, or `/quit` to exit.

Each API request is recorded in the usage CSV with a session ID, turn number, timestamp, token counts, and cost breakdown. The CSV does not contain prompts or replies and is ignored by Git by default.
Reply requests receive the system message, the running summary (when available), recent exchanges, and the current message. Summary requests receive the previous summary and the older exchanges being condensed. Summary calls are separate CSV rows with `request_type=summarization`; regular replies use `request_type=chat`. Session totals include both request types. Existing usage CSV files are upgraded to include the request type column.

The default model is `gpt-6-luna`. To use a different model supported by your OpenAI account, set `OPENAI_MODEL` in `.env`.

Before each request, the app estimates tokens in the system prompt and message content using `tiktoken`. It excludes chat-formatting overhead, so it is only an estimate; the API-reported token usage remains authoritative. If `tiktoken` does not recognize the selected model, the app uses `o200k_base` as an approximate fallback. Set `OPENAI_TOKEN_ENCODING` in `.env` to choose an encoding explicitly.

## Cost report

The default `gpt-6-luna` rates are USD per million tokens: `$0.10` input, `$0.01` cached input, `$0.125` cache writes, and `$0.50` output. The app uses API-reported usage and separates cached tokens when the API reports them. Cost estimates are saved per API request and cumulatively per session in the CSV; summarization requests appear as their own rows, and `/new` starts a new session ID.

These are estimates using standard short-context pricing and the default cache-write rate. Long-context, regional, service-tier, or future pricing changes may make actual billing differ. See [OpenAI model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna). If you change `OPENAI_MODEL`, set all of these in `.env` to that model's current rates (USD per million tokens): `OPENAI_INPUT_USD_PER_MILLION`, `OPENAI_CACHED_INPUT_USD_PER_MILLION`, `OPENAI_CACHE_WRITE_USD_PER_MILLION`, and `OPENAI_OUTPUT_USD_PER_MILLION`. Without known rates, the chatbot reports cost as unavailable instead of guessing.

## Run tests

```bash
python -m unittest discover -s tests -v
```

The tests use a mocked API client, so they do not require a key and do not incur API charges.

## Token usage and privacy

Token counts come from the API response. Once the history limit is reached, older conversation content is sent to the model for summarization and then discarded from raw in-memory history. This can reduce tokens in later reply requests, but the summary requests themselves use tokens. Summaries and messages are held in memory for the running process and are not saved to disk by this app. Requests, including summarization requests, are sent to OpenAI and are subject to its API terms and privacy practices.
