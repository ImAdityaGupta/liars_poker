# 18-claim LLM benchmark

The prompt for review is [prompt.txt](prompt.txt). That file contains only the
prompt sent to the model. A separate message supplies the current player's hand,
seat, public history and legal actions. No odds or strategy hints are supplied.

The model returns a sparse distribution, for example:

```json
{"actions":[{"action":"CALL","probability":0.25},{"action":"Trips:4","probability":0.75}]}
```

Only listed actions receive probability. One action with probability 1 is also
valid. The runner validates legality, unique actions, positive probabilities and
a total of 1, then samples locally. It tolerates total-probability rounding error
up to 0.0001 and renormalizes that tiny error. Invalid responses fail; they are
not replaced with moves or retried until a valid answer appears.

## Run one request

From `C:\Users\adidh\Documents\liars_poker`, using the existing repository Python:

```powershell
.\.venv\Scripts\python.exe -B -m pip install --no-cache-dir --target llm_benchmarking/.deps -r llm_benchmarking/requirements.txt
```

Dependencies are installed inside this folder, without changing the shared
environment. They are already installed in the current workspace.

Create an API key at <https://openrouter.ai/keys>. In Windows, open **Edit
environment variables for your account**, add a **User variable** named
`OPENROUTER_API_KEY`, and paste the key as its value. Open a new PowerShell
window afterward, or load that saved variable into an existing shell with:

```powershell
$env:OPENROUTER_API_KEY = [Environment]::GetEnvironmentVariable('OPENROUTER_API_KEY', 'User')
```

Do not put the key in a project file or commit it. The client reads only
`OPENROUTER_API_KEY` from its process environment; it does not read a `.env` file.

```powershell
# Inspect the complete request without a key or network call.
.\.venv\Scripts\python.exe -B llm_benchmarking/run_request.py --dry-run

# Make one paid request, validate its distribution, sample, and apply one move.
.\.venv\Scripts\python.exe -B llm_benchmarking/run_request.py --model anthropic/claude-haiku-5.5
```

This is a fixed demonstration position: P2 is responding to `Pair:4`. It is not
a scored game or tournament. Results, token usage, the prompt hash and request
are saved to `.local/last_request.json` (overwritten on the next successful run).
The key and HTTP headers are never saved. Only the selected public action is
applied to the existing game engine. Other benchmark-generated files also stay
in this folder; the initial repo-review test outputs were moved to `.local/`.

The client uses the official OpenAI Python SDK at
`https://openrouter.ai/api/v1`, following the
[OpenRouter quickstart](https://openrouter.ai/docs/quickstart).
It has a 90-second timeout, disables automatic retries and provider fallbacks,
requests structured JSON, and checks the returned action distribution itself.
It reports missing keys, authentication/credit/rate-limit errors, connection
failures, refusals, incomplete output and invalid distributions without moving.

Defaults are `--reasoning-effort low` and `--max-tokens 8192`, including reasoning
tokens. These are smoke-test settings, not agreed benchmark settings. The model's
temperature is left at its provider default. `--sample-seed 123` controls only the
local action draw; it does not make model generation deterministic.
Use `--provider <endpoint-slug>` to pin a provider; otherwise OpenRouter selects
an eligible initial endpoint and its reported identity is recorded.

## Small model shortlist

Verified against the [live model catalogue](https://openrouter.ai/api/v1/models)
on 26 November 2026. Prices below are that API snapshot's USD per million input /
output tokens, excluding cache discounts. Providers and model pages can quote
different prices; actual usage cost is recorded when the API supplies it.

| Model slug | Input / output | Why include it |
| --- | ---: | --- |
| [anthropic/claude-opus-5.5](https://openrouter.ai/anthropic/claude-opus-5.5) | $4 / $20 | Premium reasoning candidate |
| [openai/gpt-6.2-sol](https://openrouter.ai/openai/gpt-6.2-sol) | $2 / $10 | OpenAI comparison at a moderate price |
| [google/gemini-4-neon](https://openrouter.ai/google/gemini-4-neon) | $3 / $15 | Google comparison |
| [deepseek/deepseek-v4.1-flash](https://openrouter.ai/deepseek/deepseek-v4.1-flash) | $0.14 / $0.42 | Inexpensive open-weight comparison |
| [anthropic/claude-haiku-5.5](https://openrouter.ai/anthropic/claude-haiku-5.5) | $0.10 / $0.50 | Cheap first request and smaller-model baseline |

These are proposed comparison points, not claims about poker strength. Start
the integration check with Haiku; the five-model panel can follow after prompt
review. [models.json](models.json) retains the verified slugs, prices, supported
parameters and reasoning options. Reading this list does not launch requests.

## Offline verification

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s llm_benchmarking -p test_request.py -v
```

Tests check hidden-hand isolation, prompt/engine claim-order agreement, legality,
sparse distribution validation, sampling, and API failure handling. An offline
integration test uses the real OpenAI SDK with a mocked HTTP transport through
to applying an action in the real game engine. It makes no paid calls.
