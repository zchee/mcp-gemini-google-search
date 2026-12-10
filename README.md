# mcp-gemini-google-search

[![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/zchee/mcp-gemini-google-search/ci.yaml?branch=main&style=flat-square&label=test&logo=github)](https://github.com/zchee/mcp-gemini-google-search/actions/workflows/ci.yaml)
[![PyPI Version](https://img.shields.io/pypi/v/mcp-gemini-google-search?style=flat-square&logoColor=3775A9&logo=pypi)](https://pypi.org/project/mcp-gemini-google-search/)

An MCP stdio server for Google-grounded Gemini answers and asynchronous Gemini Deep Research reports.

This repository ports the behavior of [`yukukotani/mcp-gemini-google-search`](https://github.com/yukukotani/mcp-gemini-google-search) and extends it with Deep Research. The upstream project publishes the `mcp-gemini-google-search` npm package; this Python port is published on PyPI under the same name. The Python implementation uses the official [`google-genai`](https://googleapis.github.io/python-genai/) SDK for Gemini API and Vertex AI access and the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) low-level server.

## Features

- Always advertises three standard tools: `google_search`, `deep_research`, and `deep_research_result`
- Runs Google Search grounding through the [Interactions API](https://ai.google.dev/gemini-api/docs/interactions)
- Optionally enables [URL context](https://ai.google.dev/gemini-api/docs/interactions/url-context) and [code execution](https://ai.google.dev/gemini-api/docs/interactions/code-execution) per server or per search request
- Sends every `google_search` as an independent interaction with `store=false`
- Starts Deep Research as a provider-managed background interaction and returns a durable `interaction_id` immediately
- Returns readable text content plus schema-backed `structuredContent`; failures are readable MCP tool errors rather than opaque protocol errors
- Formats successful answers and reports as GitHub-flavored Markdown with inline `[n]` markers and a linked `## Sources` list
- Supports Google AI Studio with an API key and Vertex AI with Application Default Credentials

## Choose a tool

| Need                                                               | Tool                   | Behavior                                                                                            |
| ------------------------------------------------------------------ | ---------------------- | --------------------------------------------------------------------------------------------------- |
| A current fact, focused lookup, URL inspection, or computed answer | `google_search`        | Returns one grounded answer synchronously. Refine and call again if needed.                         |
| A comprehensive comparison, survey, or long report                 | `deep_research`        | Starts one billed background run and returns its `interaction_id`; it does not wait for the report. |
| Progress or the final report for an existing run                   | `deep_research_result` | Fetches or long-polls by `interaction_id`; it never starts another research run.                    |

## Requirements

- Python 3.14 or later
- `mcp` 2.2.0 or later (MCP Python SDK v2)

## Installation

Install the server as a [`uv`](https://docs.astral.sh/uv/) tool from [PyPI](https://pypi.org/project/mcp-gemini-google-search/):

```bash
uv tool install mcp-gemini-google-search
```

Or run it without installing using `uvx`:

```bash
uvx mcp-gemini-google-search
```

Alternatively, install with `pip`:

```bash
pip install mcp-gemini-google-search
```

To run the unreleased `main` branch instead, point `uvx` at the repository:

```bash
uvx --from git+https://github.com/zchee/mcp-gemini-google-search mcp-gemini-google-search
```

### Bundled Claude Code plugin

This repository is also a Claude Code plugin (`.claude-plugin/plugin.json` at the root). It registers the MCP server and three skills — `gemini-google-search`, `gemini-deep-research`, and `gemini-deep-research-result` — that teach the client when to search versus research, how to relay answers without dropping citations, and how to poll a Deep Research run without starting a duplicate billed run.

Install it from this repository's marketplace inside Claude Code:

```
/plugin marketplace add zchee/mcp-gemini-google-search
/plugin install mcp-gemini-google-search@mcp-gemini-google-search
```

Or load it for a single session without installing:

```bash
claude --plugin-dir .
```

The plugin starts the server with `uvx` from the PyPI release, so `uv` must be on `PATH`. Claude Code asks for the plugin's options when the plugin is enabled: one field for every setting in the [Environment reference](#environment-reference) except `CODEX_HOME`, each named after the variable it replaces. All of them are optional. A filled API key or Google Cloud project is kept in the OS keychain and the other values in `settings.json`; a field left empty falls back to the variable of the same name exported in the shell that launches Claude Code. Change them later from `/plugin`, or pass `--config KEY=value` to `claude plugin install`.

The on/off settings (`GOOGLE_GENAI_USE_VERTEXAI`, `GEMINI_ENABLE_URL_CONTEXT`, `GEMINI_ENABLE_CODE_EXECUTION`) are text fields that take `true` or `false` rather than toggles. A toggle has no "not set" position, and for these three "not set" has a meaning of its own: it lets the shell variable decide, and for `GOOGLE_GENAI_USE_VERTEXAI` it is also what allows [Application Default Credentials](#application-default-credentials) to select Vertex AI when no API key is configured. No field declares a default for the same reason — the server's own defaults apply when a field and its shell variable are both empty.

`${user_config.KEY}` resolves to the value stored for that field of the plugin configuration, declared under `userConfig` in `.claude-plugin/plugin.json`; Claude Code also substitutes `${VAR}` and `${VAR:-default}` for ordinary environment variables, and passes the VS Code spelling `${env:GOOGLE_API_KEY}` through as literal text. A field left empty reaches the server as an empty string or as the unexpanded reference, depending on the Claude Code release, and the server discards both rather than reading them as a value, so the inherited unprefixed variable — `GOOGLE_API_KEY`, `GEMINI_MODEL` and so on — takes over. Export the unprefixed names rather than their `MCP_GEMINI_` variants: an `env` entry replaces the inherited variable of the same name, so a shell-exported `MCP_GEMINI_GEMINI_MODEL` is overwritten by whatever the `user_config` reference resolves to.

On a cold `uv` cache the first launch downloads the package and its dependencies from PyPI, which on a slow connection can exceed Claude Code's default MCP startup timeout (Claude Code ignores the Codex-only `startup_timeout_sec` field). If the server fails to start once, launch again — the environment is cached — or raise the timeout with `MCP_TIMEOUT=60000 claude`.

### Bundled plugin MCP configuration

Both bundled plugins register the server from the same `.mcp.json` at the repository root:

```json
{
  "mcpServers": {
    "mcp-gemini-google-search": {
      "command": "uvx",
      "args": [
        "mcp-gemini-google-search"
      ],
      "env": {
        "MCP_GEMINI_GOOGLE_API_KEY": "${user_config.GOOGLE_API_KEY}",
        "MCP_GEMINI_GEMINI_API_KEY": "${user_config.GEMINI_API_KEY}",
        "MCP_GEMINI_GEMINI_MODEL": "${user_config.GEMINI_MODEL}",
        "MCP_GEMINI_GOOGLE_GENAI_USE_VERTEXAI": "${user_config.GOOGLE_GENAI_USE_VERTEXAI}",
        "MCP_GEMINI_GOOGLE_CLOUD_PROJECT": "${user_config.GOOGLE_CLOUD_PROJECT}",
        "MCP_GEMINI_GOOGLE_CLOUD_LOCATION": "${user_config.GOOGLE_CLOUD_LOCATION}",
        "MCP_GEMINI_GEMINI_ENABLE_URL_CONTEXT": "${user_config.GEMINI_ENABLE_URL_CONTEXT}",
        "MCP_GEMINI_GEMINI_ENABLE_CODE_EXECUTION": "${user_config.GEMINI_ENABLE_CODE_EXECUTION}",
        "MCP_GEMINI_GEMINI_DEEP_RESEARCH_AGENT": "${user_config.GEMINI_DEEP_RESEARCH_AGENT}",
        "MCP_GEMINI_GEMINI_SERVICE_TIER": "${user_config.GEMINI_SERVICE_TIER}"
      },
      "env_vars": [
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY"
      ],
      "startup_timeout_sec": 60
    }
  }
}
```

The `env` block fills the server's own `MCP_GEMINI_` namespace from the plugin options Claude Code collects when the plugin is enabled, so a key lives in the OS keychain instead of a shell profile. `env_vars` covers the two API keys in the spelling Codex understands: Codex withholds the host environment from the servers it spawns unless a variable is named there, and it forwards these two under their own names. Codex has no plugin options, so its other settings go in `$CODEX_HOME/.env`. `GOOGLE_APPLICATION_CREDENTIALS`, `CLOUDSDK_CONFIG` and `GOOGLE_CLOUD_QUOTA_PROJECT` are neither forwarded nor read from that file, so under Codex the credential file is looked up only at gcloud's default location. `startup_timeout_sec` is a Codex-only field that Claude Code ignores.

Codex CLI substitutes neither `${VAR}` nor `${user_config.VAR}` in an MCP `env` table — it passes both entries through verbatim — so the server discards them as unexpanded (see [Environment reference](#environment-reference)) and takes the key from `env_vars`, which means exporting `GOOGLE_API_KEY` or `GEMINI_API_KEY` in the shell that launches Codex is enough. `$CODEX_HOME/.env` (default `~/.codex/.env`) remains the way to keep the key out of the shell altogether; the process environment wins when a name is set in both — see [Codex dotenv file](#codex-dotenv-file).

## Configuration

### Google AI Studio

Set either `GEMINI_API_KEY` or `GOOGLE_API_KEY`. When both are set, `GOOGLE_API_KEY` takes precedence.

```bash
export GEMINI_API_KEY="your-api-key"
export GEMINI_MODEL="gemini-3.1-pro-preview" # optional
```

### Vertex AI

```bash
export GOOGLE_GENAI_USE_VERTEXAI="true"
export GOOGLE_CLOUD_PROJECT="your-gcp-project"   # required
export GOOGLE_CLOUD_LOCATION="global"            # optional, defaults to "global"
export GEMINI_MODEL="gemini-3.1-pro-preview"     # optional
```

`GOOGLE_GENAI_USE_VERTEXAI` is treated as enabled when set to one of `1`, `true`, `yes`, or `on` (case-insensitive). `GOOGLE_CLOUD_PROJECT` is required in this mode unless an [Application Default Credentials](#application-default-credentials) file is found and names a project.

If no model is configured, the server defaults to `gemini-3.1-pro-preview`.

### Application Default Credentials

Vertex AI requests are authenticated with [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials) (ADC). When no API key is configured and an ADC file exists, the server selects Vertex AI by itself, so a gcloud login is enough to run it without a key:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-gcp-project"   # optional when the credentials name a project
```

The file is looked up the way [google-auth](https://googleapis.dev/python/google-auth/latest/) does it: the path in `GOOGLE_APPLICATION_CREDENTIALS` when that variable is set, otherwise `application_default_credentials.json` in the gcloud configuration directory — `CLOUDSDK_CONFIG` when set, `~/.config/gcloud` on Linux and macOS, `%APPDATA%\gcloud` on Windows. These two variables belong to google-auth and gcloud and have no `MCP_GEMINI_` variant.

ADC is a Vertex AI credential: the `google-genai` SDK sends it only to Vertex AI, and the Google AI Studio endpoint still needs an API key. Requests authenticated this way are therefore billed to a Google Cloud project. Which backend is selected follows these rules:

- An API key always wins. With `GOOGLE_API_KEY` or `GEMINI_API_KEY` set, the ADC file is ignored unless `GOOGLE_GENAI_USE_VERTEXAI` is enabled.
- `GOOGLE_GENAI_USE_VERTEXAI` set to a value that is not truthy, such as `false` or `0`, refuses Vertex AI: the ADC file is not used and a missing API key is reported as an error, which names the variable when a file was found and passed over. An empty value counts as unset.
- Credentials that exist without a file, such as a metadata server on Compute Engine or Cloud Run, are not detected; set `GOOGLE_GENAI_USE_VERTEXAI` and `GOOGLE_CLOUD_PROJECT` for those.

When Vertex AI is selected and a file was found, the server loads it at startup and authenticates with exactly that file, so a file that is unreadable, is not valid JSON or is rejected by google-auth stops the server with an error naming the path instead of failing the first tool call. The error never repeats anything the file contains. A file that parses but holds a wrong value, such as a revoked refresh token, still fails on the first tool call, because nothing is sent to Google at startup. Only the file is read: no `gcloud` command is run, no metadata server is contacted and no token is requested until the first tool call. With Vertex AI selected, a `GOOGLE_APPLICATION_CREDENTIALS` that names no file is a startup error too. With an API key and no `GOOGLE_GENAI_USE_VERTEXAI`, the file is never opened.

The Vertex AI project is the first of these that is set:

1. `GOOGLE_CLOUD_PROJECT`.
2. The project a service account key file names (`project_id`).
3. The quota project of the credentials: `GOOGLE_CLOUD_QUOTA_PROJECT` when set, otherwise the `quota_project_id` stored in the file. `gcloud auth application-default login` stores the active gcloud project there, and `gcloud auth application-default set-quota-project` changes it.

The active `gcloud config` project is not consulted, and neither is the project a workload identity federation file could be resolved to, since that takes a network call; set `GOOGLE_CLOUD_PROJECT` for those. When none of the three is set the server exits at startup and names the variable to set.

Credentials that carry a quota project send it as the `x-goog-user-project` header on every request, as other Google clients do. When it differs from the Vertex AI project, quota and billing are attributed to the quota project, which then needs the Vertex AI API enabled. When the credentials carry none, the SDK sends `GOOGLE_GENAI_USER_PROJECT` in that header if the variable is set. A quota project that is not a project name is ignored. With `--logpath`, the log records the credential file, the Vertex AI project, which of the three it came from, and the quota project.

### Codex dotenv file

At startup the server parses `$CODEX_HOME/.env` — `~/.codex/.env` when `CODEX_HOME` is unset or blank — with [python-dotenv](https://github.com/theskumar/python-dotenv) and loads recognized entries into its own environment. Variables already exported with a usable value always take precedence, and a missing file is a silent no-op. Codex CLI reads its dotenv file for itself but does not pass it to the MCP servers it spawns, so storing `GEMINI_API_KEY` there is enough for both Codex CLI and this server — no `env` table is needed in `config.toml`. If you relocate the directory via `CODEX_HOME`, make sure that variable also reaches the server — export it, or set it in the client's `env` configuration.

### Environment reference

| Variable                       | Default                         | Behavior                                                      |
| ------------------------------ | ------------------------------- | ------------------------------------------------------------- |
| `GOOGLE_API_KEY`               | none                            | Google AI Studio key; takes precedence over `GEMINI_API_KEY`. |
| `GEMINI_API_KEY`               | none                            | Google AI Studio key used when `GOOGLE_API_KEY` is empty.     |
| `GEMINI_MODEL`                 | `gemini-3.1-pro-preview`        | Model used by `google_search`.                                |
| `GOOGLE_GENAI_USE_VERTEXAI`    | none                            | Truthy selects Vertex AI; another non-empty value refuses it. |
| `GOOGLE_CLOUD_PROJECT`         | none                            | Vertex AI project; optional when the ADC file names one.      |
| `GOOGLE_CLOUD_LOCATION`        | `global`                        | Vertex AI location.                                           |
| `GEMINI_ENABLE_URL_CONTEXT`    | disabled                        | Server default for URL context on `google_search`.            |
| `GEMINI_ENABLE_CODE_EXECUTION` | disabled                        | Server default for code execution on `google_search`.         |
| `GEMINI_DEEP_RESEARCH_AGENT`   | `deep-research-preview-04-2026` | Server default for `deep_research`.                           |
| `GEMINI_SERVICE_TIER`          | none                            | Service tier (`flex`, `standard`, `priority`) for both tools. |
| `CODEX_HOME`                   | `~/.codex`                      | Dotenv directory parsed at startup; exported variables win.   |

Every variable above is also recognized with an `MCP_GEMINI_` prefix — for example `MCP_GEMINI_GEMINI_API_KEY` or `MCP_GEMINI_GEMINI_MODEL`. A non-blank prefixed variable takes precedence over its unprefixed name, so this server can be configured independently of other tools that read the shared names. For the API keys, both prefixed keys take precedence over both unprefixed ones: `MCP_GEMINI_GOOGLE_API_KEY` > `MCP_GEMINI_GEMINI_API_KEY` > `GOOGLE_API_KEY` > `GEMINI_API_KEY`.

Precedence resolves per name first, then per source. "Exported variables win" applies to the exact same name: an exported variable beats that name in the dotenv file. Across aliases the namespace always wins — an exported `GOOGLE_API_KEY` loses to an `MCP_GEMINI_GEMINI_API_KEY` set in the dotenv file. The effective order for every setting is `MCP_GEMINI_<NAME>` (exported > dotenv) before `<NAME>` (exported > dotenv).

Before any of that is resolved, a recognized variable whose value is empty, whitespace only, or nothing but a single unexpanded client placeholder such as `${GOOGLE_API_KEY:-}` or `${user_config.GOOGLE_API_KEY}` is removed from the environment. MCP clients disagree here — Claude Code substitutes `${VAR}` in `.mcp.json` and writes an empty string when the source variable is unset, while Codex CLI passes the text through unchanged — and both spellings mean "the host had nothing to give". Dropping them keeps a shared client config additive: a placeholder is never used as a literal API key, and an empty entry never shadows the same name in `$CODEX_HOME/.env`. The rule is deliberately narrow, so a value that merely contains braces, such as `AIza-${literal}-key`, is kept verbatim. `GOOGLE_APPLICATION_CREDENTIALS`, `CLOUDSDK_CONFIG` and `GOOGLE_CLOUD_QUOTA_PROJECT` are cleaned the same way, so a placeholder is never taken for a path or for a quota project.

The dotenv file is imported with least privilege: only the configuration names in the table above (and their `MCP_GEMINI_` variants) are read from `$CODEX_HOME/.env`. Every other entry is ignored, `${VAR}` interpolation is not applied, and exporting python-dotenv's `PYTHON_DOTENV_DISABLED=1` disables the import. `CODEX_HOME` and `MCP_GEMINI_CODEX_HOME` are loader inputs rather than importable settings — the path is resolved from the process environment before the file is parsed, so set them as exported variables or in the client's `env` configuration, never inside the dotenv file.

### Optional built-in tools

The Gemini `url_context` and `code_execution` built-in tools can be enabled alongside Google Search grounding. The environment variables below set the server-wide defaults, which individual `google_search` requests can override for one call. Both defaults are disabled when the variables are unset:

```bash
export GEMINI_ENABLE_URL_CONTEXT="1"    # let the model fetch URLs mentioned in the query
export GEMINI_ENABLE_CODE_EXECUTION="1" # let the model run Python for computational answers
```

Both flags accept the same truthy spellings as `GOOGLE_GENAI_USE_VERTEXAI` (`1`, `true`, `yes`, `on`; case-insensitive). Enabled tools can increase token usage, and on Gemini 3 models Google Search grounding is billed per executed search query.

Optionally pin the Interactions API service tier for both `google_search` and `deep_research`:

```bash
export GEMINI_SERVICE_TIER="flex"  # or standard, priority
```

## Running

Run the server over stdio:

```bash
mcp-gemini-google-search
```

Optional file logging. Logs are written only to the given file (stdout is reserved for the MCP protocol):

```bash
mcp-gemini-google-search --logpath /tmp/mcp-gemini-google-search.log
```

Both `-logpath` and `--logpath` are accepted. Without this option the server does not emit routine logs; fatal startup errors still go to stderr.

## Deep Research

The server uses `deep-research-preview-04-2026` by default. Select the more exhaustive Max variant with:

```bash
export GEMINI_DEEP_RESEARCH_AGENT="deep-research-max-preview-04-2026"
```

Deep Research uses a two-tool start/poll workflow. `deep_research` starts a background run and immediately returns its `interaction_id` and initial `status`; it never waits for the multi-minute run to finish. Save that id before doing anything else: it is the only handle accepted by `deep_research_result`.

```text
deep_research(query)
        |
        v
interaction_id + initial status
        |
        v
deep_research_result(interaction_id, wait_seconds=60)
        |
        +-- non-terminal status -> poll the same interaction_id again
        +-- completed           -> Markdown text + optional sources
        `-- failed/cancelled    -> MCP tool error; stop polling
```

`deep_research_result` defaults to `wait_seconds=0`, which performs one immediate status fetch. Use `wait_seconds=60` while waiting for completion: the server rechecks the interaction about every five seconds for up to one minute, reducing client round-trips. Any non-terminal response contains `interaction_id` and `status`; a completed response also contains the Markdown report and any cited sources. A failed or cancelled run is returned as `isError=true` with a readable failure message, not as a normal structured status result.

Example transcript:

```text
deep_research({"query": "Compare QUIC and TCP for latency-sensitive services"})
→ {"interaction_id": "abc123", "status": "in_progress"}

deep_research_result({"interaction_id": "abc123", "wait_seconds": 60})
→ {"interaction_id": "abc123", "status": "in_progress"}

deep_research_result({"interaction_id": "abc123", "wait_seconds": 60})
→ {"interaction_id": "abc123", "status": "completed", "text": "...", "sources": [...]}
```

The configured agents are preview-tier Gemini agents, so their names and behavior may change. The agent environment variable allows switching versions without a server release.

> [!WARNING]
> Every `deep_research` call starts a multi-minute, billed, multi-step agent run. Never call `deep_research` twice for the same question; retain the returned `interaction_id` and poll `deep_research_result` instead.

`plan_only=true` starts a collaborative-planning interaction rather than immediately producing the full report. Poll that interaction to retrieve the plan, then approve or refine it with a new `deep_research` call whose `previous_interaction_id` is the plan's id. The same field creates a follow-up that builds on a completed run. Each approval, refinement, or follow-up call creates a new interaction and returns a new id.

Deep Research is stateful at the provider because the background run must be retrieved later by id. Treat research prompts and reports according to the current retention policy of your Gemini API or Vertex AI account. This differs from `google_search`, which explicitly sends `store=false`.

## Tool reference

### `google_search`

Performs a web search using Google Search (via the Gemini API) and returns the grounded results.

Parameters:

- `query` (string, required): The search query to find information on the web.
- `url_context` (boolean, optional): Override the `GEMINI_ENABLE_URL_CONTEXT` server default for this call only.
- `code_execution` (boolean, optional): Override the `GEMINI_ENABLE_CODE_EXECUTION` server default for this call only.

Output:

- `query` (string): The original query.
- `text` (string): The grounded response formatted as Markdown. Inline citations render as plain `[n]` markers whose numbers match the linked, ordered source list appended under a `## Sources` heading; each source URI appears exactly once. The whole document is normalized with `mdformat` (GFM).
- `sources` (array, optional): Cited sources. Each source always has a 1-based `index`; `title` and `uri` are included only when available. The key is omitted when the answer has no usable citations.

The MCP text content is the same Markdown stored in `structuredContent.text`.

### `deep_research`

Starts a billed background Deep Research run and returns immediately.

Parameters:

- `query` (string, required): The research question.
- `plan_only` (boolean, optional): Request a collaborative research plan instead of executing it. Defaults to `false`.
- `previous_interaction_id` (string, optional): Continue, refine, or approve a prior Deep Research interaction.
- `agent` (string, optional): Override the server-configured agent for this call only with `deep-research-preview-04-2026` (faster and the default) or `deep-research-max-preview-04-2026` (more comprehensive). When omitted, the server-configured agent is used.

Output:

- `interaction_id` (string): The durable identifier to pass to `deep_research_result`.
- `status` (string): The provider's initial interaction status, normally `in_progress`.

The MCP text content also names the `interaction_id`, the status, and the required next tool so clients do not have to decode `structuredContent` before preserving the id.

### `deep_research_result`

Fetches or briefly long-polls an existing Deep Research interaction. Reuse this tool instead of starting another run for the same question.

Parameters:

- `interaction_id` (string, required): The identifier returned by `deep_research`.
- `wait_seconds` (integer, optional): Long-poll duration from 0 through 60 seconds. Defaults to `0`.

Output:

- `interaction_id` (string): The fetched interaction identifier.
- `status` (string): The current non-terminal status, or `completed`. Non-terminal provider statuses are returned as-is.
- `text` (string, completed results only): The formatted Markdown report.
- `sources` (array, optional, completed results only): Cited sources; omitted when the report has none.

For a non-terminal status, the MCP text content is a progress message. For `completed`, it is the full report. `failed` and `cancelled` are terminal MCP tool errors and therefore do not produce normal structured output.

## Input validation and errors

All three input schemas reject missing required fields, wrong types, and unknown properties. The server validates arguments before dispatch and returns failures as ordinary MCP tool results with `isError=true` and readable text:

- `Invalid arguments for <tool>: ...` for schema violations
- `search query cannot be empty` or `research query cannot be empty` for blank queries
- `interaction id cannot be empty` for a blank Deep Research id
- `google search failed: ...` or `deep research failed: ...` for backend failures
- `deep research cancelled` or `deep research <status>: <detail>` for terminal research failures

Callers should inspect `isError` before reading `structuredContent`.

## Development

```bash
uv sync

# Run the test suite
uv run pytest

# Format and lint
uv run ruff format --check
uv run ruff check

# Type-check
uv run ty check

# Benchmarks (deselected by default)
uv run pytest -m benchmark --benchmark-only

# Live API tests (require a real key; deselected by default)
RUN_LIVE_API=1 GEMINI_API_KEY="your-api-key" uv run pytest -m live

# Live Vertex AI test authenticated only by Application Default Credentials
RUN_LIVE_API=1 GOOGLE_CLOUD_PROJECT="your-gcp-project" uv run pytest -m live -k adc

# Live Deep Research start/poll/cancel smoke test
RUN_LIVE_API=1 GEMINI_API_KEY="your-api-key" uv run pytest -m live

# Full multi-minute Deep Research run (explicit billed run)
RUN_SLOW=1 RUN_LIVE_API=1 GEMINI_API_KEY="your-api-key" uv run pytest -m "live and slow"
```

### Releasing

The Python package and the bundled plugins share one version, and the release workflow refuses to publish when they disagree. To cut `vX.Y.Z`:

1. Set `X.Y.Z` in every plugin manifest: the `version` fields of `.claude-plugin/plugin.json`, `.codex-plugin/plugin.json`, and `.claude-plugin/marketplace.json` (both the marketplace and its plugin entry). `uv run pytest tests/test_manifests.py` checks that they agree.
2. Commit, then push a signed tag:

   ```bash
   git tag --sign -m 'vX.Y.Z' vX.Y.Z
   git push origin vX.Y.Z
   ```

The `Release` workflow builds the distributions, checks that the built version and the plugin manifests match the tag, smoke-tests the wheel and the sdist, and publishes to PyPI through Trusted Publishing with PEP 740 attestations. Pre-release tags such as `v0.2.0rc1` publish to PyPI without touching the plugin manifests.
