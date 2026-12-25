# LLM Providers

OpenEvolve works with any OpenAI-compatible API, and with the Claude Code, GitHub Copilot and Codex CLIs without an API key.

### OpenAI (Direct)

```bash
export OPENAI_API_KEY="sk-..."
# Uses OpenAI endpoints by default
```

Chat Completions remains the default. For models or providers that only support the OpenAI Responses API, select it explicitly:

```yaml
llm:
  api_type: "responses"
  primary_model: "your-responses-compatible-model"
```

The default is `api_type: "chat_completions"`. Responses support currently covers non-streaming text generation; tool calling and streaming are not included. The Responses API does not accept the `seed` parameter, so seeded runs are less deterministic with this API type.

### Google Gemini

```yaml
# config.yaml
llm:
  api_base: "https://generativelanguage.googleapis.com/v1beta/openai/"
  primary_model: "gemini-2.5-pro"
```

```bash
export OPENAI_API_KEY="your-gemini-api-key"
```

### Local Models (Ollama/vLLM)

```yaml
# config.yaml
llm:
  api_base: "http://localhost:11434/v1"  # Ollama
  primary_model: "codellama:7b"
```

### OptiLLM (Advanced)

For maximum flexibility with rate limiting, model routing, and test-time compute:

```bash
# Install OptiLLM
pip install optillm

# Start OptiLLM proxy
optillm --port 8000

# Point OpenEvolve to OptiLLM
export OPENAI_API_KEY="your-actual-key"
```

```yaml
llm:
  api_base: "http://localhost:8000/v1"
  primary_model: "moa&readurls-o3"  # Test-time compute + web access
```

### Claude Code CLI (No API Key)

Use the [Claude Code CLI](https://code.claude.com/docs/en/headless) as the LLM backend — no API keys needed, authentication uses the CLI's own login (`claude auth login`, or the `CLAUDE_CODE_OAUTH_TOKEN` that `claude setup-token` prints), so turns spend a Claude subscription's usage.

```bash
# Install and authenticate
npm install -g @anthropic-ai/claude-code
claude auth login
```

```yaml
# config.yaml
llm:
  provider: "claude_code"
  models:
    - name: "sonnet"
      weight: 0.8
      max_budget_usd: 1.0
    - name: "haiku"
      weight: 0.2
```

Each request is one headless agent turn (`claude -p` with stream-json input and output). The system message prefixes the prompt, so Claude Code keeps its own system prompt; tools, permission mode and sandbox come from the CLI's settings files (`~/.claude/settings.json`). `reasoning_effort` (`low` to `max`) is sent as `--effort`, and `llm.structured_output` as `--json-schema`. The turn options `cwd`, `turn_directory`, `turn_program`, `turn_parent`, `turn_pending`, `turn_check` and `turn_unchanged` work as for the Codex app-server below (`openevolve/llm/agent_turn.py`). A turn refused at the subscription's usage limit (a `rate_limit_event` with status `rejected`) raises the same usage-limit error as a codex turn, with the reset the event names; a missing login stops the run. When the safeguards stop the configured model and Claude Code answers with another, the models with output in the result's `modelUsage` are logged on the turn's completion line and credited beside the configured name in the child's `llm_model` and its parent's attempts, e.g. `claude-opus-5-6 (answered by claude-opus-5-5)`.

See the [Claude Code quickstart example](../examples/claude_code_quickstart/) for a complete walkthrough.

### GitHub Copilot CLI (No API Key)

Use the [GitHub Copilot CLI](https://docs.github.com/copilot/how-tos/copilot-cli) as the LLM backend — no API keys needed, authentication uses your GitHub Copilot subscription.

```bash
# Install and authenticate
npm install -g @github/copilot
copilot login
```

```yaml
# config.yaml
llm:
  provider: "copilot_cli"
  models:
    - name: "claude-sonnet-4.6"
      weight: 0.8
      reasoning_effort: "medium"
    - name: "gpt-5.4"
      weight: 0.2
```

See the [Copilot CLI quickstart example](../examples/copilot_cli_quickstart/) for a complete walkthrough.

### Codex App Server (No API Key)

Use the [Codex CLI's app-server](https://developers.openai.com/codex/app-server/) as the LLM backend — no API keys needed. Authentication uses your ChatGPT (Codex) subscription: the app-server owns the managed browser/device-code login and refreshes the tokens itself. OpenEvolve never reads the CLI's token files, and before each generation it verifies with the app-server that a ChatGPT-plan login is active (it fails with a clear message pointing at `codex login` otherwise). To bill an API key instead, keep the default OpenAI provider — both paths coexist.

```bash
# Install and authenticate
npm install -g @openai/codex
codex login          # browser flow, or: codex login --device-code
```

```yaml
# config.yaml
llm:
  provider: "codex_app_server"
  models:
    - name: "gpt-5.3-codex"
      weight: 0.8
      reasoning_effort: "medium"
    - name: "gpt-5.3-codex-mini"
      weight: 0.2
```

Each call speaks newline-delimited JSON-RPC to a short-lived `codex app-server` process over stdio (unsupported on Windows). Threads run non-interactive: tool approvals are `never` and the sandbox is read-only, so responses are generated without mutating your workspace.

With `turn_directory: true` each iteration's turns run in a new directory under `cwd` holding its links, removed when the iteration ends, with `turn_program: <name>` each request's program as that file (read back as a structured iteration's program, a full rewrite's or a diff's), with `turn_parent: <name>` beside it the iteration's parent as a read-only file of that name on every request (a retry's program is the child it fixes), and with `turn_pending`/`turn_pending_done` the turn waits for work it starts. With `turn_check: <command>` beside them, a reply from an iteration none of whose work has answered is sent back once, in the same conversation, with "Run `<command>` on your changed program and reply after its answer.", and the reply to that is accepted; this spends neither `code_check_retries` nor `evaluation_retries`. With `turn_unchanged: <message>` (a structured iteration with `turn_program`), a reply that keeps its parent's cost, its file the parent's or its evaluation exactly the parent's under `reject_unchanged_metrics`, is sent back once an iteration with that message in place of a rejection or an evaluation retry; a second such reply is rejected (`docs/configuration.md`). A retry of an iteration (a failed code check, a failed evaluation, a child that evaluates as its parent) continues the turn before it: codex resumes its thread (`thread/resume`) and Claude Code its session (`claude -p --resume <session_id>`), in the same directory, so the model keeps the files it read, the commands it ran and their output, and is sent the retry message alone. A turn that meets the subscription's usage limit is not retried. Until the reset codex's message names (at least `llm.usage_limit_min_wait`, 60 s, and at most `llm.usage_limit_probe`, 30 min, after which one request probes it, since a reset can move earlier and bought credits end a limit), the model is not drawn: its iterations go to other models of their kind, or run in the other kind (a rewrite as a diff) when the run draws both, and wait only while no model can serve either. A missing login stops the run with the error and exit status 78 (`openevolve.cli.PROVIDER_OUTAGE_EXIT`): every later iteration would fail the same way.

## Cost Estimation

**Cost depends on your LLM provider and iterations:**

- **o3**: ~$0.15-0.60 per iteration (depending on code size)
- **o3-mini**: ~$0.03-0.12 per iteration (more cost-effective)
- **Gemini-2.5-Pro**: ~$0.08-0.30 per iteration
- **Gemini-2.5-Flash**: ~$0.01-0.05 per iteration (fastest and cheapest)
- **Local models**: Nearly free after setup
- **OptiLLM**: Use cheaper models with test-time compute for better results

**Cost-saving tips:**
- Start with fewer iterations (100-200)
- Use o3-mini, Gemini-2.5-Flash or local models for exploration
- Use cascade evaluation to filter bad programs early
- Configure smaller population sizes initially
