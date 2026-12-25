"""
Claude Code CLI interface for LLMs.

Runs the Claude Code CLI headless (`claude -p`, https://code.claude.com/docs/en/headless)
as an agent backend, one process per request, enabling OpenEvolve to run with Anthropic's
Claude models without requiring direct API keys — authentication is handled by the CLI's
own login (`claude auth login`, or the CLAUDE_CODE_OAUTH_TOKEN that `claude setup-token`
prints), so turns spend a Claude subscription's usage.

Usage in config.yaml:
    llm:
      provider: "claude_code"
      models:
        - name: "sonnet"
          weight: 1.0
          timeout: 300

Or inject programmatically:
    from openevolve.llm.claude_code import init_claude_code_client
    for model_cfg in config.llm.models:
        model_cfg.init_client = init_claude_code_client

Notes:
- The command is `claude_bin` ("claude" when unset) with `-p --input-format stream-json
  --output-format stream-json --verbose --model <name>`, then `--effort` for a reasoning
  effort, `--json-schema` for a structured output (llm.structured_output) and
  `--max-budget-usd` when max_budget_usd is set. Tools, permission mode, sandbox and
  every other setting are the CLI's settings files', such as HOME/.claude/settings.json
  (https://code.claude.com/docs/en/settings).
- The system message prefixes the prompt, as the codex_app_server provider sends it, so
  Claude Code's own system prompt, which tells the model its tools, stays.
- A request of an open session (AgentTurnLLM.session) after its first continues the
  session of the turn before with `--resume <session_id>`, the `session_id` of that
  turn's result, and sends its new message alone ("Continue conversations",
  https://code.claude.com/docs/en/headless): the model keeps the files it read, the
  commands it ran and their output. Claude Code keeps each session's transcript under
  its config directory by default, which `--resume` reads. Outside a session, earlier
  messages of the conversation go before the prompt as text under HISTORY_HEADINGS:
  stream-json input takes only user messages, each of which starts a turn of its own
  (claude 2.1.354).
- The prompt goes to stdin as a stream-json user message, so its size is not bounded by
  Linux's 128 KiB argument limit, and stdin stays open: a reply sent while pending work
  runs (turn_pending), or once with none of it answered (turn_check), is answered with
  another user message in the same conversation.
  The turn options are AgentTurnLLM's (llm/agent_turn.py), shared with the
  codex_app_server provider.
- Each stdout line is one stream-json event; a `result` event ends a turn. Its `result`
  is the final message, or with a structured output its `structured_output`. A result
  with `is_error` fails the request: as UsageLimitError, unretried, when the turn's
  latest `rate_limit_event` has status "rejected" (the subscription's session, weekly
  or model limit; its `resetsAt`, Unix seconds, is the reset), as ProviderOutage when
  the turn's assistant message carries error "authentication_failed" (no usable login),
  and as a RuntimeError, retried, otherwise
  (https://code.claude.com/docs/en/agent-sdk/typescript, SDKRateLimitEvent and
  SDKAssistantMessageError).
"""

import asyncio
import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from openevolve.llm.agent_turn import AgentTurnLLM, JsonLinesProcess, _cfg_value
from openevolve.llm.base import ProviderOutage, UsageLimitError

logger = logging.getLogger(__name__)

# The levels `claude --effort` takes (`claude --help`, 2.1.354)
VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# The rate_limit_info status of a request refused at a usage limit (SDKRateLimitEvent)
USAGE_LIMIT_REJECTED = "rejected"

# The assistant message error of a turn without a usable login (SDKAssistantMessageError)
AUTHENTICATION_FAILED = "authentication_failed"

# What a ProviderOutage for a missing login tells the user to do
LOGIN_HINT = (
    "Run `claude auth login`, or set CLAUDE_CODE_OAUTH_TOKEN to the token "
    "`claude setup-token` prints, to authenticate with your Claude subscription first."
)

# The heading of each earlier message of the conversation in the prompt, by role, and of
# the prompt after them
HISTORY_HEADINGS = {
    "user": "# Earlier request",
    "assistant": "# Your earlier reply",
    "prompt": "# This request",
}


class ClaudeCodeLLM(AgentTurnLLM):
    """LLM interface that generates through a headless Claude Code run.

    Requires the `claude` CLI, logged in with a Claude subscription.
    """

    name = "claude"

    def __init__(self, model_cfg=None):
        super().__init__(model_cfg, "sonnet")
        self.claude_bin = _cfg_value(model_cfg, "claude_bin", "claude")
        self.max_budget_usd = getattr(model_cfg, "max_budget_usd", None)
        # The models whose output the latest turn returned, from its result's modelUsage:
        # Claude Code falls back to another model when the safeguards stop this one
        self.last_answered_by: Optional[List[str]] = None
        self._validate_effort(self.reasoning_effort)
        logger.info(f"Initialized ClaudeCodeLLM with model: {self.model}")

    def _validate_effort(self, effort: Optional[str]) -> None:
        if effort is not None and effort not in VALID_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort: {effort}. Expected one of {', '.join(VALID_EFFORTS)}"
            )

    def _build_command(
        self,
        effort: Optional[str],
        output_schema: Optional[Dict[str, Any]],
        resume: Optional[str],
    ) -> List[str]:
        command = [
            self.claude_bin,
            *("-p", "--input-format", "stream-json", "--output-format", "stream-json"),
            *("--verbose", "--model", self.model),
        ]
        if effort is not None:
            command += ["--effort", effort]
        if output_schema is not None:
            command += ["--json-schema", json.dumps(output_schema)]
        if self.max_budget_usd is not None:
            command += ["--max-budget-usd", str(self.max_budget_usd)]
        if resume is not None:
            command += ["--resume", resume]
        return command

    def _run_turn(
        self,
        prompt: str,
        timeout: int,
        output_schema: Optional[Dict[str, Any]],
        history: List[tuple],
        effort: Optional[str],
        cwd: Optional[str],
        resume: Optional[str],
    ) -> Tuple[str, str]:
        if history:
            prompt = "\n\n".join(
                [f"{HISTORY_HEADINGS[role]}\n\n{text}" for role, text in history]
                + [f"{HISTORY_HEADINGS['prompt']}\n\n{prompt}"]
            )
        proc = subprocess.Popen(
            self._build_command(effort, output_schema, resume),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
            env=self.turn_environ(cwd),
        )
        session = JsonLinesProcess(proc, "claude")
        try:
            session.send(user_message(prompt))
            deadline = time.monotonic() + timeout
            # The latest rate-limit state and assistant error of the turn
            rate_limit: Optional[Dict[str, Any]] = None
            error: Optional[str] = None
            while True:
                try:
                    event = session.next_message(deadline)
                except asyncio.TimeoutError:
                    later = self.extend(cwd, timeout)
                    if later is None:
                        raise
                    deadline = later
                    continue
                if event["type"] == "rate_limit_event":
                    rate_limit = event["rate_limit_info"]
                elif event["type"] == "assistant" and "error" in event:
                    error = event["error"]
                elif event["type"] == "result":
                    if event["is_error"]:
                        raise turn_error(event["result"], rate_limit, error)
                    # A reply sent while its work runs is sent back until that work answers,
                    # and one with none of it answered, once (turn_check)
                    message = self.send_back(cwd)
                    if message is not None:
                        session.send(user_message(message))
                        deadline = time.monotonic() + timeout
                        continue
                    text = (
                        event["result"]
                        if output_schema is None
                        else json.dumps(event["structured_output"])
                    )
                    if not text.strip():
                        raise RuntimeError(
                            f"Empty response from claude. stderr: {session.stderr_summary()}"
                        )
                    # modelUsage also bills a request the safeguards stopped, with no output
                    self.last_answered_by = [
                        name
                        for name, usage in event["modelUsage"].items()
                        if usage["outputTokens"] > 0
                    ]
                    logger.info(
                        f"claude turn on {self.model} (answered by "
                        f"{', '.join(self.last_answered_by)}) completed in {event['num_turns']} "
                        f"model turns, {event['duration_ms'] / 1000:.0f} s"
                    )
                    return text, event["session_id"]
        finally:
            session.close()


def user_message(text: str) -> Dict[str, Any]:
    """`text` as a stream-json input user message"""
    return {"type": "user", "message": {"role": "user", "content": text}}


def turn_error(
    result: str, rate_limit: Optional[Dict[str, Any]], error: Optional[str]
) -> Exception:
    """The error of a turn whose result is an error: UsageLimitError when its latest
    rate-limit state was a rejection, with the reset it names (None when it names none),
    ProviderOutage on a missing login, else RuntimeError"""
    if rate_limit is not None and rate_limit["status"] == USAGE_LIMIT_REJECTED:
        resets_at = rate_limit.get("resetsAt")
        return UsageLimitError(
            result,
            None if resets_at is None else datetime.fromtimestamp(resets_at, timezone.utc),
        )
    if error == AUTHENTICATION_FAILED:
        return ProviderOutage(f"claude has no usable login: {result}. {LOGIN_HINT}")
    return RuntimeError(f"claude turn failed: {result}")


def init_claude_code_client(model_cfg):
    """Factory function compatible with OpenEvolve's init_client config hook."""
    return ClaudeCodeLLM(model_cfg)
