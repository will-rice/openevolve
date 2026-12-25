"""
Codex app-server interface for LLMs.

Uses the Codex CLI's app-server (`codex app-server`) as a non-interactive LLM
backend, enabling OpenEvolve to run with models available through a ChatGPT
(Codex) subscription without requiring direct API keys.

Authentication is delegated entirely to the app-server's managed ChatGPT login
(browser or device-code flow): the app-server persists the tokens itself and
refreshes them automatically. This adapter never reads the CLI's token files.
Before running a turn it asks the app-server for the current account state
(`account/read`) and requires a ChatGPT-plan login — if Codex is not
authenticated, it fails with actionable instructions instead of falling back
to an API key.

Usage in config.yaml:
    llm:
      provider: "codex_app_server"
      models:
        - name: "gpt-5.3-codex"
          weight: 1.0
          timeout: 300
          reasoning_effort: "medium"

Or inject programmatically:
    from openevolve.llm.codex_app_server import init_codex_app_server_client
    for model_cfg in config.llm.models:
        model_cfg.init_client = init_codex_app_server_client

Notes:
- `temperature`, `top_p` and `max_tokens` have no equivalent app-server option
  in this first pass and are therefore ignored.
- Each generation call spawns a fresh `codex app-server` process, speaks
  newline-delimited JSON-RPC over its stdio (the protocol's default transport),
  and shuts it down again. Threads are non-interactive: tool approvals are set
  to "never" and the workspace sandbox to read-only, so the model can answer
  but not mutate the tree while generating a response. `sandbox: workspace-write`
  lets a turn write under its cwd alone (no network, no temporary directories),
  for tools that need a writable directory, such as `uv run`'s cache.
- The turn options (`turn_directory`, `turn_program`, `turn_pending`, `turn_check`) are
  AgentTurnLLM's (llm/agent_turn.py), shared with the claude_code provider: a reply
  sent while pending work runs, or once with none of it answered, starts a new turn of
  the thread.
- A request of an open session (AgentTurnLLM.session) after its first resumes the
  thread of the turn before (`thread/resume` with its threadId, which loads the thread
  from the rollout codex keeps on disk; ThreadResumeParams in `codex app-server
  generate-json-schema`) and starts its new message as a turn of it, so the model keeps
  what that thread read and ran. Outside a session, earlier messages are injected into a
  new thread (`thread/inject_items`).
- A turn that meets the account's usage limit (the `error` notification's
  `codexErrorInfo` "usageLimitExceeded") raises UsageLimitError at once, with the reset
  codex's message names (None when it names none), never retried: another turn only
  meets the same limit. A missing login raises ProviderOutage.
- The stdio transport is unsupported on Windows; the backend expects a POSIX
  shell there.
"""

import asyncio
import logging
import re
import subprocess
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from openevolve.llm.agent_turn import AgentTurnLLM, JsonLinesProcess, _cfg_value
from openevolve.llm.base import ProviderOutage, UsageLimitError

logger = logging.getLogger(__name__)

# Union of reasoning efforts documented for the GPT-5.x / Codex model families.
VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

# Each thread/start sandbox mode and its turn's sandboxPolicy (`codex app-server
# generate-json-schema`: SandboxMode, ReadOnly- and WorkspaceWriteSandboxPolicy).
# workspace-write leaves out $TMPDIR and /tmp, so the cwd is the only writable root.
SANDBOX_POLICIES = {
    "read-only": {"type": "readOnly", "networkAccess": False},
    "workspace-write": {
        "type": "workspaceWrite",
        "writableRoots": [],
        "networkAccess": False,
        "excludeTmpdirEnvVar": True,
        "excludeSlashTmp": True,
    },
}

_CLIENT_INFO = {"name": "openevolve", "title": "OpenEvolve", "version": "1.0.0"}

# TurnError.codexErrorInfo of a turn that met the account's usage limit: codex maps its
# UsageLimitReached, QuotaExceeded and UsageNotIncluded errors to it
# (codex-rs/protocol/src/error.rs:601-603, rust-v0.172.0)
USAGE_LIMIT_EXCEEDED = "usageLimitExceeded"

# The reset in a usage-limit message, which codex writes in the host's local time to the
# minute: "%-I:%M %p" when it falls today, "%b %-d{suffix}, %Y %-I:%M %p" otherwise, after
# "Try again at" or "or try again at" (format_retry_timestamp and retry_suffix*,
# error.rs:989-1018). Groups: month, day and year (absent today), and the clock
USAGE_LIMIT_RESET = re.compile(
    r"[Tt]ry again at (?:([A-Z][a-z]{2}) (\d{1,2})(?:st|nd|rd|th), (\d{4}) )?(\d{1,2}:\d{2} [AP]M)\.$"
)

# The content type of an earlier turn's text in a Responses API message item, per role
# (MessageResponseItem and ContentItem in `codex app-server generate-json-schema`,
# codex-cli 0.172.0: InputTextContentItem "input_text", OutputTextContentItem "output_text")
_HISTORY_CONTENT_TYPES = {"user": "input_text", "assistant": "output_text"}


# What CodexAuthError tells the user to do
LOGIN_HINT = (
    "Run `codex login` (browser flow) or `codex login --device-code` "
    "to authenticate with your ChatGPT account first."
)


class CodexAuthError(ProviderOutage):
    """Raised when the Codex app-server reports no usable ChatGPT login.

    The Codex app-server owns the ChatGPT browser/device-code login and
    refreshes tokens itself; OpenEvolve never reads or writes the CLI's token
    files, so the only remedy is to log in via the Codex CLI first. Its message
    is whole (it ends with LOGIN_HINT), so it is the same after the worker process
    that raised it pickles it for the controller.
    """


class _AppServerSession(JsonLinesProcess):
    """Client for one `codex app-server` process speaking JSONL JSON-RPC.

    Requests are written as one JSON object per line to the process's stdin;
    responses (which echo the request id) and notifications (which omit it) are
    read line by line from stdout.
    """

    def __init__(self, proc: "subprocess.Popen", stderr_tail: int = 500):
        super().__init__(proc, "codex app-server", stderr_tail)
        self._next_id = 0

    def request(self, method: str, params: Optional[Dict[str, Any]], deadline: float) -> Any:
        """Send a request and block until its response arrives or time runs out."""
        self._next_id += 1
        request_id = self._next_id
        self.send({"id": request_id, "method": method, "params": params or {}})
        while True:
            # Read only fresh messages: next_message() would pop back the
            # notification parked below and spin until the deadline.
            message = self._read_message(deadline)
            if message.get("id") != request_id:
                # A notification (e.g. an early item/completed) or a late
                # response: park it for _collect_response instead of dropping it.
                self._pending.append(message)
                continue
            if "error" in message:
                error = message["error"] or {}
                raise RuntimeError(
                    f"codex app-server rejected {method}: "
                    f"{error.get('code')}: {error.get('message')}"
                )
            return message.get("result")

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        self.send({"method": method, "params": params or {}})


class CodexAppServerLLM(AgentTurnLLM):
    """LLM interface that generates through the Codex app-server.

    Requires the `codex` CLI to be installed and logged in with a ChatGPT
    account (the app-server manages that login and token refresh itself).
    """

    name = "codex app-server"

    def __init__(self, model_cfg=None):
        super().__init__(model_cfg, "gpt-5.3-codex")
        self.sandbox = _cfg_value(model_cfg, "sandbox", "read-only")
        if self.sandbox not in SANDBOX_POLICIES:
            raise ValueError(
                f"Invalid sandbox: {self.sandbox}. "
                f"Expected one of {', '.join(SANDBOX_POLICIES)}"
            )
        self.codex_bin = _cfg_value(model_cfg, "codex_bin", "codex")
        self._validate_effort(self.reasoning_effort)
        logger.info(f"Initialized CodexAppServerLLM with model: {self.model}")

    def _validate_effort(self, effort: Optional[str]) -> None:
        if effort is not None and effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort: {effort}. "
                f"Expected one of {', '.join(VALID_REASONING_EFFORTS)}"
            )

    def _build_command(self) -> List[str]:
        return [self.codex_bin, "app-server"]

    def _run_turn(
        self,
        prompt: str,
        timeout: int,
        output_schema: Optional[Dict[str, Any]],
        history: Sequence[tuple],
        effort: Optional[str],
        cwd: Optional[str],
        resume: Optional[str],
    ) -> Tuple[str, str]:
        deadline = time.monotonic() + timeout
        session = self._start_session(cwd)
        try:
            # JSON-RPC handshake (any request before this is rejected by the server).
            session.request("initialize", {"clientInfo": _CLIENT_INFO}, deadline)
            session.notify("initialized")

            # Auth boundary: the app-server owns the ChatGPT login and token
            # refresh; verify it has a usable subscription account up front.
            self._ensure_authenticated(session, deadline)

            thread_params: Dict[str, Any] = {
                "model": self.model,
                "approvalPolicy": "never",
                "sandbox": self.sandbox,
            }
            if cwd:
                thread_params["cwd"] = cwd
            if resume is None:
                thread_result = session.request("thread/start", thread_params, deadline)
            else:
                thread_result = session.request(
                    "thread/resume", {**thread_params, "threadId": resume}, deadline
                )
            thread_id = (thread_result or {}).get("thread", {}).get("id")
            if not thread_id:
                raise RuntimeError(f"codex app-server returned no thread id: {thread_result}")

            if history:
                # Raw Responses API items appended to the thread's model-visible history
                # (ThreadInjectItemsParams in `codex app-server generate-json-schema`)
                items = [
                    {
                        "type": "message",
                        "role": role,
                        "content": [{"type": _HISTORY_CONTENT_TYPES[role], "text": text}],
                    }
                    for role, text in history
                ]
                session.request(
                    "thread/inject_items", {"threadId": thread_id, "items": items}, deadline
                )

            turn_params: Dict[str, Any] = {
                "threadId": thread_id,
                "input": [{"type": "text", "text": prompt}],
                "sandboxPolicy": SANDBOX_POLICIES[self.sandbox],
            }
            if effort is not None:
                turn_params["effort"] = effort
            if output_schema is not None:
                turn_params["outputSchema"] = output_schema
            session.request("turn/start", turn_params, deadline)

            def extend() -> Optional[float]:
                return self.extend(cwd, timeout)

            response = self._collect_response(session, deadline, extend)
            # A reply sent while its work runs is sent back until that work answers, and
            # one with none of it answered, once (turn_check)
            while (message := self.send_back(cwd)) is not None:
                turn_params["input"] = [{"type": "text", "text": message}]
                deadline = time.monotonic() + timeout
                session.request("turn/start", turn_params, deadline)
                response = self._collect_response(session, deadline, extend)
            return response, thread_id
        finally:
            session.close()

    def _ensure_authenticated(self, session: _AppServerSession, deadline: float) -> None:
        result = session.request("account/read", {}, deadline) or {}
        # `requiresOpenaiAuth` is also true for a signed-in ChatGPT account, so
        # rely on the account type alone.
        if result.get("account") is None:
            raise CodexAuthError(
                f"Codex app-server reports the account is not authenticated. {LOGIN_HINT}"
            )
        account = result.get("account") or {}
        if account.get("type") != "chatgpt":
            raise CodexAuthError(
                "Codex app-server is not signed in with a ChatGPT account "
                f"(found auth type '{account.get('type')}'). The codex_app_server "
                "provider bills a ChatGPT subscription; to use an API key instead, "
                f"keep the default OpenAI provider. {LOGIN_HINT}"
            )

    def _collect_response(
        self,
        session: _AppServerSession,
        deadline: float,
        extend: Callable[[], Optional[float]],
    ) -> str:
        """Stream notifications until the turn finishes; return the agent message.

        The agent text arrives as `item/completed` notifications
        (`item.type == "agentMessage"`); `turn/completed` closes the turn. At the deadline,
        `extend` gives a later one while the turn's work is pending (turn_pending).
        """
        text: Optional[str] = None
        while True:
            try:
                message = session.next_message(deadline)
            except asyncio.TimeoutError:
                later = extend()
                if later is None:
                    raise
                deadline = later
                continue
            if message.get("id") is not None:
                continue  # a response, not a notification
            method = message.get("method")
            params = message.get("params") or {}
            if method == "item/completed":
                item = params.get("item") or {}
                if item.get("type") == "agentMessage":
                    text = item.get("text") or ""
            elif method == "turn/completed":
                status = (params.get("turn") or {}).get("status")
                if status and status != "completed":
                    raise RuntimeError(f"codex app-server turn did not complete: {status}")
                break
            elif method == "error":
                # ErrorNotification: a TurnError and whether codex retries the turn itself
                error = params["error"]
                if params["willRetry"]:
                    logger.warning(f"codex app-server retries the turn after an error: {params}")
                    continue
                if error.get("codexErrorInfo") == USAGE_LIMIT_EXCEEDED:
                    raise usage_limit_error(error["message"], datetime.now())
                raise RuntimeError(f"codex app-server reported an error: {params}")
        if not text or not text.strip():
            raise RuntimeError(
                f"Empty response from codex app-server. stderr: {session.stderr_summary()}"
            )
        return text

    def _start_session(self, cwd: Optional[str]) -> _AppServerSession:
        proc = subprocess.Popen(
            self._build_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
            env=self.turn_environ(cwd),
        )
        return _AppServerSession(proc)


def usage_limit_error(message: str, now: datetime) -> UsageLimitError:
    """The UsageLimitError of codex's usage-limit `message`, read at local time `now`
    (naive): reset a minute after the time it names, since codex cuts the reset to the
    minute (USAGE_LIMIT_RESET), or None when it names none ("Try again later.", or a
    workspace out of credits, error.rs:900-925, 989-996)
    """
    match = USAGE_LIMIT_RESET.search(message)
    if match is None:
        return UsageLimitError(message, None)
    month, day, year, clock = match.groups()
    time_of_day = datetime.strptime(clock, "%I:%M %p").time()
    if month is None:
        named = datetime.combine(now.date(), time_of_day)
        # Codex wrote it before midnight for a reset later that day, and it is read
        # after: that day was yesterday
        if named - now > timedelta(hours=23):
            named -= timedelta(days=1)
    else:
        date = datetime.strptime(f"{month} {day} {year}", "%b %d %Y").date()
        named = datetime.combine(date, time_of_day)
    # A naive time is the host's local time to astimezone
    return UsageLimitError(message, named.astimezone() + timedelta(minutes=1))


def init_codex_app_server_client(model_cfg):
    """Factory function compatible with OpenEvolve's init_client config hook."""
    return CodexAppServerLLM(model_cfg)
