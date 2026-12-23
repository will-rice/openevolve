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
  `turn_directory: true` runs each turn in a new temporary directory under cwd that
  holds a link to each of cwd's symbolic links and is removed after the turn, so a
  turn writes where no other turn looks. `turn_program: <name>` also writes the
  request's program (the worker's parent) there under that name, and reads it back
  when the turn ends (`last_turn_program`): a full rewrite's program is that file.
  `turn_pending: <glob>` with `turn_pending_done: <suffix>` names work a turn starts
  that it must wait for (files under its directory, each done when the file with
  that suffix is beside it): the turn's deadline waits while any is pending, and a
  reply sent while one runs starts a new turn of the thread, until all have answered.
- A turn that meets the account's usage limit (the `error` notification's
  `codexErrorInfo` "usageLimitExceeded") raises UsageLimitError at once, with the reset
  codex's message names (None when it names none), never retried: another turn only
  meets the same limit. A missing login raises ProviderOutage.
- The stdio transport is unsupported on Windows; the backend expects a POSIX
  shell there.
"""

import asyncio
import contextlib
import json
import logging
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, TypeVar

from pydantic import BaseModel

from openevolve.llm.base import LLMInterface, ProviderOutage, UsageLimitError

ReplyT = TypeVar("ReplyT", bound=BaseModel)

logger = logging.getLogger(__name__)

# Sent as a new turn of the same thread when a turn replies while work it started is
# pending (turn_pending)
TURN_PENDING_PROMPT = (
    "You replied while work you started was still running: {pending}. Wait for each one's "
    "answer, the file ending in {done} beside it, read it, and then reply again, in the same "
    "format."
)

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


def _cfg_value(model_cfg: Any, attr: str, default: Any) -> Any:
    value = getattr(model_cfg, attr, None)
    return default if value is None else value


class _AppServerSession:
    """Client for one `codex app-server` process speaking JSONL JSON-RPC.

    Requests are written as one JSON object per line to the process's stdin;
    responses (which echo the request id) and notifications (which omit it) are
    read line by line from stdout. A background thread feeds a queue so reads
    can honor a wall-clock deadline instead of blocking forever on a hung
    app-server.
    """

    def __init__(self, proc: "subprocess.Popen", stderr_tail: int = 500):
        self.proc = proc
        self._next_id = 0
        self._messages: "queue.Queue[Any]" = queue.Queue()
        self._pending: "deque[Any]" = deque()
        self._stderr_tail = stderr_tail
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._messages.put(json.loads(line))
                except json.JSONDecodeError:
                    logger.debug(f"Non-JSON line from codex app-server: {line[:200]}")
        except (ValueError, OSError):
            pass
        finally:
            self._messages.put(None)  # EOF sentinel

    def stderr_summary(self) -> str:
        try:
            raw = (self.proc.stderr.read() or "") if self.proc.stderr else ""
        except (ValueError, OSError):
            raw = ""
        return raw.strip()[-self._stderr_tail :]

    def request(self, method: str, params: Optional[Dict[str, Any]], deadline: float) -> Any:
        """Send a request and block until its response arrives or time runs out."""
        self._next_id += 1
        request_id = self._next_id
        self._send({"id": request_id, "method": method, "params": params or {}})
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
        self._send({"method": method, "params": params or {}})

    def next_message(self, deadline: float) -> Dict[str, Any]:
        """Return the next raw JSON-RPC message, honoring the wall-clock deadline."""
        if self._pending:
            return self._pending.popleft()
        return self._read_message(deadline)

    def _read_message(self, deadline: float) -> Dict[str, Any]:
        """Wait for the next new message from the app-server (ignores parked ones)."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError("codex app-server did not respond in time")
        try:
            message = self._messages.get(timeout=remaining)
        except queue.Empty:
            raise asyncio.TimeoutError("codex app-server did not respond in time")
        if message is None:  # EOF: the process exited
            raise RuntimeError(
                f"codex app-server exited unexpectedly. stderr: {self.stderr_summary()}"
            )
        return message

    def _send(self, payload: Dict[str, Any]) -> None:
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (ValueError, OSError, BrokenPipeError) as e:
            raise RuntimeError(f"Failed to write to codex app-server: {e}. {self.stderr_summary()}")

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        # Closing stdout while the reader is blocked in it can wait forever for
        # the stream's lock. Stop and reap the child before closing its read pipes.
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream:
                    stream.close()
            except (OSError, ValueError):
                pass


class CodexAppServerLLM(LLMInterface):
    """LLM interface that generates through the Codex app-server.

    Requires the `codex` CLI to be installed and logged in with a ChatGPT
    account (the app-server manages that login and token refresh itself).
    """

    def __init__(self, model_cfg=None):
        self.model = _cfg_value(model_cfg, "name", "gpt-5.3-codex")
        self.system_message = getattr(model_cfg, "system_message", None)
        self.timeout = _cfg_value(model_cfg, "timeout", 300)
        self.weight = _cfg_value(model_cfg, "weight", 1.0)
        self.retries = _cfg_value(model_cfg, "retries", 3)
        self.retry_delay = _cfg_value(model_cfg, "retry_delay", 5)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self.cwd = getattr(model_cfg, "cwd", None)
        self.turn_directory = bool(_cfg_value(model_cfg, "turn_directory", False))
        self.turn_program = getattr(model_cfg, "turn_program", None)
        # Work the turn starts that it must wait for: files matching turn_pending under the
        # turn's directory, each done when the file with suffix turn_pending_done is beside it
        self.turn_pending = getattr(model_cfg, "turn_pending", None)
        self.turn_pending_done = getattr(model_cfg, "turn_pending_done", None)
        if (self.turn_pending is None) != (self.turn_pending_done is None):
            raise ValueError("turn_pending and turn_pending_done go together")
        if self.turn_pending is not None and not self.turn_directory:
            raise ValueError("turn_pending looks in the turn's directory: set turn_directory")
        # turn_program's file as the latest turn left it; None if it removed the file
        self.last_turn_program: Optional[str] = None
        if self.turn_program is not None and not self.turn_directory:
            raise ValueError("turn_program writes into the turn's directory: set turn_directory")
        self.sandbox = _cfg_value(model_cfg, "sandbox", "read-only")
        if self.sandbox not in SANDBOX_POLICIES:
            raise ValueError(
                f"Invalid sandbox: {self.sandbox}. "
                f"Expected one of {', '.join(SANDBOX_POLICIES)}"
            )
        self.codex_bin = _cfg_value(model_cfg, "codex_bin", "codex")
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in VALID_REASONING_EFFORTS
        ):
            raise ValueError(
                f"Invalid reasoning_effort: {self.reasoning_effort}. "
                f"Expected one of {', '.join(VALID_REASONING_EFFORTS)}"
            )
        logger.info(f"Initialized CodexAppServerLLM with model: {self.model}")

    async def generate(self, prompt: str, **kwargs) -> str:
        sys_msg = kwargs.pop("system_message", self.system_message) or ""
        return await self.generate_with_context(
            system_message=sys_msg,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        return await self._generate(system_message, messages, None, kwargs)

    async def generate_structured_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        output_type: Type[ReplyT],
        **kwargs,
    ) -> ReplyT:
        """Run the turn with `output_type`'s JSON schema as the turn's outputSchema, which
        the app-server enforces as a strict structured output, and return the reply parsed
        into `output_type` (llm.structured_output).

        Raises:
            pydantic.ValidationError: The final message does not parse into `output_type`
        """
        text = await self._generate(
            system_message, messages, output_type.model_json_schema(), kwargs
        )
        return output_type.model_validate_json(text)

    async def _generate(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        output_schema: Optional[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> str:
        """One turn with retries; the final agent message's text

        The last message is the turn's input. Earlier messages, assistant replies included,
        are injected into the thread's history first. The system message prefixes the
        first message.

        Raises:
            ValueError: The last message is not the user's, or a message has another role
        """
        texts = [m["content"] for m in messages]
        if system_message:
            texts[0] = f"{system_message}\n\n{texts[0]}"
        if messages[-1]["role"] != "user":
            raise ValueError(
                f"codex app-server turns end with a user message, not {messages[-1]['role']!r}"
            )
        history = []
        for message, text in zip(messages[:-1], texts[:-1]):
            if message["role"] not in _HISTORY_CONTENT_TYPES:
                raise ValueError(
                    f"codex app-server history takes user and assistant messages, not "
                    f"{message['role']!r}"
                )
            history.append(
                {
                    "type": "message",
                    "role": message["role"],
                    "content": [{"type": _HISTORY_CONTENT_TYPES[message["role"]], "text": text}],
                }
            )
        prompt = texts[-1]

        timeout = kwargs.get("timeout", self.timeout)
        # A request's own effort, as llm/openai.py takes one, over the model's
        effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        # The program the request is about (the worker's parent), which turn_program needs
        program = kwargs.get("program")
        if self.turn_program is not None and program is None:
            raise ValueError("turn_program needs the request's program (kwargs['program'])")
        if effort is not None and effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort: {effort}. "
                f"Expected one of {', '.join(VALID_REASONING_EFFORTS)}"
            )
        retries = kwargs.get("retries", self.retries)
        retry_delay = kwargs.get("retry_delay", self.retry_delay)

        loop = asyncio.get_event_loop()
        for attempt in range(retries + 1):
            try:
                return await asyncio.wait_for(
                    loop.run_in_executor(
                        None,
                        lambda: self._run_app_server(
                            prompt, timeout, output_schema, history, effort, program
                        ),
                    ),
                    # With turn_pending, the turn's own deadline waits for its pending work
                    timeout=None if self.turn_pending is not None else timeout + 30,
                )
            except FileNotFoundError:
                logger.error(
                    "The `codex` CLI was not found. Install it and run `codex login` first."
                )
                raise
            except CodexAuthError as e:
                # Retrying cannot help until the user logs in; fail immediately.
                logger.error(f"Codex app-server authentication error (not retried): {e}")
                raise
            except (UsageLimitError, ProviderOutage):
                # Another turn meets the same limit or outage; the caller acts on it
                raise
            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(
                        f"Codex app-server timeout on attempt {attempt + 1}/{retries + 1}. Retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with timeout")
                    raise
            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"Codex app-server error on attempt {attempt + 1}/{retries + 1}: {e}. Retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with error: {e}")
                    raise

    def _build_command(self) -> List[str]:
        return [self.codex_bin, "app-server"]

    def _run_app_server(
        self,
        prompt: str,
        timeout: int,
        output_schema: Optional[Dict[str, Any]] = None,
        history: Sequence[Dict[str, Any]] = (),
        effort: Optional[str] = None,
        program: Optional[str] = None,
    ) -> str:
        deadline = time.monotonic() + timeout
        with contextlib.ExitStack() as stack:
            cwd = self.cwd
            if self.turn_directory:
                # A new directory under cwd holding a link to each of its symbolic links,
                # so the turn sees the same inputs and nothing a turn before it wrote
                base = Path(self.cwd or os.getcwd())
                cwd = stack.enter_context(tempfile.TemporaryDirectory(dir=base, prefix="turn-"))
                for entry in base.iterdir():
                    if entry.is_symlink():
                        (Path(cwd) / entry.name).symlink_to(entry.resolve())
                # The request's program as a file, for the model to edit and run
                if self.turn_program is not None and program is not None:
                    (Path(cwd) / self.turn_program).write_text(program)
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
                thread_result = session.request("thread/start", thread_params, deadline)
                thread_id = (thread_result or {}).get("thread", {}).get("id")
                if not thread_id:
                    raise RuntimeError(f"codex app-server returned no thread id: {thread_result}")

                if history:
                    # Raw Responses API items appended to the thread's model-visible history
                    # (ThreadInjectItemsParams in `codex app-server generate-json-schema`)
                    session.request(
                        "thread/inject_items",
                        {"threadId": thread_id, "items": list(history)},
                        deadline,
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

                def pending() -> List[str]:
                    """The turn's pending work, relative to its directory"""
                    if self.turn_pending is None:
                        return []
                    return sorted(
                        str(path.relative_to(cwd))
                        for path in Path(cwd).glob(self.turn_pending)
                        if not path.with_suffix(self.turn_pending_done).exists()
                    )

                def extend() -> Optional[float]:
                    """A new deadline while work is pending; None when nothing is"""
                    return time.monotonic() + timeout if pending() else None

                response = self._collect_response(session, deadline, extend)
                # A reply sent while its work runs is sent back until that work answers
                while waiting := pending():
                    turn_params["input"] = [
                        {
                            "type": "text",
                            "text": TURN_PENDING_PROMPT.format(
                                pending=", ".join(waiting), done=self.turn_pending_done
                            ),
                        }
                    ]
                    deadline = time.monotonic() + timeout
                    session.request("turn/start", turn_params, deadline)
                    response = self._collect_response(session, deadline, extend)
                if self.turn_program is not None:
                    left = Path(cwd) / self.turn_program
                    self.last_turn_program = left.read_text() if left.is_file() else None
                return response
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
