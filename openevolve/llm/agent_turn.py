"""
What the agent CLI providers (codex_app_server, claude_code) share: a request is one agent
turn, run in a directory, that may start work it must wait for.

AgentTurnLLM holds a turn's options and runs each request through them, with retries:

- `cwd`: the directory turns start in (the process's when unset).
- `turn_directory: true` runs each session (below) in a new temporary directory under cwd
  that holds a link to each of cwd's symbolic links and is removed after the session, so
  a turn writes where no other session looks.
- `turn_program: <name>` also writes each request's program (the worker's parent, or the
  child a retry fixes, kwargs["program"]) there under that name, and reads it back when
  the turn ends (`last_turn_program`): a structured iteration's program is that file.
- `turn_parent: <name>`, with turn_program, also writes the iteration's parent
  (kwargs["parent"]) there under that name, read-only, on every request, a retry's too,
  whose program is the child it fixes.
- `turn_env: {NAME: path}` sets each variable, in the environment of a turn's CLI, to its
  path made absolute against the turn's directory, so a tool the turn runs after a `cd`
  elsewhere still writes there.
- `turn_pending: <glob>` with `turn_pending_done: <suffix>` names work a turn starts that
  it must wait for (files under its directory, each done when the file with that suffix
  is beside it): the turn's deadline waits while any is pending, and a reply sent while
  one runs is answered with TURN_PENDING_PROMPT in the same conversation, until all have
  answered.
- `turn_check: <command>`, with turn_pending, names the command that starts that work:
  a reply from a session none of whose work has answered is answered once, in the same
  conversation, with TURN_CHECK_PROMPT, and the reply to that is accepted. It is the
  model's own, so it spends none of the worker's code_check_retries or
  evaluation_retries.

Requests made inside `session()` are one conversation of the CLI: the first starts its
session (a claude session, a codex thread), and each later one, which must add the reply
before it and one new user message, continues that session with its new message alone,
in the same directory, so a retry keeps what the turns before it read, ran and wrote.
The directory is removed when the session closes. Outside a session, every request is
a session of its own, its earlier messages sent as text.

A subclass runs the turn itself (`_run_turn`). UsageLimitError and ProviderOutage are
never retried: another turn only meets the same limit or outage.
"""

import asyncio
import contextlib
import json
import logging
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
from abc import abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Type, TypeVar

from pydantic import BaseModel

from openevolve.llm.base import LLMInterface, ProviderOutage, UsageLimitError

ReplyT = TypeVar("ReplyT", bound=BaseModel)

logger = logging.getLogger(__name__)

# Sent as a new turn of the same conversation when a turn replies while work it started
# is pending (turn_pending)
TURN_PENDING_PROMPT = (
    "You replied while work you started was still running: {pending}. Wait for each one's "
    "answer, the file ending in {done} beside it, read it, and then reply again, in the same "
    "format."
)
# Sent as a new turn of the same conversation, once a session, when a turn replies with none
# of its work answered (turn_check): told to check with the command, Claude turns replied
# untried all the same
TURN_CHECK_PROMPT = "Run `{command}` on your changed program and reply after its answer."


def _cfg_value(model_cfg: Any, attr: str, default: Any) -> Any:
    value = getattr(model_cfg, attr, None)
    return default if value is None else value


class JsonLinesProcess:
    """A child process that writes one JSON object per line to stdout.

    A background thread feeds a queue, so reads honor a wall-clock deadline instead of
    blocking forever on a hung process.
    """

    def __init__(self, proc: "subprocess.Popen", name: str, stderr_tail: int = 500):
        self.proc = proc
        self.name = name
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
                    logger.debug(f"Non-JSON line from {self.name}: {line[:200]}")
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

    def next_message(self, deadline: float) -> Dict[str, Any]:
        """Return the next JSON message, honoring the wall-clock deadline."""
        if self._pending:
            return self._pending.popleft()
        return self._read_message(deadline)

    def _read_message(self, deadline: float) -> Dict[str, Any]:
        """Wait for the next new message from the process (ignores parked ones)."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError(f"{self.name} did not respond in time")
        try:
            message = self._messages.get(timeout=remaining)
        except queue.Empty:
            raise asyncio.TimeoutError(f"{self.name} did not respond in time")
        if message is None:  # EOF: the process exited
            raise RuntimeError(f"{self.name} exited unexpectedly. stderr: {self.stderr_summary()}")
        return message

    def send(self, payload: Dict[str, Any]) -> None:
        """Write `payload` to the process's stdin as one line of JSON."""
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (ValueError, OSError, BrokenPipeError) as e:
            raise RuntimeError(f"Failed to write to {self.name}: {e}. {self.stderr_summary()}")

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


@dataclass
class AgentSession:
    """An open AgentTurnLLM.session: the directory its turns run in, and once a turn of it
    answered, the CLI's id for its conversation and how many messages that turn's request
    held"""

    cwd: Optional[str]
    id: Optional[str] = None
    messages: int = 0


class AgentTurnLLM(LLMInterface):
    """An LLM whose every request is one agent turn, in a directory of the turn options'
    choosing (see the module docstring)

    Subclasses set `name` (the CLI, for messages) and implement `_run_turn`.
    """

    name = "agent"

    def __init__(self, model_cfg: Any, default_model: str):
        self.model = _cfg_value(model_cfg, "name", default_model)
        self.system_message = getattr(model_cfg, "system_message", None)
        self.timeout = _cfg_value(model_cfg, "timeout", 300)
        self.weight = _cfg_value(model_cfg, "weight", 1.0)
        self.retries = _cfg_value(model_cfg, "retries", 3)
        self.retry_delay = _cfg_value(model_cfg, "retry_delay", 5)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self.cwd = getattr(model_cfg, "cwd", None)
        self.turn_directory = bool(_cfg_value(model_cfg, "turn_directory", False))
        self.turn_program = getattr(model_cfg, "turn_program", None)
        self.turn_parent = getattr(model_cfg, "turn_parent", None)
        self.turn_env: Dict[str, str] = getattr(model_cfg, "turn_env", None) or {}
        if self.turn_parent is not None and self.turn_program is None:
            raise ValueError("turn_parent goes beside turn_program's file: set turn_program")
        # Work the turn starts that it must wait for: files matching turn_pending under the
        # turn's directory, each done when the file with suffix turn_pending_done is beside it
        self.turn_pending = getattr(model_cfg, "turn_pending", None)
        self.turn_pending_done = getattr(model_cfg, "turn_pending_done", None)
        if (self.turn_pending is None) != (self.turn_pending_done is None):
            raise ValueError("turn_pending and turn_pending_done go together")
        if self.turn_pending is not None and not self.turn_directory:
            raise ValueError("turn_pending looks in the turn's directory: set turn_directory")
        # The command that starts that work, which a reply with none of it answered is sent
        # back once a session to run (send_back)
        self.turn_check = getattr(model_cfg, "turn_check", None)
        if self.turn_check is not None and self.turn_pending is None:
            raise ValueError("turn_check's work is turn_pending's: set turn_pending")
        # The directories, one per session, whose reply was sent back to run turn_check
        self.checks_sent: Set[str] = set()
        # turn_program's file as the latest turn left it; None if it removed the file
        self.last_turn_program: Optional[str] = None
        if self.turn_program is not None and not self.turn_directory:
            raise ValueError("turn_program writes into the turn's directory: set turn_directory")
        # The session requests continue, while one is open (session())
        self.active_session: Optional[AgentSession] = None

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
        """Run the turn with `output_type`'s JSON schema as its structured output, which
        the CLI enforces, and return the reply parsed into `output_type`
        (llm.structured_output).

        Raises:
            pydantic.ValidationError: The final message does not parse into `output_type`
        """
        text = await self._generate(
            system_message, messages, output_type.model_json_schema(), kwargs
        )
        return output_type.model_validate_json(text)

    def _validate_effort(self, effort: Optional[str]) -> None:
        """Raise ValueError for a reasoning effort the CLI does not take"""

    @contextlib.contextmanager
    def session(self) -> Iterator[None]:
        """Make the requests until exit one conversation in one directory (see the module
        docstring); the directory is removed at exit, on an exception too

        Raises:
            RuntimeError: A session is already open
        """
        if self.active_session is not None:
            raise RuntimeError(f"A {self.name} session is already open")
        with self._turn_cwd() as cwd:
            self.active_session = AgentSession(cwd)
            try:
                yield
            finally:
                self.active_session = None

    async def _generate(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        output_schema: Optional[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> str:
        """One turn with retries; its final message's text

        The last message is the turn's input, earlier ones its history (assistant replies
        included); the system message prefixes the first message. In a session whose
        conversation has begun, the history is the CLI's own, and the turn sends the last
        message alone.

        Raises:
            ValueError: The last message is not the user's, a message has another role, or
                in a session, the messages are not its last request's, that request's
                reply and one new message
        """
        if messages[-1]["role"] != "user":
            raise ValueError(
                f"{self.name} turns end with a user message, not {messages[-1]['role']!r}"
            )
        for message in messages[:-1]:
            if message["role"] not in ("user", "assistant"):
                raise ValueError(
                    f"{self.name} history takes user and assistant messages, not "
                    f"{message['role']!r}"
                )
        texts = [m["content"] for m in messages]
        if system_message:
            texts[0] = f"{system_message}\n\n{texts[0]}"
        history = [(m["role"], text) for m, text in zip(messages[:-1], texts[:-1])]
        prompt = texts[-1]
        session = self.active_session
        # The CLI's conversation this turn continues, which holds the history already
        resume = None if session is None else session.id
        if resume is not None:
            if len(messages) != session.messages + 2 or messages[-2]["role"] != "assistant":
                raise ValueError(
                    f"A {self.name} session's request is its last request's messages, that "
                    "request's reply and one new user message"
                )
            history = []

        timeout = kwargs.get("timeout", self.timeout)
        # A request's own effort, as llm/openai.py takes one, over the model's
        effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        self._validate_effort(effort)
        # The program the request is about (the worker's parent), which turn_program needs
        program = kwargs.get("program")
        if self.turn_program is not None and program is None:
            raise ValueError("turn_program needs the request's program (kwargs['program'])")
        # The iteration's parent, which turn_parent writes beside the program
        parent = kwargs.get("parent")
        if self.turn_parent is not None and parent is None:
            raise ValueError("turn_parent needs the iteration's parent (kwargs['parent'])")
        retries = kwargs.get("retries", self.retries)
        retry_delay = kwargs.get("retry_delay", self.retry_delay)

        loop = asyncio.get_event_loop()
        for attempt in range(retries + 1):
            try:
                response, conversation = await asyncio.wait_for(
                    loop.run_in_executor(
                        None,
                        lambda: self._turn(
                            prompt,
                            timeout,
                            output_schema,
                            history,
                            effort,
                            program,
                            parent,
                            session,
                        ),
                    ),
                    # With turn_pending, the turn's own deadline waits for its pending work
                    timeout=None if self.turn_pending is not None else timeout + 30,
                )
            except FileNotFoundError:
                logger.error(f"The {self.name} CLI was not found. Install it and log in first.")
                raise
            except (UsageLimitError, ProviderOutage) as e:
                # Another turn meets the same limit or outage; the caller acts on it
                logger.error(f"{self.name}: {e} (not retried)")
                raise
            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(
                        f"{self.name} timeout on attempt {attempt + 1}/{retries + 1}. Retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with timeout")
                    raise
            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"{self.name} error on attempt {attempt + 1}/{retries + 1}: {e}. Retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with error: {e}")
                    raise
            else:
                if session is not None:
                    session.id, session.messages = conversation, len(messages)
                return response

    def _turn(
        self,
        prompt: str,
        timeout: int,
        output_schema: Optional[Dict[str, Any]],
        history: List[tuple],
        effort: Optional[str],
        program: Optional[str],
        parent: Optional[str],
        session: Optional[AgentSession],
    ) -> Tuple[str, str]:
        """The turn in its directory, the session's or else a new one (turn_directory),
        continuing the session's conversation once it has begun; keeps the program it
        left. Its final message's text and the CLI's id for its conversation"""
        with contextlib.ExitStack() as stack:
            cwd = stack.enter_context(self._turn_cwd()) if session is None else session.cwd
            # The request's program as a file, for the model to edit and run; in a session,
            # over what the turn before left
            if self.turn_program is not None:
                (Path(cwd) / self.turn_program).write_text(program)
            # The parent, read-only, over whatever the turn before left in its place
            if self.turn_parent is not None:
                parent_file = Path(cwd) / self.turn_parent
                parent_file.unlink(missing_ok=True)
                parent_file.write_text(parent)
                parent_file.chmod(0o444)
            response, conversation = self._run_turn(
                prompt,
                timeout,
                output_schema,
                history,
                effort,
                cwd,
                None if session is None else session.id,
            )
            if self.turn_program is not None:
                left = Path(cwd) / self.turn_program
                self.last_turn_program = left.read_text() if left.is_file() else None
            return response, conversation

    def turn_environ(self, cwd: Optional[str]) -> Optional[Dict[str, str]]:
        """The environment of a turn's CLI started in `cwd`: this process's, with each
        turn_env path made absolute against `cwd`; None (inherit it) without turn_env"""
        if not self.turn_env:
            return None
        base = os.path.abspath(cwd or os.getcwd())
        return os.environ | {name: os.path.join(base, path) for name, path in self.turn_env.items()}

    @contextlib.contextmanager
    def _turn_cwd(self) -> Iterator[Optional[str]]:
        """The directory turns run in: with turn_directory, a new one under cwd holding a
        link to each of its symbolic links, so its turns see the same inputs and nothing
        another session wrote; else cwd"""
        if not self.turn_directory:
            yield self.cwd
            return
        base = Path(self.cwd or os.getcwd())
        with tempfile.TemporaryDirectory(dir=base, prefix="turn-") as cwd:
            for entry in base.iterdir():
                if entry.is_symlink():
                    (Path(cwd) / entry.name).symlink_to(entry.resolve())
            try:
                yield cwd
            finally:
                self.checks_sent.discard(cwd)

    def pending(self, cwd: Optional[str]) -> List[str]:
        """The turn's pending work (turn_pending), relative to its directory"""
        if self.turn_pending is None:
            return []
        return sorted(
            str(path.relative_to(cwd))
            for path in Path(cwd).glob(self.turn_pending)
            if not path.with_suffix(self.turn_pending_done).exists()
        )

    def send_back(self, cwd: Optional[str]) -> Optional[str]:
        """What the turn's reply is answered with in the same conversation, or None to
        accept it: TURN_PENDING_PROMPT while its work runs (turn_pending); then, once a
        session, TURN_CHECK_PROMPT when none of its work has answered (turn_check)"""
        waiting = self.pending(cwd)
        if waiting:
            return TURN_PENDING_PROMPT.format(
                pending=", ".join(waiting), done=self.turn_pending_done
            )
        # Nothing pending: any work the turn left has its answer
        if (
            self.turn_check is None
            or cwd in self.checks_sent
            or any(Path(cwd).glob(self.turn_pending))
        ):
            return None
        self.checks_sent.add(cwd)
        logger.info(f"{self.name} replied with no answered {self.turn_pending}: sent back once")
        return TURN_CHECK_PROMPT.format(command=self.turn_check)

    def extend(self, cwd: Optional[str], timeout: int) -> Optional[float]:
        """A new deadline while the turn's work is pending, or `timeout` after its latest
        work answered, so a turn has its whole timeout to read an answer; None past both"""
        if self.pending(cwd):
            return time.monotonic() + timeout
        if self.turn_pending is None:
            return None
        answered = [
            path.with_suffix(self.turn_pending_done).stat().st_mtime
            for path in Path(cwd).glob(self.turn_pending)
        ]
        left = max(answered, default=-math.inf) + timeout - time.time()
        return time.monotonic() + left if left > 0 else None

    @abstractmethod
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
        """Run one turn in `cwd` and return its final message's text (the structured
        output's JSON with `output_schema`) and the CLI's id for its conversation. The turn
        continues the conversation `resume` names, or with None starts one, whose earlier
        messages are `history`'s (role, text). Until `timeout` passes without a reply, or
        while `pending(cwd)` is not empty, the turn goes on (`extend`); a reply that
        `send_back` answers gets its message in the same conversation.
        """
