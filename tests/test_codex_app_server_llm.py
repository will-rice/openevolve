"""Tests for the Codex app-server LLM backend.

The auth boundary is exercised against an in-process fake of `codex
app-server` that speaks the same newline-delimited JSON-RPC over real OS
pipes. No network access and no real `codex` binary are involved; the fake
never touches (and the real backend must never read) the CLI's token files.
"""

import asyncio
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from openevolve.config import Config
from openevolve.llm.codex_app_server import (
    CodexAppServerLLM,
    CodexAuthError,
    init_codex_app_server_client,
)
from openevolve.llm.structured import (
    EditReply,
    EditReplyWithChangesDescription,
    RewriteReply,
    RewriteReplyWithChangesDescription,
)

# The final message of a real `codex app-server` turn (codex-cli 0.172.0, gpt-6-luna)
# whose turn/start carried EditReplyWithChangesDescription's schema as its outputSchema
STRUCTURED_TEXT = (
    '{"explanation":"Update the seed value so the program prints 2.",'
    '"edits":[{"search":"x = 1","replace":"x = 2"}],'
    '"changes_description":"1. The seed sets x to 2, so the program prints 2."}'
)

# A real multi-turn `codex app-server` exchange (codex-cli 0.172.0, gpt-6-luna, effort low):
# with the first two messages injected by thread/inject_items (answered {}), the turn on
# the third replied with the code word that only the injected assistant message holds
MULTI_TURN_SYSTEM = "Be brief."
MULTI_TURN_MESSAGES = [
    {"role": "user", "content": "Pick a code word."},
    {"role": "assistant", "content": "The code word is PLUMTREE-4471."},
    {
        "role": "user",
        "content": "What code word did you give in your previous reply? "
        "Answer with the code word only.",
    },
]
MULTI_TURN_INJECTED_ITEMS = [
    {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Be brief.\n\nPick a code word."}],
    },
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "The code word is PLUMTREE-4471."}],
    },
]
MULTI_TURN_TEXT = "PLUMTREE-4471"

AUTHENTICATED_ACCOUNT = {
    "type": "chatgpt",
    "email": "user@example.com",
    "planType": "pro",
}


class FakeAppServer:
    """In-process fake of `codex app-server` speaking JSONL JSON-RPC on real pipes.

    It validates the protocol the same way the real server does: requests
    before `initialize` are answered with an error, and the requested methods
    are recorded so tests can assert on the exact conversation.
    """

    def __init__(self, scenario="ok"):
        self.scenario = scenario
        self.requests = []
        client_to_server_r, client_to_server_w = os.pipe()
        server_to_client_r, server_to_client_w = os.pipe()
        self.stdin = os.fdopen(client_to_server_w, "w")  # client writes here
        self.stdout = os.fdopen(server_to_client_r)  # client reads here
        self._server_reader = os.fdopen(client_to_server_r)
        self._server_writer = os.fdopen(server_to_client_w, "w")
        self.stderr = None
        self.pid = os.getpid()
        self.returncode = None
        self._exiting = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    # -- Popen-compatible surface used by the client -------------------------
    def terminate(self):
        self._exiting.set()
        try:
            self._server_reader.close()
        except OSError:
            pass

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return 0

    # -- Fake server side ----------------------------------------------------
    def _reply(self, request_id, result):
        self._send({"id": request_id, "result": result})

    def _error(self, request_id, error):
        self._send({"id": request_id, "error": error})

    def _notify(self, method, params):
        self._send({"method": method, "params": params})

    def _send(self, payload):
        try:
            self._server_writer.write(json.dumps(payload) + "\n")
            self._server_writer.flush()
        except (ValueError, OSError):
            pass

    def _serve(self):
        try:
            for line in self._server_reader:
                line = line.strip()
                if not line:
                    continue
                message = json.loads(line)
                method = message.get("method")
                if not method:
                    continue
                params = message.get("params") or {}
                self.requests.append((method, params))
                if not self._dispatch(method, message.get("id"), params):
                    break
        except (ValueError, OSError):
            pass
        finally:
            try:
                self._server_writer.close()
            except OSError:
                pass

    def _dispatch(self, method, request_id, params):
        """Handle one request; return False to hang up on the client."""
        if self.scenario == "hang" and method == "account/read":
            return True  # never reply: the client must hit its deadline
        if method == "initialize":
            self._reply(request_id, {"model": "gpt-5.3-codex", "authMode": "chatgpt"})
        elif method == "initialized":
            pass  # notification, no reply
        elif method == "account/read":
            if self.scenario == "unauthenticated":
                self._reply(request_id, {"account": None, "requiresOpenaiAuth": True})
            elif self.scenario == "chatgpt_requires_openai_auth":
                self._reply(
                    request_id,
                    {"account": AUTHENTICATED_ACCOUNT, "requiresOpenaiAuth": True},
                )
            elif self.scenario == "early_notification":
                self._notify("configWarning", {"summary": "warn"})
                self._reply(
                    request_id,
                    {"account": AUTHENTICATED_ACCOUNT, "requiresOpenaiAuth": False},
                )
            elif self.scenario == "apikey_account":
                self._reply(
                    request_id,
                    {"account": {"type": "apiKey"}, "requiresOpenaiAuth": False},
                )
            else:
                self._reply(
                    request_id,
                    {"account": AUTHENTICATED_ACCOUNT, "requiresOpenaiAuth": False},
                )
        elif method == "thread/start":
            self.cwd = params.get("cwd")
            self._reply(
                request_id,
                {"thread": {"id": "thread-123", "model": params.get("model")}},
            )
        elif method == "thread/inject_items":
            self._reply(request_id, {})
        elif self.scenario == "crash_after_thread" and method == "turn/start":
            return False  # hang up: the client must see EOF
        elif method == "turn/start" and self.scenario in ("pending_try", "slow_pending"):
            # The first turn starts a try and replies; the next one finds its answer
            self.turns = getattr(self, "turns", 0) + 1
            tries = os.path.join(self.cwd, "tries")
            self._reply(
                request_id,
                {"threadId": "thread-123", "turn": {"id": "turn-1", "status": "inProgress"}},
            )
            if self.turns == 1:
                os.makedirs(tries)
                with open(os.path.join(tries, "a.py"), "w") as program:
                    program.write("x = 1\n")
                if self.scenario == "slow_pending":
                    time.sleep(2.5)
            else:
                with open(os.path.join(tries, "a.answer"), "w") as answer:
                    answer.write("combined_score: 1.0\n")
            self._notify(
                "item/completed",
                {
                    "threadId": "thread-123",
                    "item": {"id": "item-0", "type": "agentMessage", "text": "hello world"},
                },
            )
            self._notify(
                "turn/completed",
                {"threadId": "thread-123", "turn": {"id": "turn-1", "status": "completed"}},
            )
        elif method == "turn/start":
            self._reply(
                request_id,
                {"threadId": "thread-123", "turn": {"id": "turn-1", "status": "inProgress"}},
            )
            self._notify(
                "turn/started",
                {"threadId": "thread-123", "turn": {"id": "turn-1", "status": "inProgress"}},
            )
            self._notify(
                "item/completed",
                {
                    "threadId": "thread-123",
                    "item": {
                        "id": "item-0",
                        "type": "agentMessage",
                        "text": {
                            "structured": STRUCTURED_TEXT,
                            "multi_turn": MULTI_TURN_TEXT,
                        }.get(self.scenario, "hello world"),
                    },
                },
            )
            status = "interrupted" if self.scenario == "interrupted" else "completed"
            if self.scenario == "empty":
                self._notify(
                    "item/completed",
                    {
                        "threadId": "thread-123",
                        "item": {"id": "item-0", "type": "agentMessage", "text": ""},
                    },
                )
            self._notify(
                "turn/completed",
                {"threadId": "thread-123", "turn": {"id": "turn-1", "status": status}},
            )
        else:
            if request_id is not None:
                self._error(request_id, {"code": -1, "message": f"unknown method {method}"})
        return True


def _make_cfg(**overrides):
    defaults = {
        "name": "gpt-5.3-codex",
        "system_message": None,
        "timeout": 10,
        "weight": 1.0,
        "retries": 0,
        "retry_delay": 0,
        "reasoning_effort": None,
        "cwd": None,
        "sandbox": None,
        "network_access": None,
        "turn_directory": None,
        "turn_program": None,
        "turn_pending": None,
        "turn_pending_done": None,
        "codex_bin": None,
        "init_client": None,
        "provider": None,
    }
    defaults.update(overrides)
    cfg = MagicMock()
    for key, value in defaults.items():
        setattr(cfg, key, value)
    return cfg


def run_generate(
    scenario="ok",
    prompt="test prompt",
    cfg_overrides=None,
    kwargs=None,
    output_type=None,
    messages=None,
):
    """Drive one generate() call, with `output_type` one generate_structured_with_context()
    call, or with `messages` one generate_with_context(MULTI_TURN_SYSTEM, messages) call,
    against a FakeAppServer via patched Popen."""
    fake = FakeAppServer(scenario)
    captured = {}

    def _popen(cmd, **kwargs_):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs_["cwd"]
        # What the turn's directory holds when the app-server starts in it
        if captured["cwd"] is not None and os.path.isdir(captured["cwd"]):
            captured["listing"] = sorted(os.listdir(captured["cwd"]))
            program = os.path.join(captured["cwd"], "program.py")
            if os.path.exists(program):
                with open(program) as written:
                    captured["program"] = written.read()
        return fake

    llm = CodexAppServerLLM(_make_cfg(**(cfg_overrides or {})))
    captured["llm"] = llm
    outcome = {}

    def _execute():
        try:
            if messages is not None:
                outcome["result"] = asyncio.run(
                    llm.generate_with_context(MULTI_TURN_SYSTEM, messages, **(kwargs or {}))
                )
            elif output_type is None:
                outcome["result"] = asyncio.run(llm.generate(prompt, **(kwargs or {})))
            else:
                outcome["result"] = asyncio.run(
                    llm.generate_structured_with_context(
                        "", [{"role": "user", "content": prompt}], output_type, **(kwargs or {})
                    )
                )
            outcome["error"] = None
        except Exception as e:  # noqa: BLE001 - tests assert on the type
            outcome["error"] = e

    with patch("openevolve.llm.codex_app_server.subprocess.Popen", side_effect=_popen):
        _execute()
    try:
        fake.terminate()
    except OSError:
        pass
    return outcome, fake, captured


class TestCodexAppServerLLMBasics(unittest.TestCase):
    def test_init_defaults(self):
        llm = CodexAppServerLLM(_make_cfg())
        self.assertEqual(llm.model, "gpt-5.3-codex")
        self.assertEqual(llm.timeout, 10)
        self.assertEqual(llm.weight, 1.0)
        self.assertEqual(llm.retries, 0)

    def test_init_falls_back_when_config_values_are_none(self):
        llm = CodexAppServerLLM(_make_cfg(name=None, timeout=None, retries=None, retry_delay=None))
        self.assertEqual(llm.model, "gpt-5.3-codex")
        self.assertEqual(llm.timeout, 300)
        self.assertEqual(llm.retries, 3)
        self.assertEqual(llm.retry_delay, 5)

    def test_factory_function(self):
        llm = init_codex_app_server_client(_make_cfg())
        self.assertIsInstance(llm, CodexAppServerLLM)
        self.assertEqual(llm.model, "gpt-5.3-codex")

    def test_invalid_reasoning_effort_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid reasoning_effort: turbo"):
            CodexAppServerLLM(_make_cfg(reasoning_effort="turbo"))


class TestAuthBoundary(unittest.TestCase):
    def test_authenticated_chatgpt_account_generates(self):
        outcome, fake, captured = run_generate(scenario="ok")
        self.assertIsNone(outcome["error"])
        self.assertEqual(outcome["result"], "hello world")
        methods = [m for m, _ in fake.requests]
        self.assertEqual(
            methods, ["initialize", "initialized", "account/read", "thread/start", "turn/start"]
        )
        self.assertEqual(captured["cmd"], ["codex", "app-server"])

    def test_chatgpt_account_with_requires_openai_auth_flag_generates(self):
        outcome, _, _ = run_generate(scenario="chatgpt_requires_openai_auth")
        self.assertIsNone(outcome["error"])
        self.assertEqual(outcome["result"], "hello world")

    def test_notification_before_response_does_not_spin(self):
        outcome, _, _ = run_generate(scenario="early_notification", cfg_overrides={"timeout": 5})
        self.assertIsNone(outcome["error"])
        self.assertEqual(outcome["result"], "hello world")

    def test_unauthenticated_account_is_rejected_before_any_turn(self):
        outcome, fake, _ = run_generate(scenario="unauthenticated")
        self.assertIsInstance(outcome["error"], CodexAuthError)
        self.assertIn("codex login", str(outcome["error"]))
        methods = [m for m, _ in fake.requests]
        self.assertNotIn("thread/start", methods)
        self.assertNotIn("turn/start", methods)
        self.assertIn("account/read", methods)

    def test_apikey_account_is_rejected_with_apikey_guidance(self):
        outcome, fake, _ = run_generate(scenario="apikey_account")
        self.assertIsInstance(outcome["error"], CodexAuthError)
        self.assertIn("OpenAI provider", str(outcome["error"]))
        self.assertNotIn("turn/start", [m for m, _ in fake.requests])

    def test_auth_error_is_not_retried(self):
        outcome, fake, _ = run_generate(
            scenario="unauthenticated", cfg_overrides={"retries": 3, "retry_delay": 0}
        )
        self.assertIsInstance(outcome["error"], CodexAuthError)
        # Exactly one account/read round-trip: auth failures are terminal.
        self.assertEqual([m for m, _ in fake.requests].count("account/read"), 1)


class TestGenerationProtocol(unittest.TestCase):
    def test_initialize_handshake_carries_client_info(self):
        _, fake, _ = run_generate()
        params = next(p for m, p in fake.requests if m == "initialize")
        self.assertEqual(params["clientInfo"]["name"], "openevolve")

    def test_thread_is_non_interactive_and_read_only(self):
        _, fake, _ = run_generate()
        params = next(p for m, p in fake.requests if m == "thread/start")
        self.assertEqual(params["model"], "gpt-5.3-codex")
        self.assertEqual(params["approvalPolicy"], "never")
        self.assertEqual(params["sandbox"], "read-only")
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(turn["sandboxPolicy"], {"type": "readOnly", "networkAccess": False})

    def test_workspace_write_writes_under_the_cwd_alone(self):
        _, fake, _ = run_generate(cfg_overrides={"sandbox": "workspace-write", "cwd": "/srv/work"})
        params = next(p for m, p in fake.requests if m == "thread/start")
        self.assertEqual(params["sandbox"], "workspace-write")
        self.assertEqual(params["cwd"], "/srv/work")
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(
            turn["sandboxPolicy"],
            {
                "type": "workspaceWrite",
                "writableRoots": [],
                "networkAccess": False,
                "excludeTmpdirEnvVar": True,
                "excludeSlashTmp": True,
            },
        )

    def test_network_access_lets_the_turns_commands_reach_the_network(self):
        _, fake, _ = run_generate(
            cfg_overrides={"sandbox": "workspace-write", "network_access": True}
        )
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertIs(turn["sandboxPolicy"]["networkAccess"], True)
        self.assertEqual(turn["sandboxPolicy"]["type"], "workspaceWrite")

    def test_each_turn_runs_in_a_new_directory_with_the_links(self):
        with tempfile.TemporaryDirectory() as base:
            inputs = os.path.join(base, "inputs")
            os.mkdir(inputs)
            os.symlink(inputs, os.path.join(base, "competition"))
            with open(os.path.join(base, "leftover.py"), "w") as leftover:
                leftover.write("x = 1\n")
            _, fake, captured = run_generate(cfg_overrides={"turn_directory": True, "cwd": base})
            turn = captured["cwd"]
            self.assertEqual(os.path.dirname(turn), base)
            self.assertEqual(captured["listing"], ["competition"])
            params = next(p for m, p in fake.requests if m == "thread/start")
            self.assertEqual(params["cwd"], turn)
            # Removed after the turn; the base and its files stay
            self.assertFalse(os.path.exists(turn))
            self.assertEqual(sorted(os.listdir(base)), ["competition", "inputs", "leftover.py"])

    def test_the_turn_directory_holds_the_requests_program(self):
        with tempfile.TemporaryDirectory() as base:
            _, _, captured = run_generate(
                cfg_overrides={
                    "turn_directory": True,
                    "turn_program": "program.py",
                    "cwd": base,
                },
                kwargs={"program": "x = 1\n"},
            )
            llm = captured["llm"]
            self.assertEqual(captured["listing"], ["program.py"])
            self.assertEqual(captured["program"], "x = 1\n")
            # Read back as the turn left it, before its directory is removed
            self.assertEqual(llm.last_turn_program, "x = 1\n")

    def test_turn_program_needs_the_requests_program(self):
        llm = CodexAppServerLLM(
            _make_cfg(turn_directory=True, turn_program="program.py", cwd="/srv/work")
        )
        with self.assertRaisesRegex(ValueError, "needs the request's program"):
            asyncio.run(llm.generate("p"))

    def test_a_reply_sent_while_a_try_runs_is_sent_back_until_it_answers(self):
        with tempfile.TemporaryDirectory() as base:
            outcome, fake, _ = run_generate(
                "pending_try",
                cfg_overrides={
                    "turn_directory": True,
                    "turn_pending": "**/tries/*.py",
                    "turn_pending_done": ".answer",
                    "cwd": base,
                },
            )
        self.assertIsNone(outcome["error"])
        turns = [p for m, p in fake.requests if m == "turn/start"]
        self.assertEqual(len(turns), 2)
        self.assertEqual(
            turns[1]["input"][0]["text"],
            process_turn_pending_prompt("tries/a.py"),
        )

    def test_the_deadline_waits_while_a_try_runs(self):
        with tempfile.TemporaryDirectory() as base:
            outcome, fake, _ = run_generate(
                "slow_pending",
                cfg_overrides={
                    "timeout": 1,
                    "turn_directory": True,
                    "turn_pending": "**/tries/*.py",
                    "turn_pending_done": ".answer",
                    "cwd": base,
                },
            )
        self.assertIsNone(outcome["error"])
        self.assertEqual(outcome["result"], "hello world")

    def test_turn_pending_needs_its_done_suffix_and_a_turn_directory(self):
        with self.assertRaisesRegex(ValueError, "go together"):
            CodexAppServerLLM(_make_cfg(turn_pending="**/tries/*.py"))
        with self.assertRaisesRegex(ValueError, "set turn_directory"):
            CodexAppServerLLM(_make_cfg(turn_pending="**/tries/*.py", turn_pending_done=".answer"))

    def test_turn_program_needs_a_turn_directory(self):
        with self.assertRaisesRegex(ValueError, "set turn_directory"):
            CodexAppServerLLM(_make_cfg(turn_program="program.py"))

    def test_without_turn_directory_a_turn_runs_in_cwd(self):
        with tempfile.TemporaryDirectory() as base:
            _, fake, captured = run_generate(cfg_overrides={"cwd": base})
            self.assertEqual(captured["cwd"], base)
            params = next(p for m, p in fake.requests if m == "thread/start")
            self.assertEqual(params["cwd"], base)

    def test_an_unknown_sandbox_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Invalid sandbox: danger-full-access"):
            CodexAppServerLLM(_make_cfg(sandbox="danger-full-access"))

    def test_turn_input_and_effort(self):
        _, fake, _ = run_generate(
            prompt="write code",
            cfg_overrides={"reasoning_effort": "high", "system_message": "Be brief."},
        )
        params = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(params["threadId"], "thread-123")
        self.assertEqual(params["input"], [{"type": "text", "text": "Be brief.\n\nwrite code"}])
        self.assertEqual(params["effort"], "high")

    def test_a_requests_effort_overrides_the_models(self):
        _, fake, _ = run_generate(
            cfg_overrides={"reasoning_effort": "medium"}, kwargs={"reasoning_effort": "xhigh"}
        )
        params = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(params["effort"], "xhigh")

    def test_an_unknown_requested_effort_is_refused(self):
        llm = CodexAppServerLLM(_make_cfg())
        with self.assertRaisesRegex(ValueError, "Invalid reasoning_effort: extreme"):
            asyncio.run(llm.generate("p", reasoning_effort="extreme"))

    def test_no_effort_param_when_unset(self):
        _, fake, _ = run_generate()
        params = next(p for m, p in fake.requests if m == "turn/start")
        self.assertNotIn("effort", params)

    def test_custom_codex_bin_is_used(self):
        _, _, captured = run_generate(cfg_overrides={"codex_bin": "/opt/codex/bin/codex"})
        self.assertEqual(captured["cmd"], ["/opt/codex/bin/codex", "app-server"])

    def test_interrupted_turn_raises(self):
        outcome, _, _ = run_generate(scenario="interrupted")
        self.assertIsInstance(outcome["error"], RuntimeError)
        self.assertIn("did not complete", str(outcome["error"]))

    def test_empty_agent_message_raises(self):
        outcome, _, _ = run_generate(scenario="empty")
        self.assertIsInstance(outcome["error"], RuntimeError)
        self.assertIn("Empty response", str(outcome["error"]))

    def test_server_crash_mid_turn_raises(self):
        outcome, _, _ = run_generate(scenario="crash_after_thread")
        self.assertIsInstance(outcome["error"], RuntimeError)
        self.assertIn("exited unexpectedly", str(outcome["error"]))

    def test_hung_server_hits_deadline(self):
        outcome, _, _ = run_generate(scenario="hang", cfg_overrides={"timeout": 1})
        self.assertIsInstance(outcome["error"], asyncio.TimeoutError)

    def test_missing_cli_raises_without_retrying(self):
        llm = CodexAppServerLLM(_make_cfg(retries=3, retry_delay=0))
        with patch(
            "openevolve.llm.codex_app_server.subprocess.Popen",
            side_effect=FileNotFoundError("codex"),
        ) as mock_popen:
            with self.assertRaises(FileNotFoundError):
                asyncio.run(llm.generate("prompt"))
        self.assertEqual(mock_popen.call_count, 1)

    def test_retry_on_transient_failure(self):
        llm = CodexAppServerLLM(_make_cfg(retries=1, retry_delay=0))
        good = FakeAppServer("ok")
        self.addCleanup(good.terminate)
        with patch(
            "openevolve.llm.codex_app_server.subprocess.Popen",
            side_effect=[subprocess.TimeoutExpired(cmd="codex", timeout=1), good],
        ):
            result = asyncio.run(llm.generate("prompt"))
        self.assertEqual(result, "hello world")


class TestMultiTurn(unittest.TestCase):
    """Earlier messages reach the model through thread/inject_items"""

    def test_earlier_messages_are_injected_before_the_turn(self):
        outcome, fake, _ = run_generate(scenario="multi_turn", messages=MULTI_TURN_MESSAGES)
        self.assertIsNone(outcome["error"])
        self.assertEqual(outcome["result"], MULTI_TURN_TEXT)
        methods = [m for m, _ in fake.requests]
        self.assertEqual(
            methods,
            [
                "initialize",
                "initialized",
                "account/read",
                "thread/start",
                "thread/inject_items",
                "turn/start",
            ],
        )
        inject = next(p for m, p in fake.requests if m == "thread/inject_items")
        self.assertEqual(inject, {"threadId": "thread-123", "items": MULTI_TURN_INJECTED_ITEMS})
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(
            turn["input"], [{"type": "text", "text": MULTI_TURN_MESSAGES[-1]["content"]}]
        )

    def _assert_rejected_before_any_request(self, messages):
        llm = CodexAppServerLLM(_make_cfg())
        with patch("openevolve.llm.codex_app_server.subprocess.Popen") as popen:
            with self.assertRaises(ValueError):
                asyncio.run(llm.generate_with_context(MULTI_TURN_SYSTEM, messages))
        popen.assert_not_called()

    def test_conversation_must_end_with_a_user_message(self):
        self._assert_rejected_before_any_request(MULTI_TURN_MESSAGES[:2])

    def test_history_takes_only_user_and_assistant_messages(self):
        self._assert_rejected_before_any_request(
            [{"role": "system", "content": "x"}, MULTI_TURN_MESSAGES[-1]]
        )


class TestCodexAppServerConfig(unittest.TestCase):
    def test_config_round_trip_without_api_key(self):
        from openevolve.config import Config

        config = Config.from_dict(
            {
                "llm": {
                    "provider": "codex_app_server",
                    "models": [
                        {
                            "name": "gpt-5.3-codex",
                            "weight": 1.0,
                            "reasoning_effort": "medium",
                            "codex_bin": "/opt/codex/bin/codex",
                            "cwd": "/srv/empty",
                            "sandbox": "workspace-write",
                        }
                    ],
                }
            }
        )
        model = config.llm.models[0]
        self.assertEqual(model.provider, "codex_app_server")
        self.assertIsNone(model.api_key)
        self.assertEqual(model.reasoning_effort, "medium")
        # dacite drops a key the config has no field for, so the provider would fall
        # back to the `codex` on PATH and the process's own directory
        llm = CodexAppServerLLM(model)
        self.assertEqual(llm.codex_bin, "/opt/codex/bin/codex")
        self.assertEqual(llm.cwd, "/srv/empty")
        self.assertEqual(llm.sandbox, "workspace-write")

    def test_provider_propagates_from_llm_config(self):
        from openevolve.config import Config

        config = Config.from_dict(
            {
                "llm": {
                    "provider": "codex_app_server",
                    "models": [{"name": "gpt-5.3-codex", "weight": 1.0}],
                }
            }
        )
        self.assertEqual(config.llm.models[0].provider, "codex_app_server")
        self.assertEqual(config.llm.evaluator_models[0].provider, "codex_app_server")


class TestProviderRegistry(unittest.TestCase):
    def test_codex_app_server_in_registry(self):
        from openevolve.llm.ensemble import _PROVIDER_REGISTRY

        self.assertIn("codex_app_server", _PROVIDER_REGISTRY)

    def test_ensemble_creates_codex_app_server(self):
        from openevolve.llm.ensemble import _create_model

        cfg = _make_cfg()
        cfg.provider = "codex_app_server"
        self.assertIsInstance(_create_model(cfg), CodexAppServerLLM)

    def test_apikey_default_path_still_opensai(self):
        """No provider configured -> the OpenAI (API key) path is untouched."""
        from openevolve.config import Config
        from openevolve.llm.ensemble import LLMEnsemble

        config = Config.from_dict({"llm": {"models": [{"name": "gpt-4"}]}})
        ensemble = LLMEnsemble(config.llm.models)
        self.assertEqual(type(ensemble.models[0]).__name__, "OpenAILLM")


if __name__ == "__main__":
    unittest.main()


class TestStructuredOutput(unittest.TestCase):
    """llm.structured_output through the turn's outputSchema"""

    def test_reply_is_parsed_into_the_output_type(self):
        outcome, fake, _ = run_generate(
            scenario="structured", output_type=EditReplyWithChangesDescription
        )
        self.assertIsNone(outcome["error"])
        reply = outcome["result"]
        self.assertEqual([(e.search, e.replace) for e in reply.edits], [("x = 1", "x = 2")])
        self.assertTrue(reply.changes_description.startswith("1. The seed sets x to 2"))
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertEqual(turn["outputSchema"], EditReplyWithChangesDescription.model_json_schema())

    def test_schema_is_strict(self):
        # The app-server refuses a schema without additionalProperties: false (400
        # invalid_json_schema from a real turn)
        schema = EditReplyWithChangesDescription.model_json_schema()
        self.assertIs(schema["additionalProperties"], False)
        self.assertIs(schema["$defs"]["CodeEdit"]["additionalProperties"], False)

    def test_rewrite_schemas_are_strict(self):
        # The same refusal applies to the full-rewrite replies; strict schemas also need
        # every property listed as required
        for output_type, fields in (
            (RewriteReply, ["explanation", "code"]),
            (RewriteReplyWithChangesDescription, ["explanation", "code", "changes_description"]),
        ):
            schema = output_type.model_json_schema()
            self.assertIs(schema["additionalProperties"], False)
            self.assertEqual(list(schema["properties"]), fields)
            self.assertEqual(schema["required"], fields)
            self.assertNotIn("$defs", schema)

    def test_text_turn_has_no_output_schema(self):
        _, fake, _ = run_generate()
        turn = next(p for m, p in fake.requests if m == "turn/start")
        self.assertNotIn("outputSchema", turn)

    def test_reply_outside_the_type_fails_validation(self):
        outcome, _, _ = run_generate(scenario="ok", output_type=EditReply)
        self.assertIsInstance(outcome["error"], ValidationError)

    def test_structured_output_config_accepts_the_provider(self):
        config = Config.from_dict(
            {
                "llm": {
                    "structured_output": True,
                    "models": [{"name": "gpt-6-luna", "provider": "codex_app_server"}],
                }
            }
        )
        self.assertTrue(config.llm.models[0].structured_output)


def process_turn_pending_prompt(pending):
    """TURN_PENDING_PROMPT as the provider fills it for `pending` and `.answer`"""
    from openevolve.llm.agent_turn import TURN_PENDING_PROMPT

    return TURN_PENDING_PROMPT.format(pending=pending, done=".answer")
