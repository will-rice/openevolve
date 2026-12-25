"""An iteration's retries continue its agent turn's session, against real processes.

The claude_code models run tests/fake_claude.py as their `claude` (events recorded from
claude 2.1.354), the codex_app_server models tests/fake_codex_app_server.py as their
`codex app-server`. The run test starts `openevolve-run` itself, workers and all.
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_claude_code_llm import claude, messages
from test_usage_limit import LOGGED_IN, REPO_ROOT, REWRITE, SEED, codex, reply_turn

from openevolve.config import LLMModelConfig
from openevolve.llm.claude_code import ClaudeCodeLLM
from openevolve.llm.codex_app_server import CodexAppServerLLM
from openevolve.llm.ensemble import LLMEnsemble

# The session_id of the recorded tool_then_one and two turns
SESSION_ID = "b4e659f3-8586-4074-8458-bfcee0574ec3"
# The thread the stand-in app-server makes
THREAD_ID = "01a2344f-bceb-7700-a533-05158d979502"
PARENT = "x = 1\n"
FIRST = [{"role": "user", "content": "Write it."}]
# An evaluator under which a program evaluates as SEED does unless it returns 2
EVALUATOR = (
    "def evaluate(program_path):\n"
    "    code = open(program_path).read()\n"
    "    return {'combined_score': 0.6 if 'return 2' in code else 0.5}\n"
)


def retry(reply):
    """FIRST, its `reply` and a retry message"""
    return FIRST + [
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "Fix it."},
    ]


def workspace(tmp_path):
    """A turns' cwd holding one link, as qcc's workspace holds `competition/`"""
    base = tmp_path / "workspace"
    base.mkdir()
    (base / "competition").symlink_to(tmp_path)
    return base


def turns(log):
    """What the stand-in app-server logged of each turn"""
    return [json.loads(line) for line in log.read_text().splitlines()]


def claude_llm(claude_bin, base):
    config = dict(
        name="opus",
        claude_bin=str(claude_bin),
        retries=0,
        retry_delay=0,
        timeout=30,
        cwd=str(base),
        turn_directory=True,
        turn_program="program.py",
    )
    return ClaudeCodeLLM(LLMModelConfig(**config))


def test_a_claude_retry_resumes_the_session_in_the_same_directory(tmp_path):
    """The retry runs `claude --resume <the first turn's session_id>` with its new message
    alone, where the first turn's file still is and program.py is the parent again"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["tool_then_one"], "shell": "touch notes.txt && echo 'x = 2' > program.py"},
            {"events": ["two"], "shell": "cp program.py ../seen.py"},
        ],
    )
    model = claude_llm(claude_bin, base)

    async def conversation():
        with model.session():
            reply = await model.generate_with_context("Be brief.", FIRST, program=PARENT)
            return await model.generate_with_context("Be brief.", retry(reply), program=PARENT)

    assert asyncio.run(conversation()) == "two"
    first, second = messages(log)
    assert "--resume" not in first["argv"]
    assert second["argv"][-2:] == ["--resume", SESSION_ID]
    assert second["text"] == "Fix it."
    assert second["cwd"] == first["cwd"]
    assert "notes.txt" in second["listing"]
    assert (base / "seen.py").read_text() == PARENT
    assert sorted(path.name for path in base.iterdir()) == ["competition", "seen.py"]


def test_a_session_request_that_does_not_extend_the_last_is_refused(tmp_path):
    claude_bin, log = claude(tmp_path, [{"events": ["two"]}])
    model = claude_llm(claude_bin, workspace(tmp_path))

    async def conversation():
        with model.session():
            await model.generate_with_context("", FIRST, program=PARENT)
            await model.generate_with_context("", FIRST, program=PARENT)

    with pytest.raises(ValueError, match="last request's messages"):
        asyncio.run(conversation())
    assert len(messages(log)) == 1


def test_a_conversations_directory_goes_on_an_exception(tmp_path):
    """LLMEnsemble.conversation opens the model's session at its first request and
    closes it, removing its directory, when the iteration raises"""
    base = workspace(tmp_path)
    claude_bin, log = claude(tmp_path, [{"events": ["two"], "shell": "touch notes.txt"}])
    ensemble = LLMEnsemble(
        [
            LLMModelConfig(
                name="opus",
                provider="claude_code",
                claude_bin=str(claude_bin),
                retries=0,
                timeout=30,
                cwd=str(base),
                turn_directory=True,
            )
        ]
    )

    with pytest.raises(RuntimeError, match="the iteration failed"):
        with ensemble.conversation():
            asyncio.run(ensemble.generate_with_context("", FIRST, model_index=0))
            assert Path(messages(log)[0]["cwd"]).exists()
            raise RuntimeError("the iteration failed")

    assert sorted(path.name for path in base.iterdir()) == ["competition"]
    assert ensemble.models[0].active_session is None


def test_a_codex_retry_resumes_its_thread_in_the_same_directory(tmp_path):
    """The retry's app-server resumes the first turn's thread and starts the new message
    as a turn of it, where a file left beside the first turn still is"""
    base = workspace(tmp_path)
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [reply_turn("one"), reply_turn("two")])
    model = CodexAppServerLLM(
        LLMModelConfig(
            name="gpt-6.2-sol",
            codex_bin=str(codex_bin),
            retries=0,
            timeout=30,
            cwd=str(base),
            turn_directory=True,
            turn_program="program.py",
        )
    )

    async def conversation():
        with model.session():
            reply = await model.generate_with_context("", FIRST, program=PARENT)
            (Path(turns(log)[0]["cwd"]) / "notes.txt").touch()
            return await model.generate_with_context("", retry(reply), program=PARENT)

    assert asyncio.run(conversation()) == "two"
    first, second = turns(log)
    assert (first["threadId"], first["resumed"]) == (THREAD_ID, False)
    assert (second["threadId"], second["resumed"]) == (THREAD_ID, True)
    assert second["cwd"] == first["cwd"]
    assert "notes.txt" in second["listing"]
    assert sorted(path.name for path in base.iterdir()) == ["competition"]


def test_an_iterations_retry_resumes_the_claude_session(tmp_path):
    """A rewrite that evaluates as its parent is asked again (reject_unchanged_metrics):
    the retry resumes the first turn's session in its directory, its rewrite is kept,
    and the directory is gone after the run"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["two"], "shell": "touch notes.txt", "result": REWRITE},
            {"events": ["two"], "result": REWRITE.replace("return 1", "return 2")},
        ],
    )
    (tmp_path / "seed.py").write_text(SEED)
    (tmp_path / "evaluator.py").write_text(EVALUATOR)
    config = {
        "random_seed": 42,
        "full_rewrite_probability": 1.0,
        "reject_unchanged_metrics": True,
        "evaluation_retries": 1,
        "database": {"num_islands": 1},
        "evaluator": {"parallel_evaluations": 1, "timeout": 60, "cascade_evaluation": False},
        "llm": {
            "retries": 0,
            "retry_delay": 0,
            "timeout": 30,
            "models": [
                {
                    "name": "opus",
                    "provider": "claude_code",
                    "claude_bin": str(claude_bin),
                    "cwd": str(base),
                    "turn_directory": True,
                }
            ],
        },
    }
    (tmp_path / "config.yaml").write_text(json.dumps(config))

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "openevolve.cli",
            str(tmp_path / "seed.py"),
            str(tmp_path / "evaluator.py"),
            *("--config", str(tmp_path / "config.yaml")),
            *("--iterations", "1", "--output", str(tmp_path / "out")),
        ],
        cwd=REPO_ROOT,
        env=dict(os.environ, OPENAI_API_KEY="unused"),
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    first, second = messages(log)
    assert "--resume" not in first["argv"]
    assert second["argv"][-2:] == ["--resume", SESSION_ID]
    assert second["cwd"] == first["cwd"]
    assert "notes.txt" in second["listing"]
    assert sorted(path.name for path in base.iterdir()) == ["competition"]
