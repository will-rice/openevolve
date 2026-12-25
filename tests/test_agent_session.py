"""An iteration's retries continue its agent turn's session, against real processes.

The claude_code models run tests/fake_claude.py as their `claude` (events recorded from
claude 2.1.354), the codex_app_server models tests/fake_codex_app_server.py as their
`codex app-server`. The run test starts `openevolve-run` itself, workers and all.
"""

import asyncio
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from test_claude_code_llm import claude, messages
from test_usage_limit import LOGGED_IN, REPO_ROOT, REWRITE, SEED, codex, reply_turn

from openevolve.config import Config, LLMModelConfig
from openevolve.llm.agent_turn import TURN_CHECK_PROMPT
from openevolve.llm.claude_code import ClaudeCodeLLM
from openevolve.llm.codex_app_server import CodexAppServerLLM
from openevolve.llm.ensemble import LLMEnsemble

# The session_id of the recorded tool_then_one and two turns
SESSION_ID = "b4e659f3-8586-4074-8458-bfcee0574ec3"
# The thread the stand-in app-server makes
THREAD_ID = "01a2344f-bceb-7700-a533-05158d979502"
PARENT = "x = 1\n"
# qcc's turn options: tries under the turn's directory, each answered beside it, and the
# command that leaves one
TRIES = {"turn_pending": "**/tries/*.py", "turn_pending_done": ".answer"}
CHECK = "uv run qcc-try <file>"
# A shell command that leaves an answered try, as `uv run qcc-try` does
TRIED = "mkdir -p tries && touch tries/a.py tries/a.answer"
FIRST = [{"role": "user", "content": "Write it."}]
# A diff iteration of `openevolve-run` (run_iteration's options), and the program its
# turns leave, which evaluates above SEED
DIFF = {"full_rewrite_probability": 0.0}
CHANGED = SEED.replace("return 0", "return 2")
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


def claude_llm(claude_bin, base, **fields):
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
    return ClaudeCodeLLM(LLMModelConfig(**config, **fields))


def codex_llm(codex_bin, base, **fields):
    config = dict(
        name="gpt-6.2-sol",
        codex_bin=str(codex_bin),
        retries=0,
        timeout=30,
        cwd=str(base),
        turn_directory=True,
        turn_program="program.py",
    )
    return CodexAppServerLLM(LLMModelConfig(**config, **fields))


def test_a_claude_reply_without_a_try_is_sent_back_once_to_run_the_check(tmp_path):
    """The reply of a turn that left no answered try gets TURN_CHECK_PROMPT in the same
    session; the next reply is the request's, though it tried nothing either"""
    claude_bin, log = claude(tmp_path, [{"events": ["tool_then_one"]}, {"events": ["two"]}])
    model = claude_llm(claude_bin, workspace(tmp_path), turn_check=CHECK, **TRIES)

    async def conversation():
        with model.session():
            return await model.generate_with_context("", FIRST, program=PARENT)

    assert asyncio.run(conversation()) == "two"
    first, second = messages(log)
    assert second["text"] == TURN_CHECK_PROMPT.format(command=CHECK)
    assert second["cwd"] == first["cwd"]


def test_a_claude_reply_after_a_try_is_accepted_at_once(tmp_path):
    claude_bin, log = claude(tmp_path, [{"events": ["tool_then_one"], "shell": TRIED}])
    model = claude_llm(claude_bin, workspace(tmp_path), turn_check=CHECK, **TRIES)

    assert asyncio.run(model.generate("p", program=PARENT)) == "one"
    assert len(messages(log)) == 1


def test_a_claude_session_is_sent_back_to_its_check_once(tmp_path):
    """A retry of the same iteration that tries nothing either is accepted at once"""
    claude_bin, log = claude(tmp_path, [{"events": ["two"]}])
    model = claude_llm(claude_bin, workspace(tmp_path), turn_check=CHECK, **TRIES)

    async def conversation():
        with model.session():
            reply = await model.generate_with_context("", FIRST, program=PARENT)
            return await model.generate_with_context("", retry(reply), program=PARENT)

    assert asyncio.run(conversation()) == "two"
    assert [sent["text"] for sent in messages(log)] == [
        "Write it.",
        TURN_CHECK_PROMPT.format(command=CHECK),
        "Fix it.",
    ]


def test_a_codex_reply_without_a_try_is_sent_back_once_to_run_the_check(tmp_path):
    """The check prompt starts a new turn of the same thread, whose reply is the request's"""
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [reply_turn("one"), reply_turn("two")])
    model = codex_llm(codex_bin, workspace(tmp_path), turn_check=CHECK, **TRIES)

    assert asyncio.run(model.generate("p", program=PARENT)) == "two"
    first, second = turns(log)
    assert second["text"] == TURN_CHECK_PROMPT.format(command=CHECK)
    assert second["threadId"] == first["threadId"] == THREAD_ID
    assert second["cwd"] == first["cwd"]


def test_a_codex_reply_after_a_try_is_accepted_at_once(tmp_path):
    codex_bin, log = codex(
        tmp_path,
        "codex",
        LOGGED_IN,
        [{"shell": TRIED, "notifications": reply_turn("one")}],
    )
    model = codex_llm(codex_bin, workspace(tmp_path), turn_check=CHECK, **TRIES)

    assert asyncio.run(model.generate("p", program=PARENT)) == "one"
    assert len(turns(log)) == 1


def test_turn_check_needs_the_tries_it_looks_for():
    with pytest.raises(ValueError, match="set turn_pending"):
        ClaudeCodeLLM(LLMModelConfig(name="opus", turn_directory=True, turn_check=CHECK))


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


def test_a_claude_retry_finds_the_parent_read_only_beside_the_child_it_fixes(tmp_path):
    """turn_parent writes the iteration's parent on every request: the retry's program.py
    is the child it fixes, and the parent is back though the first turn removed it"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {
                "events": ["tool_then_one"],
                "shell": "stat -c %a parent.py > ../mode && rm parent.py",
            },
            {"events": ["two"], "shell": "cp parent.py ../seen.py && cp program.py ../child.py"},
        ],
    )
    model = claude_llm(claude_bin, base, turn_parent="parent.py")

    async def conversation():
        with model.session():
            reply = await model.generate_with_context("", FIRST, program=PARENT, parent=PARENT)
            return await model.generate_with_context(
                "", retry(reply), program="x = 2\n", parent=PARENT
            )

    assert asyncio.run(conversation()) == "two"
    first, second = messages(log)
    assert first["listing"] == second["listing"] == ["competition", "parent.py", "program.py"]
    assert (base / "mode").read_text() == "444\n"
    assert (base / "seen.py").read_text() == PARENT
    assert (base / "child.py").read_text() == "x = 2\n"
    assert sorted(path.name for path in base.iterdir()) == [
        "child.py",
        "competition",
        "mode",
        "seen.py",
    ]


def test_turn_parent_needs_the_iterations_parent_and_turn_program(tmp_path):
    claude_bin, _ = claude(tmp_path, [{"events": ["two"]}])
    model = claude_llm(claude_bin, workspace(tmp_path), turn_parent="parent.py")
    with pytest.raises(ValueError, match="kwargs\\['parent'\\]"):
        asyncio.run(model.generate("p", program=PARENT))
    with pytest.raises(ValueError, match="set turn_program"):
        ClaudeCodeLLM(LLMModelConfig(name="opus", turn_directory=True, turn_parent="parent.py"))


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


def claude_model(claude_bin, base, **turn_options):
    """A run's claude_code model on `claude_bin`, with its turns under `base`"""
    return {
        "name": "opus",
        "provider": "claude_code",
        "claude_bin": str(claude_bin),
        "cwd": str(base),
        "turn_directory": True,
        **turn_options,
    }


def run_iteration(tmp_path, model, returncode=0, iterations=1, **options):
    """`iterations` iterations of `openevolve-run` on `model`, rewrites unless `options`,
    top-level config keys, say otherwise, and its output directory; the run exits with
    `returncode`, 1 when no iteration made a child"""
    (tmp_path / "seed.py").write_text(SEED)
    (tmp_path / "evaluator.py").write_text(EVALUATOR)
    config = {
        "random_seed": 42,
        "full_rewrite_probability": 1.0,
        "reject_unchanged_metrics": True,
        "code_check_retries": 0,
        "evaluation_retries": 0,
        "database": {"num_islands": 1},
        "evaluator": {"parallel_evaluations": 1, "timeout": 60, "cascade_evaluation": False},
        "llm": {"retries": 0, "retry_delay": 0, "timeout": 30, "models": [model]},
        **options,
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
            *("--iterations", str(iterations), "--output", str(tmp_path / "out")),
        ],
        cwd=REPO_ROOT,
        env=dict(os.environ, OPENAI_API_KEY="unused"),
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == returncode, result.stdout + result.stderr
    return tmp_path / "out"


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

    run_iteration(tmp_path, claude_model(claude_bin, base), evaluation_retries=1)

    first, second = messages(log)
    assert "--resume" not in first["argv"]
    assert second["argv"][-2:] == ["--resume", SESSION_ID]
    assert second["cwd"] == first["cwd"]
    assert "notes.txt" in second["listing"]
    assert sorted(path.name for path in base.iterdir()) == ["competition"]


def test_sending_a_reply_back_to_its_check_spends_no_retry(tmp_path):
    """With no code check or evaluation retries, an untried reply still goes back to run
    the check once, and the rewrite it is answered with is the iteration's child"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["two"], "result": REWRITE},
            {"events": ["two"], "result": REWRITE.replace("return 1", "return 2")},
        ],
    )

    out = run_iteration(tmp_path, claude_model(claude_bin, base, turn_check=CHECK, **TRIES))

    first, second = messages(log)
    assert second["text"] == TURN_CHECK_PROMPT.format(command=CHECK)
    assert second["cwd"] == first["cwd"]
    assert "return 2" in (out / "best" / "best_program.py").read_text()


def test_a_claude_diffs_program_is_the_file_its_turn_left(tmp_path):
    """A structured diff on a turn_program model asks for no edits: the program evaluated
    is program.py exactly as the turn left it, the program its turn could test"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(CHANGED)} > program.py",
                "structured_output": {"explanation": "Return 2."},
            }
        ],
    )

    out = run_iteration(
        tmp_path,
        claude_model(claude_bin, base, turn_program="program.py", structured_output=True),
        **DIFF,
    )

    (sent,) = messages(log)
    schema = json.loads(sent["argv"][sent["argv"].index("--json-schema") + 1])
    assert sorted(schema["properties"]) == ["explanation"]
    assert (out / "best" / "best_program.py").read_text() == CHANGED


def test_a_codex_diffs_program_is_the_file_its_turn_left(tmp_path):
    """As a Claude diff's: the codex turn's reply is its explanation alone, and the
    program evaluated is program.py as the turn left it"""
    base = workspace(tmp_path)
    codex_bin, log = codex(
        tmp_path,
        "codex",
        LOGGED_IN,
        [
            {
                "shell": f"printf %s {shlex.quote(CHANGED)} > program.py",
                "notifications": reply_turn(json.dumps({"explanation": "Return 2."})),
            }
        ],
    )
    model = {
        "name": "gpt-6.2-sol",
        "provider": "codex_app_server",
        "codex_bin": str(codex_bin),
        "cwd": str(base),
        "turn_directory": True,
        "turn_program": "program.py",
        "structured_output": True,
    }

    out = run_iteration(tmp_path, model, **DIFF)

    assert len(turns(log)) == 1
    assert (out / "best" / "best_program.py").read_text() == CHANGED


def test_a_diff_file_changed_outside_its_blocks_is_sent_back_not_reverted(tmp_path):
    """enforce_evolve_blocks does not revert a turn's file, which would evaluate a
    program the turn never tested: the turn is asked again, from the file it left, and
    its fixed file is the program evaluated"""
    base = workspace(tmp_path)
    outside = "import os\n" + CHANGED
    claude_bin, log = claude(
        tmp_path,
        [
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(outside)} > program.py",
                "structured_output": {"explanation": "Return 2."},
            },
            {
                "events": ["structured"],
                "shell": "cp program.py ../sent_back.py && "
                f"printf %s {shlex.quote(CHANGED)} > program.py",
                "structured_output": {"explanation": "Return 2, inside the block."},
            },
        ],
    )

    out = run_iteration(
        tmp_path,
        claude_model(claude_bin, base, turn_program="program.py", structured_output=True),
        enforce_evolve_blocks=True,
        code_check_retries=1,
        **DIFF,
    )

    first, second = messages(log)
    assert "outside the EVOLVE-BLOCK regions" in second["text"]
    assert "program.py now holds the program your previous reply produced" in second["text"]
    assert (base / "sent_back.py").read_text() == outside
    assert (out / "best" / "best_program.py").read_text() == CHANGED


# qcc's turn_unchanged message, and a program that evaluates as SEED does though its code
# differs, as a refit that keeps the parent's cost does
UNCHANGED = "A reply that keeps the parent's cost is discarded. Make a change that moves the cost."
TIE = SEED + "# a refit\n"


def test_a_claude_reply_that_keeps_the_parent_is_sent_back_once(tmp_path):
    """A turn that leaves program.py as its parent is not rejected at once: with
    turn_unchanged, the same session gets that message, spending no retry, and the
    program.py its next reply leaves is the one evaluated"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["structured"], "structured_output": {"explanation": "At its floor."}},
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(CHANGED)} > program.py",
                "structured_output": {"explanation": "Return 2."},
            },
        ],
    )

    out = run_iteration(
        tmp_path,
        claude_model(
            claude_bin,
            base,
            turn_program="program.py",
            structured_output=True,
            turn_unchanged=UNCHANGED,
        ),
        **DIFF,
    )

    first, second = messages(log)
    assert "--resume" in second["argv"]
    assert second["cwd"] == first["cwd"]
    assert second["text"].startswith(UNCHANGED)
    assert "program.py now holds the program your previous reply produced" in second["text"]
    assert (out / "best" / "best_program.py").read_text() == CHANGED


def test_a_codex_reply_that_ties_its_parent_is_sent_back_once(tmp_path):
    """A turn whose program evaluates exactly as its parent (reject_unchanged_metrics)
    gets turn_unchanged in the same thread, not the evaluation retry it has none of"""
    base = workspace(tmp_path)
    codex_bin, log = codex(
        tmp_path,
        "codex",
        LOGGED_IN,
        [
            {
                "shell": f"printf %s {shlex.quote(TIE)} > program.py",
                "notifications": reply_turn(json.dumps({"explanation": "No change lowers it."})),
            },
            {
                "shell": f"printf %s {shlex.quote(CHANGED)} > program.py",
                "notifications": reply_turn(json.dumps({"explanation": "Return 2."})),
            },
        ],
    )
    model = {
        "name": "gpt-6.2-sol",
        "provider": "codex_app_server",
        "codex_bin": str(codex_bin),
        "cwd": str(base),
        "turn_directory": True,
        "turn_program": "program.py",
        "structured_output": True,
        "turn_unchanged": UNCHANGED,
    }

    out = run_iteration(tmp_path, model, **DIFF)

    first, second = turns(log)
    assert second["threadId"] == first["threadId"] == THREAD_ID
    assert second["text"].startswith(UNCHANGED)
    assert (out / "best" / "best_program.py").read_text() == CHANGED


def test_a_reply_that_keeps_the_parent_is_sent_back_only_once(tmp_path):
    """A second reply that keeps the parent's cost fails the iteration: the send-back
    cannot loop, and it is the iteration's only one, whichever way the parent was kept"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["structured"], "structured_output": {"explanation": "Unchanged."}},
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(TIE)} > program.py",
                "structured_output": {"explanation": "A refit."},
            },
            {"events": ["structured"], "structured_output": {"explanation": "Never asked."}},
        ],
    )

    run_iteration(
        tmp_path,
        claude_model(
            claude_bin,
            base,
            turn_program="program.py",
            structured_output=True,
            turn_unchanged=UNCHANGED,
        ),
        returncode=1,
        **DIFF,
    )

    assert len(messages(log)) == 2


def test_without_turn_unchanged_a_reply_that_keeps_the_parent_is_rejected_at_once(tmp_path):
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["structured"], "structured_output": {"explanation": "Unchanged."}},
            {"events": ["structured"], "structured_output": {"explanation": "Never asked."}},
        ],
    )

    run_iteration(
        tmp_path,
        claude_model(claude_bin, base, turn_program="program.py", structured_output=True),
        returncode=1,
        **DIFF,
    )

    assert len(messages(log)) == 1


def test_turn_unchanged_needs_a_structured_turn_program():
    """It judges the program a turn leaves in turn_program's file, which is a structured
    iteration's program alone"""
    for model in (
        {"name": "deepseek", "structured_output": True, "turn_unchanged": UNCHANGED},
        {
            "name": "opus",
            "provider": "claude_code",
            "turn_directory": True,
            "turn_program": "program.py",
            "turn_unchanged": UNCHANGED,
        },
    ):
        with pytest.raises(ValueError, match="turn_unchanged"):
            Config.from_dict({"llm": {"models": [model]}})


def test_an_attempt_shows_what_its_code_changed_not_what_its_reply_said(tmp_path):
    """Previous Attempts shows an attempt's changes as the diff of its program against
    the parent, never its reply's explanation: a turn's conclusion ("no change lowers
    the cost") read by later turns stopped them trying (2026-12-25)"""
    base = workspace(tmp_path)
    claude_bin, log = claude(
        tmp_path,
        [
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(TIE)} > program.py",
                "structured_output": {"explanation": "At its floor: no change lowers it."},
            },
            {
                "events": ["structured"],
                "shell": f"printf %s {shlex.quote(CHANGED)} > program.py",
                "structured_output": {"explanation": "Return 2."},
            },
        ],
    )

    run_iteration(
        tmp_path,
        claude_model(claude_bin, base, turn_program="program.py", structured_output=True),
        iterations=2,
        prompt={"previous_attempts": "parent"},
        **DIFF,
    )

    first, second = messages(log)
    history = second["text"].partition("Previous Attempts")[2]
    assert "# a refit" in history and "Evaluation is identical" in history
    assert "floor" not in second["text"] and "lowers it" not in second["text"]


# A shell step that leaves another directory first, as a turn's `cd competition && uv run`
# does, and records the cache path its tools would read
SEEN_ENV = 'cd / && printf %s "$UV_CACHE_DIR" > "$OLDPWD/../seen_env"'


def test_a_claude_turn_reads_turn_env_as_paths_in_its_own_directory(tmp_path):
    """turn_env's relative paths reach the turn's tools resolved against its directory,
    so a tool run after `cd` elsewhere still writes there"""
    claude_bin, log = claude(tmp_path, [{"events": ["two"], "shell": SEEN_ENV}])
    base = workspace(tmp_path)
    model = claude_llm(claude_bin, base, turn_env={"UV_CACHE_DIR": ".uv-cache"})

    asyncio.run(model.generate("p", program=PARENT))
    (first,) = messages(log)
    assert (base / "seen_env").read_text() == os.path.join(first["cwd"], ".uv-cache")


def test_a_codex_turn_reads_turn_env_as_paths_in_its_own_directory(tmp_path):
    codex_bin, log = codex(
        tmp_path, "codex", LOGGED_IN, [{"shell": SEEN_ENV, "notifications": reply_turn("one")}]
    )
    base = workspace(tmp_path)
    model = codex_llm(codex_bin, base, turn_env={"UV_CACHE_DIR": ".uv-cache"})

    asyncio.run(model.generate("p", program=PARENT))
    (first,) = turns(log)
    assert (base / "seen_env").read_text() == os.path.join(first["cwd"], ".uv-cache")
