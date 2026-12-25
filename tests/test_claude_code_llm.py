"""The Claude Code CLI backend against a real process.

Each test's model runs tests/fake_claude.py as its `claude`, which replays stream-json
events recorded from claude 2.1.354 (tests/fake_claude_events.json). The run tests start
`openevolve-run` itself, workers and all, with a codex model on the stand-in app-server
beside it (tests/fake_codex_app_server.py).
"""

import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import BaseModel
from test_usage_limit import (
    LOGGED_IN,
    REPO_ROOT,
    REWRITE,
    codex,
    command,
    config_file,
    iteration_errors,
    limit_turn,
    model,
    reply_turn,
    reset_message,
    run,
    run_log,
    turns,
)

from openevolve.config import Config, LLMModelConfig
from openevolve.llm.agent_turn import TURN_PENDING_PROMPT
from openevolve.llm.base import ProviderOutage, UsageLimitError
from openevolve.llm.claude_code import HISTORY_HEADINGS, ClaudeCodeLLM
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.process_parallel import _choose_evolution_mode, _mode_turn

FAKE = Path(__file__).parent / "fake_claude.py"
# The recorded rate_limit_event's resetsAt (Unix seconds), which usage_limit rejects at
RESETS_AT = 1798491600


class Word(BaseModel):
    """The structured output the recorded `structured` turn answered"""

    word: str


def claude(directory, turns_script, name="claude"):
    """A claude_bin that runs the stand-in with `turns_script`, and its message log"""
    script = directory / f"{name}.json"
    script.write_text(json.dumps({"turns": turns_script}))
    log = directory / f"{name}.messages"
    wrapper = directory / name
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE} {script} {log} "$@"\n')
    wrapper.chmod(0o755)
    return wrapper, log


def messages(log):
    """What each user message the stand-in read was, in order"""
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def llm(claude_bin, **fields):
    """A claude_code model on `claude_bin` that does not wait between retries"""
    config = dict(name="opus", claude_bin=str(claude_bin), retries=0, retry_delay=0, timeout=30)
    return ClaudeCodeLLM(LLMModelConfig(**{**config, **fields}))


def test_a_turn_sends_the_system_message_and_prompt_as_one_user_message(tmp_path):
    """The system message prefixes the prompt, as codex_app_server sends it, and Claude
    Code's own system prompt stays: no --system-prompt"""
    claude_bin, log = claude(tmp_path, [{"events": ["tool_then_one"]}])

    reply = asyncio.run(llm(claude_bin).generate("Say one.", system_message="Be brief."))

    assert reply == "one"
    (sent,) = messages(log)
    assert sent["text"] == "Be brief.\n\nSay one."
    assert sent["argv"] == [
        *("-p", "--input-format", "stream-json", "--output-format", "stream-json"),
        *("--verbose", "--model", "opus"),
    ]


def test_a_requests_effort_and_budget_reach_the_command(tmp_path):
    claude_bin, log = claude(tmp_path, [{"events": ["two"]}])

    asyncio.run(llm(claude_bin, max_budget_usd=2.5).generate("p", reasoning_effort="high"))

    (sent,) = messages(log)
    assert sent["argv"][-4:] == ["--effort", "high", "--max-budget-usd", "2.5"]


def test_an_effort_claude_does_not_take_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Invalid reasoning_effort: none"):
        llm(tmp_path / "claude", reasoning_effort="none")


def test_a_structured_turn_returns_its_structured_output(tmp_path):
    """The schema goes as --json-schema; the reply is the result's structured_output"""
    claude_bin, log = claude(tmp_path, [{"events": ["structured"]}])

    reply = asyncio.run(
        llm(claude_bin).generate_structured_with_context(
            "", [{"role": "user", "content": "Say a fruit."}], Word
        )
    )

    assert reply == Word(word="apple")
    argv = messages(log)[0]["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == Word.model_json_schema()


def test_earlier_messages_go_before_the_prompt_under_their_headings(tmp_path):
    claude_bin, log = claude(tmp_path, [{"events": ["two"]}])

    asyncio.run(
        llm(claude_bin).generate_with_context(
            "Be brief.",
            [
                {"role": "user", "content": "Write it."},
                {"role": "assistant", "content": "Written."},
                {"role": "user", "content": "Fix it."},
            ],
        )
    )

    assert messages(log)[0]["text"] == (
        f"{HISTORY_HEADINGS['user']}\n\nBe brief.\n\nWrite it.\n\n"
        f"{HISTORY_HEADINGS['assistant']}\n\nWritten.\n\n"
        f"{HISTORY_HEADINGS['prompt']}\n\nFix it."
    )


def test_each_turn_runs_in_a_new_directory_with_the_links_and_the_program(tmp_path):
    """The turn edits program.py, which is read back before its directory goes"""
    base = tmp_path / "workspace"
    base.mkdir()
    (base / "competition").symlink_to(tmp_path)
    (base / "leftover.py").write_text("x = 0\n")
    claude_bin, log = claude(
        tmp_path, [{"events": ["tool_then_one"], "shell": "echo 'x = 2' > program.py"}]
    )
    model = llm(claude_bin, cwd=str(base), turn_directory=True, turn_program="program.py")

    asyncio.run(model.generate("p", program="x = 1\n"))

    (sent,) = messages(log)
    assert Path(sent["cwd"]).parent == base
    assert sent["listing"] == ["competition", "program.py"]
    assert model.last_turn_program == "x = 2\n"
    assert sorted(path.name for path in base.iterdir()) == ["competition", "leftover.py"]


def test_a_reply_sent_while_a_try_runs_is_answered_until_the_try_answers(tmp_path):
    """The second message, in the same process, names the pending try; once its answer
    is beside it, that turn's reply is the request's"""
    claude_bin, log = claude(
        tmp_path,
        [
            {"events": ["tool_then_one"], "shell": "mkdir tries && touch tries/a.py"},
            {"events": ["two"], "shell": "touch tries/a.answer"},
        ],
    )
    model = llm(
        claude_bin,
        cwd=str(tmp_path),
        turn_directory=True,
        turn_pending="**/tries/*.py",
        turn_pending_done=".answer",
    )

    assert asyncio.run(model.generate("p")) == "two"
    first, second = messages(log)
    assert second["text"] == TURN_PENDING_PROMPT.format(pending="tries/a.py", done=".answer")
    assert second["cwd"] == first["cwd"]


def test_the_deadline_waits_while_a_try_runs(tmp_path):
    """The try answers 3 s into a 1 s timeout: the turn waits for it"""
    claude_bin, _ = claude(
        tmp_path,
        [
            {"events": ["tool_then_one"], "shell": "mkdir tries && touch tries/a.py"},
            {"events": ["two"], "shell": "sleep 3 && touch tries/a.answer"},
        ],
    )
    model = llm(
        claude_bin,
        timeout=1,
        cwd=str(tmp_path),
        turn_directory=True,
        turn_pending="**/tries/*.py",
        turn_pending_done=".answer",
    )

    assert asyncio.run(model.generate("p")) == "two"


def test_a_turn_has_its_whole_timeout_to_read_a_tries_answer(tmp_path):
    """With a 4 s timeout, the try answers at 6 s and the turn replies 3 s later, past
    the deadline that its pending try extended to 8 s, within 4 s of the answer"""
    claude_bin, _ = claude(
        tmp_path,
        [
            {"events": ["tool_then_one"], "shell": "mkdir tries && touch tries/a.py"},
            {"events": ["two"], "shell": "sleep 6 && touch tries/a.answer && sleep 3"},
        ],
    )
    model = llm(
        claude_bin,
        timeout=4,
        cwd=str(tmp_path),
        turn_directory=True,
        turn_pending="**/tries/*.py",
        turn_pending_done=".answer",
    )

    assert asyncio.run(model.generate("p")) == "two"


def test_a_turn_past_its_timeout_with_nothing_pending_times_out(tmp_path):
    claude_bin, _ = claude(tmp_path, [{"events": ["two"], "shell": "sleep 3"}])

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(llm(claude_bin, timeout=1).generate("p"))


def test_a_usage_limit_raises_its_reset_after_one_turn(tmp_path):
    """A rejected rate limit is the subscription's limit: one turn, unretried, with the
    reset the event names"""
    claude_bin, log = claude(tmp_path, [{"events": ["usage_limit"]}])

    with pytest.raises(UsageLimitError) as raised:
        asyncio.run(llm(claude_bin, retries=2).generate("p"))

    assert raised.value.resets_at == datetime.fromtimestamp(RESETS_AT, timezone.utc)
    assert str(raised.value) == "You've hit your weekly limit · resets Dec 29, 1am"
    assert len(messages(log)) == 1


def test_a_missing_login_is_an_outage_after_one_turn(tmp_path):
    claude_bin, log = claude(tmp_path, [{"events": ["not_logged_in"]}])

    with pytest.raises(ProviderOutage, match="Not logged in"):
        asyncio.run(llm(claude_bin, retries=2).generate("p"))

    assert len(messages(log)) == 1


def test_a_claude_that_exits_mid_turn_is_retried(tmp_path):
    """The first process exits before its result; the retry's turn replies"""
    claude_bin, log = claude(tmp_path, [{"events": [], "shell": "exit 3"}, {"events": ["two"]}])

    assert asyncio.run(llm(claude_bin, retries=1).generate("p")) == "two"
    assert len(messages(log)) == 2


def test_structured_output_takes_the_claude_code_provider():
    config = Config.from_dict(
        {
            "llm": {
                "structured_output": True,
                "models": [{"name": "opus", "provider": "claude_code"}],
            }
        }
    )
    assert config.llm.models[0].structured_output


def ensemble(tmp_path, selection, weights=(1.0, 1.0)):
    """Two full_rewrite claude models and a diff one, picking by `selection`"""
    return LLMEnsemble(
        [
            LLMModelConfig(
                name=name,
                provider="claude_code",
                claude_bin=str(tmp_path / "claude"),
                iterations=iterations,
                weight=weight,
                model_selection=selection,
            )
            for name, iterations, weight in [
                ("a", "full_rewrite", weights[0]),
                ("b", "full_rewrite", weights[1]),
                ("diff", "diff", 1.0),
            ]
        ]
    )


def test_round_robin_takes_each_model_of_a_kind_in_turn(tmp_path):
    models = ensemble(tmp_path, "round_robin")

    picks = [models.sample_index(kind) for kind in ["full_rewrite", "diff"] * 3]

    assert picks == [0, 2, 1, 2, 0, 2]


def test_round_robin_passes_a_limited_model_and_a_zero_weight(tmp_path):
    models = ensemble(tmp_path, "round_robin")
    models.limited_until[1] = datetime.now(timezone.utc) + timedelta(days=1)
    assert [models.sample_index("full_rewrite") for _ in range(3)] == [0, 0, 0]

    unweighted = ensemble(tmp_path, "round_robin", weights=(0.0, 1.0))
    assert [unweighted.sample_index("full_rewrite") for _ in range(3)] == [1, 1, 1]


def test_round_robin_alternates_each_mode_across_restarts(tmp_path):
    """Each iteration on a fresh ensemble, as after a restart: the rewrites still alternate
    between a and b while the diffs drawn between them go to the diff model"""
    config = Config.from_dict({"random_seed": 42, "full_rewrite_probability": 0.5})
    picks = {"diff": [], "full_rewrite": []}
    for iteration in range(1, 21):
        mode = _choose_evolution_mode(config, iteration)
        fresh = ensemble(tmp_path, "round_robin")
        picks[mode].append(fresh.sample_index(mode, _mode_turn(config, iteration, mode)))

    assert len(picks["diff"]) > 0
    assert picks["full_rewrite"] == [0, 1] * (len(picks["full_rewrite"]) // 2) + [0] * (
        len(picks["full_rewrite"]) % 2
    )
    assert set(picks["diff"]) == {2}


def test_round_robin_without_a_seed_refuses_both_modes():
    config = Config.from_dict({"random_seed": None, "full_rewrite_probability": 0.5})

    with pytest.raises(ValueError, match="random_seed"):
        _mode_turn(config, 3, "diff")


def test_an_unknown_model_selection_is_refused(tmp_path):
    with pytest.raises(ValueError, match="model_selection"):
        ensemble(tmp_path, "first")


def claude_model(claude_bin):
    return {
        "name": "opus",
        "provider": "claude_code",
        "claude_bin": str(claude_bin),
        "iterations": "full_rewrite",
    }


def rewrites(n):
    """Each turn a rewrite of its own, so none is the parent it rewrites"""
    return [REWRITE.replace("return 1", f"return {k}") for k in range(1, n + 1)]


def test_a_run_alternates_rewrites_between_codex_and_claude(tmp_path):
    """llm.model_selection round_robin: codex, claude, codex, claude"""
    codex_bin, codex_log = codex(
        tmp_path, "codex", LOGGED_IN, [reply_turn(text) for text in rewrites(4)[::2]]
    )
    claude_bin, claude_log = claude(
        tmp_path, [{"events": ["two"], "result": text} for text in rewrites(4)[1::2]]
    )
    models = [model("gpt-6.2-sol", codex_bin, "full_rewrite"), claude_model(claude_bin)]

    result, log_text = run(tmp_path, models, 4, model_selection="round_robin")

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    started = sorted(
        [(time, "codex") for time in turns(codex_log)]
        + [(entry["started"], "claude") for entry in messages(claude_log)]
    )
    assert [backend for _, backend in started] == ["codex", "claude", "codex", "claude"]


def test_a_claude_usage_limit_sends_its_rewrites_to_codex(tmp_path):
    """Claude at its limit until its named reset: the next rewrites are codex's"""
    codex_bin, codex_log = codex(tmp_path, "codex", LOGGED_IN, [reply_turn(t) for t in rewrites(3)])
    claude_bin, claude_log = claude(tmp_path, [{"events": ["usage_limit"]}])
    models = [claude_model(claude_bin), model("gpt-6.2-sol", codex_bin, "full_rewrite")]

    result, log_text = run(tmp_path, models, 3, model_selection="round_robin")

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    assert len(messages(claude_log)) == 1
    assert len(turns(codex_log)) == 3


def test_a_codex_usage_limit_sends_its_rewrites_to_claude(tmp_path):
    tomorrow = datetime.now().astimezone() + timedelta(days=1)
    codex_bin, codex_log = codex(
        tmp_path, "codex", LOGGED_IN, [limit_turn(reset_message(tomorrow))]
    )
    claude_bin, claude_log = claude(
        tmp_path, [{"events": ["two"], "result": text} for text in rewrites(3)]
    )
    models = [model("gpt-6.2-sol", codex_bin, "full_rewrite"), claude_model(claude_bin)]

    result, log_text = run(tmp_path, models, 3, model_selection="round_robin")

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    assert len(turns(codex_log)) == 1
    assert len(messages(claude_log)) == 3


def test_a_resumed_run_continues_the_round_robin(tmp_path):
    """Iteration 1 rewrites on gpt-6.2-sol; the run resumed from its checkpoint gives
    iteration 2 to the next rewrite model, not to gpt-6.2-sol again"""
    sol_bin, sol_log = codex(tmp_path, "sol", LOGGED_IN, [reply_turn(t) for t in rewrites(3)[::2]])
    other_bin, other_log = codex(tmp_path, "other", LOGGED_IN, [reply_turn(rewrites(3)[1])])
    models = [
        model("gpt-6.2-sol", sol_bin, "full_rewrite"),
        model("gpt-6.2-other", other_bin, "full_rewrite"),
    ]
    config_file(tmp_path, models, 1.0, 60, 1800, "round_robin")
    config = json.loads((tmp_path / "config.yaml").read_text())
    (tmp_path / "config.yaml").write_text(json.dumps({**config, "checkpoint_interval": 1}))

    for resume in [[], ["--checkpoint", str(tmp_path / "out" / "checkpoints" / "checkpoint_1")]]:
        result = subprocess.run(
            command(tmp_path, 1) + resume,
            cwd=REPO_ROOT,
            env=dict(os.environ, OPENAI_API_KEY="unused"),
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    assert iteration_errors(run_log(tmp_path)) == []
    assert (len(turns(sol_log)), len(turns(other_log))) == (1, 1)


def test_a_turn_another_model_answered_records_it(tmp_path, caplog):
    """The safeguards stopped claude-opus-5-6 and Claude Code fell back: the turn names
    claude-opus-5-5, the model whose output it returned, and not the one billed no output"""
    claude_bin, _ = claude(tmp_path, [{"events": ["refusal_fallback"]}])
    model = llm(claude_bin, name="claude-opus-5-6")

    with caplog.at_level("INFO", logger="openevolve.llm.claude_code"):
        assert asyncio.run(model.generate("p")) == "two"

    assert model.last_answered_by == ["claude-opus-5-5"]
    assert "claude turn on claude-opus-5-6 (answered by claude-opus-5-5)" in caplog.text


def test_a_run_credits_a_child_to_the_model_that_answered(tmp_path):
    """The attempt and the child name the configured model and the one that answered"""
    claude_bin, _ = claude(
        tmp_path, [{"events": ["refusal_fallback"], "result": text} for text in rewrites(1)]
    )
    models = [dict(claude_model(claude_bin), name="claude-opus-5-6")]
    config_file(tmp_path, models, 1.0, 60, 1800)
    config = json.loads((tmp_path / "config.yaml").read_text())
    (tmp_path / "config.yaml").write_text(json.dumps({**config, "checkpoint_interval": 1}))

    result = subprocess.run(
        command(tmp_path, 1),
        cwd=REPO_ROOT,
        env=dict(os.environ, OPENAI_API_KEY="unused"),
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    programs = tmp_path / "out" / "checkpoints" / "checkpoint_1" / "programs"
    (child,) = [
        program
        for program in (json.loads(path.read_text()) for path in programs.glob("*.json"))
        if program["iteration_found"] == 1
    ]
    assert child["metadata"]["llm_model"] == "claude-opus-5-6 (answered by claude-opus-5-5)"


def test_a_run_stopped_by_an_error_saves_its_checkpoint(tmp_path):
    """Iteration 2's turn finds no login and the run stops (ProviderOutage): it still
    saves checkpoint_1, so a resumed run does not redo iteration 1"""
    claude_bin, _ = claude(
        tmp_path, [{"events": ["two"], "result": rewrites(1)[0]}, {"events": ["not_logged_in"]}]
    )

    result, log_text = run(tmp_path, [claude_model(claude_bin)], 3)

    assert result.returncode == 78, result.stdout + result.stderr
    assert (tmp_path / "out" / "checkpoints" / "checkpoint_1").is_dir(), log_text


def test_a_worker_that_dies_stops_the_run(tmp_path):
    """Iteration 2's turn kills its worker: the pool is broken, so submitting iteration 3
    fails and the run stops with an error and its checkpoint instead of ending as if its
    iterations were done"""
    kill_worker = "kill -9 $(ps -o ppid= -p $PPID)"
    claude_bin, _ = claude(
        tmp_path,
        [{"events": ["two"], "result": rewrites(1)[0]}, {"events": [], "shell": kill_worker}],
    )

    result, log_text = run(tmp_path, [claude_model(claude_bin)], 3)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "Maximum iterations reached" not in log_text
    assert (tmp_path / "out" / "checkpoints" / "checkpoint_1").is_dir(), log_text
