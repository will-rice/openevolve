"""A codex model at its usage limit, or logged out, against a real process.

Each test's model runs tests/fake_codex_app_server.py as its `codex app-server`, which
replays responses recorded from codex-cli 0.172.0's app-server: the ErrorNotification
and failed turn/completed of a turn that met the usage limit (the error as the loop's
log quoted it on 2026-12-19 and 2026-11-24), and account/read's result without a login
(a real app-server started with an empty CODEX_HOME, 2026-12-23). The run tests start
`openevolve-run` itself, workers and all.
"""

import asyncio
import json
import os
import pickle
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from openevolve.cli import PROVIDER_OUTAGE_EXIT
from openevolve.config import LLMModelConfig
from openevolve.llm.base import ProviderOutage, UsageLimitError
from openevolve.llm.codex_app_server import CodexAppServerLLM, usage_limit_error

FAKE = Path(__file__).parent / "fake_codex_app_server.py"
REPO_ROOT = Path(__file__).parent.parent

# account/read's results: the recorded turn's login (pro plan), and no login
LOGGED_IN = {
    "account": {"type": "chatgpt", "email": "user@example.com", "planType": "pro"},
    "requiresOpenaiAuth": True,
}
LOGGED_OUT = {
    "account": None,
    "userId": None,
    "requiresOpenaiAuth": True,
    "workspaceRouting": None,
}
# The usage-limit messages as codex sent them: a reset on another day, and one on the
# same day (codex-rs/protocol/src/error.rs:1007-1018, rust-v0.172.0)
LIMIT_ANOTHER_DAY = (
    "You’ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase "
    "more credits or try again at Dec 21st, 2026 11:34 PM."
)
LIMIT_SAME_DAY = (
    "You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit "
    "https://chatgpt.com/settings/usage to purchase more credits or try again at 7:27 AM."
)
# A usage limit codex knows no reset for (error.rs:989-996)
LIMIT_NO_RESET = "You’ve hit your usage limit. Try again later."
# A diff every descendant of SEED takes, each a program of its own (n)
DIFF = "<<<<<<< SEARCH\ndef f():\n=======\ndef f():\n    # {n}\n>>>>>>> REPLACE"
REWRITE = "```python\n# EVOLVE-BLOCK-START\ndef f():\n    return 1\n# EVOLVE-BLOCK-END\n```"
SEED = "# EVOLVE-BLOCK-START\ndef f():\n    return 0\n# EVOLVE-BLOCK-END\n"
EVALUATOR = "def evaluate(program_path):\n    return {'combined_score': 0.5}\n"


def limit_turn(message):
    """The notifications of a turn that met the usage limit with `message`"""
    error = {
        "message": message,
        "codexErrorInfo": "usageLimitExceeded",
        "additionalDetails": None,
        "misalignment": None,
    }
    thread, turn = "01a2903c-06fa-7401-a163-d6bf0ddc35b3", "01a2903c-0706-77d3-b093-3cd74f0cb595"
    return [
        {
            "method": "error",
            "params": {"error": error, "willRetry": False, "threadId": thread, "turnId": turn},
        },
        {
            "method": "turn/completed",
            "params": {
                "threadId": thread,
                "turn": {"id": turn, "items": [], "status": "failed", "error": error},
            },
        },
    ]


def reply_turn(text):
    """The notifications of a turn that replied `text`"""
    return [
        {"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": text}}},
        {"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "completed"}}},
    ]


def codex(directory, name, account, turns):
    """A codex_bin that runs the stand-in with `account` and `turns`, and its turn log"""
    script = directory / f"{name}.json"
    script.write_text(json.dumps({"account": account, "turns": turns}))
    log = directory / f"{name}.turns"
    wrapper = directory / name
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} {FAKE} {script} {log} "$@"\n')
    wrapper.chmod(0o755)
    return wrapper, log


def turns(log):
    """When each turn the stand-in served started"""
    if not log.exists():
        return []
    return [json.loads(line)["started"] for line in log.read_text().splitlines()]


def reset_message(at):
    """LIMIT_SAME_DAY, or LIMIT_ANOTHER_DAY, with its reset at local time `at`"""
    clock = at.strftime("%I:%M %p").lstrip("0")
    if at.date() == datetime.now().date():
        return LIMIT_SAME_DAY.replace("7:27 AM", clock)
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(at.day % 10 if at.day not in (11, 12, 13) else 0, "th")
    return LIMIT_ANOTHER_DAY.replace(
        "Dec 21st, 2026 11:34 PM", f"{at:%b} {at.day}{suffix}, {at:%Y} {clock}"
    )


def generate(codex_bin, retries=1):
    """One call of a codex model that retries `retries` times"""
    llm = CodexAppServerLLM(
        LLMModelConfig(
            name="gpt-6.2-sol", codex_bin=str(codex_bin), retries=retries, retry_delay=0, timeout=30
        )
    )
    return asyncio.run(llm.generate("p"))


def test_a_usage_limit_raises_its_reset_after_one_turn(tmp_path):
    """Retrying meets the same limit: one turn, then the reset, a minute after the
    message's, which codex cuts to the minute"""
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [limit_turn(LIMIT_ANOTHER_DAY)])

    with pytest.raises(UsageLimitError) as raised:
        generate(codex_bin)

    assert len(turns(log)) == 1
    assert raised.value.resets_at == datetime(2026, 12, 21, 23, 35).astimezone()
    assert str(raised.value) == LIMIT_ANOTHER_DAY


def test_a_usage_limit_on_the_same_day_resets_today(tmp_path):
    codex_bin, _ = codex(tmp_path, "codex", LOGGED_IN, [limit_turn(LIMIT_SAME_DAY)])

    with pytest.raises(UsageLimitError) as raised:
        generate(codex_bin)

    today = datetime.now().date()
    assert (
        raised.value.resets_at == datetime(today.year, today.month, today.day, 7, 28).astimezone()
    )


def test_a_usage_limit_without_a_reset_names_none(tmp_path):
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [limit_turn(LIMIT_NO_RESET)])

    with pytest.raises(UsageLimitError) as raised:
        generate(codex_bin)

    assert len(turns(log)) == 1
    assert raised.value.resets_at is None


def test_an_error_codex_retries_keeps_the_turn(tmp_path):
    """An error notification with willRetry (recorded from codex on a dropped stream) is
    codex retrying the turn itself: the turn's reply still arrives, in the same turn"""
    reconnecting = {
        "method": "error",
        "params": {
            "error": {
                "message": "Reconnecting... 1/5",
                "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": None}},
                "additionalDetails": "stream disconnected before completion: Transport error: "
                "network error: error decoding response body",
                "misalignment": None,
            },
            "willRetry": True,
            "threadId": "01a1f433-001c-74a1-876a-1da4d9247211",
            "turnId": "01a1f433-0196-7e73-84b0-feb3e4fc72e6",
        },
    }
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [[reconnecting, *reply_turn(REWRITE)]])

    assert generate(codex_bin, retries=0) == REWRITE
    assert len(turns(log)) == 1


def test_a_same_day_reset_read_after_midnight_was_yesterdays():
    """Codex wrote "11:59 PM" before midnight; read after it, that was yesterday"""
    late = LIMIT_SAME_DAY.replace("7:27 AM", "11:59 PM")

    after_midnight = usage_limit_error(late, datetime(2026, 12, 23, 0, 0, 30))
    morning = usage_limit_error(LIMIT_SAME_DAY, datetime(2026, 12, 23, 0, 0, 30))

    assert after_midnight.resets_at == datetime(2026, 12, 23, 0, 0).astimezone()
    assert morning.resets_at == datetime(2026, 12, 23, 7, 28).astimezone()


def test_a_usage_limit_error_pickles_whole():
    error = usage_limit_error(LIMIT_ANOTHER_DAY, datetime(2026, 12, 19, 21, 36))

    copy = pickle.loads(pickle.dumps(error))

    assert (str(copy), copy.resets_at) == (LIMIT_ANOTHER_DAY, error.resets_at)


def test_no_login_is_an_outage_before_any_turn(tmp_path):
    codex_bin, log = codex(tmp_path, "codex", LOGGED_OUT, [reply_turn("unused")])

    with pytest.raises(ProviderOutage, match="not authenticated"):
        generate(codex_bin)

    assert turns(log) == []


def config_file(directory, models, probability, min_wait, probe, model_selection="weighted"):
    """A run's config: `models`, picked by `model_selection`, rewrites drawn with
    `probability`, and the usage-limit waits"""
    (directory / "seed.py").write_text(SEED)
    (directory / "evaluator.py").write_text(EVALUATOR)
    config = {
        "random_seed": 42,
        "full_rewrite_probability": probability,
        "database": {"num_islands": 1},
        "evaluator": {"parallel_evaluations": 1, "timeout": 60, "cascade_evaluation": False},
        "llm": {
            "retries": 1,
            "retry_delay": 0,
            "timeout": 30,
            "usage_limit_min_wait": min_wait,
            "usage_limit_probe": probe,
            "model_selection": model_selection,
            "models": models,
        },
    }
    (directory / "config.yaml").write_text(json.dumps(config))


def command(directory, iterations):
    """`openevolve-run` on `directory`'s config_file"""
    return [
        sys.executable,
        "-m",
        "openevolve.cli",
        str(directory / "seed.py"),
        str(directory / "evaluator.py"),
        "--config",
        str(directory / "config.yaml"),
        "--iterations",
        str(iterations),
        "--output",
        str(directory / "out"),
    ]


def run_log(directory):
    return "".join(path.read_text() for path in (directory / "out" / "logs").glob("*.log"))


def run(
    directory,
    models,
    iterations,
    probability=1.0,
    min_wait=60,
    probe=1800,
    model_selection="weighted",
):
    """Run `openevolve-run` with `models`, picked by `model_selection`, rewrites drawn
    with `probability`; its completed process and log"""
    config_file(directory, models, probability, min_wait, probe, model_selection)
    result = subprocess.run(
        command(directory, iterations),
        cwd=REPO_ROOT,
        env=dict(os.environ, OPENAI_API_KEY="unused"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    return result, run_log(directory)


def model(name, codex_bin, iterations, weight=1.0):
    return {
        "name": name,
        "provider": "codex_app_server",
        "codex_bin": str(codex_bin),
        "iterations": iterations,
        "weight": weight,
    }


def iteration_errors(log):
    return [line for line in log.splitlines() if "Iteration " in line and " error" in line]


def test_a_rewrite_no_model_serves_waits_for_the_reset(tmp_path):
    """The only model is at its limit until the end of this minute, and the run draws
    only rewrites: the iteration waits for the reset, then runs, and does not fail"""
    now = datetime.now().astimezone()
    codex_bin, log = codex(
        tmp_path, "codex", LOGGED_IN, [limit_turn(reset_message(now)), reply_turn(REWRITE)]
    )

    result, log_text = run(tmp_path, [model("gpt-6.2-sol", codex_bin, "full_rewrite")], 1)

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    started = turns(log)
    assert len(started) == 2
    reset = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    assert started[1] >= reset.timestamp()


def test_a_reset_already_past_waits_the_minimum(tmp_path):
    """A named reset already past does not spin: the model waits usage_limit_min_wait"""
    codex_bin, log = codex(
        tmp_path, "codex", LOGGED_IN, [limit_turn(LIMIT_ANOTHER_DAY), reply_turn(REWRITE)]
    )

    result, log_text = run(
        tmp_path, [model("gpt-6.2-sol", codex_bin, "full_rewrite")], 1, min_wait=3, probe=3600
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    started = turns(log)
    assert len(started) == 2
    assert started[1] - started[0] >= 3


@pytest.mark.parametrize("limit", [LIMIT_ANOTHER_DAY, LIMIT_NO_RESET], ids=["later", "unnamed"])
def test_a_limit_is_probed_after_usage_limit_probe(tmp_path, limit):
    """A reset named for tomorrow, or none, is probed after usage_limit_probe: a reset
    moves earlier, and bought credits end a limit, so the probe's turn may be served"""
    if limit == LIMIT_ANOTHER_DAY:
        limit = reset_message(datetime.now().astimezone() + timedelta(days=1))
    codex_bin, log = codex(tmp_path, "codex", LOGGED_IN, [limit_turn(limit), reply_turn(REWRITE)])

    result, log_text = run(
        tmp_path, [model("gpt-6.2-sol", codex_bin, "full_rewrite")], 1, min_wait=1, probe=3
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == []
    started = turns(log)
    assert len(started) == 2
    assert 3 <= started[1] - started[0] < 30


def test_rewrites_go_to_another_model_until_the_reset(tmp_path):
    """The model at its limit is drawn first, then not again before its reset"""
    tomorrow = datetime.now().astimezone() + timedelta(days=1)
    limited, limited_log = codex(
        tmp_path, "limited", LOGGED_IN, [limit_turn(reset_message(tomorrow))]
    )
    # A rewrite of its own each turn, so none is the parent it rewrites
    rewrites = [reply_turn(REWRITE.replace("return 1", f"return {n}")) for n in (1, 2, 3)]
    other, other_log = codex(tmp_path, "other", LOGGED_IN, rewrites)
    models = [
        model("gpt-6.2-sol", limited, "full_rewrite", weight=1000.0),
        model("gpt-6.1-sol", other, "full_rewrite", weight=1.0),
    ]

    result, log_text = run(tmp_path, models, 3)

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == [], log_text
    assert len(turns(limited_log)) == 1
    assert len(turns(other_log)) == 3


def test_a_rewrite_runs_as_a_diff_while_the_rewrite_model_is_limited(tmp_path):
    """With rewrites and diffs drawn, an iteration drawn as a rewrite while the rewrite
    model is at its limit runs as a diff instead of waiting"""
    tomorrow = datetime.now().astimezone() + timedelta(days=1)
    rewriter, rewriter_log = codex(
        tmp_path, "rewriter", LOGGED_IN, [limit_turn(reset_message(tomorrow))]
    )
    diffs = [reply_turn(DIFF.format(n=n)) for n in range(6)]
    differ, differ_log = codex(tmp_path, "differ", LOGGED_IN, diffs)
    models = [
        model("gpt-6.2-sol", rewriter, "full_rewrite"),
        model("deepseek-v4.1-flash", differ, "diff"),
    ]

    result, log_text = run(tmp_path, models, 6, probability=0.5)

    assert result.returncode == 0, result.stdout + result.stderr
    assert iteration_errors(log_text) == [], log_text
    assert len(turns(rewriter_log)) == 1
    assert len(turns(differ_log)) == 6
    assert "waits until" not in log_text


def test_sigterm_stops_a_run_whose_iteration_waits(tmp_path):
    """A run waiting for a reset stops on SIGTERM, its worker with it"""
    tomorrow = datetime.now().astimezone() + timedelta(days=1)
    codex_bin, _ = codex(tmp_path, "codex", LOGGED_IN, [limit_turn(reset_message(tomorrow))])
    config_file(tmp_path, [model("gpt-6.2-sol", codex_bin, "full_rewrite")], 1.0, 60, 3600)
    process = subprocess.Popen(
        command(tmp_path, 5),
        cwd=REPO_ROOT,
        env=dict(os.environ, OPENAI_API_KEY="unused"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while "waits until" not in (
            run_log(tmp_path) if (tmp_path / "out" / "logs").exists() else ""
        ):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.5)
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=60)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    time.sleep(1)
    with pytest.raises(ProcessLookupError):
        os.killpg(process.pid, 0)


def test_no_login_stops_the_run_once_and_loudly(tmp_path):
    codex_bin, log = codex(tmp_path, "codex", LOGGED_OUT, [reply_turn(REWRITE)])

    result, log_text = run(tmp_path, [model("gpt-6.2-sol", codex_bin, "full_rewrite")], 20)

    assert result.returncode == PROVIDER_OUTAGE_EXIT, result.stdout + result.stderr
    assert "Evolution complete!" not in result.stdout
    assert log_text.count("🛑") == 1
    assert "Iteration 2 " not in log_text
    assert turns(log) == []
