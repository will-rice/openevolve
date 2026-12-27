"""
Tests for prompt.previous_attempts="parent": a parent keeps its latest finished iterations
(Program.attempts) and "Previous Attempts" shows them in place of the island's top programs
"""

import http.server
import json
import os
import subprocess
import sys
import threading

import pytest

from openevolve.config import Config, LLMModelConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import FAILED_REASON_CHARS, evaluated_outcome, failed_outcome
from openevolve.prompt.sampler import PromptSampler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVALUATOR_CODE = """
def evaluate(program_path):
    return {"combined_score": 0.5}
"""


def test_a_parent_keeps_its_latest_attempts():
    config = Config()
    config.database.in_memory = True
    config.database.parent_attempts = 4
    db = ProgramDatabase(config.database)
    db.add(Program(id="parent", code="x = 1", metrics={"combined_score": 0.5}))

    for i in range(6):
        db.record_attempt("parent", {"changes": f"try {i}", "outcome": "Evaluation failed"})
    db.record_attempt("gone", {"changes": "lost", "outcome": "Evaluation failed"})

    assert [a["changes"] for a in db.get("parent").attempts] == [f"try {i}" for i in range(2, 6)]


def test_parent_attempts_need_structured_replies():
    config = Config()
    config.llm.models = [LLMModelConfig(name="text-model")]
    config.prompt.previous_attempts = "parent"
    with pytest.raises(ValueError, match="structured_output"):
        config.validate_evolution_mode()

    config.prompt.previous_attempts = "latest"
    with pytest.raises(ValueError, match="'top_programs' or 'parent'"):
        config.validate_evolution_mode()


def test_previous_attempts_shows_the_parents_attempts_newest_first():
    config = Config()
    sampler = PromptSampler(config.prompt)
    top = {
        "id": "top",
        "code": "def top_program(): pass",
        "metrics": {"combined_score": 0.9},
        "metadata": {},
    }

    prompt = sampler.build_prompt(
        current_program="x = 1",
        program_metrics={"combined_score": 0.5},
        previous_programs=[],
        top_programs=[top],
        parent_attempts=[
            {"changes": "older edit", "outcome": "Evaluation is identical to the parent's"},
            {"changes": "newer edit", "outcome": "Evaluated: combined_score=0.4000"},
        ],
    )

    history = prompt["user"].split("## Previous Attempts")[1].split("## Top Performing")[0]
    assert history.index("Attempt 2") < history.index("newer edit") < history.index("Attempt 1")
    assert "- Outcome: Evaluated: combined_score=0.4000" in history
    assert "- Outcome: Evaluation is identical to the parent's" in history
    assert "top_program" not in history


class _StructuredReplyHandler(http.server.BaseHTTPRequestHandler):
    """Answers each chat completion with a structured edit that leaves the score unchanged,
    keeping every request's prompt"""

    prompts: list = []

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.prompts.append(request["messages"][-1]["content"])
        n = len(self.prompts)
        reply = {
            "explanation": f"edit number {n}",
            "edits": [{"search": "    return 0", "replace": f"    return 0  # {n}"}],
        }
        body = json.dumps(
            {
                "id": f"chatcmpl-{n}",
                "object": "chat.completion",
                "created": 0,
                "model": "stub-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(reply)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_a_rejected_attempt_reaches_the_next_prompt_from_its_parent(tmp_path):
    """A run end to end: the first child builds the parent's score and is rejected, and the
    third iteration, from the same parent, shows what that attempt's program changed, not its
    reply's explanation, and its outcome. The
    controller submits its first num_workers * 2 iterations from one snapshot, so the
    second iteration's prompt predates the first's result"""
    server = http.server.HTTPServer(("127.0.0.1", 0), _StructuredReplyHandler)
    _StructuredReplyHandler.prompts = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        program_file = tmp_path / "initial_program.py"
        program_file.write_text(
            "# EVOLVE-BLOCK-START\ndef f():\n    return 0\n# EVOLVE-BLOCK-END\n"
        )
        eval_file = tmp_path / "evaluator.py"
        eval_file.write_text(EVALUATOR_CODE)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "llm:\n"
            f"  api_base: http://127.0.0.1:{server.server_port}/v1\n"
            "  primary_model: stub-model\n"
            "  structured_output: true\n"
            "  retries: 0\n"
            "  timeout: 30\n"
            "prompt:\n"
            "  previous_attempts: parent\n"
            "database:\n"
            "  num_islands: 1\n"
            "evaluator:\n"
            "  parallel_evaluations: 1\n"
            "reject_unchanged_metrics: true\n"
            "evaluation_retries: 0\n"
            "checkpoint_interval: 3\n"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "openevolve.cli",
                str(program_file),
                str(eval_file),
                "--config",
                str(config_file),
                "--iterations",
                "3",
                "--output",
                str(tmp_path / "out"),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "OPENAI_API_KEY": "test-key-for-unit-tests"},
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        server.shutdown()
        server.server_close()

    prompts = _StructuredReplyHandler.prompts
    assert len(prompts) == 3, result.stdout + result.stderr
    assert "edit number 1" not in prompts[0]
    history = prompts[2].split("## Previous Attempts")[1].split("## Top Performing")[0]
    assert "- Changes: Change 1: 'return 0' to 'return 0  # 1'" in history
    assert "edit number" not in history
    assert "- Outcome: Evaluation is identical to the parent's" in history
    # The checkpoint keeps which model made each attempt
    (checkpoint,) = (tmp_path / "out" / "checkpoints").glob("checkpoint_*")
    attempts = [
        attempt
        for path in (checkpoint / "programs").glob("*.json")
        for attempt in json.loads(path.read_text()).get("attempts", [])
    ]
    assert attempts and {attempt["model"] for attempt in attempts} == {"stub-model"}


COMPARING_EVALUATOR_CODE = """
from openevolve.evaluation_result import EvaluationResult

def evaluate(program_path):
    with open(program_path) as f:
        size = len(f.read())
    return EvaluationResult(metrics={"combined_score": size / 1000}, artifacts={"size": str(size)})

def compare(child_artifacts, parent_artifacts):
    return f"Its size went from {parent_artifacts['size']} to {child_artifacts['size']}."
"""


def test_an_evaluated_attempt_shows_the_evaluation_files_comparison(tmp_path):
    """A run end to end: each child's score differs from its parent's, so it is kept, and
    its outcome in the parent's attempts ends with what compare said of its artifacts
    against the parent's"""
    server = http.server.HTTPServer(("127.0.0.1", 0), _StructuredReplyHandler)
    _StructuredReplyHandler.prompts = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    initial = "# EVOLVE-BLOCK-START\ndef f():\n    return 0\n# EVOLVE-BLOCK-END\n"
    try:
        program_file = tmp_path / "initial_program.py"
        program_file.write_text(initial)
        eval_file = tmp_path / "evaluator.py"
        eval_file.write_text(COMPARING_EVALUATOR_CODE)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "llm:\n"
            f"  api_base: http://127.0.0.1:{server.server_port}/v1\n"
            "  primary_model: stub-model\n"
            "  structured_output: true\n"
            "  retries: 0\n"
            "  timeout: 30\n"
            "prompt:\n"
            "  previous_attempts: parent\n"
            "database:\n"
            "  num_islands: 1\n"
            "evaluator:\n"
            "  parallel_evaluations: 1\n"
            "checkpoint_interval: 2\n"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "openevolve.cli",
                str(program_file),
                str(eval_file),
                "--config",
                str(config_file),
                "--iterations",
                "2",
                "--output",
                str(tmp_path / "out"),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "OPENAI_API_KEY": "test-key-for-unit-tests"},
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        server.shutdown()
        server.server_close()

    (checkpoint,) = (tmp_path / "out" / "checkpoints").glob("checkpoint_*")
    outcomes = [
        attempt["outcome"]
        for path in (checkpoint / "programs").glob("*.json")
        for attempt in json.loads(path.read_text()).get("attempts", [])
    ]
    assert outcomes, result.stdout + result.stderr
    # The first child adds "  # 1" (5 characters) to the initial program
    expected = f"Its size went from {len(initial)} to {len(initial) + 5}."
    assert any(outcome.endswith(expected) for outcome in outcomes), outcomes


def test_an_evaluated_outcome_tells_a_tie_from_a_gain_at_full_precision():
    tie = evaluated_outcome(
        {"combined_score": 34.54823411896233, "qubits": 36.0},
        {"combined_score": 34.54823411896233, "qubits": 36.0},
        ["qubits"],
        "",
    )
    assert "Evaluated: combined_score=34.5482" in tie
    assert tie.endswith(
        "Its fitness, 34.54823411896233, is the same as its parent's, 34.54823411896233."
    )
    gain = evaluated_outcome({"combined_score": 34.5483}, {"combined_score": 34.5482}, [], "")
    assert gain.endswith("Its fitness, 34.5483, is above its parent's, 34.5482.")
    loss = evaluated_outcome({"combined_score": 1.0}, {"combined_score": 2.0}, [], "")
    assert "is below its parent's" in loss


def test_an_evaluated_outcome_ends_with_the_artifacts_comparison():
    outcome = evaluated_outcome(
        {"combined_score": 1.0}, {"combined_score": 2.0}, [], "Region a: 5 to 3."
    )
    assert outcome.endswith("is below its parent's, 2.0. Region a: 5 to 3.")


def test_a_failed_outcome_is_one_plain_line_cut_at_a_space():
    traceback = "\n".join(
        ["program.py exited 1: KeyError: 22", "Traceback (most recent call last):"]
        + [f'  File "/tmp/program.py", line {n}, in main' for n in range(40)]
    )
    assert failed_outcome({"failure": traceback}) == (
        "Evaluation failed: program.py exited 1: KeyError: 22"
    )
    assert failed_outcome({"stderr": b"\n  boom\nmore", "stdout": "ok"}) == (
        "Evaluation failed: boom; ok"
    )
    words = " ".join(["word"] * 200)
    long = failed_outcome({"failure": words})
    assert "\n" not in long and "```" not in long
    assert len(long.removeprefix("Evaluation failed: ")) <= FAILED_REASON_CHARS
    assert long.endswith(" word ...")
