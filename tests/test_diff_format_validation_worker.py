"""
Tests that the iteration worker rejects malformed, unapplied or no-op LLM
responses before evaluating a child program, and enforces EVOLVE-BLOCK regions
when configured.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve import process_parallel as process_parallel_module
from openevolve.config import Config, LLMModelConfig
from openevolve.database import Program
from openevolve.prompt.sampler import PromptSampler

PARENT_CODE = "x = 1\ny = 1"
VALID_BLOCK = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
EXTRA_SEPARATOR = "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n=======\n>>>>>>> REPLACE\n"
USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
MODEL = "test-model"


class _WorkerTestBase(unittest.TestCase):
    """Run _run_iteration_worker with mocked LLM, prompt sampler and evaluator"""

    parent_code = PARENT_CODE
    iteration = 3

    def setUp(self):
        self.config = Config()
        self.config.diff_based_evolution = True
        self.config.language = "python"  # set by the controller in real runs

        parent = Program(
            id="parent",
            code=self.parent_code,
            metrics={"combined_score": 0.5},
            metadata={"island": 0},
        )
        self.snapshot = {
            "programs": {"parent": parent.to_dict()},
            "artifacts": {},
            "islands": [["parent"]],
            "current_island": 0,
            "sampling_island": 0,
            "feature_dimensions": [],
        }

        self.evaluator = MagicMock()
        self.evaluator.evaluate_program = AsyncMock(return_value={"combined_score": 1.0})
        self.evaluator.get_pending_artifacts.return_value = None
        # The evaluation file defines no check()
        self.evaluator.check_program.return_value = ""

        self.sampler = MagicMock()
        self.sampler.build_prompt.return_value = {"system": "sys", "user": "usr"}
        self.models = [LLMModelConfig(name=MODEL)]

    def _run(self, llm_response, llm_error=None, usage=USAGE):
        self.llm_response = llm_response
        llm = MagicMock()
        llm.generate_with_context = AsyncMock(return_value=llm_response, side_effect=llm_error)
        llm.last_usage = usage
        llm.last_model = MODEL
        llm.last_answered_by = None
        llm.sample_index.return_value = 0
        # The iteration runs in the mode it drew: no model is at its usage limit
        llm.wait_for.side_effect = lambda kinds: kinds[0]
        llm.models_cfg = self.models
        self.llm = llm
        # Worker globals are only created in worker processes, hence create=True.
        with patch.multiple(
            process_parallel_module,
            create=True,
            _worker_config=self.config,
            _worker_llm_ensemble=llm,
            _worker_prompt_sampler=self.sampler,
            _worker_evaluator=self.evaluator,
        ):
            return process_parallel_module._run_iteration_worker(
                self.iteration, self.snapshot, "parent", []
            )

    def assert_rejected(self, result, message):
        self.assertIsNone(result.child_program_dict)
        self.assertIn(message, result.error)
        self.assertEqual(result.iteration, self.iteration)
        self.assertEqual(result.token_usage, USAGE)
        # Kept so failed iterations can be inspected (evolution_trace.include_failures)
        self.assertEqual(result.llm_response, self.llm_response)
        self.assertEqual(result.prompt, {"system": "sys", "user": "usr"})
        self.assertEqual(result.parent_id, "parent")
        self.evaluator.evaluate_program.assert_not_called()

    def evaluated_code(self):
        self.evaluator.evaluate_program.assert_called_once()
        return self.evaluator.evaluate_program.call_args.args[0]


class TestWorkerDiffFormatValidation(_WorkerTestBase):
    """Malformed SEARCH/REPLACE delimiters are rejected before evaluation"""

    def test_extra_separator_is_rejected_without_evaluation(self):
        result = self._run(EXTRA_SEPARATOR)
        self.assert_rejected(result, "Malformed SEARCH/REPLACE delimiter sequence")

    def test_malformed_later_block_rejects_whole_response(self):
        bad = EXTRA_SEPARATOR.replace("x", "y")
        result = self._run(VALID_BLOCK + bad)
        self.assert_rejected(result, "Malformed SEARCH/REPLACE delimiter sequence")

    def test_stray_marker_is_rejected_without_evaluation(self):
        result = self._run(VALID_BLOCK + "=======\n")
        self.assert_rejected(result, "Unmatched SEARCH/REPLACE delimiter")

    def test_rejected_with_changes_description_mode(self):
        # The changes-description path shares the same extraction step.
        self.config.prompt.programs_as_changes_description = True
        result = self._run(EXTRA_SEPARATOR)
        self.assert_rejected(result, "Malformed SEARCH/REPLACE delimiter sequence")

    def test_no_diffs_error_is_unchanged(self):
        result = self._run("I could not think of a change.")
        self.assert_rejected(result, "No valid diffs found in response")

    def test_valid_diff_is_applied_and_evaluated(self):
        result = self._run("Plan: bump x.\n" + VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["code"], "x = 2\ny = 1")
        self.assertEqual(result.child_program_dict["parent_id"], "parent")
        self.assertEqual(result.token_usage, USAGE)
        self.evaluator.evaluate_program.assert_called_once()
        self.assertEqual(self.evaluator.evaluate_program.call_args.args[0], "x = 2\ny = 1")

    def test_custom_diff_pattern_keeps_permissive_parsing(self):
        # Stricter validation applies only to the standard pattern; custom
        # patterns keep their previous behaviour.
        self.config.diff_pattern = r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE\n?"
        result = self._run(EXTRA_SEPARATOR)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["code"], "x = 2\n=======\ny = 1")
        self.evaluator.evaluate_program.assert_called_once()


class TestWorkerLLMFailures(_WorkerTestBase):
    """Failed LLM calls still say what was asked, for evolution_trace.include_failures"""

    def _assert_keeps_context(self, result, message):
        self.assertIsNone(result.child_program_dict)
        self.assertIn(message, result.error)
        self.assertEqual(result.prompt, {"system": "sys", "user": "usr"})
        self.assertEqual(result.parent_id, "parent")
        self.assertEqual(result.target_island, 0)
        self.assertEqual(result.evolution_mode, "diff")
        self.assertIsNone(result.llm_response)
        self.evaluator.evaluate_program.assert_not_called()

    def test_llm_exception(self):
        result = self._run(None, llm_error=RuntimeError("connection refused"))
        self._assert_keeps_context(result, "LLM generation failed: connection refused")
        self.assertIsNone(result.token_usage)

    def test_llm_returns_none(self):
        result = self._run(None)
        self._assert_keeps_context(result, "LLM returned None response")
        self.assertEqual(result.token_usage, USAGE)


class TestWorkerTruncatedResponse(_WorkerTestBase):
    """A response cut off at llm.max_tokens says so in the iteration error"""

    CUT_OFF = dict(USAGE, finish_reason="length")

    def test_cut_off_before_any_diff(self):
        result = self._run("Plan: first I will", usage=self.CUT_OFF)
        self.assertEqual(
            result.error,
            "No valid diffs found in response (response was cut off at llm.max_tokens)",
        )
        self.evaluator.evaluate_program.assert_not_called()

    def test_cut_off_inside_a_diff(self):
        result = self._run(VALID_BLOCK.replace(">>>>>>> REPLACE\n", ""), usage=self.CUT_OFF)
        self.assertIn("(response was cut off at llm.max_tokens)", result.error)
        self.evaluator.evaluate_program.assert_not_called()

    def test_complete_response_error_is_unchanged(self):
        result = self._run(
            "I could not think of a change.", usage=dict(USAGE, finish_reason="stop")
        )
        self.assertEqual(result.error, "No valid diffs found in response")


class TestWorkerRecordsModel(_WorkerTestBase):
    """Each program records the model that generated it (#381)"""

    def test_child_metadata_has_llm_model(self):
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metadata"]["llm_model"], MODEL)


class TestWorkerUnappliedDiffs(_WorkerTestBase):
    """Diffs that do not change the parent are reported, not evaluated (#346)"""

    def test_no_matching_search_block_is_rejected(self):
        response = "<<<<<<< SEARCH\nz = 1\n=======\nz = 2\n>>>>>>> REPLACE\n"
        result = self._run(response)
        self.assert_rejected(result, "None of the 1 SEARCH block(s) matched")

    def test_partial_match_applies_matching_blocks(self):
        response = VALID_BLOCK + "<<<<<<< SEARCH\nz = 1\n=======\nz = 2\n>>>>>>> REPLACE\n"
        with self.assertLogs(process_parallel_module.logger, level="WARNING") as logs:
            result = self._run(response)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertIn("only 1 of 2 SEARCH block(s) matched", "\n".join(logs.output))

    def test_diff_that_changes_nothing_is_rejected(self):
        response = "<<<<<<< SEARCH\nx = 1\n=======\nx = 1\n>>>>>>> REPLACE\n"
        result = self._run(response)
        self.assert_rejected(result, "Diff did not change the parent program")

    def test_trailing_whitespace_mismatch_still_applies(self):
        response = "<<<<<<< SEARCH\nx = 1   \n=======\nx = 2\n>>>>>>> REPLACE\n"
        result = self._run(response)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")

    def test_identical_full_rewrite_is_rejected(self):
        self.config.diff_based_evolution = False
        result = self._run(f"```python\n{PARENT_CODE}\n```")
        self.assert_rejected(result, "Rewrite is identical to the parent program")

    def test_changed_full_rewrite_is_evaluated(self):
        self.config.diff_based_evolution = False
        result = self._run("```python\nx = 5\ny = 1\n```")
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 5\ny = 1")


BLOCK_PARENT = (
    "import os\n"
    "# EVOLVE-BLOCK-START\n"
    "def solve():\n"
    "    return 1\n"
    "# EVOLVE-BLOCK-END\n"
    "def reward():\n"
    "    return 0"
)


def _diff(search, replace):
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


class TestWorkerEnforceEvolveBlocks(_WorkerTestBase):
    """enforce_evolve_blocks reverts edits outside EVOLVE-BLOCK regions (#106, #422)"""

    parent_code = BLOCK_PARENT

    def setUp(self):
        super().setUp()
        self.config.enforce_evolve_blocks = True

    def test_disabled_by_default(self):
        self.assertFalse(Config().enforce_evolve_blocks)

    def test_outside_edits_kept_when_disabled(self):
        self.config.enforce_evolve_blocks = False
        result = self._run(_diff("    return 0", "    return 999"))
        self.assertIsNone(result.error)
        self.assertIn("return 999", self.evaluated_code())

    def test_inside_edit_is_evaluated_unchanged(self):
        result = self._run(_diff("    return 1", "    return 2"))
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), BLOCK_PARENT.replace("return 1", "return 2"))

    def test_outside_edit_is_reverted_before_evaluation(self):
        response = _diff("    return 1", "    return 2") + _diff("    return 0", "    return 999")
        with self.assertLogs(process_parallel_module.logger, level="INFO") as logs:
            result = self._run(response)
        self.assertIsNone(result.error)
        expected = BLOCK_PARENT.replace("return 1", "return 2")
        self.assertEqual(self.evaluated_code(), expected)
        self.assertEqual(result.child_program_dict["code"], expected)
        self.assertIn("reverted edits outside the EVOLVE-BLOCK regions", "\n".join(logs.output))

    def test_only_outside_edits_are_sent_back_then_rejected(self):
        outside = _diff("    return 0", "    return 999")
        result = self._run(outside)
        self.assertIsNone(result.child_program_dict)
        self.assertIn("All edits were outside the EVOLVE-BLOCK regions", result.error)
        calls = self.llm.generate_with_context.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1].kwargs["messages"][1:],
            [
                {"role": "assistant", "content": outside},
                {
                    "role": "user",
                    "content": process_parallel_module.REPLY_RETRY_PROMPT.format(
                        problem=process_parallel_module.EDITS_OUTSIDE_BLOCKS.format(blocks="all"),
                        redo=process_parallel_module.CODE_CHECK_RETRY_DIFF.format(
                            changes_description=""
                        ),
                    ),
                },
            ],
        )
        self.evaluator.evaluate_program.assert_not_called()

    def test_an_inside_edit_after_outside_ones_is_kept(self):
        inside = _diff("    return 1", "    return 2")
        result = self._run(inside, llm_error=[_diff("    return 0", "    return 999"), inside])
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), BLOCK_PARENT.replace("return 1", "return 2"))

    def test_removed_marker_is_rejected(self):
        result = self._run(_diff("# EVOLVE-BLOCK-END", "# the end"))
        self.assert_rejected(result, "EVOLVE-BLOCK markers were changed or removed")

    def test_full_rewrite_is_not_enforced(self):
        # A rewrite is a free redesign: edits outside the blocks stay, markers may go
        self.config.diff_based_evolution = False
        rewrite = "import os, sys\ndef solve():\n    return 2\ndef reward():\n    return 999"
        result = self._run(f"```python\n{rewrite}\n```")
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), rewrite)

    def test_config_loads_from_dict(self):
        config = Config.from_dict({"enforce_evolve_blocks": True})
        self.assertTrue(config.enforce_evolve_blocks)
        self.assertTrue(config.to_dict()["enforce_evolve_blocks"])


class TestWorkerCountsEvaluatorUsage(_WorkerTestBase):
    """The evaluator's LLM feedback calls are added to the iteration's token usage"""

    def test_evaluator_usage_is_added(self):
        self.evaluator.llm_ensemble.take_usage.return_value = {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
            "calls": 2,
        }
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(
            result.token_usage,
            {"prompt_tokens": 16, "completion_tokens": 10, "total_tokens": 26, "calls": 3},
        )


if __name__ == "__main__":
    unittest.main()


class TestWorkerUnchangedMetrics(_WorkerTestBase):
    """reject_unchanged_metrics discards a child its evaluation cannot tell from its parent"""

    def test_equal_metrics_are_kept_by_default(self):
        self.evaluator.evaluate_program.return_value = {"combined_score": 0.5}
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metrics"], {"combined_score": 0.5})

    def test_equal_metrics_are_rejected_when_enabled(self):
        self.config.reject_unchanged_metrics = True
        self.evaluator.evaluate_program.return_value = {"combined_score": 0.5}
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.child_program_dict)
        self.assertIn("Evaluation is identical to the parent's", result.error)
        self.assertEqual(result.parent_id, "parent")
        self.assertEqual(result.llm_response, VALID_BLOCK)
        self.evaluator.get_pending_artifacts.assert_called_once()

    def test_changed_metrics_are_kept_when_enabled(self):
        self.config.reject_unchanged_metrics = True
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metrics"], {"combined_score": 1.0})

    def test_equal_metrics_are_sent_back_and_a_change_kept(self):
        self.config.reject_unchanged_metrics = True
        self.config.evaluation_retries = 1
        self.evaluator.evaluate_program.side_effect = [
            {"combined_score": 0.5},
            {"combined_score": 1.0},
        ]
        result = self._run(FIXED_BLOCK, llm_error=[VALID_BLOCK, FIXED_BLOCK])
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metrics"], {"combined_score": 1.0})
        messages = self.llm.generate_with_context.await_args.kwargs["messages"]
        self.assertEqual(
            messages[2],
            {
                "role": "user",
                "content": process_parallel_module.UNCHANGED_METRICS_RETRY_PROMPT.format(
                    metrics="combined_score=0.5000",
                    check="",
                    redo=process_parallel_module.CODE_CHECK_RETRY_DIFF.format(
                        changes_description=""
                    ),
                ),
            },
        )
        self.assertIn(
            "its metrics equal the parent's (combined_score=0.5000)", messages[2]["content"]
        )

    def test_a_turn_with_a_check_is_told_to_run_it_on_its_fix(self):
        self.config.reject_unchanged_metrics = True
        self.config.evaluation_retries = 1
        self.models = [LLMModelConfig(name=MODEL, turn_check="uv run qcc-try program.py")]
        self.evaluator.evaluate_program.side_effect = [
            {"combined_score": 0.5},
            {"combined_score": 1.0},
        ]
        self._run(FIXED_BLOCK, llm_error=[VALID_BLOCK, FIXED_BLOCK])
        retry = self.llm.generate_with_context.await_args.kwargs["messages"][2]["content"]
        self.assertIn(
            "Run `uv run qcc-try program.py` on the fixed program before you reply: it shows "
            "exactly what the evaluation will see.",
            retry,
        )

    def test_equal_metrics_after_the_retry_are_rejected(self):
        self.config.reject_unchanged_metrics = True
        self.config.evaluation_retries = 1
        self.evaluator.evaluate_program.return_value = {"combined_score": 0.5}
        result = self._run(VALID_BLOCK)
        self.assertIn("Evaluation is identical to the parent's", result.error)
        self.assertEqual(self.llm.generate_with_context.await_count, 2)


class TestWorkerFailedEvaluations(_WorkerTestBase):
    """reject_failed_evaluations discards a child whose evaluation failed"""

    def test_failed_evaluation_is_kept_by_default(self):
        self.evaluator.evaluate_program.return_value = {"error": 0.0}
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metrics"], {"error": 0.0})

    def test_failed_evaluation_is_rejected_when_enabled(self):
        self.config.reject_failed_evaluations = True
        self.evaluator.evaluate_program.return_value = {"error": 0.0}
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.child_program_dict)
        self.assertIn("Evaluation failed", result.error)
        self.assertEqual(result.parent_id, "parent")
        self.assertEqual(result.llm_response, VALID_BLOCK)

    def test_failure_is_reported_as_failed_not_unchanged(self):
        # A failed child of a failed parent has its parent's metrics; it is reported
        # as a failure, which is what it is
        self.config.reject_failed_evaluations = True
        self.config.reject_unchanged_metrics = True
        self.snapshot["programs"]["parent"]["metrics"] = {"error": 0.0}
        self.evaluator.evaluate_program.return_value = {"error": 0.0}
        result = self._run(VALID_BLOCK)
        self.assertIn("Evaluation failed", result.error)

    def test_scored_evaluation_is_kept_when_enabled(self):
        self.config.reject_failed_evaluations = True
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metrics"], {"combined_score": 1.0})


FIXED_BLOCK = "<<<<<<< SEARCH\nx = 1\n=======\nx = 3\n>>>>>>> REPLACE\n"
LINT = "child.py:1:1: F821 undefined name 'z'"


class TestWorkerCodeCheck(_WorkerTestBase):
    """A child failing the evaluation file's check() goes back to the same model"""

    def _run_replies(self, *replies):
        """Run one iteration whose LLM requests are answered by `replies` in order"""
        return self._run(replies[-1], llm_error=list(replies))

    def assert_retry_messages(self, messages, *replies):
        """The conversation is the prompt, then each failed reply and its check messages"""
        self.assertEqual(messages[0], {"role": "user", "content": "usr"})
        self.assertEqual(len(messages), 1 + 2 * len(replies))
        for index, reply in enumerate(replies):
            self.assertEqual(messages[1 + 2 * index], {"role": "assistant", "content": reply})
            retry = messages[2 + 2 * index]
            self.assertEqual(retry["role"], "user")
            self.assertIn(LINT, retry["content"])
            if self.config.diff_based_evolution:
                self.assertIn("original parent program", retry["content"])
            else:
                self.assertIn("Give the whole rewritten program again", retry["content"])

    def test_retries_default_to_one(self):
        self.assertEqual(Config().code_check_retries, 1)

    def test_negative_retries_are_rejected(self):
        with self.assertRaises(ValueError):
            Config.from_dict({"code_check_retries": -1})

    def test_passing_check_is_evaluated_after_one_request(self):
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.evaluator.check_program.assert_called_once_with("x = 2\ny = 1")
        self.assertEqual(self.llm.generate_with_context.await_count, 1)
        self.assertEqual(self.evaluated_code(), "x = 2\ny = 1")
        self.assertEqual(result.token_usage, USAGE)

    def test_failed_check_is_sent_back_in_the_same_conversation(self):
        self.evaluator.check_program.side_effect = [LINT, ""]
        result = self._run_replies(VALID_BLOCK, FIXED_BLOCK)
        self.assertIsNone(result.error)
        calls = self.llm.generate_with_context.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs["messages"], [{"role": "user", "content": "usr"}])
        self.assert_retry_messages(calls[1].kwargs["messages"], VALID_BLOCK)
        self.assertEqual(calls[1].kwargs["model_index"], calls[0].kwargs["model_index"])
        # The retry's edits apply to the parent, not to the failed child
        self.assertEqual(self.evaluated_code(), "x = 3\ny = 1")
        self.assertEqual(result.llm_response, FIXED_BLOCK)
        self.assertEqual(
            result.token_usage,
            {
                "prompt_tokens": 22,
                "completion_tokens": 14,
                "total_tokens": 36,
                "calls": 2,
                "finish_reason": None,
            },
        )

    def test_check_failing_every_retry_is_rejected(self):
        self.config.code_check_retries = 2
        self.evaluator.check_program.return_value = LINT
        result = self._run_replies(VALID_BLOCK, VALID_BLOCK, FIXED_BLOCK)
        self.assertIsNone(result.child_program_dict)
        self.assertEqual(result.error, f"Code check failed: {LINT}")
        self.assertEqual(result.llm_response, FIXED_BLOCK)
        self.assertEqual(result.token_usage["calls"], 3)
        self.assertEqual(self.evaluator.check_program.call_count, 3)
        self.assert_retry_messages(
            self.llm.generate_with_context.await_args.kwargs["messages"], VALID_BLOCK, VALID_BLOCK
        )
        self.evaluator.evaluate_program.assert_not_called()

    def test_zero_retries_reject_the_first_failure(self):
        self.config.code_check_retries = 0
        self.evaluator.check_program.return_value = LINT
        result = self._run(VALID_BLOCK)
        self.assert_rejected(result, f"Code check failed: {LINT}")
        self.assertEqual(self.llm.generate_with_context.await_count, 1)

    def test_full_rewrite_is_retried(self):
        self.config.diff_based_evolution = False
        first, fixed = "```python\nx = z\ny = 1\n```", "```python\nx = 5\ny = 1\n```"
        self.evaluator.check_program.side_effect = [LINT, ""]
        result = self._run_replies(first, fixed)
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), "x = 5\ny = 1")
        self.assert_retry_messages(
            self.llm.generate_with_context.await_args.kwargs["messages"], first
        )


SETS_PARENT = (
    "import os\n"
    "# EVOLVE-BLOCK-START MAIN\n"
    "main = 1\n"
    "# EVOLVE-BLOCK-END MAIN\n"
    "glue = 1\n"
    "# EVOLVE-BLOCK-START END\n"
    "end = 1\n"
    "# EVOLVE-BLOCK-END END"
)
EDIT_ALL = (
    _diff("main = 1", "main = 2") + _diff("end = 1", "end = 2") + _diff("glue = 1", "glue = 2")
)
MAIN_SENTENCE = (
    "This request may change only the code inside the EVOLVE-BLOCK regions named MAIN; "
    "changes anywhere else are discarded."
)


class TestWorkerEvolveBlockSets(_WorkerTestBase):
    """evolve_block_sets restricts each diff iteration to one drawn set of named blocks,
    and the prompt names the same set"""

    parent_code = SETS_PARENT

    def setUp(self):
        super().setUp()
        self.config.enforce_evolve_blocks = True
        self.config.evolve_block_sets = [["MAIN"], ["END"], ["MAIN", "END"]]
        self.sampler = PromptSampler(self.config.prompt)

    def test_prompt_and_enforcement_use_the_drawn_set(self):
        drawn = set()
        for iteration in range(12):
            with self.subTest(iteration=iteration):
                self.iteration = iteration
                self.evaluator.evaluate_program.reset_mock()
                result = self._run(EDIT_ALL)
                self.assertIsNone(result.error)
                editable = result.child_program_dict["metadata"]["editable_blocks"]
                self.assertEqual(
                    editable,
                    process_parallel_module._choose_editable_blocks(
                        self.config, iteration, "diff", SETS_PARENT
                    ),
                )
                drawn.add(tuple(editable))
                self.assertIn(
                    f"inside the EVOLVE-BLOCK regions named {' and '.join(editable)};",
                    result.prompt["user"],
                )
                expected = SETS_PARENT
                for name in editable:
                    expected = expected.replace(f"{name.lower()} = 1", f"{name.lower()} = 2")
                self.assertEqual(self.evaluated_code(), expected)
        self.assertEqual(drawn, {("MAIN",), ("END",), ("MAIN", "END")})

    def test_code_check_retry_keeps_the_drawn_set(self):
        self.config.evolve_block_sets = [["MAIN"]]
        self.evaluator.check_program.side_effect = ["lint error", ""]
        retry = _diff("main = 1", "main = 3") + _diff("end = 1", "end = 3")
        result = self._run(retry, llm_error=[EDIT_ALL, retry])
        self.assertIsNone(result.error)
        self.assertIn(MAIN_SENTENCE, result.prompt["user"])
        self.assertEqual(self.evaluated_code(), SETS_PARENT.replace("main = 1", "main = 3"))

    def test_evaluation_retry_keeps_the_drawn_set(self):
        self.config.evolve_block_sets = [["MAIN"]]
        self.config.evaluation_retries = 1
        self.evaluator.evaluate_program.side_effect = [{"error": 0.0}, {"combined_score": 1.0}]
        retry = _diff("main = 1", "main = 3") + _diff("end = 1", "end = 3")
        result = self._run(retry, llm_error=[EDIT_ALL, retry])
        self.assertIsNone(result.error)
        self.assertEqual(result.child_program_dict["metadata"]["editable_blocks"], ["MAIN"])
        self.assertEqual(
            self.evaluator.evaluate_program.call_args.args[0],
            SETS_PARENT.replace("main = 1", "main = 3"),
        )

    def test_edits_only_outside_the_set_are_rejected(self):
        self.config.evolve_block_sets = [["MAIN"]]
        result = self._run(_diff("end = 1", "end = 2"))
        self.assertIn(
            "All edits were outside the EVOLVE-BLOCK regions named ['MAIN']", result.error
        )
        # The rejection carries its set, for per-set outcomes in the failure trace
        self.assertEqual(result.editable_blocks, ["MAIN"])
        self.evaluator.evaluate_program.assert_not_called()

    def test_renamed_block_is_rejected(self):
        result = self._run(_diff("# EVOLVE-BLOCK-END END", "# EVOLVE-BLOCK-END TAIL"))
        self.assertIn("EVOLVE-BLOCK markers were changed or removed", result.error)
        self.evaluator.evaluate_program.assert_not_called()

    def test_parent_with_all_blocks_draws_from_all_sets(self):
        drawn = {
            tuple(
                process_parallel_module._choose_editable_blocks(self.config, i, "diff", SETS_PARENT)
            )
            for i in range(40)
        }
        self.assertEqual(drawn, {("MAIN",), ("END",), ("MAIN", "END")})

    def test_draws_only_sets_the_parent_fully_has(self):
        self.config.evolve_block_sets = [["MAIN"], ["MAIN", "TAIL"], ["TAIL"], ["END"]]
        drawn = {
            tuple(
                process_parallel_module._choose_editable_blocks(self.config, i, "diff", SETS_PARENT)
            )
            for i in range(40)
        }
        self.assertEqual(drawn, {("MAIN",), ("END",)})

    def test_parent_without_named_blocks_gets_unscoped_diffs(self):
        # e.g. a rewrite that dropped the block names
        unnamed = SETS_PARENT.replace(" MAIN\n", "\n").replace(" END\n", "\n")
        unnamed = unnamed.replace("# EVOLVE-BLOCK-END END", "# EVOLVE-BLOCK-END")
        self.assertNotIn("MAIN", unnamed)
        self.snapshot["programs"]["parent"]["code"] = unnamed
        result = self._run(EDIT_ALL)
        self.assertIsNone(result.error)
        self.assertIsNone(result.child_program_dict["metadata"]["editable_blocks"])
        self.assertIn(
            "features are valuable.\n\nYou MUST use the exact SEARCH/REPLACE",
            result.prompt["user"],
        )
        self.assertEqual(
            self.evaluated_code(),
            unnamed.replace("main = 1", "main = 2").replace("end = 1", "end = 2"),
        )

    def test_parent_without_any_blocks_gets_unscoped_diffs(self):
        self.snapshot["programs"]["parent"]["code"] = "main = 1\nend = 1"
        result = self._run(_diff("main = 1", "main = 2"))
        self.assertIsNone(result.error)
        self.assertIsNone(result.child_program_dict["metadata"]["editable_blocks"])
        self.assertEqual(self.evaluated_code(), "main = 2\nend = 1")

    def test_rewrite_with_malformed_markers_is_rejected(self):
        self.config.diff_based_evolution = False
        rewrite = "# EVOLVE-BLOCK-START MAIN\nmain = 9\n# EVOLVE-BLOCK-END END"
        result = self._run(f"```python\n{rewrite}\n```")
        self.assertIn("The rewrite's EVOLVE-BLOCK markers are malformed", result.error)
        self.evaluator.evaluate_program.assert_not_called()

    def test_full_rewrite_is_not_restricted(self):
        self.config.diff_based_evolution = False
        rewrite = "main = 9\nend = 9"
        result = self._run(f"```python\n{rewrite}\n```")
        self.assertIsNone(result.error)
        self.assertEqual(self.evaluated_code(), rewrite)
        self.assertIsNone(result.child_program_dict["metadata"]["editable_blocks"])
        self.assertNotIn("EVOLVE-BLOCK regions named", result.prompt["user"])

    def test_without_sets_every_block_is_editable_and_the_prompt_reads_as_before(self):
        self.config.evolve_block_sets = []
        result = self._run(EDIT_ALL)
        self.assertIsNone(result.error)
        self.assertIsNone(result.child_program_dict["metadata"]["editable_blocks"])
        self.assertEqual(
            self.evaluated_code(),
            SETS_PARENT.replace("main = 1", "main = 2").replace("end = 1", "end = 2"),
        )
        self.assertIn(
            "features are valuable.\n\nYou MUST use the exact SEARCH/REPLACE",
            result.prompt["user"],
        )

    def test_seeded_draw_is_reproducible(self):
        draws = [
            [
                process_parallel_module._choose_editable_blocks(self.config, i, "diff", SETS_PARENT)
                for i in range(20)
            ]
            for _ in range(2)
        ]
        self.assertEqual(draws[0], draws[1])
        self.config.random_seed = 7
        reseeded = [
            process_parallel_module._choose_editable_blocks(self.config, i, "diff", SETS_PARENT)
            for i in range(20)
        ]
        self.assertNotEqual(draws[0], reseeded)
        self.assertIsNone(
            process_parallel_module._choose_editable_blocks(
                self.config, 0, "full_rewrite", SETS_PARENT
            )
        )


class TestEditableBlocksPrompt(unittest.TestCase):
    """The {editable_blocks} placeholder in default and template_dir templates"""

    def test_structured_template_names_the_set(self):
        user = PromptSampler(Config().prompt).build_prompt(
            current_program="x = 1",
            structured_output=True,
            editable_blocks=["A", "B", "C"],
        )["user"]
        self.assertIn(
            "This request may change only the code inside the EVOLVE-BLOCK regions named "
            "A, B and C; changes anywhere else are discarded.",
            user,
        )

    def test_template_dir_without_placeholder(self):
        with tempfile.TemporaryDirectory() as template_dir:
            Path(template_dir, "diff_user.txt").write_text("Improve:\n{current_program}\n")
            config = Config()
            config.prompt.template_dir = template_dir
            user = PromptSampler(config.prompt).build_prompt(
                current_program="x = 1", editable_blocks=["MAIN"]
            )["user"]
        self.assertEqual(user, "Improve:\nx = 1\n")

    def test_template_dir_with_placeholder(self):
        with tempfile.TemporaryDirectory() as template_dir:
            Path(template_dir, "diff_user.txt").write_text("{editable_blocks}|{current_program}")
            config = Config()
            config.prompt.template_dir = template_dir
            sampler = PromptSampler(config.prompt)
            with_set = sampler.build_prompt(current_program="x", editable_blocks=["MAIN"])
            without = sampler.build_prompt(current_program="x")
        self.assertEqual(with_set["user"], f"{MAIN_SENTENCE}|x")
        self.assertEqual(without["user"], "|x")


class TestEvolveBlockSetsConfig(unittest.TestCase):
    def test_default_is_empty(self):
        self.assertEqual(Config().evolve_block_sets, [])

    def test_loads_with_enforcement(self):
        config = Config.from_dict(
            {"enforce_evolve_blocks": True, "evolve_block_sets": [["MAIN"], ["MAIN", "END"]]}
        )
        self.assertEqual(config.evolve_block_sets, [["MAIN"], ["MAIN", "END"]])

    def test_invalid_configs_are_rejected(self):
        for case, config_dict in {
            "no enforcement": {"evolve_block_sets": [["MAIN"]]},
            "no diffs": {
                "enforce_evolve_blocks": True,
                "diff_based_evolution": False,
                "evolve_block_sets": [["MAIN"]],
            },
            "empty set": {"enforce_evolve_blocks": True, "evolve_block_sets": [[]]},
            "bad name": {"enforce_evolve_blocks": True, "evolve_block_sets": [["MAIN END"]]},
        }.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, "evolve_block_sets"):
                    Config.from_dict(config_dict)


FAILED = {"error": 0.0}
TRACEBACK = "TypeError: 'NoneType' object is not iterable"


class TestWorkerEvaluationRetry(_WorkerTestBase):
    """A child whose evaluation failed goes back to the same model with its error"""

    def setUp(self):
        super().setUp()
        self.config.evaluation_retries = 1
        # The retry renders artifacts the way the prompt sampler does
        self.sampler._render_artifacts = PromptSampler(self.config.prompt)._render_artifacts
        self.evaluator.evaluate_program.side_effect = [FAILED, {"combined_score": 1.0}]
        self.evaluator.get_pending_artifacts.side_effect = [{"stderr": TRACEBACK}, None]

    def test_retries_default_to_zero(self):
        self.assertEqual(Config().evaluation_retries, 0)
        with self.assertRaises(ValueError):
            Config.from_dict({"evaluation_retries": -1})
        with self.assertRaises(ValueError):
            Config.from_dict({"evaluation_retries": True})

    def test_zero_retries_evaluate_once(self):
        self.config.evaluation_retries = 0
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(self.llm.generate_with_context.await_count, 1)
        self.assertEqual(self.evaluator.evaluate_program.await_count, 1)
        self.assertEqual(result.child_program_dict["metrics"], FAILED)

    def test_failed_evaluation_is_sent_back_and_the_fix_kept(self):
        result = self._run(FIXED_BLOCK, llm_error=[VALID_BLOCK, FIXED_BLOCK])
        self.assertIsNone(result.error)
        calls = self.llm.generate_with_context.await_args_list
        self.assertEqual(len(calls), 2)
        messages = calls[1].kwargs["messages"]
        self.assertEqual(
            messages[:2],
            [
                {"role": "user", "content": "usr"},
                {"role": "assistant", "content": VALID_BLOCK},
            ],
        )
        self.assertEqual(
            messages[2],
            {
                "role": "user",
                "content": process_parallel_module.EVALUATION_RETRY_PROMPT.format(
                    error=PromptSampler(self.config.prompt)._render_artifacts(
                        {"stderr": TRACEBACK}
                    ),
                    keep=process_parallel_module.EVALUATION_RETRY_KEEP,
                    check="",
                    redo=process_parallel_module.CODE_CHECK_RETRY_DIFF.format(
                        changes_description=""
                    ),
                ),
            },
        )
        self.assertIn(TRACEBACK, messages[2]["content"])
        evaluations = self.evaluator.evaluate_program.await_args_list
        self.assertEqual([call.args[0] for call in evaluations], ["x = 2\ny = 1", "x = 3\ny = 1"])
        # Each evaluation has its own id, and the kept child is the second
        first_id, second_id = (call.args[1] for call in evaluations)
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(result.child_program_dict["id"], second_id)
        self.assertEqual(result.child_program_dict["code"], "x = 3\ny = 1")
        self.assertEqual(result.child_program_dict["metrics"], {"combined_score": 1.0})
        # The failed first child's artifacts are not the kept child's
        self.assertIsNone(result.artifacts)
        self.assertEqual(result.llm_response, FIXED_BLOCK)
        self.assertEqual(result.token_usage["calls"], 2)
        self.assertEqual(result.token_usage["total_tokens"], 36)

    def test_failed_evaluation_without_artifacts_says_only_that(self):
        self.evaluator.get_pending_artifacts.side_effect = [None, None]
        self._run(FIXED_BLOCK, llm_error=[VALID_BLOCK, FIXED_BLOCK])
        retry = self.llm.generate_with_context.await_args.kwargs["messages"][2]["content"]
        self.assertTrue(
            retry.startswith("The program your reply produced failed its evaluation.\n\n")
        )

    def test_failing_every_retry_is_rejected_as_today(self):
        self.config.reject_failed_evaluations = True
        self.evaluator.evaluate_program.side_effect = [FAILED, FAILED]
        self.evaluator.get_pending_artifacts.side_effect = [{"stderr": TRACEBACK}] * 2
        result = self._run(FIXED_BLOCK, llm_error=[VALID_BLOCK, FIXED_BLOCK])
        self.assertIsNone(result.child_program_dict)
        self.assertEqual(result.error, "Evaluation failed")
        self.assertEqual(self.evaluator.evaluate_program.await_count, 2)
        self.assertEqual(self.llm.generate_with_context.await_count, 2)

    def test_scored_child_is_not_retried(self):
        self.evaluator.evaluate_program.side_effect = [{"combined_score": 0.1}]
        self.evaluator.get_pending_artifacts.side_effect = [None]
        result = self._run(VALID_BLOCK)
        self.assertIsNone(result.error)
        self.assertEqual(self.llm.generate_with_context.await_count, 1)

    def test_code_check_and_evaluation_retries_are_counted_apart(self):
        self.evaluator.check_program.side_effect = [LINT, "", ""]
        third = "<<<<<<< SEARCH\nx = 1\n=======\nx = 4\n>>>>>>> REPLACE\n"
        result = self._run(third, llm_error=[VALID_BLOCK, FIXED_BLOCK, third])
        self.assertIsNone(result.error)
        messages = self.llm.generate_with_context.await_args.kwargs["messages"]
        self.assertEqual(len(messages), 5)
        self.assertIn(LINT, messages[2]["content"])
        self.assertIn(TRACEBACK, messages[4]["content"])
        self.assertEqual(result.child_program_dict["code"], "x = 4\ny = 1")
        self.assertEqual(result.token_usage["calls"], 3)


class TestWorkerRewriteRequest(_WorkerTestBase):
    """A full rewrite's requests carry llm.rewrite_reasoning_effort and rewrite_timeout"""

    REWRITE = "```python\nx = 5\ny = 1\n```"

    def setUp(self):
        super().setUp()
        self.config.llm.rewrite_reasoning_effort = "xhigh"
        self.config.llm.rewrite_timeout = 7200

    def test_a_rewrite_asks_with_its_own_effort_and_timeout(self):
        self.config.diff_based_evolution = False
        self._run(self.REWRITE)
        kwargs = self.llm.generate_with_context.await_args.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "xhigh")
        self.assertEqual(kwargs["timeout"], 7200)

    def test_each_iteration_draws_a_model_for_its_kind(self):
        self.config.diff_based_evolution = False
        self._run(self.REWRITE)
        self.llm.sample_index.assert_called_once_with("full_rewrite", None)

    def test_a_model_without_a_user_template_gets_its_kinds(self):
        self._run(VALID_BLOCK)
        self.assertIsNone(self.sampler.build_prompt.call_args.kwargs["template_key"])

    def test_a_models_user_template_replaces_its_kinds(self):
        self.models = [LLMModelConfig(name=MODEL, user_template="api_diff_user")]
        self._run(VALID_BLOCK)
        self.assertEqual(
            self.sampler.build_prompt.call_args.kwargs["template_key"], "api_diff_user"
        )

    def test_a_diff_asks_with_the_models(self):
        self._run(VALID_BLOCK)
        self.llm.sample_index.assert_called_once_with("diff", None)
        kwargs = self.llm.generate_with_context.await_args.kwargs
        self.assertNotIn("reasoning_effort", kwargs)
        self.assertNotIn("timeout", kwargs)

    def test_unset_they_are_the_models(self):
        self.assertIsNone(Config().llm.rewrite_reasoning_effort)
        self.assertIsNone(Config().llm.rewrite_timeout)
