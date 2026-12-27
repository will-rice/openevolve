"""
Tests for the evaluation file's optional check(program_path, **evaluator_args)
"""

import os

from test_evaluator_args import EvaluatorArgsTestBase


class TestEvaluatorCheck(EvaluatorArgsTestBase):
    """check_program runs the evaluation file's optional check()"""

    def test_check_reads_the_program_with_evaluator_args(self):
        eval_file = self._write_eval_file(
            """
import os

seen = []

def evaluate(program_path, prefix=""):
    return {"score": 1.0}

def check(program_path, prefix=""):
    seen.append(program_path)
    with open(program_path) as f:
        code = f.read()
    return "" if "z" not in code else prefix + "undefined name 'z'"
"""
        )
        evaluator = self._create_evaluator(eval_file, evaluator_args={"prefix": "F821 "})
        self.assertEqual(evaluator.check_program("x = 1"), "")
        self.assertEqual(evaluator.check_program("x = z"), "F821 undefined name 'z'")
        seen = evaluator.evaluation_module.seen
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(path.endswith(".py") and not os.path.exists(path) for path in seen))

    def test_without_check_every_program_passes(self):
        eval_file = self._write_eval_file(
            """
def evaluate(program_path):
    return {"score": 1.0}
"""
        )
        evaluator = self._create_evaluator(eval_file)
        self.assertIsNone(evaluator.check_function)
        self.assertEqual(evaluator.check_program("x = z"), "")

    def test_check_without_the_evaluator_args_raises_at_startup(self):
        eval_file = self._write_eval_file(
            """
def evaluate(program_path, weight=1.0):
    return {"score": weight}

def check(program_path):
    return ""
"""
        )
        with self.assertRaisesRegex(ValueError, "'check'.*weight"):
            self._create_evaluator(eval_file, evaluator_args={"weight": 2.0})


class TestEvaluatorCompare(EvaluatorArgsTestBase):
    """compare_artifacts runs the evaluation file's optional compare()"""

    def test_compare_reads_the_child_and_parent_artifacts(self):
        eval_file = self._write_eval_file(
            """
def evaluate(program_path):
    return {"score": 1.0}

def compare(child_artifacts, parent_artifacts):
    return f"size {parent_artifacts['size']} to {child_artifacts['size']}"
"""
        )
        evaluator = self._create_evaluator(eval_file)
        self.assertEqual(evaluator.compare_artifacts({"size": "3"}, {"size": "5"}), "size 5 to 3")

    def test_without_compare_nothing_is_compared(self):
        eval_file = self._write_eval_file(
            """
def evaluate(program_path):
    return {"score": 1.0}
"""
        )
        evaluator = self._create_evaluator(eval_file)
        self.assertIsNone(evaluator.compare_function)
        self.assertEqual(evaluator.compare_artifacts({"size": "3"}, {"size": "5"}), "")
