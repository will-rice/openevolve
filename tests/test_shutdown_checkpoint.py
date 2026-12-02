"""
A run stopped by a signal saves a checkpoint of its last iteration, so it resumes
there instead of redoing every iteration since the last checkpoint_interval.
"""

import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock

os.environ.setdefault("OPENAI_API_KEY", "test")

from openevolve.config import Config
from openevolve.controller import OpenEvolve
from openevolve.database import Program


class TestShutdownCheckpoint(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.program_file = os.path.join(self.test_dir, "initial_program.py")
        with open(self.program_file, "w") as f:
            f.write("x = 1\n")
        self.eval_file = os.path.join(self.test_dir, "evaluator.py")
        with open(self.eval_file, "w") as f:
            f.write("def evaluate(program_path):\n    return {'combined_score': 1.0}\n")
        self.output_dir = os.path.join(self.test_dir, "out")

    def tearDown(self):
        import shutil

        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _stopped_run(self, last_iteration):
        config = Config()
        config.checkpoint_interval = 10
        config.database.in_memory = True
        controller = OpenEvolve(
            initial_program_path=self.program_file,
            evaluation_file=self.eval_file,
            config=config,
            output_dir=self.output_dir,
        )
        controller.database.add(
            Program(id="p", code="x = 2\n", metrics={"combined_score": 1.0}),
            iteration=last_iteration,
        )
        controller.parallel_controller = MagicMock()
        controller.parallel_controller.run_evolution = AsyncMock(return_value=None)
        controller.parallel_controller.shutdown_event.is_set.return_value = True
        asyncio.run(controller._run_evolution_with_checkpoints(1, 100, None))
        return os.path.join(self.output_dir, "checkpoints")

    def test_a_stopped_run_saves_its_last_iteration(self):
        checkpoints = self._stopped_run(last_iteration=7)
        self.assertEqual(os.listdir(checkpoints), ["checkpoint_7"])
        self.assertTrue(
            os.path.exists(os.path.join(checkpoints, "checkpoint_7", "best_program.py"))
        )

    def test_a_run_stopped_before_any_iteration_saves_nothing(self):
        checkpoints = self._stopped_run(last_iteration=0)
        self.assertFalse(os.path.exists(checkpoints))


if __name__ == "__main__":
    unittest.main()
