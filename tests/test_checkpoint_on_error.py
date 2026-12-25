"""
Tests for interval checkpoints on iterations that end in an error: every completed
iteration counts toward checkpoint_interval, so a run whose iterations are mostly
rejected still saves its iteration count and its parents' attempts
"""

import asyncio
from concurrent.futures import Future

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController, SerializableResult


class RejectingController(ProcessParallelController):
    """Every iteration comes back as the worker's rejection of its child."""

    def _submit_iteration(self, iteration, island_id=None):
        future = Future()
        future.set_result(
            SerializableResult(
                error="Evaluation is identical to the parent's",
                parent_id="seed",
                iteration=iteration,
            )
        )
        return future


def test_an_iteration_that_ends_in_an_error_reaches_its_interval_checkpoint(tmp_path):
    config = Config()
    config.database.in_memory = True
    config.checkpoint_interval = 2
    config.checkpoint_on_improvement = False
    database = ProgramDatabase(config.database)
    database.add(Program(id="seed", code="def f(): return 0", metrics={"combined_score": 0}))
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("def evaluate(program_path):\n    return {'combined_score': 0}\n")
    checkpoints = []

    controller = RejectingController(config, str(evaluator), database)
    controller.start()
    try:
        asyncio.run(
            controller.run_evolution(
                start_iteration=1,
                max_iterations=4,
                target_score=None,
                checkpoint_callback=checkpoints.append,
            )
        )
    finally:
        controller.stop()

    assert checkpoints == [2, 4]


def test_a_rejected_iteration_is_the_last_iteration_a_stop_checkpoint_saves(tmp_path):
    """A stopped run saves checkpoint_<database.last_iteration> and resumes after it
    (controller.py's shutdown path), so a rejected iteration must advance it: with it
    left at the last admitted child, a stop saved checkpoint_5 under an earlier
    checkpoint_10, and a run that admitted none saved nothing and started afresh"""
    config = Config()
    config.database.in_memory = True
    config.checkpoint_interval = 10
    config.checkpoint_on_improvement = False
    database = ProgramDatabase(config.database)
    database.add(Program(id="seed", code="def f(): return 0", metrics={"combined_score": 0}))
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("def evaluate(program_path):\n    return {'combined_score': 0}\n")

    controller = RejectingController(config, str(evaluator), database)
    controller.start()
    try:
        asyncio.run(
            controller.run_evolution(
                start_iteration=1,
                max_iterations=3,
                target_score=None,
                checkpoint_callback=None,
            )
        )
    finally:
        controller.stop()

    assert database.last_iteration == 3
