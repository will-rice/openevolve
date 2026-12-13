"""
Tests for how far iterations are submitted ahead of the workers: a parent is sampled
when its iteration is submitted, so an iteration queued behind a busy worker would
run on the parent of an older database, missing a better program found meanwhile
"""

import asyncio
from concurrent.futures import Future

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController, SerializableResult


class ReadFuture(Future):
    """A finished iteration that notes when the controller reads its result."""

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.set_result(SerializableResult(error="test result"))

    def result(self, timeout=None):
        self.controller.unread -= 1
        return super().result(timeout)


class CountingController(ProcessParallelController):
    """Records, at each submission, how many submitted iterations are still unread."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unread = 0
        self.ahead = []
        self.islands = []

    def _submit_iteration(self, iteration, island_id=None):
        self.ahead.append(self.unread)
        self.islands.append(island_id)
        self.unread += 1
        return ReadFuture(self)


def test_one_worker_gets_each_iteration_after_the_last_one_is_read(tmp_path):
    config = Config()
    config.database.in_memory = True
    config.database.num_islands = 5
    config.evaluator.parallel_evaluations = 1
    database = ProgramDatabase(config.database)
    database.add(Program(id="seed", code="def f(): return 0", metrics={"combined_score": 0}))
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("def evaluate(program_path):\n    return {'combined_score': 0}\n")

    controller = CountingController(config, str(evaluator), database)
    controller.start()
    try:
        asyncio.run(controller.run_evolution(start_iteration=1, max_iterations=7))
    finally:
        controller.stop()

    assert controller.ahead == [0] * 7
    assert controller.islands == [0, 1, 2, 3, 4, 0, 1]
