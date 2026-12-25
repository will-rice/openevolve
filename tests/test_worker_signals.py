"""Worker processes under the controller's signal handlers, run for real.

openevolve-run installs its graceful-shutdown handler for SIGTERM and SIGINT before it
starts the process pool (controller.py), and forked workers inherit it. A worker must
still exit on SIGTERM, as a supervisor stopping the run's process group sends it, and
ignore SIGINT, whose shutdown the controller drives.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

# A controller that installs handlers as controller.py does, starts its pool, sends the
# worker SIGINT then SIGTERM, and prints the worker's exit code
CONTROLLER = """
import os, signal, sys
from openevolve.config import Config
from openevolve.database import ProgramDatabase
from openevolve.process_parallel import ProcessParallelController

config = Config()
config.database.in_memory = True
config.evaluator.parallel_evaluations = 1
controller = ProcessParallelController(config, sys.argv[1], ProgramDatabase(config.database))
signal.signal(signal.SIGINT, lambda signum, frame: None)
signal.signal(signal.SIGTERM, lambda signum, frame: None)
controller.start()
pid = controller.executor.submit(os.getpid).result()
(worker,) = controller.executor._processes.values()
os.kill(pid, signal.SIGINT)
assert controller.executor.submit(os.getpid).result() == pid
os.kill(pid, signal.SIGTERM)
worker.join(10)
print(worker.exitcode)
controller.stop()
"""


def test_a_worker_exits_on_sigterm_and_ignores_sigint(tmp_path):
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("def evaluate(program_path):\n    return {'combined_score': 0}\n")

    result = subprocess.run(
        [sys.executable, "-c", CONTROLLER, str(evaluator)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == "-15", result.stdout + result.stderr
