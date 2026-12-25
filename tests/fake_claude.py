"""A stand-in for the `claude` CLI for tests: standard library only.

A test writes a wrapper as the model's claude_bin that runs
`fake_claude.py <script> <log> <claude's arguments>`. It reads stream-json user messages
on stdin, as `claude -p --input-format stream-json` does, and answers each with the
events of a turn. <script> is JSON: {"turns": a list of turns, each {"events": names of
recorded turns in fake_claude_events.json, whose events it writes in order,
optionally "shell": a command it runs in its cwd first, as the model's shell would, and
optionally "result": the text its result events carry in place of the recorded one, and
optionally "structured_output": the object they carry in place of the recorded one}}.
The n-th user message over every process run with the same <log> gets turns[n], the
last turn once they run out. Each message appends to <log> a line of JSON with the
arguments, the cwd, its listing, the message's text and its Unix time, so a test sees
what each turn was sent and where.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

EVENTS = json.loads((Path(__file__).parent / "fake_claude_events.json").read_text())


def main() -> None:
    """Answer stdin's user messages until stdin closes."""
    script = json.loads(Path(sys.argv[1]).read_text())
    log = Path(sys.argv[2])
    for line in sys.stdin:
        message = json.loads(line)
        n = len(log.read_text().splitlines()) if log.exists() else 0
        with log.open("a") as turns:
            entry = {
                "argv": sys.argv[3:],
                "cwd": os.getcwd(),
                "listing": sorted(os.listdir()),
                "text": message["message"]["content"],
                "started": time.time(),
            }
            turns.write(json.dumps(entry) + "\n")
        turn = script["turns"][min(n, len(script["turns"]) - 1)]
        if "shell" in turn:
            subprocess.run(turn["shell"], shell=True, check=True)
        for name in turn["events"]:
            for event in EVENTS[name]:
                if event["type"] == "result" and "result" in turn:
                    event = dict(event, result=turn["result"])
                if event["type"] == "result" and "structured_output" in turn:
                    event = dict(event, structured_output=turn["structured_output"])
                print(json.dumps(event), flush=True)


if __name__ == "__main__":
    main()
