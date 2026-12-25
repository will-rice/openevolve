"""A stand-in for `codex app-server` for tests: standard library only.

A test writes a wrapper as the model's codex_bin that runs
`fake_codex_app_server.py <script> <log> app-server`. It speaks the app-server's
newline-delimited JSON-RPC on stdin and stdout and answers each request with the
response a real app-server (codex-cli 0.172.0) sends, trimmed to the fields the
provider reads. <script> is JSON: {"account": account/read's result, "turns": a list
of turns, each the notifications that follow its turn/start's response, or
{"shell": a command it runs in its cwd first, as the model's shell would,
"notifications": those notifications}}. The n-th
turn/start over every process run with the same <log> gets turns[n], the last turn
once they run out; each turn/start appends {"started": its Unix time, "threadId": the
thread it starts in, "resumed": whether this process resumed that thread, "cwd": the
process's cwd, "listing": that directory's entries, "text": its input's text} to <log>
as a line of JSON, so a test sees how many turns ran, when, where, in which thread and
what each was sent. thread/resume takes the
thread thread/start makes, as a real app-server takes a thread whose rollout it kept.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# The id of the thread thread/start makes, as a real app-server answered it
THREAD = "01a2344f-bceb-7700-a533-05158d979502"


def main() -> None:
    """Answer stdin's requests until stdin closes."""
    script = json.loads(Path(sys.argv[1]).read_text())
    log = Path(sys.argv[2])
    resumed = False
    for line in sys.stdin:
        request = json.loads(line)
        method = request["method"]
        if method == "initialize":
            result = {"userAgent": "openevolve/0.172.0", "platformFamily": "unix"}
        elif method == "initialized":
            continue
        elif method == "account/read":
            result = script["account"]
        elif method == "thread/start":
            result = {"thread": {"id": THREAD}}
        elif method == "thread/resume":
            if request["params"]["threadId"] != THREAD:
                sys.exit(f"the stand-in has no thread {request['params']['threadId']}")
            resumed = True
            result = {"thread": {"id": THREAD}}
        elif method == "turn/start":
            turn = len(log.read_text().splitlines()) if log.exists() else 0
            with log.open("a") as turns:
                entry = {
                    "started": time.time(),
                    "threadId": request["params"]["threadId"],
                    "resumed": resumed,
                    "cwd": os.getcwd(),
                    "listing": sorted(os.listdir()),
                    "text": request["params"]["input"][0]["text"],
                }
                turns.write(json.dumps(entry) + "\n")
            in_progress = {"id": "01a2344f-bd6f-7193-a743-15d68d486b44", "status": "inProgress"}
            send({"id": request["id"], "result": {"turn": in_progress}})
            notifications = script["turns"][min(turn, len(script["turns"]) - 1)]
            if isinstance(notifications, dict):
                subprocess.run(notifications["shell"], shell=True, check=True)
                notifications = notifications["notifications"]
            for notification in notifications:
                send(notification)
            continue
        else:
            sys.exit(f"the stand-in has no response for {method}")
        send({"id": request["id"], "result": result})


def send(message: dict) -> None:
    print(json.dumps(message), flush=True)


if __name__ == "__main__":
    main()
