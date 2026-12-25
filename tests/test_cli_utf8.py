"""Exercise CLI text pipes with real processes under a non-UTF-8 locale."""

import os
import subprocess
import sys
import unittest

CHECK_CLI = r"""
import json
import locale
import sys
import time
from unittest.mock import patch

if locale.getpreferredencoding(False).lower().replace('-', '') == 'utf8':
    sys.exit(77)

text = chr(0x4E2D) + chr(0x6587) + chr(0x1F9EA)
write_text = 'import sys; sys.stdout.buffer.write(' + repr(text.encode('utf-8')) + ')'
command = [sys.executable, '-c', write_text]
case = sys.argv[1]

if case in ('claude_output', 'claude_input'):
    import asyncio
    import os
    import tempfile
    from openevolve.config import LLMModelConfig
    from openevolve.llm.claude_code import ClaudeCodeLLM
    # A `claude` whose turn's result is the text, or the message it read
    reply = repr(text) if case == 'claude_output' else 'message["message"]["content"]'
    stand_in = (
        'import json, sys\n'
        'message = json.loads(sys.stdin.buffer.readline())\n'
        f'result = {{"type": "result", "is_error": False, "result": {reply}, '
        '"num_turns": 1, "duration_ms": 1, "session_id": "b4e659f3-8586-4074-8458-bfcee0574ec3", '
        '"modelUsage": {"claude-haiku-5-5": {"outputTokens": 1}}}\n'
        'sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False) + chr(10)).encode())\n'
    )
    with tempfile.TemporaryDirectory() as directory:
        claude = os.path.join(directory, 'claude')
        with open(claude, 'w', encoding='utf-8') as wrapper:
            wrapper.write(f'#!{sys.executable}\n{stand_in}')
        os.chmod(claude, 0o755)
        model = ClaudeCodeLLM(LLMModelConfig(claude_bin=claude, retries=0, timeout=5))
        result = asyncio.run(model.generate(text))
elif case == 'copilot_output':
    from openevolve.llm.copilot_cli import CopilotCLILLM
    result = CopilotCLILLM()._run_cli(command, timeout=5)
else:
    from openevolve.llm.codex_app_server import CodexAppServerLLM
    payload = {'method': 'example', 'params': {'text': text}}
    wire = (json.dumps(payload, ensure_ascii=False) + chr(10)).encode('utf-8')
    command = [sys.executable, '-c', 'import sys; sys.stdout.buffer.write(' + repr(wire) + ')']
    model = CodexAppServerLLM()
    with patch.object(model, '_build_command', return_value=command):
        session = model._start_session(None)
    try:
        message = session.next_message(time.monotonic() + 5)
        assert message['method'] == 'example'
        result = message['params']['text']
    finally:
        session.close()

assert result == text, (ascii(result), ascii(text))
"""


class TestCliUtf8(unittest.TestCase):
    def _check_cli(self, case):
        env = dict(os.environ, LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
        result = subprocess.run(
            [sys.executable, "-c", CHECK_CLI, case],
            capture_output=True,
            encoding="utf-8",
            timeout=15,
            env=env,
        )
        if result.returncode == 77:
            self.skipTest("This platform retains a UTF-8 default locale")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_claude_reads_utf8_output(self):
        self._check_cli("claude_output")

    def test_claude_sends_utf8_stdin(self):
        self._check_cli("claude_input")

    def test_copilot_reads_utf8_output(self):
        self._check_cli("copilot_output")

    def test_codex_reads_utf8_jsonl(self):
        self._check_cli("codex_output")


if __name__ == "__main__":
    unittest.main()
