"""The engine install on Kaggle retries a stalled download instead of failing the whole job."""

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloud.common import install_engine


class Runner:
    """Records commands; the package install fails as told, everything else succeeds."""

    def __init__(self, failures):
        self.failures, self.commands = list(failures), []

    def __call__(self, command, check, timeout):
        self.commands.append((command, timeout))
        if "install" in command and "vllm==1" in command and self.failures:
            raise self.failures.pop(0)


class InstallTests(unittest.TestCase):
    def test_a_stalled_download_is_tried_again(self):
        run = Runner([subprocess.TimeoutExpired("uv", 900), subprocess.CalledProcessError(1, "uv")])
        self.assertEqual(install_engine("/tmp/e", ["vllm==1"], attempts=3, seconds=900, run=run), 3)
        installs = [command for command, _ in run.commands if "vllm==1" in command]
        self.assertEqual(len(installs), 3)
        self.assertIn("/tmp/e/bin/python", installs[0])
        self.assertTrue(all(timeout == 900 for _, timeout in run.commands))

    def test_the_last_failure_is_raised(self):
        run = Runner([subprocess.TimeoutExpired("uv", 9)] * 2)
        with self.assertRaises(subprocess.TimeoutExpired):
            install_engine("/tmp/e", ["vllm==1"], attempts=2, seconds=9, run=run)

    def test_a_quick_install_runs_once(self):
        run = Runner([])
        self.assertEqual(install_engine("/tmp/e", ["vllm==1"], run=run), 1)
        self.assertEqual(sum("vllm==1" in command for command, _ in run.commands), 1)


if __name__ == "__main__":
    unittest.main()
