"""CPU-only launcher checks; retired variables must fail before Electron starts."""
import os
from pathlib import Path
import subprocess
import unittest


class RetiredEnvironmentTest(unittest.TestCase):
    def test_retired_variables_fail_even_when_empty(self):
        script = Path(__file__).resolve().with_name("start-electron.sh")
        retired = ("PM_RUNTIME_DIR", "PM_HALIDE_WORKER")
        for name in retired:
            for value in ("", "/missing/retired-resource"):
                with self.subTest(name=name, value=value):
                    env = {key: value for key, value in os.environ.items() if key not in retired}
                    env.update({"PM_AI_CPU": "1", name: value})
                    result = subprocess.run(
                        ["bash", str(script)], env=env, capture_output=True, text=True, check=False
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(f"{name} is retired", result.stderr)
                    self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
