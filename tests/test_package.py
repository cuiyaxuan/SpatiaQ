"""Package-level checks: every module imports and the CLI works."""
import importlib
import unittest

import spatiaq

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None

NEEDS_TORCH = {"models", "engine", "utils", "hybrid.model"}


class PackageTest(unittest.TestCase):
    def test_version(self):
        self.assertRegex(spatiaq.__version__, r"^\d+\.\d+\.\d+")

    def test_every_module_imports(self):
        for name in spatiaq.V10_MODULES + spatiaq.V11_MODULES:
            if torch is None and name in NEEDS_TORCH:
                continue
            with self.subTest(module=name):
                importlib.import_module(f"spatiaq.{name}")

    def test_cli_version(self):
        from spatiaq.cli import main

        with self.assertRaises(SystemExit) as ctx:
            main(["--version"])
        self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
