"""Every place that installs ruff for linting pins the same version: CI's lint job, the
local CI runner's lint job, and pyproject's dev and all extras. So a ruff release can't
fail every PR at once, and a local `ruff check .` agrees with CI."""

import re
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALLERS = [REPO_ROOT / ".github/workflows/ci.yml", REPO_ROOT / "scripts/ci/install.sh"]


def ruff_specs(text):
    """Each ruff requirement in ``text``, as written after ``ruff``."""
    return re.findall(r"(?<![\w-])ruff(?![\w-])([^\s\"',]*)", text)


class RuffPinTests(unittest.TestCase):
    def test_every_lint_install_pins_the_dev_extras_ruff(self):
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        dev = [spec for req in extras["dev"] for spec in ruff_specs(req)]
        self.assertEqual(len(dev), 1, "the dev extra lists ruff once")
        pin = dev[0]
        self.assertRegex(pin, r"^==\d+\.\d+\.\d+$", "the dev extra pins one exact ruff")
        self.assertEqual([spec for req in extras["all"] for spec in ruff_specs(req)], [pin])
        for path in INSTALLERS:
            installs = [line for line in path.read_text().splitlines()
                        if "pip install" in line and ruff_specs(line)]
            self.assertTrue(installs, f"{path.name} installs no ruff")
            for line in installs:
                self.assertEqual(ruff_specs(line), [pin], f"{path.name}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
