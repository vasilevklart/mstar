"""Install hints name a distribution we publish and extras it defines.

The import package is ``mstar``, but the distribution is ``mstar-ai``: the bare name on
PyPI is another project (pyproject.toml), so a hint that puts an extra on it installs
that project instead.
"""

import re
import subprocess
import tomllib
import unittest
from pathlib import Path

from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[2]


def published() -> dict[str, set[str]]:
    """Each distribution's extras: mstar-ai and the alias packages that forward to it."""
    projects = [REPO_ROOT / "pyproject.toml", *sorted(REPO_ROOT.glob("packaging/aliases/*/pyproject.toml"))]
    extras = {}
    for path in projects:
        project = tomllib.loads(path.read_text())["project"]
        extras[project["name"]] = {canonicalize_name(extra) for extra in project.get("optional-dependencies", {})}
    return extras


class InstallHintTests(unittest.TestCase):
    def setUp(self):
        self.extras = published()
        names = "|".join(sorted(map(re.escape, self.extras), key=len, reverse=True))
        extra = r"[\w.-]+"
        self.hint = re.compile(rf"(?<![\w.-])({names}|mstar)\[\s*({extra}(?:\s*,\s*{extra})*)\s*\]")

    def invalid_hints(self, line):
        for name, asked in self.hint.findall(line):
            declared = self.extras.get(name, set())
            if any(canonicalize_name(extra.strip()) not in declared for extra in asked.split(",")):
                yield f"{name}[{asked}]"

    def test_quoted_comma_and_space_extras(self):
        for dist in self.extras:
            with self.subTest(dist=dist):
                self.assertEqual(list(self.invalid_hints(f'pip install "{dist}[bagel, Qwen3-TTS]"')), [])
                unknown = f"{dist}[bagel, not-an-extra]"
                self.assertEqual(list(self.invalid_hints(f'pip install "{unknown}"')), [unknown])

    def test_hints_name_a_published_distribution_and_its_extras(self):
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        wrong = []
        for rel in tracked:
            try:
                lines = (REPO_ROOT / rel).read_text().splitlines()
            except (UnicodeDecodeError, OSError):  # binary, or removed in the working tree
                continue
            wrong += [
                f"{rel}:{number}: {hint}"
                for number, line in enumerate(lines, 1)
                for hint in self.invalid_hints(line)
            ]
        self.assertEqual(wrong, [], "say mstar-ai[<extra>], with an extra pyproject.toml defines")


if __name__ == "__main__":
    unittest.main()
