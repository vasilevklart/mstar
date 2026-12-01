"""The vjepa2 extra installs what V-JEPA 2 loads at start: transformers, from
4.53 (where AutoVideoProcessor maps V-JEPA 2's), for the checkpoint's video
processor. Without it ``pip install 'mstar-ai[vjepa2]'`` then
``mstar serve vjepa2`` stopped at ``No module named 'transformers'``."""

import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class VJepa2ExtraTests(unittest.TestCase):
    def test_the_vjepa2_extra_installs_a_transformers_with_its_video_processor(self):
        extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
        self.assertIn("transformers>=4.53", extras["vjepa2"])


if __name__ == "__main__":
    unittest.main()
