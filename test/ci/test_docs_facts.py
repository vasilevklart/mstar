"""Check the README and docs against the source tree.

Documented config paths name YAMLs in configs/ at the top of the repo, which setup.py copies into the package.
Models served with a default config appear in DEFAULT_CONFIGS, and checkout extras appear in pyproject.toml.
test_install_hints.py checks distribution-specific extras for mstar-ai and its aliases.

Compare the classifier CPythons with the Linux matrix as release.yml's CIBW_BUILD expression selects it for
release and manual runs. The wheel job verifies the built artifacts by installing them and running test/rust.
"""

import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

from packaging.utils import canonicalize_name
from test_extra_python_versions import project, supported_pythons

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from mstar.cli.main import DEFAULT_CONFIGS  # noqa: E402  (imports no torch)

# stand-ins the docs use for the reader's own
PLACEHOLDERS = {"configs/your_model.yaml", "MODEL"}


def docs():
    """The tracked README and docs pages, as ``(path, text)``."""
    tracked = subprocess.run(["git", "ls-files", "README.md", "docs"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    return [(rel, (REPO_ROOT / rel).read_text()) for rel in tracked if rel.endswith((".md", ".rst", ".mdx"))]


def commands(text):
    """Yield the starting line and argv of each relevant command, including Markdown and RST code spans."""
    number = 1
    for line in re.split(r"(?<!\\)\n", text):
        # a shell comment's "# or: <command>" is an alternative command, so each side is read on its own
        for snippet in (part for span in re.split(r"`+", line.replace("\\\n", ""))
                        for part in re.split(r"(?:^|\s)#\s*or:\s*", span)):
            if not re.search(r"\bmstar\s+serve\b|--config\b|\.\[", snippet):
                continue
            yield from ((number, args) for args in _argvs(snippet))
        number += line.count("\n") + 1


def _argvs(snippet):
    """Each command in ``snippet``, split as the shell would; prose that doesn't lex (an apostrophe) by whitespace."""
    lexer = shlex.shlex(snippet, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        # a sentence: words up to a comment, each without its closing punctuation
        tokens = [word.rstrip(".,;:") for word in snippet.split("#", 1)[0].split()]
    args = []
    for token in tokens:
        if token in {";", "&", "&&", "|", "||"}:
            if args:
                yield args
            args = []
        else:
            args.append(token)
    if args:
        yield args


def config_values(args):
    for i, arg in enumerate(args):
        if arg == "--config" and i + 1 < len(args):
            yield args[i + 1]
        elif arg.startswith("--config="):
            yield arg.removeprefix("--config=")


def configs(args):
    """Concrete paths referring to configs/ in the checkout."""
    return [p for p in config_values(args) if p.startswith("configs/") and "<" not in p]


def served(args):
    """Model names in invocations that use the CLI's default config."""
    if any(config_values(args)):
        return
    for i, model in enumerate(args[2:]):
        if args[i:i + 2] == ["mstar", "serve"] and re.fullmatch(r"\w[\w.-]*", model):
            yield model


def checkout_extras(args):
    for arg in args:
        match = re.fullmatch(r"\.\[([^\]]+)\]", arg)
        if match:
            for extra in match[1].split(","):
                if not extra.strip().startswith("<"):
                    yield canonicalize_name(extra.strip())


def found(parse):
    """``path:line: item`` for each item ``parse`` finds in a command of the README or the docs."""
    return [(f"{rel}:{number}", item) for rel, text in docs() for number, command in commands(text)
            for item in parse(command)]


class ParsingTest(unittest.TestCase):
    @staticmethod
    def parsed(text, parse):
        return [item for _, args in commands(text) for item in parse(args)]

    def test_a_token_is_read_whole(self):
        text = '--config "configs/kokoro.yaml.bak" and ``--config=configs/kokoro.yaml``.'
        self.assertEqual(self.parsed(text, configs), ["configs/kokoro.yaml.bak", "configs/kokoro.yaml"])
        self.assertEqual(self.parsed("run `mstar serve qwen3_5_0.8b`. Then mstar serve BAGEL --port 1", served),
                         ["qwen3_5_0.8b", "BAGEL"])

    def test_a_command_with_its_own_config_or_a_placeholder_names_no_model(self):
        self.assertEqual(self.parsed("mstar serve BAGEL && mstar serve custom --config my.yaml", served), ["BAGEL"])
        self.assertEqual(self.parsed("`mstar serve custom --config=my.yaml` or `mstar serve BAGEL`", served), ["BAGEL"])
        self.assertEqual(self.parsed("mstar serve --help, or mstar serve <model>", served), [])
        self.assertEqual(self.parsed("## mstar serve {#mstar-serve}", served), [])
        self.assertEqual(self.parsed("mstar-serve --config configs/<model>.yaml", configs), [])

    def test_a_checkout_extra_is_read_whole_and_normalized(self):
        text = 'pip install -e ".[bagel, Qwen3_TTS,not-an-extra]" or .[<extras>]'
        self.assertEqual(self.parsed(text, checkout_extras), ["bagel", "qwen3-tts", "not-an-extra"])
        self.assertEqual(self.parsed(r"re.search(r'self_attn\.[qv]_proj', name)", checkout_extras), [])

    def test_continuations_keep_the_starting_line(self):
        text = "mstar serve a \\\n  --config b.yaml\nmstar serve c  # --config"
        self.assertEqual(list(commands(text)), [(1, ["mstar", "serve", "a", "--config", "b.yaml"]),
                                               (3, ["mstar", "serve", "c"])])

    def test_a_commented_alternative_is_read_and_prose_does_not_break_parsing(self):
        text = "mstar serve wan22   # or: mstar-serve --config configs/missing.yaml"
        self.assertEqual(self.parsed(text, configs), ["configs/missing.yaml"])
        self.assertEqual(self.parsed("Here's how to use mstar serve bagel.", served), ["bagel"])


class DocsFactsTest(unittest.TestCase):
    def test_the_guides_that_show_commands_are_read(self):
        read = dict(docs())
        for doc in ("README.md", "docs/quickstart.rst", "docs/mintlify/quickstart.mdx"):
            self.assertTrue([m for _, c in commands(read[doc]) for m in served(c)], f"{doc} shows no mstar serve")

    def test_documented_configs_exist_in_the_repo_root_configs_directory(self):
        available = {p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "configs").glob("*.yaml") if p.is_file()}
        missing = [f"{where}: {path}" for where, path in found(configs)
                   if path not in PLACEHOLDERS and path not in available]
        self.assertEqual(missing, [], "documented config paths missing from the repo's top-level configs/*.yaml")

    def test_every_documented_model_is_one_mstar_serve_knows(self):
        unknown = [f"{where}: {model}" for where, model in found(served)
                   if model not in PLACEHOLDERS and model not in DEFAULT_CONFIGS]
        self.assertEqual(unknown, [], "add the model to DEFAULT_CONFIGS (mstar/cli/main.py) or fix the doc")

    def test_every_documented_checkout_extra_exists(self):
        declared = {canonicalize_name(name) for name in project()["optional-dependencies"]}
        unknown = [f"{where}: {extra}" for where, extra in found(checkout_extras) if extra not in declared]
        self.assertEqual(unknown, [])

    def test_release_and_manual_selectors_match_the_classifier_pythons(self):
        claimed = [f"cp{major}{minor}-manylinux_*" for major, minor in supported_pythons(project())]
        workflow = (REPO_ROOT / ".github/workflows/release.yml").read_text()
        match = re.search(
            r"^ *CIBW_BUILD: *\$\{\{ *\(([^)]+)\) *&& *'([^']+)' *\|\| *'([^']+)' *\}\} *$",
            workflow, re.MULTILINE,
        )
        self.assertIsNotNone(match, "expected two events selecting the full CIBW_BUILD matrix and a PR fallback")
        condition, full_matrix, fallback = match.groups()
        self.assertCountEqual([operand.strip() for operand in condition.split("||")],
                              ["github.event_name == 'release'", "github.event_name == 'workflow_dispatch'"])
        self.assertCountEqual(full_matrix.split(), claimed)
        self.assertEqual(fallback, "cp312-manylinux_*")


if __name__ == "__main__":
    unittest.main()
