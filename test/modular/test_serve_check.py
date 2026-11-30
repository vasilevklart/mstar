"""Install diagnostics and help for the two serving commands."""

import importlib.metadata
import sys
import types
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec

import pytest

from mstar.utils import serve_check


@pytest.fixture
def pure_wheel(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mstar_rust", None)
    monkeypatch.setattr(serve_check, "CHECKOUT_RUST", tmp_path / "rust")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.2.3")


@pytest.fixture
def cli_without_server(monkeypatch):
    # Other tests may already have loaded the CLI and the server during collection.
    monkeypatch.setitem(sys.modules, "mstar.api_server", None)
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", None)
    from mstar.cli import main

    return importlib.reload(main)


def test_a_checkout_keeps_its_own_build_hints(pure_wheel, tmp_path):
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust" / "Cargo.toml").write_text('[package]\nname = "mstar-rust"\n[lib]\nname = "mstar_rust"\n')
    assert serve_check.why_it_cannot_serve() is None


def test_pure_wheel_explains_where_and_how_to_reinstall(pure_wheel):
    problem = serve_check.why_it_cannot_serve()
    assert "no mstar_rust extension, so it can't serve" in problem
    assert "Linux x86_64 and aarch64 with glibc 2.28 or newer and CPython 3.12 to 3.14 (not free-threaded)" in problem
    assert "`pip install --force-reinstall --no-deps mstar-ai==1.2.3`" in problem
    assert "`uv pip install --reinstall-package mstar-ai --no-deps mstar-ai==1.2.3`" in problem
    assert "Elsewhere mstar-ai installs only the client SDK" in problem


def test_unknown_version_reinstalls_with_dependencies(pure_wheel, monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    problem = serve_check.why_it_cannot_serve()
    assert "version is unknown" in problem
    assert "`pip install --force-reinstall mstar-ai`" in problem
    assert "--no-deps" not in problem


def test_mstar_serve_refuses_before_the_banner_and_server_import(cli_without_server, pure_wheel, capsys):
    with pytest.raises(SystemExit, match="no mstar_rust extension"):
        cli_without_server.main(["serve", "kokoro"])
    assert "mstar serving" not in capsys.readouterr().err


def test_low_level_command_refuses_before_server_import(cli_without_server, pure_wheel, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mstar-serve", "--config", "configs/kokoro.yaml"])
    with pytest.raises(SystemExit, match="no mstar_rust extension"):
        cli_without_server.mstar_serve()


@pytest.mark.parametrize("flag", ["--help", "-h", "--he", "--hel"])
def test_low_level_command_help_needs_no_extension(pure_wheel, monkeypatch, flag):
    """The server's own parser prints the help: the install check lets it through."""
    calls = []
    server = types.ModuleType("mstar.api_server.entrypoint")
    server.main = calls.append
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", server)
    from mstar.cli.main import mstar_serve

    monkeypatch.setattr(sys, "argv", ["mstar-serve", flag])
    mstar_serve()
    assert calls == [None]


def test_mstar_serve_help(cli_without_server, pure_wheel, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_without_server.main(["serve", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "usage: mstar serve " in help_text
    assert "--gpus" in help_text


def test_low_level_command_launches_with_the_extension(pure_wheel, monkeypatch):
    extension = module_from_spec(ModuleSpec("mstar_rust", loader=None))
    monkeypatch.setitem(sys.modules, "mstar_rust", extension)
    calls = []
    server = types.ModuleType("mstar.api_server.entrypoint")
    server.main = calls.append
    monkeypatch.setitem(sys.modules, "mstar.api_server.entrypoint", server)
    from mstar.cli.main import mstar_serve

    monkeypatch.setattr(sys, "argv", ["mstar-serve", "--config", "configs/kokoro.yaml"])
    mstar_serve()
    assert calls == [None]  # the server reads sys.argv, as it does when run directly


def test_both_console_scripts_go_through_the_check():
    """The installed commands are the ones these tests exercise: mstar-serve's script must be the wrapper, or a pure
    wheel's mstar-serve skips the check and fails late."""
    import tomllib
    from pathlib import Path

    scripts = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["mstar"] == "mstar.cli.main:main"
    assert scripts["mstar-serve"] == "mstar.cli.main:mstar_serve"
