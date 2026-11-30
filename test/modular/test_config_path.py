"""``--config configs/<name>.yaml`` finds the config M* ships when the working directory has no such file, as after
a pip install; any other path is used as given."""

import errno
import importlib.resources
import os
import types
from unittest.mock import patch

import pytest

from mstar.cli import main as cli
from mstar.utils import config_path
from mstar.utils.config_path import resolve_config_path, shipped_config


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """A working directory with no configs/ in it, as after a pip install."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """An installed package: its configs only in ``default_configs/``, and no checkout's crate beside it."""
    packaged = tmp_path / "default_configs"
    packaged.mkdir()
    (packaged / "kokoro.yaml").write_text("packaged: true\n")
    (packaged / "__init__.py").write_text("")
    monkeypatch.setattr(importlib.resources, "files", lambda _: packaged)
    monkeypatch.setattr(config_path, "CHECKOUT_RUST", tmp_path / "site-packages" / "rust")
    return packaged


def test_an_existing_path_is_used_as_given(elsewhere, installed):
    mine = elsewhere / "configs" / "kokoro.yaml"
    mine.parent.mkdir()
    mine.write_text("mine: true\n")
    (elsewhere / "mine.cfg").write_text("mine: true\n")
    (installed / "orpheus.yaml").write_text("packaged: true\n")
    (elsewhere / "orpheus.yaml").mkdir()  # a shipped name, but the user's directory: opening it fails, as before
    (installed / "bagel.yaml").write_text("packaged: true\n")
    (elsewhere / "bagel.yaml").symlink_to(elsewhere / "deleted.yaml")  # the user's link, broken: it fails, as before
    for given in ("configs/kokoro.yaml", "mine.cfg", "orpheus.yaml", "configs", "bagel.yaml"):
        assert resolve_config_path(given) == given


def test_a_dangling_configs_link_is_not_replaced_by_a_shipped_config(elsewhere, installed):
    (elsewhere / "configs").symlink_to(elsewhere / "removed-deployment")
    assert resolve_config_path("configs/kokoro.yaml") is None  # the launcher reports the user's missing path


@pytest.mark.parametrize("given", ["configs/kokoro.yaml", "./configs/kokoro.yaml", "kokoro.yaml"])
def test_a_shipped_name_resolves_from_anywhere(elsewhere, installed, given):
    assert resolve_config_path(given) == str(installed / "kokoro.yaml")


def test_only_a_configs_or_bare_yaml_name_falls_back_to_the_shipped_configs(elsewhere, installed):
    for given in (
        "configs/no_such_model.yaml", str(elsewhere / "configs" / "kokoro.yaml"),
        "other/kokoro.yaml", "configs/kokoro.yaml/", "configs/__init__.py",
    ):
        assert resolve_config_path(given) is None, given


def test_a_local_permission_error_reaches_the_cli(elsewhere, installed):
    given = "configs/kokoro.yaml"
    denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), given)
    # chmod cannot deny traversal to a test running as root.
    with patch("os.lstat", side_effect=denied), pytest.raises(SystemExit) as exc:
        cli._resolve_config("kokoro", given)
    assert str(denied) in str(exc.value)


def test_an_installed_package_reads_no_configs_folder_beside_it(tmp_path, installed):
    beside = tmp_path / "site-packages" / "configs"
    beside.mkdir(parents=True)
    (beside / "orpheus.yaml").write_text("someone else's: true\n")
    assert shipped_config("orpheus.yaml") is None


def test_a_checkout_finds_its_configs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.resources, "files", lambda _: tmp_path / "default_configs")  # only the marker
    (tmp_path / "rust").mkdir()
    (tmp_path / "rust" / "Cargo.toml").write_text('[lib]\nname = "mstar_rust"\n')
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "kokoro.yaml").write_text("checkout: true\n")
    monkeypatch.setattr(config_path, "CHECKOUT_RUST", tmp_path / "rust")
    assert shipped_config("kokoro.yaml") == str(tmp_path / "configs" / "kokoro.yaml")


def test_mstar_serve_takes_a_shipped_config_name(elsewhere, installed):
    assert cli._resolve_config("kokoro", "configs/kokoro.yaml") == str(installed / "kokoro.yaml")
    with pytest.raises(SystemExit, match="--config path not found"):
        cli._resolve_config("kokoro", "configs/no_such_model.yaml")
    os.mkfifo("kokoro.yaml")
    assert cli._resolve_config("kokoro", "kokoro.yaml") == "kokoro.yaml"


@pytest.mark.parametrize(("given", "diagnostic"), [
    ("kokoro.yaml", "is a directory"),
    ("configs/kokoro.yaml", os.strerror(errno.ENOENT)),
])
def test_cli_rejects_a_directory_and_a_dangling_link_before_launch(elsewhere, installed, given, diagnostic):
    (elsewhere / "kokoro.yaml").mkdir()
    (elsewhere / "configs").mkdir()
    (elsewhere / "configs" / "kokoro.yaml").symlink_to("missing")
    with pytest.raises(SystemExit) as exc:
        cli._resolve_config("kokoro", given)
    assert diagnostic in str(exc.value)
    assert given in str(exc.value)


def test_mstar_serve_passes_the_resolved_or_missing_path_to_open(elsewhere, installed, monkeypatch):
    from mstar.api_server import entrypoint

    opened = []

    def stop_at_open(path, *args, **kwargs):
        opened.append(str(path))
        raise FileNotFoundError(path)

    monkeypatch.setattr(entrypoint, "open", stop_at_open, raising=False)
    monkeypatch.setattr(entrypoint, "log_off_thread", lambda: None)
    # main sets the key guard and drops MSTAR_API_KEY from the environment; keep both from later tests
    monkeypatch.setattr(entrypoint, "api_key_guard", types.SimpleNamespace(set=lambda key: None))
    monkeypatch.delenv("MSTAR_API_KEY", raising=False)
    for given in ("configs/kokoro.yaml", "configs/no_such_model.yaml"):
        with pytest.raises(FileNotFoundError):
            entrypoint.main(["--config", given])
    assert opened == [str(installed / "kokoro.yaml"), "configs/no_such_model.yaml"]
