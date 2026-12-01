"""A weight download through huggingface_hub logs a line per HTTP request at
INFO, through httpx on huggingface_hub 1.x and httpx2 on 2.x. A server at INFO
keeps them out of its log and keeps their warnings."""

from __future__ import annotations

import importlib.util
import logging

import pytest

from mstar.utils.logging_config import _NOISY_LOGGERS, quiet_noisy_loggers

CLIENT_LOGGERS = ("httpx", "httpx2", "httpcore.connection", "httpcore2.connection")


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(f"{record.name} {record.getMessage()}")


@pytest.fixture
def info_root():
    """The root logger at INFO with one handler, as ``basicConfig`` leaves it, and
    every logger this touches at its default level; all put back afterwards."""
    root = logging.getLogger()
    names = {*_NOISY_LOGGERS, *CLIENT_LOGGERS, *(name.split(".")[0] for name in CLIENT_LOGGERS)}
    saved = root.handlers[:], root.level, {name: logging.getLogger(name).level for name in names}
    for name in names:
        logging.getLogger(name).setLevel(logging.NOTSET)
    lines = _Lines()
    root.handlers[:] = [lines]
    root.setLevel(logging.INFO)
    yield lines
    root.handlers[:], root.level, levels = saved
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def test_http_request_lines_stay_out_and_warnings_stay_in(info_root):
    quiet_noisy_loggers()
    for name in CLIENT_LOGGERS:
        logging.getLogger(name).info('HTTP Request: HEAD https://huggingface.co/x "HTTP/1.1 200 OK"')
        logging.getLogger(name).warning("retrying")
    assert info_root.lines == [f"{name} retrying" for name in CLIENT_LOGGERS]


@pytest.mark.skipif(importlib.util.find_spec("httpx2") is None, reason="huggingface_hub 1.x: no httpx2")
def test_a_request_through_the_installed_httpx2_logs_nothing_at_info(info_root):
    import httpx2

    quiet_noisy_loggers()
    with httpx2.Client(transport=httpx2.MockTransport(lambda request: httpx2.Response(200))) as client:
        client.head("https://huggingface.co/api/models/x")
    assert info_root.lines == []
