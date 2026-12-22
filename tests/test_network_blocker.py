import socket
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


@pytest.mark.allow_network
def test_the_marker_lifts_the_block():
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", 9)) != 0  # refused by the OS, not by the blocker


def test_unix_sockets_are_not_blocked():
    with socket.socket(socket.AF_UNIX) as s, pytest.raises(FileNotFoundError):
        s.connect("no-such.sock")


@pytest.mark.parametrize("swallowed", [False, True])
def test_a_connect_fails_the_test_even_when_the_code_swallows_the_error(pytester, swallowed):
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())
    pytester.makepyfile(
        f"""
        import socket

        def test_it():
            try:
                socket.socket().connect(("127.0.0.1", 9))
            except RuntimeError:
                if not {swallowed}:
                    raise
        """
    )

    result = pytester.runpytest_inprocess()

    assert result.ret != 0
    result.stdout.fnmatch_lines(["*tried to connect to*" if not swallowed else "*network connect attempted*"])
