"""A real SIGKILL of a purge process at a stage boundary: a fresh process on the same dir finishes it and nothing of the purged edition is left or served."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import json
import signal
import subprocess
import sys

import numpy
import pytest

from citesearch.documents_rebuild import _forget_open_clients
from tests.test_documents_crash import ROOT, state_of
from tests.test_documents_crash import embedder  # noqa: F401
from tests.test_purge_dry_run import stack  # noqa: F401
from tests.test_purge_real import ERASED, MARKER, disk_bytes, rows_of

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")

POINTS = [
    ("citesearch.documents_purge._stage", "hidden"),
    ("citesearch.documents_rebuild._step", "built"),
    ("citesearch.documents_rebuild._step", "old_moved"),
]


def child(stack, tmp_path, *args):
    return subprocess.run([sys.executable, "-m", "tests.purge_kill_child", *args[:1], str(tmp_path), stack.v1_sha, *args[1:]], cwd=ROOT, capture_output=True, text=True, timeout=120)  # noqa: S603


@pytest.mark.parametrize(("target", "name"), POINTS, ids=[name for _, name in POINTS])
def test_a_sigkilled_purge_is_finished_by_a_fresh_process(stack, tmp_path, target, name):
    stack.retain_v1()
    _forget_open_clients()
    rows = rows_of(stack)
    as_bytes = lambda vec: numpy.array(vec, dtype="float32").tobytes()  # noqa: E731
    kept = {as_bytes(vec) for row, (_, vec) in rows.items() if not row.startswith("doc:runbook-v1:")}
    vectors = [v for v in (as_bytes(vec) for row, (_, vec) in rows.items() if row.startswith("doc:runbook-v1:")) if v not in kept]
    before = disk_bytes(stack)
    assert MARKER.encode() in before and any(v in before for v in vectors)  # the byte scan can see both
    _forget_open_clients()

    killed = child(stack, tmp_path, "kill", target, name)
    assert killed.returncode == -signal.SIGKILL, killed.stderr[-500:]

    fresh = child(stack, tmp_path, "restart")
    assert fresh.returncode == 0, fresh.stderr[-500:]
    reply = json.loads(fresh.stdout.strip().splitlines()[-1])
    assert reply["swept"] == ERASED  # the start alone finished it
    assert reply["status"] == 200 and reply["stores"] == ERASED
    assert MARKER not in reply["ground"] and "runbook-v1" not in reply["ground"]
    assert state_of(stack.settings)["runbook-v1"]["purged"]["stores"] == ERASED
    after = disk_bytes(stack)
    assert MARKER.encode() not in after and not any(v in after for v in vectors)
