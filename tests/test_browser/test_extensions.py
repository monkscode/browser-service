"""Runs that start together on an empty extensions folder: browser-use's own unpacking, small archives, no net."""

import inspect
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from browser_use.browser.profile import BrowserProfile

from browser_service.browser import extensions
from browser_service.tasks import workflow as wf
from tests.test_tasks.test_workflow_execution import (  # noqa: F401  (fixture)
    arm,
    run_workflow,
    workflow_harness,
)

IDS = [
    "ddkjiahejlhfcafbddmgiahcphecmpfh",
    "edibdbjcniadpccecjdfdjjppcpchdlm",
    "gidlfommnbibbmegmgajdbikelkdcmcl",
]
FILES = 40


@pytest.fixture
def unpacked(tmp_path, monkeypatch):
    """The folders browser-use unpacked, in order; its extensions folder holds the archives only."""
    monkeypatch.setenv("BROWSER_USE_CONFIG_DIR", str(tmp_path))
    plain = inspect.unwrap(getattr(BrowserProfile, extensions._UNPACK))
    monkeypatch.setattr(BrowserProfile, extensions._UNPACK, plain)
    (tmp_path / "extensions").mkdir()
    for name in IDS:
        with zipfile.ZipFile(tmp_path / "extensions" / f"{name}.crx", "w") as archive:
            archive.writestr("manifest.json", json.dumps({"manifest_version": 3}))
            for i in range(FILES):
                archive.writestr(f"rules/{i}.json", "{}")
    seen, extract = [], BrowserProfile._extract_extension

    def slow(self, crx, folder):
        seen.append(folder.name)
        time.sleep(0.2)  # the others are at the same place by then
        extract(self, crx, folder)

    monkeypatch.setattr(BrowserProfile, "_extract_extension", slow)
    return seen


def _start_together(runs=3):
    profiles, together = [BrowserProfile() for _ in range(runs)], threading.Barrier(runs)

    def start(profile):
        together.wait(5)
        extensions.unpack_extensions_one_at_a_time()
        return getattr(profile, extensions._UNPACK)()

    with ThreadPoolExecutor(runs) as pool:
        return list(pool.map(start, profiles))


def test_each_extension_is_unpacked_once_and_whole(unpacked, tmp_path):
    folders = [str(tmp_path / "extensions" / name) for name in IDS]
    assert _start_together() == [folders] * 3
    assert unpacked == IDS
    for name in IDS:
        assert len(list((tmp_path / "extensions" / name / "rules").iterdir())) == FILES


def test_a_failed_unpacking_lets_the_next_run_try(unpacked, tmp_path):
    (tmp_path / "extensions" / f"{IDS[0]}.crx").write_bytes(b"cut")
    assert [len(paths) for paths in _start_together()] == [2, 2, 2]
    assert unpacked.count(IDS[0]) == 3


def test_a_run_never_gets_a_half_written_folder(tmp_path, unpacked, monkeypatch, caplog):
    """The first run writes slowly: manifest.json is there, the rest is not. The next one starts without."""
    half, go_on = threading.Event(), threading.Event()
    extract = BrowserProfile._extract_extension

    def slow(self, crx, folder):
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"manifest_version": 3}))
        half.set()
        assert go_on.wait(10)
        extract(self, crx, folder)

    monkeypatch.setattr(BrowserProfile, "_extract_extension", slow)
    monkeypatch.setattr(extensions, "_WAIT_S", 0.05)
    extensions.unpack_extensions_one_at_a_time()
    start = getattr(BrowserProfile, extensions._UNPACK)
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(start, BrowserProfile())
        try:
            assert half.wait(10)
            assert pool.submit(start, BrowserProfile()).result(10) == []
            assert "(signal: extensions-skipped)" in caplog.text
            monkeypatch.setattr(extensions, "_WAIT_S", 10)
            third = pool.submit(start, BrowserProfile())  # the runs after it may wait again
        finally:
            go_on.set()
        folders = [str(tmp_path / "extensions" / name) for name in IDS]
        assert writer.result(10) == third.result(10) == folders
    assert unpacked == IDS


def test_a_second_call_changes_nothing(unpacked):
    extensions.unpack_extensions_one_at_a_time()
    once = getattr(BrowserProfile, extensions._UNPACK)
    extensions.unpack_extensions_one_at_a_time()
    assert getattr(BrowserProfile, extensions._UNPACK) is once


def test_another_browser_use_is_left_alone(unpacked, monkeypatch, caplog):
    monkeypatch.delattr(BrowserProfile, extensions._UNPACK)
    extensions.unpack_extensions_one_at_a_time()
    assert "(signal: extensions-unlocked)" in caplog.text


def test_a_plan_has_it_before_its_browser_session(workflow_harness):  # noqa: F811
    arm(workflow_harness, [])
    sessions_then = []
    with patch.object(wf, "unpack_extensions_one_at_a_time") as once:
        once.side_effect = lambda: sessions_then.append(len(workflow_harness.sessions))
        run_workflow(workflow_harness)
    assert (sessions_then, len(workflow_harness.sessions)) == ([0], 1)
