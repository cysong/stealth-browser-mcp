"""Tests for multi-server-safe browser process tracking.

Run with: python -m unittest discover -s tests
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psutil  # noqa: E402

import process_cleanup as pc_module  # noqa: E402
from process_cleanup import (  # noqa: E402
    OWNER_ALIVE,
    OWNER_DEAD,
    OWNER_UNKNOWN,
    ProcessCleanup,
    ProfileInUseError,
)


class FakeProcess:
    """Minimal stand-in for an asyncio/subprocess browser process handle."""

    def __init__(self, pid):
        self.pid = pid


def start_sleeper() -> subprocess.Popen:
    """Start a harmless long-running child process (stands in for a server or browser)."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


class ProcessCleanupTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.pid_file = Path(self.tmpdir.name) / "pids.json"
        self.children = []
        # No test may ever kill a real process through ProcessCleanup.
        self.kill_patch = mock.patch.object(
            ProcessCleanup, "_kill_process_by_pid", autospec=True, return_value=True
        )
        self.kill_mock = self.kill_patch.start()
        # Treat sleeper processes' "profile" as unused by any real browser by default.
        self.profile_patch = mock.patch.object(
            ProcessCleanup, "_get_browser_pids_for_profile", autospec=True, return_value=set()
        )
        self.profile_pids_mock = self.profile_patch.start()

    def tearDown(self):
        self.kill_patch.stop()
        self.profile_patch.stop()
        for child in self.children:
            stop(child)
        self.tmpdir.cleanup()

    def spawn_child(self) -> subprocess.Popen:
        child = start_sleeper()
        self.children.append(child)
        return child

    def make_server(self, owner_proc=None) -> ProcessCleanup:
        """Create a ProcessCleanup that simulates a server process (owner_proc or this process)."""
        if owner_proc is None:
            return ProcessCleanup(pid_file=self.pid_file, register_handlers=False)
        return ProcessCleanup(
            pid_file=self.pid_file,
            owner_pid=owner_proc.pid,
            owner_create_time=psutil.Process(owner_proc.pid).create_time(),
            register_handlers=False,
        )

    def read_entries(self):
        if not self.pid_file.exists():
            return {}
        with open(self.pid_file) as handle:
            return json.load(handle)["browser_processes"]


class StartupTests(ProcessCleanupTestCase):
    def test_startup_does_not_kill_or_rewrite(self):
        dead_owner = self.spawn_child()
        browser = self.spawn_child()
        server_a = self.make_server(dead_owner)
        server_a.track_browser_process("a1", FakeProcess(browser.pid), "/tmp/profile-a", True)
        stop(dead_owner)  # server A exits uncleanly -> its entry is now an orphan
        before = self.pid_file.read_bytes()

        with mock.patch.object(ProcessCleanup, "_cleanup_profile_dir") as cleanup_dir:
            ProcessCleanup(pid_file=self.pid_file, register_handlers=True)
            cleanup_dir.assert_not_called()

        self.kill_mock.assert_not_called()
        self.assertEqual(self.pid_file.read_bytes(), before)
        self.assertIsNone(browser.poll(), "browser process must survive server startup")

    def test_module_has_no_startup_recovery(self):
        self.assertFalse(hasattr(ProcessCleanup, "_recover_orphaned_processes"))


class MultiServerTests(ProcessCleanupTestCase):
    def test_two_servers_do_not_overwrite_each_other(self):
        owner_a, owner_b = self.spawn_child(), self.spawn_child()
        server_a = self.make_server(owner_a)
        server_b = self.make_server(owner_b)

        server_a.track_browser_process("a1", FakeProcess(11111), "/tmp/pa", True)
        server_b.track_browser_process("b1", FakeProcess(22222), "/tmp/pb", True)
        server_a.track_browser_process("a2", FakeProcess(11112), "/tmp/pa2", True)

        entries = self.read_entries()
        self.assertEqual(set(entries), {"a1", "a2", "b1"})
        self.assertEqual(entries["a1"]["owner_pid"], owner_a.pid)
        self.assertEqual(entries["b1"]["owner_pid"], owner_b.pid)

        server_a.untrack_browser_process("a1")
        self.assertEqual(set(self.read_entries()), {"a2", "b1"})

        server_a.untrack_browser_process("a2")
        self.assertEqual(set(self.read_entries()), {"b1"})
        self.assertTrue(self.pid_file.exists())

    def test_shutdown_cleans_only_own_entries(self):
        owner_a, owner_b = self.spawn_child(), self.spawn_child()
        browser_a, browser_b = self.spawn_child(), self.spawn_child()
        server_a = self.make_server(owner_a)
        server_b = self.make_server(owner_b)
        server_a.track_browser_process("a1", FakeProcess(browser_a.pid), "/tmp/pa", True)
        server_b.track_browser_process("b1", FakeProcess(browser_b.pid), "/tmp/pb", True)

        server_a._cleanup_all_tracked()

        killed_pids = {call.args[1] for call in self.kill_mock.call_args_list}
        self.assertIn(browser_a.pid, killed_pids)
        self.assertNotIn(browser_b.pid, killed_pids)
        self.assertEqual(set(self.read_entries()), {"b1"})

    def test_concurrent_merge_writes_keep_all_entries(self):
        """Many servers tracking at once (separate processes) must not lose entries."""
        script = (
            "import sys; sys.path.insert(0, %r)\n"
            "from process_cleanup import ProcessCleanup\n"
            "class P: pass\n"
            "pc = ProcessCleanup(pid_file=%r, register_handlers=False)\n"
            "for i in range(15):\n"
            "    p = P(); p.pid = 100000 + i\n"
            "    pc.track_browser_process(f'{sys.argv[1]}-{i}', p, None, False)\n"
        ) % (str(SRC_DIR), str(self.pid_file))
        procs = [
            subprocess.Popen([sys.executable, "-c", script, f"s{n}"]) for n in range(4)
        ]
        for proc in procs:
            self.assertEqual(proc.wait(timeout=60), 0)
        entries = self.read_entries()
        self.assertEqual(len(entries), 60)
        self.assertEqual(len({entry["owner_pid"] for entry in entries.values()}), 4)

    def test_save_preserves_foreign_entries(self):
        foreign = {
            "browser_processes": {
                "legacy": {"pid": 4242, "user_data_dir": "/tmp/legacy", "timestamp": 1},
            }
        }
        self.pid_file.write_text(json.dumps(foreign))
        server = self.make_server()
        server.track_browser_process("mine", FakeProcess(5151), "/tmp/mine", True)
        server.untrack_browser_process("mine")
        self.assertEqual(set(self.read_entries()), {"legacy"})


class OrphanDetectionTests(ProcessCleanupTestCase):
    def test_entry_becomes_orphan_only_after_owner_dies(self):
        owner = self.spawn_child()
        server_a = self.make_server(owner)
        server_a.track_browser_process("a1", FakeProcess(31337), "/tmp/pa", True)
        observer = self.make_server()

        entry = observer._load_tracked_pids()["a1"]
        self.assertEqual(observer.get_owner_status(entry), OWNER_ALIVE)
        self.assertEqual(observer.list_orphaned_browsers(False)["orphaned"], [])

        stop(owner)
        entry = observer._load_tracked_pids()["a1"]
        self.assertEqual(observer.get_owner_status(entry), OWNER_DEAD)
        orphans = observer.list_orphaned_browsers(False)["orphaned"]
        self.assertEqual([item["instance_id"] for item in orphans], ["a1"])
        self.kill_mock.assert_not_called()

    def test_pid_reuse_is_not_mistaken_for_live_owner(self):
        owner = self.spawn_child()
        server = self.make_server(owner)
        server.track_browser_process("a1", FakeProcess(1), "/tmp/pa", True)
        observer = self.make_server()
        entry = observer._load_tracked_pids()["a1"]
        entry["owner_create_time"] -= 1000  # same pid, different process start time
        self.assertEqual(observer.get_owner_status(entry), OWNER_DEAD)

    def test_legacy_entries_are_unknown_not_orphan(self):
        self.pid_file.write_text(json.dumps({"browser_processes": {"old": 4242}}))
        report = self.make_server().list_orphaned_browsers(False)
        self.assertEqual(report["orphaned"], [])
        self.assertEqual([item["instance_id"] for item in report["unknown_owner"]], ["old"])
        self.assertEqual(report["unknown_owner"][0]["owner_status"], OWNER_UNKNOWN)


class CleanupToolTests(ProcessCleanupTestCase):
    def _make_orphan(self, instance_id="o1", profile="/tmp/orphan-profile"):
        owner = self.spawn_child()
        browser = self.spawn_child()
        self.make_server(owner).track_browser_process(
            instance_id, FakeProcess(browser.pid), profile, True
        )
        stop(owner)
        return browser

    def test_cleanup_requires_confirm(self):
        browser = self._make_orphan()
        server = self.make_server()
        with self.assertRaises(ValueError):
            server.cleanup_orphaned_browsers(["o1"], confirm=False)
        self.kill_mock.assert_not_called()
        self.assertIn("o1", self.read_entries())
        self.assertIsNone(browser.poll())

    def test_cleanup_kills_confirmed_orphan_and_keeps_others(self):
        browser = self._make_orphan()
        live_owner = self.spawn_child()
        self.make_server(live_owner).track_browser_process(
            "live1", FakeProcess(98765), "/tmp/live-profile", True
        )
        server = self.make_server()

        result = server.cleanup_orphaned_browsers(["o1", "live1", "missing"], confirm=True)
        statuses = {item["instance_id"]: item["status"] for item in result["results"]}
        self.assertEqual(statuses, {"o1": "cleaned", "live1": "skipped", "missing": "skipped"})
        killed_pids = {call.args[1] for call in self.kill_mock.call_args_list}
        self.assertEqual(killed_pids, {browser.pid})
        self.assertEqual(set(self.read_entries()), {"live1"})

    def test_orphan_profile_used_by_live_owner_is_not_profile_killed(self):
        """An orphan with a dead main pid must not take down another server's browser."""
        owner = self.spawn_child()
        self.make_server(owner).track_browser_process(
            "o1", FakeProcess(2**22 - 3), "/tmp/shared", True
        )
        stop(owner)
        live_owner = self.spawn_child()
        live_browser = self.spawn_child()
        self.make_server(live_owner).track_browser_process(
            "live1", FakeProcess(live_browser.pid), "/tmp/shared", True
        )
        self.profile_pids_mock.return_value = {live_browser.pid}

        result = self.make_server().cleanup_orphaned_browsers(["o1"], confirm=True)
        self.assertEqual(result["results"][0]["status"], "cleaned")
        self.kill_mock.assert_not_called()
        self.assertEqual(set(self.read_entries()), {"live1"})


class SpawnConflictTests(ProcessCleanupTestCase):
    def test_free_profile_passes(self):
        self.make_server().check_profile_available("/tmp/free-profile")
        self.make_server().check_profile_available(None)

    def test_profile_held_by_live_server_is_refused(self):
        owner = self.spawn_child()
        browser = self.spawn_child()
        self.make_server(owner).track_browser_process(
            "b1", FakeProcess(browser.pid), "/tmp/busy", True
        )
        self.profile_pids_mock.return_value = {browser.pid}
        with self.assertRaises(ProfileInUseError) as ctx:
            self.make_server().check_profile_available("/tmp/busy")
        self.assertEqual(ctx.exception.conflict["reason"], "owned_by_live_server")
        self.assertEqual(ctx.exception.conflict["owner_pid"], owner.pid)
        self.assertIn(str(owner.pid), str(ctx.exception))
        self.kill_mock.assert_not_called()

    def test_profile_held_by_orphan_is_refused_without_killing(self):
        owner = self.spawn_child()
        browser = self.spawn_child()
        self.make_server(owner).track_browser_process(
            "o1", FakeProcess(browser.pid), "/tmp/orphaned", True
        )
        stop(owner)
        self.profile_pids_mock.return_value = {browser.pid}
        with self.assertRaises(ProfileInUseError) as ctx:
            self.make_server().check_profile_available("/tmp/orphaned")
        self.assertEqual(ctx.exception.conflict["reason"], "orphaned")
        self.assertIn("cleanup_orphaned_browsers", str(ctx.exception))
        self.kill_mock.assert_not_called()
        self.assertIsNone(browser.poll())
        self.assertIn("o1", self.read_entries())

    def test_profile_held_by_untracked_browser_is_refused(self):
        self.profile_pids_mock.return_value = {424242}
        with self.assertRaises(ProfileInUseError) as ctx:
            self.make_server().check_profile_available("/tmp/manual")
        self.assertEqual(ctx.exception.conflict["reason"], "untracked")
        self.kill_mock.assert_not_called()


class SingletonTests(unittest.TestCase):
    def test_module_singleton_owner_is_this_process(self):
        self.assertEqual(pc_module.process_cleanup.owner_pid, os.getpid())


if __name__ == "__main__":
    unittest.main()
