"""Robust process and temp-profile cleanup for browser instances.

Several MCP server processes may run at the same time (one per MCP client
session) and share a single PID file. Every tracked entry therefore records the
server process that owns it (``owner_pid`` + ``owner_create_time``). A server
only ever kills or untracks its own entries. Entries whose owner server has
exited are reported as orphans, and are only cleaned up through an explicit,
user-confirmed call to :meth:`ProcessCleanup.cleanup_orphaned_browsers`.
Nothing is killed or deleted when a server starts.
"""

import atexit
import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set

import psutil

from debug_logger import debug_logger

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


OWNER_ALIVE = "alive"
OWNER_DEAD = "dead"
OWNER_UNKNOWN = "unknown"

# Process create times are floats; allow a little slack when comparing them.
_CREATE_TIME_TOLERANCE_SECONDS = 1.0


class ProfileInUseError(Exception):
    """Raised when a requested user_data_dir is already used by another browser."""

    def __init__(self, message: str, conflict: Dict[str, Any]):
        super().__init__(message)
        self.conflict = conflict


class ProcessCleanup:
    """Track browser processes per server and clean up only what this server owns."""

    DEFAULT_ORPHAN_PROFILE_MAX_AGE_SECONDS = 21600
    PROFILE_SWEEP_PREFIX = "uc_"
    PID_FILE_VERSION = 2

    def __init__(
        self,
        pid_file: Optional[os.PathLike] = None,
        owner_pid: Optional[int] = None,
        owner_create_time: Optional[float] = None,
        register_handlers: bool = True,
    ):
        """
        Initialize process cleanup state.

        Startup is intentionally side-effect free: no browser is killed, no
        profile is removed and the shared PID file is not rewritten.

        Args:
            pid_file: Shared PID metadata file. Defaults to ``~/.stealth_browser_pids.json``.
            owner_pid: PID recorded as owner of entries tracked by this instance (defaults to this process).
            owner_create_time: Create time of the owner process (defaults to the real create time).
            register_handlers: Register atexit/signal handlers that clean up this server's own browsers.

        Returns:
            None
        """
        self.pid_file = Path(pid_file) if pid_file else Path(
            os.path.expanduser("~/.stealth_browser_pids.json")
        )
        self.lock_file = self.pid_file.with_name(self.pid_file.name + ".lock")
        self.owner_pid = owner_pid if owner_pid is not None else os.getpid()
        if owner_create_time is None:
            owner_create_time = self._get_process_create_time(self.owner_pid)
        self.owner_create_time = owner_create_time
        self.tracked_pids: Set[int] = set()
        self.browser_processes: Dict[str, Dict[str, Any]] = {}
        self.orphan_profile_max_age_seconds = self._parse_nonnegative_int_env(
            "BROWSER_ORPHAN_PROFILE_MAX_AGE",
            self.DEFAULT_ORPHAN_PROFILE_MAX_AGE_SECONDS,
        )
        if register_handlers:
            self._setup_cleanup_handlers()

    @staticmethod
    def _get_process_create_time(pid: Optional[int]) -> Optional[float]:
        """
        Return a process create time, or None when unavailable.

        Args:
            pid (Optional[int]): Process id.

        Returns:
            Optional[float]: Create time in epoch seconds.
        """
        if not isinstance(pid, int) or pid <= 0:
            return None
        try:
            return psutil.Process(pid).create_time()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return None
        except Exception:
            return None

    @classmethod
    def _is_same_live_process(cls, pid: Any, create_time: Any) -> Optional[bool]:
        """
        Check whether a recorded (pid, create_time) pair still refers to a running process.

        Args:
            pid (Any): Recorded process id.
            create_time (Any): Recorded create time, or None if unknown.

        Returns:
            Optional[bool]: True if alive, False if gone (or pid reused), None if it cannot be determined.
        """
        if not isinstance(pid, int) or pid <= 0:
            return None
        try:
            process = psutil.Process(pid)
            if process.status() == psutil.STATUS_ZOMBIE:
                return False
            actual_create_time = process.create_time()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return False
        except psutil.AccessDenied:
            return True if psutil.pid_exists(pid) else False
        except Exception:
            return None
        if isinstance(create_time, (int, float)):
            return abs(actual_create_time - float(create_time)) <= _CREATE_TIME_TOLERANCE_SECONDS
        return True

    def get_owner_status(self, metadata: Dict[str, Any]) -> str:
        """
        Classify the owner server of a tracked entry.

        Args:
            metadata (Dict[str, Any]): Tracked entry metadata.

        Returns:
            str: ``alive``, ``dead`` or ``unknown`` (legacy entry without owner info).
        """
        owner_pid = metadata.get("owner_pid")
        if not isinstance(owner_pid, int):
            return OWNER_UNKNOWN
        alive = self._is_same_live_process(owner_pid, metadata.get("owner_create_time"))
        if alive is None:
            return OWNER_UNKNOWN
        return OWNER_ALIVE if alive else OWNER_DEAD

    def _is_own_entry(self, metadata: Dict[str, Any]) -> bool:
        """
        Check whether a tracked entry was created by this ProcessCleanup owner.

        Args:
            metadata (Dict[str, Any]): Tracked entry metadata.

        Returns:
            bool: True if this instance owns the entry.
        """
        if metadata.get("owner_pid") != self.owner_pid:
            return False
        recorded = metadata.get("owner_create_time")
        if isinstance(recorded, (int, float)) and isinstance(self.owner_create_time, (int, float)):
            return abs(float(recorded) - self.owner_create_time) <= _CREATE_TIME_TOLERANCE_SECONDS
        return True

    @staticmethod
    def _parse_nonnegative_int_env(name: str, default: int) -> int:
        """
        Parse a non-negative integer environment variable.

        Args:
            name (str): Environment variable name.
            default (int): Fallback value if parsing fails.

        Returns:
            int: Parsed value or fallback default.
        """
        value = os.getenv(name)
        if value is None:
            return default
        try:
            parsed = int(value.strip())
        except (TypeError, ValueError):
            return default
        if parsed < 0:
            return default
        return parsed

    @staticmethod
    def _normalize_path(path: Optional[str]) -> Optional[str]:
        """
        Normalize a filesystem path for safe comparison.

        Args:
            path (Optional[str]): Path to normalize.

        Returns:
            Optional[str]: Normalized path string or None.
        """
        if not path:
            return None
        return os.path.normcase(os.path.normpath(str(path)))

    @staticmethod
    def _is_browser_process_name(process_name: str) -> bool:
        """
        Determine whether a process name belongs to a supported browser.

        Args:
            process_name (str): Process executable name.

        Returns:
            bool: True when the process looks like a Chromium-family browser.
        """
        normalized_name = (process_name or "").lower()
        return any(
            marker in normalized_name
            for marker in ("chrome", "chromium", "msedge", "edge", "brave")
        )

    @classmethod
    def _extract_profile_dir_from_cmdline(
        cls,
        cmdline: list[str],
    ) -> Optional[str]:
        """
        Extract the user-data-dir argument from a browser command line.

        Args:
            cmdline (list[str]): Process command line.

        Returns:
            Optional[str]: Normalized user-data-dir path if present.
        """
        for index, arg in enumerate(cmdline):
            if arg.startswith("--user-data-dir="):
                return cls._normalize_path(arg.split("=", 1)[1])
            if arg == "--user-data-dir" and index + 1 < len(cmdline):
                return cls._normalize_path(cmdline[index + 1])
        return None

    @classmethod
    def _normalize_process_metadata(
        cls,
        raw_processes: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Normalize old and new PID-file formats into the current metadata shape.

        Args:
            raw_processes (Dict[str, Any]): Raw metadata loaded from disk.

        Returns:
            Dict[str, Dict[str, Any]]: Normalized process metadata keyed by instance id.
        """
        normalized: Dict[str, Dict[str, Any]] = {}
        for instance_id, raw_value in raw_processes.items():
            if isinstance(raw_value, int):
                metadata = {
                    "pid": raw_value,
                    "user_data_dir": None,
                    "uses_custom_data_dir": None,
                    "timestamp": 0,
                    "browser_create_time": None,
                    "owner_pid": None,
                    "owner_create_time": None,
                }
            elif isinstance(raw_value, dict):
                pid = raw_value.get("pid")
                # pid may be None for entries whose browser is gone but whose
                # temp profile cleanup was deferred.
                if pid is not None and not isinstance(pid, int):
                    continue
                owner_pid = raw_value.get("owner_pid")
                metadata = {
                    "pid": pid,
                    "user_data_dir": raw_value.get("user_data_dir"),
                    "uses_custom_data_dir": raw_value.get("uses_custom_data_dir"),
                    "timestamp": raw_value.get("timestamp", 0),
                    "browser_create_time": raw_value.get("browser_create_time"),
                    "owner_pid": owner_pid if isinstance(owner_pid, int) else None,
                    "owner_create_time": raw_value.get("owner_create_time"),
                }
            else:
                continue

            metadata["user_data_dir"] = cls._normalize_path(metadata["user_data_dir"])
            normalized[instance_id] = metadata

        return normalized

    def _setup_cleanup_handlers(self):
        """
        Register process cleanup hooks for normal interpreter shutdown and signals.

        Returns:
            None
        """
        atexit.register(self._cleanup_all_tracked)

        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, self._signal_handler)
        if hasattr(signal, "SIGINT"):
            signal.signal(signal.SIGINT, self._signal_handler)

        if sys.platform == "win32" and hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """
        Handle interpreter termination signals by cleaning tracked browser resources.

        Args:
            signum: Signal number.
            frame: Current stack frame.

        Returns:
            None
        """
        debug_logger.log_info(
            "process_cleanup",
            "signal_handler",
            f"Received signal {signum}, initiating cleanup...",
        )
        self._cleanup_all_tracked()
        sys.exit(0)

    @contextlib.contextmanager
    def _pid_file_lock(self) -> Iterator[None]:
        """
        Hold an exclusive inter-process lock guarding the shared PID file.

        Yields:
            None
        """
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_file, "a+") as lock_handle:
            if sys.platform == "win32":
                lock_handle.seek(0)
                msvcrt.locking(lock_handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_handle.seek(0)
                    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _read_pid_file_unlocked(self) -> Dict[str, Dict[str, Any]]:
        """
        Read all tracked entries (from every server) without taking the lock.

        Returns:
            Dict[str, Dict[str, Any]]: Tracked browser metadata keyed by instance id.
        """
        try:
            if not self.pid_file.exists():
                return {}
            with open(self.pid_file, "r") as file_handle:
                data = json.load(file_handle)
            return self._normalize_process_metadata(data.get("browser_processes", {}))
        except Exception as error:
            debug_logger.log_warning(
                "process_cleanup",
                "load_pids",
                f"Failed to load PID file: {error}",
            )
            return {}

    def _write_pid_file_unlocked(self, entries: Dict[str, Dict[str, Any]]) -> None:
        """
        Atomically write all tracked entries. Removes the file when empty.

        Args:
            entries (Dict[str, Dict[str, Any]]): Full set of entries to persist.

        Returns:
            None
        """
        if not entries:
            if self.pid_file.exists():
                self.pid_file.unlink()
            return
        data = {
            "version": self.PID_FILE_VERSION,
            "browser_processes": entries,
            "timestamp": time.time(),
        }
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=self.pid_file.name + ".",
            suffix=".tmp",
            dir=str(self.pid_file.parent),
        )
        try:
            with os.fdopen(fd, "w") as file_handle:
                json.dump(data, file_handle)
            os.replace(tmp_path, self.pid_file)
        except Exception:
            with contextlib.suppress(Exception):
                os.unlink(tmp_path)
            raise

    def _update_pid_file(
        self,
        mutator: Callable[[Dict[str, Dict[str, Any]]], None],
    ) -> bool:
        """
        Locked read-modify-write of the shared PID file.

        Args:
            mutator: Callback that mutates the full entry mapping in place.

        Returns:
            bool: True if the update was persisted.
        """
        try:
            with self._pid_file_lock():
                entries = self._read_pid_file_unlocked()
                mutator(entries)
                self._write_pid_file_unlocked(entries)
            return True
        except Exception as error:
            debug_logger.log_warning(
                "process_cleanup",
                "update_pids",
                f"Failed to update PID file: {error}",
            )
            return False

    def _load_tracked_pids(self) -> Dict[str, Dict[str, Any]]:
        """
        Load all tracked browser metadata (from every server) from disk.

        Returns:
            Dict[str, Dict[str, Any]]: Tracked browser metadata keyed by instance id.
        """
        try:
            with self._pid_file_lock():
                return self._read_pid_file_unlocked()
        except Exception as error:
            debug_logger.log_warning(
                "process_cleanup",
                "load_pids",
                f"Failed to lock PID file: {error}",
            )
            return self._read_pid_file_unlocked()

    def _persist_own_entry(self, instance_id: str) -> None:
        """
        Upsert (or remove, if no longer tracked) one of this server's entries.

        Args:
            instance_id (str): Instance id owned by this server.

        Returns:
            None
        """
        metadata = self.browser_processes.get(instance_id)

        def mutate(entries: Dict[str, Dict[str, Any]]) -> None:
            if metadata is None:
                existing = entries.get(instance_id)
                if existing is None or self._is_own_entry(existing):
                    entries.pop(instance_id, None)
            else:
                entries[instance_id] = dict(metadata)

        self._update_pid_file(mutate)

    def _save_tracked_pids(self):
        """
        Merge this server's tracked entries into the shared PID file.

        Entries owned by other servers are preserved; own entries that are no
        longer tracked in memory are removed.

        Returns:
            None
        """
        own = {key: dict(value) for key, value in self.browser_processes.items()}

        def mutate(entries: Dict[str, Dict[str, Any]]) -> None:
            for instance_id in list(entries.keys()):
                if self._is_own_entry(entries[instance_id]) and instance_id not in own:
                    del entries[instance_id]
            entries.update(own)

        self._update_pid_file(mutate)

    def _get_active_browser_profile_dirs(self) -> Set[str]:
        """
        Collect browser profile directories used by currently running browser processes.

        Returns:
            Set[str]: Normalized active browser profile directories.
        """
        active_profile_dirs: Set[str] = set()
        for process in psutil.process_iter(["name", "cmdline"]):
            try:
                process_name = process.info.get("name") or ""
                if not self._is_browser_process_name(process_name):
                    continue
                cmdline = process.info.get("cmdline") or []
                profile_dir = self._extract_profile_dir_from_cmdline(cmdline)
                if profile_dir:
                    active_profile_dirs.add(profile_dir)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            except Exception as error:
                debug_logger.log_warning(
                    "process_cleanup",
                    "active_profiles",
                    f"Failed inspecting process {getattr(process, 'pid', 'unknown')}: {error}",
                )
        return active_profile_dirs

    def _get_browser_pids_for_profile(self, user_data_dir: Optional[str]) -> Set[int]:
        """
        Collect all live browser PIDs currently using a specific profile directory.

        Args:
            user_data_dir (Optional[str]): Browser profile directory to match.

        Returns:
            Set[int]: Matching browser process ids.
        """
        normalized_profile_dir = self._normalize_path(user_data_dir)
        if normalized_profile_dir is None:
            return set()

        matching_pids: Set[int] = set()
        for process in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                process_name = process.info.get("name") or ""
                if not self._is_browser_process_name(process_name):
                    continue
                cmdline = process.info.get("cmdline") or []
                profile_dir = self._extract_profile_dir_from_cmdline(cmdline)
                if profile_dir == normalized_profile_dir:
                    matching_pids.add(process.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            except Exception as error:
                debug_logger.log_warning(
                    "process_cleanup",
                    "profile_pids",
                    f"Failed inspecting process {getattr(process, 'pid', 'unknown')}: {error}",
                )

        return matching_pids

    def _kill_processes_for_metadata(
        self,
        instance_id: str,
        metadata: Dict[str, Any],
    ) -> bool:
        """
        Kill all browser processes associated with tracked metadata.

        Args:
            instance_id (str): Browser instance id.
            metadata (Dict[str, Any]): Tracked process metadata.

        Profile-wide matching (which also catches renderer/helper processes) is
        only used while the recorded main browser process is still alive. If the
        main process is gone, other processes using the same profile may belong
        to a different browser (another server or the user), so they are left
        alone. Profiles claimed by another live-owner entry are never touched.

        Returns:
            bool: True if all associated browser processes were killed or already absent.
        """
        main_pid = metadata.get("pid")
        main_alive = self._is_same_live_process(main_pid, metadata.get("browser_create_time"))
        if not main_alive:
            return True

        pids_to_kill: Set[int] = {main_pid}
        profile_dir = metadata.get("user_data_dir")
        if profile_dir and not self._profile_claimed_by_other_live_owner(instance_id, profile_dir):
            pids_to_kill |= self._get_browser_pids_for_profile(profile_dir)

        success = True
        for pid in sorted(pids_to_kill):
            if not self._kill_process_by_pid(pid, instance_id):
                success = False
        return success

    def _cleanup_profile_dir(
        self,
        profile_dir: str,
        instance_id: str,
        active_profile_dirs: Optional[Set[str]] = None,
    ) -> bool:
        """
        Remove a browser temp profile directory when it is safe to do so.

        Args:
            profile_dir (str): Profile directory to remove.
            instance_id (str): Browser instance id for diagnostics.
            active_profile_dirs (Optional[Set[str]]): Active profile set used to avoid deleting in-use directories.

        Returns:
            bool: True if the directory was removed or already absent.
        """
        normalized_profile_dir = self._normalize_path(profile_dir)
        if normalized_profile_dir is None:
            return False

        path = Path(profile_dir)
        if not path.exists():
            return True

        for attempt in range(5):
            current_active_profiles = (
                active_profile_dirs
                if active_profile_dirs is not None and attempt == 0
                else self._get_active_browser_profile_dirs()
            )
            if normalized_profile_dir in current_active_profiles:
                if attempt == 4:
                    debug_logger.log_info(
                        "process_cleanup",
                        "cleanup_profile",
                        f"Skipping active profile directory for {instance_id}: {profile_dir}",
                    )
                    return False
                time.sleep(0.15)
                continue
            try:
                shutil.rmtree(path, ignore_errors=False)
                debug_logger.log_info(
                    "process_cleanup",
                    "cleanup_profile",
                    f"Removed temp profile for {instance_id}: {profile_dir}",
                )
                return True
            except FileNotFoundError:
                return True
            except (PermissionError, OSError) as error:
                if attempt == 4:
                    debug_logger.log_warning(
                        "process_cleanup",
                        "cleanup_profile",
                        f"Failed to remove temp profile for {instance_id}: {error}",
                    )
                    return False
                time.sleep(0.15)

        return False

    def _cleanup_profile_for_metadata(
        self,
        instance_id: str,
        metadata: Dict[str, Any],
        active_profile_dirs: Optional[Set[str]] = None,
    ) -> bool:
        """
        Remove an auto-generated profile directory described by tracked metadata.

        Args:
            instance_id (str): Browser instance id.
            metadata (Dict[str, Any]): Persisted process metadata.
            active_profile_dirs (Optional[Set[str]]): Active profile set used to avoid deleting live directories.

        Returns:
            bool: True if cleanup succeeded or nothing needed to be removed.
        """
        if metadata.get("uses_custom_data_dir") is True:
            return False

        profile_dir = metadata.get("user_data_dir")
        if not profile_dir:
            return False

        return self._cleanup_profile_dir(profile_dir, instance_id, active_profile_dirs)

    def _profile_claimed_by_other_live_owner(
        self,
        instance_id: str,
        profile_dir: Optional[str],
        entries: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> bool:
        """
        Check whether another entry whose owner server is alive uses the same profile.

        Args:
            instance_id (str): Entry being processed (excluded from the check).
            profile_dir (Optional[str]): Profile directory to check.
            entries (Optional[Dict[str, Dict[str, Any]]]): Pre-loaded entries.

        Returns:
            bool: True if a different live-owner entry claims the profile.
        """
        normalized = self._normalize_path(profile_dir)
        if normalized is None:
            return False
        if entries is None:
            entries = self._load_tracked_pids()
            for key, value in self.browser_processes.items():
                entries.setdefault(key, value)
        for other_id, other in entries.items():
            if other_id == instance_id:
                continue
            if self._normalize_path(other.get("user_data_dir")) != normalized:
                continue
            if self._is_own_entry(other) or self.get_owner_status(other) != OWNER_DEAD:
                return True
        return False

    def _describe_entry(self, instance_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Build a JSON-friendly description of a tracked entry for tool output.

        Args:
            instance_id (str): Instance id.
            metadata (Dict[str, Any]): Tracked metadata.

        Returns:
            Dict[str, Any]: Description including live browser pids.
        """
        main_pid = metadata.get("pid")
        main_alive = bool(
            self._is_same_live_process(main_pid, metadata.get("browser_create_time"))
        )
        profile_pids = sorted(self._get_browser_pids_for_profile(metadata.get("user_data_dir")))
        timestamp = metadata.get("timestamp")
        created_at = None
        if isinstance(timestamp, (int, float)) and timestamp > 0:
            created_at = datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")
        return {
            "instance_id": instance_id,
            "owner_pid": metadata.get("owner_pid"),
            "owner_status": self.get_owner_status(metadata),
            "browser_pid": main_pid,
            "browser_pid_alive": main_alive,
            "profile_browser_pids": profile_pids,
            "user_data_dir": metadata.get("user_data_dir"),
            "uses_custom_data_dir": metadata.get("uses_custom_data_dir"),
            "created_at": created_at,
        }

    def find_stale_temp_profiles(
        self,
        entries: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[str]:
        """
        Find stale nodriver ``uc_*`` temp profiles that nothing is using.

        A profile qualifies when it is older than ``BROWSER_ORPHAN_PROFILE_MAX_AGE``,
        no running browser uses it, and no tracked entry of a live server claims it.

        Args:
            entries (Optional[Dict[str, Dict[str, Any]]]): Pre-loaded tracked entries.

        Returns:
            List[str]: Stale temp profile paths.
        """
        if self.orphan_profile_max_age_seconds == 0:
            return []

        temp_root = Path(tempfile.gettempdir())
        if not temp_root.exists():
            return []

        if entries is None:
            entries = self._load_tracked_pids()
        claimed = {
            self._normalize_path(metadata.get("user_data_dir"))
            for metadata in list(entries.values()) + list(self.browser_processes.values())
            if self._is_own_entry(metadata) or self.get_owner_status(metadata) != OWNER_DEAD
        }
        active_profile_dirs = self._get_active_browser_profile_dirs()
        now = time.time()
        stale: List[str] = []

        try:
            candidates = list(temp_root.glob(f"{self.PROFILE_SWEEP_PREFIX}*"))
        except Exception as error:
            debug_logger.log_warning(
                "process_cleanup",
                "stale_profiles",
                f"Failed to enumerate temp profiles: {error}",
            )
            return []

        for candidate in candidates:
            try:
                if not candidate.is_dir():
                    continue
                normalized_candidate = self._normalize_path(str(candidate))
                if normalized_candidate in active_profile_dirs or normalized_candidate in claimed:
                    continue
                if now - candidate.stat().st_mtime < self.orphan_profile_max_age_seconds:
                    continue
                stale.append(str(candidate))
            except FileNotFoundError:
                continue
            except Exception as error:
                debug_logger.log_warning(
                    "process_cleanup",
                    "stale_profiles",
                    f"Failed processing {candidate}: {error}",
                )
        return sorted(stale)

    def list_orphaned_browsers(self, include_stale_temp_profiles: bool = True) -> Dict[str, Any]:
        """
        Read-only report of tracked browsers whose owner server is gone.

        Args:
            include_stale_temp_profiles (bool): Also report stale ``uc_*`` temp profiles.

        Returns:
            Dict[str, Any]: ``orphaned`` (cleanable), ``unknown_owner`` (legacy, not cleanable) and
            optionally ``stale_temp_profiles``.
        """
        entries = self._load_tracked_pids()
        orphaned: List[Dict[str, Any]] = []
        unknown: List[Dict[str, Any]] = []
        for instance_id, metadata in sorted(entries.items()):
            if self._is_own_entry(metadata):
                continue
            status = self.get_owner_status(metadata)
            if status == OWNER_DEAD:
                orphaned.append(self._describe_entry(instance_id, metadata))
            elif status == OWNER_UNKNOWN:
                unknown.append(self._describe_entry(instance_id, metadata))

        report: Dict[str, Any] = {
            "orphaned": orphaned,
            "unknown_owner": unknown,
        }
        if include_stale_temp_profiles:
            report["stale_temp_profiles"] = self.find_stale_temp_profiles(entries)
        return report

    def cleanup_orphaned_browsers(
        self,
        instance_ids: Iterable[str],
        confirm: bool,
        include_stale_temp_profiles: bool = False,
    ) -> Dict[str, Any]:
        """
        Kill and untrack the given orphaned browsers. Requires explicit confirmation.

        Only entries whose owner server is verifiably dead are processed;
        everything else is skipped with a reason.

        Args:
            instance_ids (Iterable[str]): Orphaned instance ids to clean up.
            confirm (bool): Must be True; signals that the user approved this cleanup.
            include_stale_temp_profiles (bool): Also delete stale ``uc_*`` temp profiles.

        Returns:
            Dict[str, Any]: Per-instance results.
        """
        if confirm is not True:
            raise ValueError(
                "confirm must be true. Show the list from list_orphaned_browsers to the user "
                "and get explicit approval before cleaning up."
            )

        requested = list(dict.fromkeys(instance_ids or []))
        entries = self._load_tracked_pids()
        results: List[Dict[str, Any]] = []
        removed_ids: List[str] = []

        for instance_id in requested:
            metadata = entries.get(instance_id)
            if metadata is None:
                results.append({"instance_id": instance_id, "status": "skipped", "reason": "not tracked"})
                continue
            if self._is_own_entry(metadata):
                results.append({
                    "instance_id": instance_id,
                    "status": "skipped",
                    "reason": "owned by this server; use close_instance instead",
                })
                continue
            status = self.get_owner_status(metadata)
            if status != OWNER_DEAD:
                results.append({
                    "instance_id": instance_id,
                    "status": "skipped",
                    "reason": f"owner server status is '{status}' (pid {metadata.get('owner_pid')}); only orphans whose owner exited can be cleaned up",
                })
                continue

            description = self._describe_entry(instance_id, metadata)
            killed = self._kill_processes_for_metadata(instance_id, metadata)
            profile_removed = False
            if killed:
                profile_removed = self._cleanup_profile_for_metadata(
                    instance_id,
                    metadata,
                    active_profile_dirs=self._get_active_browser_profile_dirs(),
                )
                removed_ids.append(instance_id)
            description.update({
                "status": "cleaned" if killed else "failed",
                "temp_profile_removed": profile_removed,
            })
            results.append(description)

        if removed_ids:
            def mutate(current: Dict[str, Dict[str, Any]]) -> None:
                for instance_id in removed_ids:
                    existing = current.get(instance_id)
                    # Re-check under the lock: never drop an entry that changed owner.
                    if existing is not None and self.get_owner_status(existing) == OWNER_DEAD:
                        del current[instance_id]

            self._update_pid_file(mutate)

        report: Dict[str, Any] = {"results": results}
        if include_stale_temp_profiles:
            removed_profiles = []
            for profile_dir in self.find_stale_temp_profiles():
                if self._cleanup_profile_dir(profile_dir, "orphan-cleanup"):
                    removed_profiles.append(profile_dir)
            report["removed_temp_profiles"] = removed_profiles

        if removed_ids:
            debug_logger.log_info(
                "process_cleanup",
                "cleanup_orphans",
                f"Cleaned up {len(removed_ids)} orphaned browser entrie(s): {removed_ids}",
            )
        return report

    def check_profile_available(self, user_data_dir: Optional[str]) -> None:
        """
        Refuse to launch on a profile already used by a running browser. Never kills anything.

        Args:
            user_data_dir (Optional[str]): Requested profile directory (None means auto temp profile).

        Raises:
            ProfileInUseError: When the profile is in use, with a description of who uses it.

        Returns:
            None
        """
        normalized = self._normalize_path(
            os.path.abspath(os.path.expanduser(user_data_dir)) if user_data_dir else None
        )
        if normalized is None:
            return
        live_pids = self._get_browser_pids_for_profile(normalized)
        if not live_pids:
            return

        entries = self._load_tracked_pids()
        for key, value in self.browser_processes.items():
            entries.setdefault(key, value)
        matching = {
            instance_id: metadata
            for instance_id, metadata in entries.items()
            if self._normalize_path(metadata.get("user_data_dir")) == normalized
        }

        for instance_id, metadata in matching.items():
            if self._is_own_entry(metadata):
                raise ProfileInUseError(
                    f"user_data_dir '{user_data_dir}' is already used by browser instance "
                    f"{instance_id} of this server. Reuse that instance or close it with "
                    f"close_instance first.",
                    {"reason": "own_instance", "instance_id": instance_id},
                )
        for instance_id, metadata in matching.items():
            if self.get_owner_status(metadata) == OWNER_ALIVE:
                raise ProfileInUseError(
                    f"user_data_dir '{user_data_dir}' is in use by browser instance {instance_id} "
                    f"owned by another running stealth-browser server (owner pid "
                    f"{metadata.get('owner_pid')}, browser pids {sorted(live_pids)}). Wait for that "
                    f"session to finish and close its browser, or use a different user_data_dir.",
                    {
                        "reason": "owned_by_live_server",
                        "instance_id": instance_id,
                        "owner_pid": metadata.get("owner_pid"),
                        "browser_pids": sorted(live_pids),
                    },
                )
        orphans = [
            self._describe_entry(instance_id, metadata)
            for instance_id, metadata in matching.items()
            if self.get_owner_status(metadata) == OWNER_DEAD
        ]
        if orphans:
            raise ProfileInUseError(
                f"user_data_dir '{user_data_dir}' is held by an orphaned browser whose owner server "
                f"has exited (browser pids {sorted(live_pids)}; instance ids "
                f"{[item['instance_id'] for item in orphans]}). Nothing was killed. Show this to "
                f"the user and, only after they explicitly approve, call "
                f"cleanup_orphaned_browsers(instance_ids=[...], confirm=true), then retry.",
                {"reason": "orphaned", "orphans": orphans, "browser_pids": sorted(live_pids)},
            )
        raise ProfileInUseError(
            f"user_data_dir '{user_data_dir}' is in use by browser process(es) {sorted(live_pids)} "
            f"that this server does not track (a manually started browser, or a server running an "
            f"older version). Nothing was killed. Close that browser or use a different "
            f"user_data_dir.",
            {
                "reason": "untracked",
                "browser_pids": sorted(live_pids),
                "unknown_owner": [
                    self._describe_entry(instance_id, metadata)
                    for instance_id, metadata in matching.items()
                ],
            },
        )

    def track_browser_process(
        self,
        instance_id: str,
        browser_process,
        user_data_dir: Optional[str] = None,
        uses_custom_data_dir: Optional[bool] = None,
    ) -> bool:
        """
        Track a browser process and its profile metadata for future cleanup.

        Args:
            instance_id: Browser instance identifier.
            browser_process: Browser process object with `.pid`.
            user_data_dir: Browser profile directory.
            uses_custom_data_dir: Whether the profile directory was explicitly provided by the user.

        Returns:
            bool: True if tracking was successful.
        """
        try:
            if not hasattr(browser_process, "pid") or not browser_process.pid:
                debug_logger.log_warning(
                    "process_cleanup",
                    "track_process",
                    f"Browser process for {instance_id} has no PID",
                )
                return False

            pid = browser_process.pid
            metadata = {
                "pid": pid,
                "user_data_dir": self._normalize_path(user_data_dir),
                "uses_custom_data_dir": uses_custom_data_dir,
                "timestamp": time.time(),
                "browser_create_time": self._get_process_create_time(pid),
                "owner_pid": self.owner_pid,
                "owner_create_time": self.owner_create_time,
            }
            self.browser_processes[instance_id] = metadata
            self.tracked_pids.add(pid)
            self._persist_own_entry(instance_id)

            debug_logger.log_info(
                "process_cleanup",
                "track_process",
                f"Tracking browser process {pid} for instance {instance_id}",
                metadata,
            )
            return True
        except Exception as error:
            debug_logger.log_error(
                "process_cleanup",
                "track_process",
                error,
            )
            return False

    def untrack_browser_process(self, instance_id: str) -> bool:
        """
        Stop tracking a browser process and persist the updated metadata file.

        Args:
            instance_id: Browser instance identifier.

        Returns:
            bool: True if untracking was successful.
        """
        try:
            metadata = self.browser_processes.get(instance_id)
            if metadata is None:
                return False

            pid = metadata.get("pid")
            if isinstance(pid, int):
                self.tracked_pids.discard(pid)
            del self.browser_processes[instance_id]
            self._persist_own_entry(instance_id)

            debug_logger.log_info(
                "process_cleanup",
                "untrack_process",
                f"Stopped tracking process {pid} for instance {instance_id}",
            )
            return True
        except Exception as error:
            debug_logger.log_error(
                "process_cleanup",
                "untrack_process",
                error,
            )
            return False

    def kill_browser_process(self, instance_id: str) -> bool:
        """
        Kill a specific tracked browser process and clean its temp profile when appropriate.

        Args:
            instance_id: Browser instance identifier.

        Returns:
            bool: True if the process was killed or already gone.
        """
        metadata = self.browser_processes.get(instance_id)
        if metadata is None:
            return False

        success = self._kill_processes_for_metadata(instance_id, metadata)
        if success:
            active_profile_dirs = self._get_active_browser_profile_dirs()
            cleaned = self._cleanup_profile_for_metadata(
                instance_id,
                metadata,
                active_profile_dirs=active_profile_dirs,
            )
            if (
                cleaned
                or metadata.get("uses_custom_data_dir") is True
                or not metadata.get("user_data_dir")
            ):
                self.untrack_browser_process(instance_id)
            else:
                metadata["pid"] = None
                self.browser_processes[instance_id] = metadata
                self._persist_own_entry(instance_id)
        return success

    def finalize_browser_process(self, instance_id: str) -> bool:
        """
        Finalize tracked metadata after a browser was stopped elsewhere.

        Args:
            instance_id: Browser instance identifier.

        Returns:
            bool: True if the tracked process was fully finalized.
        """
        metadata = self.browser_processes.get(instance_id)
        if metadata is None:
            return False

        pid = metadata.get("pid")
        profile_pids = self._get_browser_pids_for_profile(metadata.get("user_data_dir"))
        if profile_pids:
            return False
        if self._is_same_live_process(pid, metadata.get("browser_create_time")):
            return False

        active_profile_dirs = self._get_active_browser_profile_dirs()
        cleaned = self._cleanup_profile_for_metadata(
            instance_id,
            metadata,
            active_profile_dirs=active_profile_dirs,
        )
        if (
            cleaned
            or metadata.get("uses_custom_data_dir") is True
            or not metadata.get("user_data_dir")
        ):
            self.untrack_browser_process(instance_id)
            return True

        metadata["pid"] = None
        self.browser_processes[instance_id] = metadata
        self._persist_own_entry(instance_id)
        return False

    def cleanup_deferred_profiles(self) -> int:
        """
        Retry cleanup for tracked temp profiles whose browser process is already gone.

        Returns:
            int: Number of deferred profile entries fully finalized.
        """
        finalized_count = 0
        active_profile_dirs = self._get_active_browser_profile_dirs()

        for instance_id in list(self.browser_processes.keys()):
            metadata = self.browser_processes.get(instance_id)
            if metadata is None:
                continue

            pid = metadata.get("pid")
            if self._is_same_live_process(pid, metadata.get("browser_create_time")):
                continue

            cleaned = self._cleanup_profile_for_metadata(
                instance_id,
                metadata,
                active_profile_dirs=active_profile_dirs,
            )
            if (
                cleaned
                or metadata.get("uses_custom_data_dir") is True
                or not metadata.get("user_data_dir")
            ):
                if self.untrack_browser_process(instance_id):
                    finalized_count += 1

        if finalized_count:
            debug_logger.log_info(
                "process_cleanup",
                "cleanup_deferred_profiles",
                f"Finalized {finalized_count} deferred browser profile cleanup entrie(s)",
            )

        return finalized_count

    def _kill_process_by_pid(self, pid: int, instance_id: str = "unknown") -> bool:
        """
        Kill a browser process by PID using escalating termination methods.

        Args:
            pid: Process ID to kill.
            instance_id: Instance identifier for diagnostics.

        Returns:
            bool: True if the process was killed or already absent.
        """
        try:
            if not psutil.pid_exists(pid):
                debug_logger.log_info(
                    "process_cleanup",
                    "kill_process",
                    f"Process {pid} for {instance_id} already terminated",
                )
                return True

            try:
                process = psutil.Process(pid)
                process_name = process.name()
                if not self._is_browser_process_name(process_name):
                    debug_logger.log_warning(
                        "process_cleanup",
                        "kill_process",
                        f"PID {pid} is not a browser process ({process_name}), skipping",
                    )
                    return False
            except psutil.NoSuchProcess:
                return True
            except Exception as error:
                debug_logger.log_warning(
                    "process_cleanup",
                    "kill_process",
                    f"Could not verify process {pid}: {error}",
                )

            try:
                process = psutil.Process(pid)
                process.terminate()
                try:
                    process.wait(timeout=3)
                    debug_logger.log_info(
                        "process_cleanup",
                        "kill_process",
                        f"Process {pid} for {instance_id} terminated gracefully",
                    )
                    return True
                except psutil.TimeoutExpired:
                    pass
            except psutil.NoSuchProcess:
                return True
            except Exception as error:
                debug_logger.log_warning(
                    "process_cleanup",
                    "kill_process",
                    f"Failed to terminate process {pid} gracefully: {error}",
                )

            try:
                process = psutil.Process(pid)
                process.kill()
                try:
                    process.wait(timeout=2)
                    debug_logger.log_info(
                        "process_cleanup",
                        "kill_process",
                        f"Process {pid} for {instance_id} force killed",
                    )
                    return True
                except psutil.TimeoutExpired:
                    debug_logger.log_warning(
                        "process_cleanup",
                        "kill_process",
                        f"Process {pid} for {instance_id} did not die after force kill",
                    )
                    return False
            except psutil.NoSuchProcess:
                return True
            except Exception as error:
                debug_logger.log_error(
                    "process_cleanup",
                    "kill_process",
                    error,
                )
                return False
        except Exception as error:
            debug_logger.log_error(
                "process_cleanup",
                "kill_process",
                error,
            )
            return False

    def _cleanup_all_tracked(self):
        """
        Clean up this server's own browser processes and temp profiles on shutdown.

        Entries owned by other servers are never touched.

        Returns:
            None
        """
        if not self.browser_processes:
            debug_logger.log_info(
                "process_cleanup",
                "cleanup_all",
                "No browser processes to clean up",
            )
            return

        debug_logger.log_info(
            "process_cleanup",
            "cleanup_all",
            f"Cleaning up {len(self.browser_processes)} browser processes...",
        )

        cleaned_count = 0
        for instance_id in list(self.browser_processes.keys()):
            if self.kill_browser_process(instance_id) or self.finalize_browser_process(instance_id):
                cleaned_count += 1

        debug_logger.log_info(
            "process_cleanup",
            "cleanup_all",
            f"Cleaned up {cleaned_count} tracked browser process entries",
        )

        self._save_tracked_pids()

    def get_tracked_processes(self) -> Dict[str, int]:
        """
        Return currently tracked browser PIDs keyed by instance id.

        Returns:
            Dict[str, int]: Mapping of instance id to process id.
        """
        return {
            instance_id: metadata["pid"]
            for instance_id, metadata in self.browser_processes.items()
            if isinstance(metadata.get("pid"), int)
        }

    def is_process_alive(self, instance_id: str) -> bool:
        """
        Check whether a tracked process is still alive.

        Args:
            instance_id: Browser instance identifier.

        Returns:
            bool: True if the tracked process still exists.
        """
        metadata = self.browser_processes.get(instance_id)
        if metadata is None:
            return False

        pid = metadata.get("pid")
        if not isinstance(pid, int):
            return bool(self._get_browser_pids_for_profile(metadata.get("user_data_dir")))

        return psutil.pid_exists(pid) or bool(
            self._get_browser_pids_for_profile(metadata.get("user_data_dir"))
        )


process_cleanup = ProcessCleanup()
