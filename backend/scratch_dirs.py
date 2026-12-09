"""Backend scratch space under <data root>/tmp.

Uploads, normalized images and rendered PDF pages are copies of the user's
documents, so they live in the app's own data root (not the system temp dir)
in a per-process session folder: <data root>/tmp/session-<instance>/. Request
folders inside it are removed when the request ends, the session folder when
the backend exits normally, and a sweep at startup removes the session folders
of backends that are no longer running (killed, crashed, power loss).

The data root can be a folder the user chose (DEEPSEEK_OCR_DATA_DIR), so the
sweep is deliberately narrow: it acts only inside a tmp folder that carries
the backend's marker file, which the backend writes only into a tmp folder it
created itself; only on entries named session-* that hold a readable owner
file; never follows symbolic links and never touches a session whose owner
process is alive.
"""
import json
import os
import re
import shutil
import tempfile
import threading
import time

MARKER_NAME = '.deepseek-ocr-scratch'
MARKER_TEXT = 'Scratch space of the DeepSeek OCR backend. Session folders here are removed automatically.\n'
OWNER_FILE = 'owner.json'
SESSION_PREFIX = 'session-'
_SESSION_NAME = re.compile(r'^session-[A-Za-z0-9_-]{1,64}$')
_SAFE_INSTANCE = re.compile(r'[^A-Za-z0-9_-]')


def is_process_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied: it exists.
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _remove_tree(path):
    """Remove a directory tree without following links; a link itself is just unlinked."""
    if os.path.islink(path):
        os.unlink(path)
        return
    shutil.rmtree(path, ignore_errors=True)


class ScratchSpace:
    def __init__(self, root, instance_id, pid=None):
        self.root = os.path.abspath(root)
        safe_instance = _SAFE_INSTANCE.sub('', str(instance_id or ''))[:64] or 'standalone'
        self.session_dir = os.path.join(self.root, SESSION_PREFIX + safe_instance)
        self.pid = pid if pid is not None else os.getpid()
        self._lock = threading.Lock()
        self._ready = False

    def _ensure_root(self):
        if os.path.islink(self.root):
            raise RuntimeError(f'Scratch folder {self.root} is a symbolic link; refusing to use it.')
        try:
            os.makedirs(self.root)
        except FileExistsError:
            return  # Ours from an earlier run (marked), or the user's own: then it is never swept.
        with open(os.path.join(self.root, MARKER_NAME), 'w', encoding='utf-8') as handle:
            handle.write(MARKER_TEXT)

    def ensure_session(self):
        """Create (once) and return this process's session folder."""
        with self._lock:
            if self._ready and os.path.isdir(self.session_dir):
                return self.session_dir
            self._ensure_root()
            os.makedirs(self.session_dir, exist_ok=True)
            with open(os.path.join(self.session_dir, OWNER_FILE), 'w', encoding='utf-8') as handle:
                json.dump({'pid': self.pid, 'created_at': time.time()}, handle)
            self._ready = True
            return self.session_dir

    def make_request_dir(self, prefix):
        """A new private folder for one request or job inside the session folder."""
        return tempfile.mkdtemp(prefix=f'{prefix}-', dir=self.ensure_session())

    def subdir(self, name):
        path = os.path.join(self.ensure_session(), name)
        os.makedirs(path, exist_ok=True)
        return path

    def remove_session(self):
        with self._lock:
            if os.path.isdir(self.session_dir):
                _remove_tree(self.session_dir)
            self._ready = False

    def sweep_stale_sessions(self):
        """Remove session folders of backends that are gone. Returns the removed folder names."""
        marker = os.path.join(self.root, MARKER_NAME)
        if os.path.islink(self.root) or not os.path.isfile(marker):
            return []
        removed = []
        for entry in os.scandir(self.root):
            if not _SESSION_NAME.match(entry.name) or entry.path == self.session_dir:
                continue
            if entry.is_symlink():
                os.unlink(entry.path)
                removed.append(entry.name)
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
            try:
                with open(os.path.join(entry.path, OWNER_FILE), 'r', encoding='utf-8') as handle:
                    owner_pid = json.load(handle).get('pid')
            except (OSError, ValueError, AttributeError):
                # Not a session folder of ours (or one whose owner is still writing its owner file).
                continue
            if owner_pid is not None and is_process_alive(owner_pid):
                continue
            _remove_tree(entry.path)
            removed.append(entry.name)
        return removed


def remove_dir_quietly(path):
    if path and os.path.lexists(path):
        _remove_tree(path)
