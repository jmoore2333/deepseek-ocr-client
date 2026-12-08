"""F58: copies of user documents live in <data root>/tmp and are removed on exit or at the next start."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import scratch_dirs
from isolated_backend import ocr_server


def dead_pid():
    process = subprocess.Popen([sys.executable, '-c', 'pass'])
    process.wait()
    return process.pid


class ScratchSpaceTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name) / 'tmp'

    def make_session(self, name, pid):
        session = self.root / name
        (session / 'uploads').mkdir(parents=True)
        (session / 'uploads' / 'input.pdf').write_bytes(b'%PDF-')
        (session / scratch_dirs.OWNER_FILE).write_text(json.dumps({'pid': pid}))
        return session

    def test_session_lifecycle(self):
        space = scratch_dirs.ScratchSpace(str(self.root), 'abc/../def')
        request_dir = space.make_request_dir('ocr')
        self.assertTrue(request_dir.startswith(space.session_dir + os.sep))
        self.assertEqual(os.path.basename(space.session_dir), 'session-abcdef')
        self.assertTrue((self.root / scratch_dirs.MARKER_NAME).is_file())
        space.remove_session()
        self.assertFalse(os.path.exists(space.session_dir))

    def test_sweep_removes_only_sessions_of_stopped_backends(self):
        space = scratch_dirs.ScratchSpace(str(self.root), 'current')
        space.ensure_session()
        stale = self.make_session('session-stale', dead_pid())
        unowned = self.make_session('session-unowned', None)
        live = self.make_session('session-live', os.getpid())
        other = self.root / 'user-folder'
        other.mkdir()
        removed = space.sweep_stale_sessions()
        self.assertEqual(sorted(removed), ['session-stale', 'session-unowned'])
        self.assertFalse(stale.exists())
        self.assertFalse(unowned.exists())
        self.assertTrue(live.exists())
        self.assertTrue(other.exists())
        self.assertTrue(os.path.isdir(space.session_dir))

    @unittest.skipIf(os.name == 'nt', 'symbolic links need extra rights on Windows')
    def test_sweep_never_follows_links(self):
        space = scratch_dirs.ScratchSpace(str(self.root), 'current')
        space.ensure_session()
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / 'precious.txt').write_text('keep')
        os.symlink(outside, self.root / 'session-link')
        self.assertEqual(space.sweep_stale_sessions(), ['session-link'])
        self.assertTrue((outside / 'precious.txt').exists())

    def test_no_sweep_without_the_marker(self):
        self.root.mkdir()
        self.make_session('session-stale', dead_pid())
        space = scratch_dirs.ScratchSpace(str(self.root), 'current')
        self.assertEqual(space.sweep_stale_sessions(), [])

    def test_backend_uses_the_data_root(self):
        self.assertEqual(ocr_server.SCRATCH.root, os.path.join(ocr_server.DATA_DIR, 'tmp'))
        self.assertIn('session-', ocr_server.SCRATCH.session_dir)


if __name__ == '__main__':
    unittest.main()
