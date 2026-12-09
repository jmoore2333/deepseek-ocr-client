"""F38/F39/F78: pinned revisions, offline-first resolution, verified, repairing and cancellable downloads."""
import hashlib
import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import model_store

REPO = 'example/tiny-ocr'
REVISION = '0123456789abcdef0123456789abcdef01234567'
FILES = {
    'config.json': b'{"model_type": "tiny"}\n',
    'modeling_tiny.py': b'print("reviewed code")\n',
    'model.safetensors': b'\x00' * 4096,
}
LFS_FILES = {'model.safetensors'}


def git_oid(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def fixture_manifest():
    entries = []
    for path, data in FILES.items():
        entry = {'path': path, 'size': len(data), 'git_oid': git_oid(data)}
        if path in LFS_FILES:
            entry['sha256'] = hashlib.sha256(data).hexdigest()
        entries.append(entry)
    return {'schema': 1, 'models': {f'{REPO}@{REVISION}': {'files': entries}}}


def build_cache(cache_dir, files=FILES, use_links=True):
    """A Hugging Face cache layout: blobs named by hash, snapshot entries linking to them."""
    manifest = {entry['path']: entry for entry in fixture_manifest()['models'][f'{REPO}@{REVISION}']['files']}
    repo = Path(cache_dir) / ('models--' + REPO.replace('/', '--'))
    snapshot = repo / 'snapshots' / REVISION
    (repo / 'blobs').mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    (repo / 'refs').mkdir(exist_ok=True)
    (repo / 'refs' / 'main').write_text(REVISION)
    for path, data in files.items():
        entry = manifest[path]
        blob = repo / 'blobs' / (entry.get('sha256') or entry['git_oid'])
        blob.write_bytes(data)
        target = snapshot / path
        if use_links:
            os.symlink(os.path.join('..', '..', 'blobs', blob.name), target)
        else:
            target.write_bytes(data)
    return snapshot


def spec_for(manifest=None, environ=None):
    environ = environ if environ is not None else {
        'DEEPSEEK_OCR_MODEL_NAME': REPO, 'DEEPSEEK_OCR_MODEL_REVISION': REVISION}
    return model_store.resolve_model_spec('torch', environ, manifest if manifest is not None else fixture_manifest())


class CacheTestCase(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.cache = temp_dir.name


class ModelSpecTests(unittest.TestCase):
    def test_pinned_defaults(self):
        torch_spec = model_store.resolve_model_spec('torch', {})
        mlx_spec = model_store.resolve_model_spec('mlx', {})
        self.assertEqual((torch_spec.repo_id, torch_spec.revision),
                         ('deepseek-ai/DeepSeek-OCR-2', 'aaa02f3811945a91062062994c5c4a3f4c0af2b0'))
        self.assertEqual((mlx_spec.repo_id, mlx_spec.revision),
                         ('mlx-community/DeepSeek-OCR-2-8bit', '17e005594620469a9aca994d21834f9886cc0b69'))
        for spec in (torch_spec, mlx_spec):
            names = {entry.path for entry in spec.files}
            self.assertIn('config.json', names)
            self.assertTrue(any(name.endswith('.safetensors') for name in names))
            self.assertTrue(spec.pinned)
        self.assertTrue(any(entry.path.endswith('.py') and not entry.is_lfs for entry in torch_spec.files))
        self.assertGreater(torch_spec.total_bytes, 6 * 10**9)
        self.assertGreater(mlx_spec.total_bytes, 3 * 10**9)

    def test_overrides_must_be_pinned(self):
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.resolve_model_spec('torch', {'DEEPSEEK_OCR_MODEL_NAME': 'someone/model'})
        self.assertEqual(caught.exception.error_code, 'load_failed')
        with self.assertRaises(model_store.ModelStoreError):
            model_store.resolve_model_spec('torch', {'DEEPSEEK_OCR_MODEL_NAME': '../../etc',
                                                     'DEEPSEEK_OCR_MODEL_REVISION': REVISION})
        spec = model_store.resolve_model_spec('torch', {'DEEPSEEK_OCR_MODEL_NAME': 'someone/model',
                                                        'DEEPSEEK_OCR_MODEL_REVISION': REVISION.upper()})
        self.assertEqual((spec.revision, spec.files, spec.pinned), (REVISION, None, False))
        self.assertTrue(spec.warnings)

    def test_legacy_name_and_local_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            spec = model_store.resolve_model_spec('mlx', {'MODEL_NAME': folder})
            self.assertEqual(spec.local_dir, os.path.abspath(folder))
            self.assertEqual(len(spec.warnings), 2)


@unittest.skipIf(os.name == 'nt', 'symbolic links need extra rights on Windows')
class OfflineResolutionTests(CacheTestCase):
    def test_cached_model_resolves_without_any_network_request(self):
        snapshot = build_cache(self.cache)
        requests_sent = []

        def refuse(*_args, **_kwargs):
            requests_sent.append(1)
            raise AssertionError('network access during local resolution')

        environ = dict(os.environ, HF_ENDPOINT='http://127.0.0.1:9')
        environ.pop('HF_HUB_OFFLINE', None)
        with mock.patch('requests.adapters.HTTPAdapter.send', refuse), \
                mock.patch.object(socket, 'create_connection', refuse):
            started = time.monotonic()
            folder = model_store.ensure_model(self.cache, spec_for(), environ=environ)
            elapsed = time.monotonic() - started
        self.assertEqual(folder, str(snapshot))
        self.assertEqual(requests_sent, [])
        self.assertLess(elapsed, 1.0)

    def test_tampered_code_and_wrong_blobs_are_detected(self):
        snapshot = build_cache(self.cache)
        code = snapshot / 'modeling_tiny.py'
        blob = Path(os.path.realpath(code))
        blob.write_bytes(b'print("changed")\n#####\n')  # Same length is not required: size check first.
        folder, problems = model_store.resolve_local(self.cache, spec_for())
        self.assertIsNone(folder)
        self.assertIn('modeling_tiny.py', problems)
        blob.write_bytes(FILES['modeling_tiny.py'][:-2] + b'!\n')
        self.assertIn('differs', model_store.resolve_local(self.cache, spec_for())[1]['modeling_tiny.py'])

    def test_missing_model_offline(self):
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.ensure_model(self.cache, spec_for(), environ={'HF_HUB_OFFLINE': '1'})
        self.assertEqual(caught.exception.error_code, 'offline_model_missing')

    def test_copied_files_without_links_are_accepted(self):
        build_cache(self.cache, use_links=False)
        self.assertIsNotNone(model_store.resolve_local(self.cache, spec_for())[0])

    def test_progress_counts_partial_downloads(self):
        spec = spec_for()
        build_cache(self.cache, files={'config.json': FILES['config.json']})
        weights = next(entry for entry in spec.files if entry.path == 'model.safetensors')
        blobs = Path(self.cache) / ('models--' + REPO.replace('/', '--')) / 'blobs'
        (blobs / (weights.blob_name + '.incomplete')).write_bytes(b'\x00' * 1000)
        progress = model_store.measure_progress(self.cache, spec, spec.files)
        self.assertEqual(progress.bytes_done, len(FILES['config.json']) + 1000)
        self.assertEqual((progress.files_done, progress.files_total), (1, 3))
        self.assertEqual(progress.total_bytes, sum(len(data) for data in FILES.values()))


class DownloadTests(CacheTestCase):
    """The real download child process, against local endpoints that refuse or never answer."""

    def environ(self, endpoint):
        environ = dict(os.environ, HF_ENDPOINT=endpoint, HF_HUB_ETAG_TIMEOUT='30', HF_HUB_DOWNLOAD_TIMEOUT='30')
        environ.pop('HF_HUB_OFFLINE', None)
        return environ

    def test_unreachable_hub_reports_offline(self):
        started = time.monotonic()
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.ensure_model(self.cache, spec_for(), environ=self.environ('http://127.0.0.1:9'),
                                     stall_seconds=60)
        self.assertEqual(caught.exception.error_code, 'offline_model_missing', str(caught.exception))
        # Reported as offline, not after the 60 s stall timer. Windows takes about
        # 2 s per refused connection to localhost, and the hub client retries:
        # about 35 s on GitHub's Windows runners, a second or two elsewhere.
        self.assertLess(time.monotonic() - started, 50)

    def silent_server(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(('127.0.0.1', 0))
        server.listen(8)
        self.addCleanup(server.close)
        return f'http://127.0.0.1:{server.getsockname()[1]}'

    def test_cancel_stops_a_hanging_download(self):
        cancel = threading.Event()
        threading.Timer(1.0, cancel.set).start()
        stages = []
        started = time.monotonic()
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.ensure_model(self.cache, spec_for(), environ=self.environ(self.silent_server()),
                                     cancel_event=cancel, on_stage=stages.append, stall_seconds=60)
        self.assertEqual(caught.exception.error_code, 'cancelled')
        self.assertEqual(stages, ['resolving', 'downloading'])
        self.assertLess(time.monotonic() - started, 15)

    def test_the_download_process_verifies_tls_with_the_os_store(self):
        """The download runs in its own process, so it loads truststore itself (2.1 locks), like the backend."""
        import subprocess
        request = {'cache_dir': str(self.cache), 'repo_id': 'example/model', 'revision': '0' * 40, 'files': []}
        worker = os.path.join(os.path.dirname(model_store.__file__), 'model_store.py')
        # stdin stays open while it works: the worker exits when it closes (its parent died).
        process = subprocess.Popen([sys.executable, '-u', worker, '--download-worker'], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   env=model_store._child_environment(str(self.cache), self.environ('http://127.0.0.1:9')))
        try:
            process.stdin.write((json.dumps(request) + '\n').encode('utf-8'))
            process.stdin.flush()
            output = process.stdout.read().decode('utf-8')
            returncode = process.wait(timeout=60)
            errors = process.stderr.read().decode('utf-8', 'replace')
        finally:
            process.stdin.close()
            process.stdout.close()
            process.stderr.close()
            if process.poll() is None:
                process.kill()
                process.wait()
        events = [json.loads(line) for line in output.splitlines() if line.strip()]
        try:
            import truststore  # noqa: F401
        except ImportError:  # a runtime from before 2.1
            expected = 'certifi'
        else:
            expected = 'system'
        self.assertEqual(events[:1], [{'event': 'tls', 'trust': expected}], errors)
        self.assertEqual(returncode, 0, errors)

    def test_stalled_download_fails(self):
        spec = spec_for()
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.download_files(self.cache, spec, spec.files, stall_seconds=1, poll_seconds=0.2,
                                       environ=self.environ(self.silent_server()), python_executable=sys.executable)
        self.assertEqual(caught.exception.error_code, 'download_failed')
        self.assertIn('stalled', str(caught.exception))


class FakeHub:
    """A local stand-in for huggingface.co's resolve endpoint (HEAD and GET) serving the fixture files.

    xet: describe the LFS files as Xet-backed, like huggingface.co does. This hub has no Xet service, so
    only a plain HTTP download of them can succeed. GET answers a Range request (resume) with 206.
    trickle: (piece bytes, seconds between pieces) for a slow but steady connection.
    """

    def __init__(self, files=FILES, xet=False, trickle=None):
        self.files = dict(files)
        self.requests = []
        self.ranges = []
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def answer(self, send_body):
                prefix = f'/{REPO}/resolve/{REVISION}/'
                path = unquote(self.path.split('?')[0])
                name = path[len(prefix):] if path.startswith(prefix) else None
                hub.requests.append((self.command, name))
                if name not in FILES:
                    self.send_error(404)
                    return
                data = hub.files[name]  # The metadata always describes the reviewed file.
                start = 0
                requested = self.headers.get('Range') if send_body else None
                if requested:
                    hub.ranges.append((name, requested))
                    start = int(requested.removeprefix('bytes=').split('-')[0])
                self.send_response(206 if start else 200)
                self.send_header('X-Repo-Commit', REVISION)
                self.send_header('ETag', f'"{git_oid(FILES[name])}"')
                if name in LFS_FILES:
                    self.send_header('X-Linked-Etag', f'"{hashlib.sha256(FILES[name]).hexdigest()}"')
                    self.send_header('X-Linked-Size', str(len(FILES[name])))
                    if xet:
                        self.send_header('X-Xet-Hash', hashlib.sha256(b'xet' + FILES[name]).hexdigest())
                        self.send_header('X-Xet-Refresh-Route', f'/api/models/{REPO}/xet-read-token/{REVISION}')
                if start:
                    self.send_header('Content-Range', f'bytes {start}-{len(data) - 1}/{len(data)}')
                self.send_header('Content-Length', str(len(data) - start))
                self.end_headers()
                if send_body and trickle:
                    piece, pause = trickle
                    try:
                        for offset in range(start, len(data), piece):
                            self.wfile.write(data[offset:offset + piece])
                            self.wfile.flush()
                            time.sleep(pause)
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # The download process was stopped.
                elif send_body:
                    self.wfile.write(data[start:])

            def do_HEAD(self):
                self.answer(False)

            def do_GET(self):
                self.answer(True)

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f'http://127.0.0.1:{self.server.server_address[1]}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def downloaded(self):
        return sorted(name for method, name in self.requests if method == 'GET')


@unittest.skipIf(os.name == 'nt', 'symbolic links need extra rights on Windows')
class RepairTests(CacheTestCase):
    """R5: cached files that fail the check are downloaded again, not trusted because they exist."""

    def start_hub(self, files=FILES, xet=False, trickle=None):
        hub = FakeHub(files, xet=xet, trickle=trickle)
        self.addCleanup(hub.close)
        environ = dict(os.environ, HF_ENDPOINT=hub.endpoint, HF_HUB_ETAG_TIMEOUT='10', HF_HUB_DOWNLOAD_TIMEOUT='10')
        environ.pop('HF_HUB_OFFLINE', None)
        return hub, environ

    def assert_reviewed(self, snapshot):
        for path, data in FILES.items():
            self.assertEqual((snapshot / path).read_bytes(), data, path)
        self.assertEqual(model_store.resolve_local(self.cache, spec_for()), (str(snapshot), {}))

    def test_damaged_and_relinked_files_are_downloaded_again(self):
        snapshot = build_cache(self.cache)
        code_blob = Path(os.path.realpath(snapshot / 'modeling_tiny.py'))
        code_blob.write_bytes(FILES['modeling_tiny.py'][:-2] + b'!\n')  # Same size, other content.
        stray = snapshot.parent.parent / 'blobs' / ('0' * 64)
        stray.write_bytes(b'not the weights')
        (snapshot / 'model.safetensors').unlink()
        os.symlink(os.path.join('..', '..', 'blobs', stray.name), snapshot / 'model.safetensors')
        self.assertEqual(sorted(model_store.resolve_local(self.cache, spec_for())[1]),
                         ['model.safetensors', 'modeling_tiny.py'])
        hub, environ = self.start_hub()
        folder = model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=30)
        self.assertEqual(folder, str(snapshot))
        self.assert_reviewed(snapshot)
        self.assertEqual(hub.downloaded(), ['model.safetensors', 'modeling_tiny.py'])  # config.json was fine.
        hub.requests.clear()
        model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=30)
        self.assertEqual(hub.requests, [])  # Repaired for good: the next load stays offline.

    def test_xet_backed_weights_download_over_https_and_continue_a_partial_download(self):
        """hf-xet restarts a file after a cancel; the worker turns it off unless the user set HF_HUB_DISABLE_XET."""
        snapshot = build_cache(self.cache, files={name: data for name, data in FILES.items()
                                                  if name != 'model.safetensors'})
        weights = FILES['model.safetensors']
        partial = snapshot.parent.parent / 'blobs' / (hashlib.sha256(weights).hexdigest() + '.incomplete')
        partial.write_bytes(weights[:1000])  # What a cancelled download left behind.
        hub, environ = self.start_hub(xet=True)
        environ.pop('HF_HUB_DISABLE_XET', None)
        model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=30)
        self.assert_reviewed(snapshot)
        self.assertEqual(hub.ranges, [('model.safetensors', 'bytes=1000-')])
        self.assertEqual(model_store._child_environment(str(self.cache), {})['HF_HUB_DISABLE_XET'], '1')
        self.assertEqual(model_store._child_environment(str(self.cache), {'HF_HUB_DISABLE_XET': '0'})
                         ['HF_HUB_DISABLE_XET'], '0')

    def test_a_slow_but_steady_download_is_not_declared_stalled(self):
        # About 1.6 MB/s in 64 KB pieces, never idle, for about 4 s: longer than the stall limit. With
        # huggingface_hub's 10 MiB write chunks the .incomplete file stayed empty until the end.
        weights = bytes(range(256)) * (6 * 1024 * 4)
        with mock.patch.dict(FILES, {'model.safetensors': weights}):
            snapshot = build_cache(self.cache, files={name: data for name, data in FILES.items()
                                                      if name != 'model.safetensors'})
            hub, environ = self.start_hub(FILES, trickle=(64 * 1024, 0.04))
            model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=3)
            self.assert_reviewed(snapshot)

    def test_copied_files_and_damaged_blobs_of_missing_entries_are_replaced(self):
        snapshot = build_cache(self.cache, use_links=False)
        (snapshot / 'config.json').write_bytes(b'{"model_type": "other"}\n')
        # A missing entry whose blob is still cached but damaged: a plain download would link it as it is.
        (snapshot / 'modeling_tiny.py').unlink()
        blob = snapshot.parent.parent / 'blobs' / git_oid(FILES['modeling_tiny.py'])
        blob.write_bytes(b'print("changed")\n')
        hub, environ = self.start_hub()
        model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=30)
        self.assert_reviewed(snapshot)
        self.assertEqual(hub.downloaded(), ['config.json', 'modeling_tiny.py'])

    def test_a_download_that_stays_wrong_is_removed_and_reported(self):
        snapshot = build_cache(self.cache, files={name: data for name, data in FILES.items()
                                                  if name != 'model.safetensors'})
        hub, environ = self.start_hub(dict(FILES, **{'model.safetensors': b'\x01' * 4096}))
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.ensure_model(self.cache, spec_for(), environ=environ, stall_seconds=30)
        self.assertEqual(caught.exception.error_code, 'download_failed')
        self.assertIn('model.safetensors', str(caught.exception))
        self.assertIn('it was removed', str(caught.exception))
        self.assertFalse(os.path.lexists(snapshot / 'model.safetensors'))
        weights_blob = snapshot.parent.parent / 'blobs' / hashlib.sha256(FILES['model.safetensors']).hexdigest()
        self.assertFalse(weights_blob.exists())


class ManifestTests(unittest.TestCase):
    def test_manifest_lists_only_pinned_models(self):
        manifest = model_store.load_manifest()
        self.assertEqual(sorted(manifest['models']), sorted(f'{repo}@{rev}' for repo, rev in
                                                            model_store.PINNED_MODELS.values()))
        for key, entry in manifest['models'].items():
            for item in entry['files']:
                with self.subTest(model=key, path=item['path']):
                    self.assertRegex(item['git_oid'], r'^[0-9a-f]{40}$')
                    self.assertNotIn('..', item['path'])
                    if 'sha256' in item:
                        self.assertRegex(item['sha256'], r'^[0-9a-f]{64}$')
        json.dumps(manifest)


if __name__ == '__main__':
    unittest.main()
