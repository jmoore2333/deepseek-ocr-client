"""F38/F39/F78: pinned revisions, offline-first resolution, verified and cancellable downloads."""
import hashlib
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
        self.assertLess(time.monotonic() - started, 30)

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

    def test_stalled_download_fails(self):
        spec = spec_for()
        with self.assertRaises(model_store.ModelStoreError) as caught:
            model_store.download_files(self.cache, spec, spec.files, stall_seconds=1, poll_seconds=0.2,
                                       environ=self.environ(self.silent_server()), python_executable=sys.executable)
        self.assertEqual(caught.exception.error_code, 'download_failed')
        self.assertIn('stalled', str(caught.exception))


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
