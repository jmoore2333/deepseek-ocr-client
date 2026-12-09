"""Security tests for the backend's local API contract.

Covers findings F06r (no CORS, Origin/Host/token gate), F17 (OS-assigned port,
instance identity, discovery file, bind errors), F79 (no-store responses) and the
empty-queue run folder. Needs only Flask besides the standard library; run it with
the backend's Python environment from the repository root:

    python -m unittest discover -s tests/backend -v
"""
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from unittest import mock

from PIL import Image

import isolated_backend as env
from isolated_backend import ocr_server

BACKEND_SCRIPT = env.PROJECT_ROOT / 'backend' / 'ocr_server.py'
POSIX = os.name == 'posix'


class GateTestCase(unittest.TestCase):
    def setUp(self):
        self.client = ocr_server.app.test_client()

    def send(self, method, path, headers=None, **kwargs):
        """Send an authenticated request; header values of None are left out."""
        merged = dict(env.AUTH_HEADERS)
        merged.update(headers or {})
        merged = {name: value for name, value in merged.items() if value is not None}
        response = self.client.open(path, method=method, headers=merged, **kwargs)
        self.addCleanup(response.close)  # File responses hold the served file open.
        return response

    def assertNoStore(self, response):
        self.assertEqual(response.headers.get('Cache-Control'), 'no-store')
        self.assertEqual(response.headers.get('X-Content-Type-Options'), 'nosniff')


class RequestGateTests(GateTestCase):
    def test_origin_header_is_rejected_on_every_route(self):
        routes = [('GET', '/health'), ('GET', '/progress'), ('POST', '/queue/clear'),
                  ('POST', '/load_model'), ('GET', '/outputs/result.mmd'), ('GET', '/no-such-route')]
        for origin in ('https://evil.example', 'null', ''):
            for method, path in routes:
                with self.subTest(origin=origin, method=method, path=path):
                    response = self.send(method, path, headers={'Origin': origin})
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.get_json(),
                                     {'success': False, 'error': 'cross-origin requests are not allowed'})

    def test_origin_is_rejected_before_any_handler_runs(self):
        item = {'id': 9001, 'filename': 'kept.png', 'status': 'pending', 'progress': 0,
                'temp_path': os.path.join(str(env.SCRATCH_DIR), 'missing-upload.png'), 'error': None}
        ocr_server.processing_queue.append(item)
        self.addCleanup(ocr_server.processing_queue.clear)
        with mock.patch.object(ocr_server, 'load_model') as load_model:
            # A top-level form POST from a web page carries Origin: null and no token.
            for path in ('/queue/clear', '/load_model'):
                response = self.send('POST', path, headers={'Origin': 'null', 'X-DeepSeek-Token': None})
                self.assertEqual(response.status_code, 403)
        load_model.assert_not_called()
        self.assertEqual(ocr_server.processing_queue, [item])

    def test_foreign_host_is_rejected(self):
        port = env.API_PORT
        for host in ('evil.example', f'evil.example:{port}', f'127.0.0.1:{port + 1}', '127.0.0.1',
                     'localhost', f'0.0.0.0:{port}', f'[::1]:{port}', f'127.0.0.1:{port}.evil.example', None):
            with self.subTest(host=host):
                response = self.send('GET', '/health', headers={'Host': host})
                self.assertEqual(response.status_code, 403)
                self.assertEqual(response.get_json(), {'success': False, 'error': 'invalid host'})

    def test_loopback_host_names_are_accepted(self):
        for host in (f'127.0.0.1:{env.API_PORT}', f'localhost:{env.API_PORT}', f'LOCALHOST:{env.API_PORT}'):
            with self.subTest(host=host):
                self.assertEqual(self.send('GET', '/health', headers={'Host': host}).status_code, 200)

    def test_missing_or_wrong_token_is_unauthorized(self):
        token = env.API_TOKEN
        for supplied in (None, '', 'wrong', token[:-1], token + 'x', token.upper(), 'töken'):
            for method, path in (('GET', '/health'), ('POST', '/queue/process'), ('GET', '/no-such-route')):
                with self.subTest(token=supplied, path=path):
                    response = self.send(method, path, headers={'X-DeepSeek-Token': supplied})
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.get_json(), {'success': False, 'error': 'unauthorized'})

    def test_valid_token_returns_health_with_instance(self):
        response = self.send('GET', '/health')
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload['status'], 'ok')
        self.assertEqual(payload['instance'], env.INSTANCE_ID)
        self.assertEqual(payload['app_version'], env.APP_VERSION)
        for key in ('model_loaded', 'model_initialized', 'loading_in_progress', 'runtime_backend',
                    'preferred_device', 'device_state', 'gpu_available', 'preferred_gpu_available',
                    'torch_available', 'mlx_available', 'cuda_memory'):
            self.assertIn(key, payload)

    def test_every_response_is_no_store(self):
        responses = {
            'ok': self.send('GET', '/health'),
            'unauthorized': self.send('GET', '/health', headers={'X-DeepSeek-Token': None}),
            'cross-origin': self.send('GET', '/health', headers={'Origin': 'https://evil.example'}),
            'not-found': self.send('GET', '/no-such-route'),
        }
        for name, response in responses.items():
            with self.subTest(response=name):
                self.assertNoStore(response)

    def test_no_cors_headers_are_sent(self):
        preflight = {'Origin': 'https://evil.example', 'Access-Control-Request-Method': 'POST'}
        responses = [
            self.send('GET', '/health'),
            self.send('GET', '/health', headers={'Origin': 'https://evil.example'}),
            self.send('OPTIONS', '/queue/add', headers=preflight),
            self.send('OPTIONS', '/health'),
        ]
        for response in responses:
            with self.subTest(status=response.status_code):
                cors_headers = [name for name in response.headers.keys() if name.lower().startswith('access-control-')]
                self.assertEqual(cors_headers, [])


class FileServingTests(GateTestCase):
    def setUp(self):
        super().setUp()
        self.output_dir = Path(ocr_server.OUTPUT_DIR)
        self.figure = self.output_dir / 'images' / 'figure.jpg'
        self.figure.parent.mkdir(parents=True, exist_ok=True)
        self.figure.write_bytes(b'\xff\xd8\xff\xe0figure-bytes')
        self.secret = Path(ocr_server.DATA_DIR) / 'secret.txt'
        self.secret.write_text('top secret', encoding='utf-8')
        self.addCleanup(self.figure.unlink)
        self.addCleanup(self.secret.unlink)

    def test_output_files_are_served_no_store(self):
        response = self.send('GET', '/outputs/images/figure.jpg')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b'\xff\xd8\xff\xe0figure-bytes')
        self.assertNoStore(response)

    def test_output_path_traversal_is_blocked(self):
        for path in ('/outputs/../secret.txt', '/outputs/%2e%2e/secret.txt', '/outputs/..%2fsecret.txt',
                     '/outputs/images/../../secret.txt', '/outputs/' + str(self.secret).lstrip('/'),
                     '/outputs/' + str(self.secret)):
            with self.subTest(path=path):
                response = self.send('GET', path, follow_redirects=True)
                self.assertEqual(response.status_code, 404)
                self.assertNotIn(b'top secret', response.data)

    def test_current_page_image_is_served_no_store(self):
        page = Path(ocr_server.DATA_DIR) / 'page_0001.jpg'
        page.write_bytes(b'\xff\xd8\xff\xe0page-bytes')
        self.addCleanup(page.unlink)
        ocr_server.update_progress('processing', 'ocr', 'Rendering page', 1, current_page_image=str(page))
        self.addCleanup(ocr_server.update_progress, 'idle', '', '', 0, 0)

        response = self.send('GET', '/current_page_image?t=1')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data, b'\xff\xd8\xff\xe0page-bytes')
        self.assertNoStore(response)


class QueueRunFolderTests(GateTestCase):
    def queue_folders(self):
        output_dir = Path(ocr_server.OUTPUT_DIR)
        return sorted(output_dir.glob('queue_*')) if output_dir.is_dir() else []

    def test_processing_an_empty_queue_creates_no_run_folder(self):
        self.assertEqual(ocr_server.processing_queue, [])
        with mock.patch.object(ocr_server, 'is_model_ready', return_value=True):
            response = self.send('POST', '/queue/process')
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual((payload['status'], payload['total'], payload['queue_folder']), ('success', 0, None))
        self.assertEqual(self.queue_folders(), [])
        self.assertFalse(ocr_server.queue_processing_active)

    def test_forged_queue_runs_have_no_side_effects(self):
        with mock.patch.object(ocr_server, 'load_model') as load_model:
            for _ in range(3):
                response = self.send('POST', '/queue/process', headers={'Origin': 'null', 'X-DeepSeek-Token': None})
                self.assertEqual(response.status_code, 403)
        load_model.assert_not_called()
        self.assertEqual(self.queue_folders(), [])


class ConfigurationTests(unittest.TestCase):
    def test_paths_follow_the_environment(self):
        self.assertEqual(ocr_server.DATA_DIR, os.path.abspath(env.DATA_DIR))
        self.assertEqual(ocr_server.OUTPUT_DIR, os.path.join(ocr_server.DATA_DIR, 'outputs'))
        self.assertEqual(ocr_server.MODEL_CACHE_DIR, os.path.abspath(env.MODEL_DIR))
        self.assertEqual(ocr_server.DISCOVERY_FILE, os.path.abspath(env.DISCOVERY_FILE))

    def test_data_dir_prefers_the_new_variable_over_the_legacy_one(self):
        resolve = ocr_server.resolve_data_dir
        self.assertEqual(resolve({'DEEPSEEK_OCR_DATA_DIR': 'new', 'DEEPSEEK_OCR_CACHE_DIR': 'legacy'}),
                         os.path.abspath('new'))
        self.assertEqual(resolve({'DEEPSEEK_OCR_CACHE_DIR': 'legacy'}), os.path.abspath('legacy'))
        self.assertEqual(resolve({}), os.path.abspath(ocr_server.default_data_root()))

    def test_standalone_defaults_match_the_desktop_app(self):
        # Mirrors the data layout and discovery-file contract used by main.js.
        cases = [
            ('Darwin', {}, ('Library', 'Application Support', 'deepseek-ocr-client', 'ocr-data'),
             ('Library', 'Application Support', 'deepseek-ocr-client')),
            ('Windows', {'LOCALAPPDATA': 'local-app-data', 'APPDATA': 'roaming-app-data'},
             'local-app-data', 'roaming-app-data'),
            ('Windows', {}, ('AppData', 'Local', 'deepseek-ocr-client'), ('AppData', 'Roaming', 'deepseek-ocr-client')),
            ('Linux', {'XDG_DATA_HOME': 'xdg-data', 'XDG_CONFIG_HOME': 'xdg-config'}, 'xdg-data', 'xdg-config'),
            ('Linux', {}, ('.local', 'share', 'deepseek-ocr-client'), ('.config', 'deepseek-ocr-client')),
        ]
        cleared = {name: '' for name in ('APPDATA', 'LOCALAPPDATA', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME')}
        for system, overrides, data_root, user_data in cases:
            with self.subTest(system=system, overrides=overrides), \
                    mock.patch.object(ocr_server.platform, 'system', return_value=system), \
                    mock.patch.dict(os.environ, {**cleared, **overrides}):
                home = os.path.expanduser('~')

                def expected(spec):
                    if isinstance(spec, tuple):
                        return os.path.join(home, *spec)
                    return os.path.join(spec, 'deepseek-ocr-client')

                self.assertEqual(ocr_server.default_data_root(), expected(data_root))
                self.assertEqual(ocr_server.default_user_data_dir(), expected(user_data))

    def test_listen_address_parsing(self):
        self.assertEqual(ocr_server.parse_listen_port(None), 0)
        self.assertEqual(ocr_server.parse_listen_port(' 0 '), 0)
        self.assertEqual(ocr_server.parse_listen_port('65535'), 65535)
        for bad in ('-1', '65536', 'abc', '1.5'):
            with self.subTest(port=bad), self.assertRaises(ValueError):
                ocr_server.parse_listen_port(bad)
        self.assertEqual(ocr_server.parse_listen_host(None), '127.0.0.1')
        self.assertEqual(ocr_server.parse_listen_host('127.0.0.2'), '127.0.0.2')
        for bad in ('0.0.0.0', '192.168.1.20', '::1', 'localhost', 'example.com'):
            with self.subTest(host=bad), self.assertRaises(ValueError):
                ocr_server.parse_listen_host(bad)


class TlsTrustTests(unittest.TestCase):
    """With truststore (the 2.1 locks) the backend trusts the OS store; the download process: test_model_store."""

    def test_diagnostics_report_which_certificates_verify_tls(self):
        import ssl
        runtime = ocr_server.collect_runtime_diagnostics()['runtime']
        try:
            import truststore
        except ImportError:  # a runtime from before 2.1
            self.assertEqual(runtime['tls_trust'], 'certifi')
            return
        self.assertEqual(runtime['tls_trust'], 'system')
        self.assertIs(ssl.SSLContext, truststore.SSLContext)


class DiscoveryFileTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.directory = Path(temp_dir.name) / 'user-data'
        self.path = self.directory / 'backend.json'

    def test_record_describes_this_backend(self):
        record = ocr_server.build_discovery_record(43210)
        self.assertEqual(set(record), {'schema', 'url', 'port', 'token', 'instance', 'pid',
                                       'app_version', 'data_dir', 'started_at'})
        self.assertEqual(record['schema'], 1)
        self.assertEqual(record['url'], 'http://127.0.0.1:43210')
        self.assertEqual(record['port'], 43210)
        self.assertEqual(record['token'], env.API_TOKEN)
        self.assertEqual(record['instance'], env.INSTANCE_ID)
        self.assertEqual(record['pid'], os.getpid())
        self.assertEqual(record['app_version'], env.APP_VERSION)
        self.assertEqual(record['data_dir'], ocr_server.DATA_DIR)
        self.assertIsNotNone(datetime.fromisoformat(record['started_at']).tzinfo)

    def test_write_replaces_atomically_and_is_owner_only(self):
        self.directory.mkdir(parents=True)
        self.path.write_text('{"schema": 1, "instance": "previous"}', encoding='utf-8')
        if POSIX:
            os.chmod(self.path, 0o644)

        record = ocr_server.build_discovery_record(43210)
        ocr_server.write_discovery_file(str(self.path), record)

        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8')), record)
        self.assertEqual(sorted(entry.name for entry in self.directory.iterdir()), ['backend.json'])
        if POSIX:
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_write_creates_the_parent_directory(self):
        ocr_server.write_discovery_file(str(self.path), {'schema': 1, 'instance': env.INSTANCE_ID})
        self.assertTrue(self.path.is_file())

    def test_remove_only_deletes_this_instance(self):
        ocr_server.write_discovery_file(str(self.path), {'schema': 1, 'instance': 'newer-instance'})
        self.assertFalse(ocr_server.remove_discovery_file(str(self.path), env.INSTANCE_ID))
        self.assertTrue(self.path.exists())

        ocr_server.write_discovery_file(str(self.path), {'schema': 1, 'instance': env.INSTANCE_ID})
        self.assertTrue(ocr_server.remove_discovery_file(str(self.path), env.INSTANCE_ID))
        self.assertFalse(self.path.exists())
        self.assertFalse(ocr_server.remove_discovery_file(str(self.path), env.INSTANCE_ID))

        self.path.write_text('not json', encoding='utf-8')
        self.assertFalse(ocr_server.remove_discovery_file(str(self.path), env.INSTANCE_ID))
        self.assertTrue(self.path.exists())


class BindTests(unittest.TestCase):
    def test_port_zero_binds_an_os_assigned_loopback_port(self):
        listener = ocr_server.bind_listen_socket('127.0.0.1', 0)
        self.addCleanup(listener.close)
        host, port = listener.getsockname()
        self.assertEqual(host, '127.0.0.1')
        self.assertGreater(port, 0)

    def test_busy_port_raises(self):
        listener = ocr_server.bind_listen_socket('127.0.0.1', 0)
        self.addCleanup(listener.close)
        with self.assertRaises(OSError):
            ocr_server.bind_listen_socket('127.0.0.1', listener.getsockname()[1]).close()

    def test_run_server_reports_bind_failure_with_exit_code_98(self):
        listener = ocr_server.bind_listen_socket('127.0.0.1', 0)
        self.addCleanup(listener.close)
        port = listener.getsockname()[1]
        stderr = io.StringIO()
        with mock.patch.object(ocr_server, 'API_PORT', port), contextlib.redirect_stderr(stderr), \
                self.assertRaises(SystemExit) as exit_info:
            ocr_server.run_server()
        self.assertEqual(exit_info.exception.code, 98)
        self.assertIn(f'DEEPSEEK_OCR_BIND_ERROR: 127.0.0.1:{port}: ', stderr.getvalue())
        self.assertFalse(env.DISCOVERY_FILE.exists())


def _http_get(url, headers):
    """GET without any proxy (like the app's own clients); returns (status, headers, json)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=10) as response:
            return response.status, response.headers, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.headers, json.loads(error.read())


def _http_post_file(url, headers, field, filename, content):
    """multipart/form-data POST of one file, without any proxy; returns (status, json)."""
    boundary = 'deepseek-ocr-test-boundary'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + content + f'\r\n--{boundary}--\r\n'.encode()
    request = urllib.request.Request(url, data=body, method='POST', headers={
        **headers, 'Content-Type': f'multipart/form-data; boundary={boundary}'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


def _stop(process):
    if process.poll() is None:
        process.kill()
        process.wait(timeout=30)


class LiveBackendTests(unittest.TestCase):
    """Runs backend/ocr_server.py as the desktop app would (no model load)."""

    def start_backend(self, work_dir, port):
        work_dir.mkdir(parents=True)
        child_env = os.environ.copy()
        for name in ('DEEPSEEK_OCR_API_TOKEN', 'DEEPSEEK_OCR_INSTANCE_ID'):
            child_env.pop(name, None)  # A standalone run generates its own.
        child_env.update({
            'DEEPSEEK_OCR_PORT': str(port),
            'DEEPSEEK_OCR_DISCOVERY_FILE': str(work_dir / 'backend.json'),
            'PYTHONUNBUFFERED': '1',
        })
        log_path = work_dir / 'backend.log'
        old_umask = os.umask(0o022) if POSIX else None  # The usual default, inherited by the child.
        try:
            with open(log_path, 'wb') as log_file:
                process = subprocess.Popen([sys.executable, str(BACKEND_SCRIPT)], cwd=str(work_dir),
                                           env=child_env, stdout=log_file, stderr=subprocess.STDOUT)
        finally:
            if POSIX:
                os.umask(old_umask)
        self.addCleanup(_stop, process)
        return process, log_path

    def wait_for_discovery_file(self, process, path, log_path, timeout=180):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists():
                return json.loads(path.read_text(encoding='utf-8'))
            if process.poll() is not None:
                break
            time.sleep(0.1)
        self.fail(f'backend did not publish {path} (exit code {process.poll()}):\n'
                  + log_path.read_text(encoding='utf-8', errors='replace')[-4000:])

    def test_standalone_backend_contract(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)

        process, log_path = self.start_backend(root / 'first', port=0)
        discovery_path = root / 'first' / 'backend.json'
        record = self.wait_for_discovery_file(process, discovery_path, log_path)

        port = record['port']
        self.assertGreater(port, 0)
        self.assertEqual(record['url'], f'http://127.0.0.1:{port}')
        self.assertEqual(record['pid'], process.pid)
        self.assertEqual(len(record['token']), 64)
        self.assertNotEqual(record['token'], env.API_TOKEN)
        self.assertEqual(record['data_dir'], ocr_server.DATA_DIR)
        if POSIX:
            self.assertEqual(stat.S_IMODE(discovery_path.stat().st_mode), 0o600)

        health_url = record['url'] + '/health'
        status, headers, payload = _http_get(health_url, {'X-DeepSeek-Token': record['token']})
        self.assertEqual((status, payload['status'], payload['instance']), (200, 'ok', record['instance']))
        self.assertEqual(headers.get('Cache-Control'), 'no-store')
        self.assertEqual(_http_get(health_url, {})[0], 401)
        self.assertEqual(_http_get(health_url, {'X-DeepSeek-Token': record['token'],
                                                'Origin': 'https://evil.example'})[0], 403)

        if POSIX:
            # The copies of the user's documents are owner-only even under the usual umask 022
            # (the data folder can be a shared or pre-existing one).
            image = io.BytesIO()
            Image.new('RGB', (8, 8), 'white').save(image, 'PNG')
            status, payload = _http_post_file(record['url'] + '/queue/add', {'X-DeepSeek-Token': record['token']},
                                              'files', 'scan.png', image.getvalue())
            self.assertEqual((status, payload.get('added')), (200, 1), payload)
            session = Path(ocr_server.DATA_DIR) / 'tmp' / f'session-{record["instance"]}'
            uploads = list(session.glob('uploads/*/*'))
            self.assertEqual(len(uploads), 1, uploads)
            for path in (session, uploads[0].parent, uploads[0]):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0, path)

        second, second_log = self.start_backend(root / 'second', port=port)
        self.assertEqual(second.wait(timeout=180), 98)
        self.assertIn(f'DEEPSEEK_OCR_BIND_ERROR: 127.0.0.1:{port}: ', second_log.read_text(encoding='utf-8'))
        self.assertFalse((root / 'second' / 'backend.json').exists())
        self.assertEqual(json.loads(discovery_path.read_text(encoding='utf-8')), record)

        process.terminate()
        exit_code = process.wait(timeout=60)
        if POSIX:  # Windows terminate() is TerminateProcess: no cleanup can run.
            self.assertEqual(exit_code, 0)
            self.assertFalse(discovery_path.exists())


if __name__ == '__main__':
    unittest.main()
