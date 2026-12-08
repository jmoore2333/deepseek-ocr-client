"""/outputs/<path> serves files below outputs/ only; every refusal, and every unknown route, is the JSON 404 body.

test_security.py covers the plain '..' forms; these are the encoded, doubled, absolute and Windows forms, plus
routes that do not exist and methods a route does not take.
"""
import shutil
import unittest
from pathlib import Path

from isolated_backend import AUTH_HEADERS, ocr_server

NOT_FOUND = {'success': False, 'status': 'error', 'error_code': 'not_found', 'error': 'Not found',
             'message': 'Not found'}


class OutputsTestCase(unittest.TestCase):
    def setUp(self):
        self.client = ocr_server.app.test_client()
        self.outputs = Path(ocr_server.OUTPUT_DIR)
        self.run = self.outputs / 'single_20261208_120000_000'
        (self.run / 'images').mkdir(parents=True, exist_ok=True)
        (self.run / 'result.mmd').write_text('# Result', encoding='utf-8')
        (self.run / 'images' / 'figure 1.png').write_bytes(b'\x89PNG figure')
        self.secret = Path(ocr_server.DATA_DIR) / 'secret.txt'
        self.secret.write_text('top secret', encoding='utf-8')
        self.addCleanup(shutil.rmtree, self.outputs, True)
        self.addCleanup(self.secret.unlink, True)

    def send(self, method, path):
        response = self.client.open(path, method=method, headers=AUTH_HEADERS)
        self.addCleanup(response.close)
        return response

    def assertNotFound(self, response):
        self.assertEqual(response.status_code, 404, response.get_data(as_text=True))
        self.assertEqual(response.get_json(), NOT_FOUND)
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        self.assertNotIn(b'top secret', response.get_data())


class OutputFileTests(OutputsTestCase):
    def test_files_below_outputs_are_served(self):
        run = self.run.name
        for path in (f'/outputs/{run}/result.mmd', f'/outputs/{run}/./result.mmd',
                     f'/outputs/{run}/images/../result.mmd', f'/outputs/{run}/result.mmd?t=5'):
            with self.subTest(path=path):
                response = self.send('GET', path)
                self.assertEqual((response.status_code, response.get_data()), (200, b'# Result'))
        figure = self.send('GET', f'/outputs/{run}/images/figure%201.png')
        self.assertEqual((figure.status_code, figure.mimetype), (200, 'image/png'))

    def test_paths_that_leave_outputs_are_refused(self):
        run = self.run.name
        absolute = str(self.secret).replace('\\', '/').lstrip('/')
        for path in ('/outputs/%2E%2E%2Fsecret.txt', f'/outputs/{run}/..%2f..%2fsecret.txt',
                     f'/outputs/{run}/../../secret.txt', f'/outputs/{run}/images/%2e%2e/%2e%2e/%2e%2e/secret.txt',
                     '/outputs/%252e%252e/secret.txt', '/outputs/..%5csecret.txt', f'/outputs/{run}%5c..%5c..%5csecret.txt',
                     '/outputs/C:%5cWindows%5cwin.ini', '/outputs/C:/Windows/win.ini', '/outputs/%2fetc%2fpasswd',
                     '/outputs//etc/passwd', f'/outputs//{absolute}', f'/outputs/%2f{absolute}',
                     '/outputs/secret.txt%00.png', f'/outputs/{run}/result.mmd%00'):
            with self.subTest(path=path):
                self.assertNotFound(self.send('GET', path))

    def test_folders_and_missing_files_are_not_found(self):
        run = self.run.name
        for path in (f'/outputs/{run}', f'/outputs/{run}/', f'/outputs/{run}/images', '/outputs/', '/outputs',
                     f'/outputs/{run}/missing.txt', '/outputs/missing/result.mmd'):
            with self.subTest(path=path):
                self.assertNotFound(self.send('GET', path))

    def test_output_files_are_read_only(self):
        for method in ('POST', 'PUT', 'DELETE'):
            with self.subTest(method=method):
                self.assertNotFound(self.send(method, f'/outputs/{self.run.name}/result.mmd'))
        self.assertTrue((self.run / 'result.mmd').is_file())


class UnknownRouteTests(OutputsTestCase):
    def test_unknown_routes_and_methods_are_a_json_not_found(self):
        for method, path in (('GET', '/'), ('GET', '/nope'), ('GET', '/health/'), ('GET', '//health'),
                             ('POST', '/health'), ('GET', '/ocr'), ('GET', '/queue/process'), ('PUT', '/queue/add'),
                             ('GET', '/queue/remove/1'), ('DELETE', '/queue/remove/-1'),
                             ('DELETE', '/queue/remove/abc'), ('GET', '/searchable_pdf'), ('POST', '/diagnostics')):
            with self.subTest(method=method, path=path):
                self.assertNotFound(self.send(method, path))

    def test_the_gate_still_runs_first(self):
        response = self.client.get('/nope', headers={'Host': AUTH_HEADERS['Host']})
        self.assertEqual((response.status_code, response.get_json()), (401, {'success': False, 'error': 'unauthorized'}))
        response.close()


if __name__ == '__main__':
    unittest.main()
