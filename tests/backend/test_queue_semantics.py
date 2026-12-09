"""Queue controls while a run is going: remove, clear, retry, pause, resume and cancel, and what /queue/status shows.

The mock backend (tests/e2e/mock_backend.js) copies these rules; test_mock_contract.py checks that it does.
"""
import os
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

from backend_fixtures import png_bytes, raster_pdf_bytes
from engine_stub import Response, StubbedEngineTestCase
from isolated_backend import AUTH_HEADERS, ocr_server

PAUSED_MESSAGE = 'Queue paused - waiting to resume...'


class RunningQueueTestCase(StubbedEngineTestCase):
    """A queue run in a thread whose model calls wait for self.gate."""

    def setUp(self):
        super().setUp()
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)

    def add(self, *files):
        response = self.post('/queue/add', {'files': [self.upload(data, name) for data, name in files]})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return [entry['id'] for entry in response.get_json()['files']]

    def status(self):
        return self.get('/queue/status').get_json()

    def item(self, item_id):
        return next(item for item in self.status()['items'] if item['id'] == item_id)

    def upload_copy(self, item_id):
        with ocr_server.queue_lock:
            return next(item['input_path'] for item in ocr_server.processing_queue if item['id'] == item_id)

    def start_run(self, gated_calls=1):
        for _ in range(gated_calls):
            self.responses.append(Response(gate=self.gate))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_until(lambda: len(self.calls) >= 1, 'the first model call')
        return thread, result

    def finish_run(self, thread, result):
        self.gate.set()
        thread.join(30)
        self.assertFalse(thread.is_alive())
        response = result['response']
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def wait_until(self, condition, what, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, f'timed out waiting for {what}')
            time.sleep(0.02)

    def delete(self, path):
        return self.client.delete(path, headers=AUTH_HEADERS)

    def assertError(self, response, status, error_code, message=None):
        body = response.get_json()
        self.assertEqual((response.status_code, body['success'], body['status'], body['error_code']),
                         (status, False, 'error', error_code), body)
        if message is not None:
            self.assertEqual((body['error'], body['message']), (message, message))


class ChangesDuringARunTests(RunningQueueTestCase):
    def test_a_run_whose_items_were_removed_while_the_model_loaded_creates_no_folder(self):
        [item_id] = self.add((png_bytes(), 'a.png'))
        loading, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        model = ocr_server.model
        ocr_server.model = None

        def wait_for_model(should_stop=None):
            loading.set()
            release.wait(10)
            ocr_server.model = model
            return True

        with mock.patch.object(ocr_server, 'wait_for_model', wait_for_model):
            thread, result = self.in_thread(self.post, '/queue/process')
            self.assertTrue(loading.wait(10))
            self.assertEqual(self.delete(f'/queue/remove/{item_id}').status_code, 200)
            release.set()
            thread.join(30)
        body = result['response'].get_json()
        self.assertEqual((body['queue_folder'], body['total']), (None, 0))
        outputs = Path(ocr_server.OUTPUT_DIR)
        self.assertEqual(list(outputs.glob('queue_*')) if outputs.exists() else [], [])

    def test_the_item_being_processed_cannot_be_removed(self):
        first, second = self.add((png_bytes(), 'first.png'), (png_bytes(), 'second.png'))
        thread, result = self.start_run()
        self.assertError(self.delete(f'/queue/remove/{first}'), 409, 'busy', 'Cannot remove item currently processing')
        self.assertTrue(os.path.isfile(self.upload_copy(first)))
        second_copy = self.upload_copy(second)
        response = self.delete(f'/queue/remove/{second}')
        self.assertEqual(response.get_json(), {'status': 'success', 'success': True, 'message': f'Item {second} removed'})
        self.assertFalse(os.path.exists(second_copy))
        self.assertError(self.delete(f'/queue/remove/{second}'), 404, 'not_found', 'Item not found')
        body = self.finish_run(thread, result)
        self.assertEqual([entry['id'] for entry in body['results']], [first])

    def test_clear_and_retry_failed_wait_for_the_run(self):
        self.add((png_bytes(), 'first.png'))
        thread, result = self.start_run()
        self.assertError(self.post('/queue/clear'), 409, 'busy', 'Cannot clear queue while processing')
        self.assertError(self.post('/queue/retry_failed'), 409, 'busy', 'Cannot retry while queue is processing')
        self.assertError(self.post('/queue/process'), 409, 'busy', 'Queue is already processing')
        self.assertEqual(self.status()['total'], 1)
        self.assertEqual(self.finish_run(thread, result)['completed'], 1)
        self.assertEqual(self.post('/queue/clear').get_json()['message'], 'Queue cleared')

    def test_controls_need_a_run(self):
        for path in ('/queue/pause', '/queue/resume', '/queue/cancel'):
            with self.subTest(path=path):
                self.assertError(self.post(path), 409, 'not_processing', 'Queue is not processing')
        self.assertFalse(self.status()['paused'])

    def test_an_empty_run_has_the_full_answer(self):
        body = self.post('/queue/process').get_json()
        self.assertEqual(body, {'status': 'success', 'success': True, 'queue_folder': None, 'completed': 0,
                                'failed': 0, 'total': 0, 'canceled': False, 'truncated': 0, 'results': []})


class PauseAndCancelTests(RunningQueueTestCase):
    def test_pause_holds_the_next_item_until_resume(self):
        first, second = self.add((png_bytes(), 'first.png'), (png_bytes(), 'second.png'))
        thread, result = self.start_run()
        self.assertEqual(self.post('/queue/pause').get_json()['message'], 'Queue paused')
        self.gate.set()
        self.wait_until(lambda: self.get('/progress').get_json()['message'] == PAUSED_MESSAGE, 'the paused queue')
        status = self.status()
        self.assertEqual((status['paused'], status['is_processing'], status['completed'], status['pending']),
                         (True, True, 1, 1))
        self.assertEqual(self.item(second)['status'], 'pending')
        self.assertIsNone(status['current_file'])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.post('/queue/resume').get_json()['message'], 'Queue resumed')
        body = self.finish_run(thread, result)
        self.assertEqual([entry['id'] for entry in body['results']], [first, second])
        self.assertFalse(self.status()['paused'])

    def test_a_pdf_pauses_between_pages_and_shows_it(self):
        (item_id,) = self.add((raster_pdf_bytes(3), 'long.pdf'))
        thread, result = self.start_run()
        current = self.status()['current_file']
        self.assertEqual((current['id'], current['progress_detail']), (item_id, 'Page 1/3'))
        page = Path(current['image_path'])
        self.assertEqual(page.name, 'page_0001.png')
        self.post('/queue/pause')
        self.gate.set()
        self.wait_until(lambda: self.status()['current_file']['progress_detail'] == 'Page 1/3 (Paused)',
                        'the paused page')
        self.assertEqual(self.item(item_id)['status'], 'processing')
        self.assertEqual(len(self.calls), 1)
        image = self.get('/current_page_image?t=1')
        self.assertEqual((image.status_code, image.mimetype), (200, 'image/png'))
        image.close()
        self.post('/queue/resume')
        body = self.finish_run(thread, result)
        self.assertEqual((body['completed'], len(self.calls)), (1, 3))

    def test_cancel_while_paused_ends_the_run(self):
        first, second = self.add((png_bytes(), 'first.png'), (png_bytes(), 'second.png'))
        thread, result = self.start_run()
        self.post('/queue/pause')
        self.gate.set()
        self.wait_until(lambda: self.get('/progress').get_json()['message'] == PAUSED_MESSAGE, 'the paused queue')
        self.assertEqual(self.post('/queue/cancel').get_json()['message'], 'Queue cancellation requested')
        body = self.finish_run(thread, result)
        self.assertEqual((body['canceled'], body['completed'], body['total']), (True, 1, 1))
        self.assertEqual(self.item(second)['status'], 'pending')
        self.assertTrue(os.path.isfile(self.upload_copy(second)))
        status = self.status()
        self.assertEqual((status['paused'], status['cancel_requested'], status['is_processing']), (False, False, False))


class ProgressDetailTests(RunningQueueTestCase):
    def test_an_image_is_page_1_of_1_and_shows_its_uploaded_copy(self):
        (item_id,) = self.add((png_bytes(), 'scan.png'))
        thread, result = self.start_run()
        current = self.status()['current_file']
        self.assertEqual((current['id'], current['filename'], current['progress_detail']),
                         (item_id, 'scan.png', 'Page 1/1'))
        self.assertEqual(self.item(item_id)['progress_detail'], 'Page 1/1')
        self.assertEqual(current['image_path'], self.upload_copy(item_id))
        self.assertTrue(os.path.isfile(current['image_path']))
        self.finish_run(thread, result)
        item = self.item(item_id)
        self.assertEqual((item['status'], item['progress'], item['progress_detail']), ('completed', 100, None))
        self.assertIsNone(self.status()['current_file'])


class PageImageTests(StubbedEngineTestCase):
    def test_no_page_image_is_a_json_not_found(self):
        response = self.get('/current_page_image?t=1')
        body = response.get_json()
        self.assertEqual((response.status_code, body['error_code'], body['error']),
                         (404, 'not_found', 'No page image is being processed.'))
        self.assertEqual(response.headers['Cache-Control'], 'no-store')

    def test_a_page_image_that_is_gone_is_a_json_not_found(self):
        ocr_server.update_progress('processing', 'ocr', 'Rendering page', 1,
                                   current_page_image=os.path.join(ocr_server.DATA_DIR, 'gone.png'))
        response = self.get('/current_page_image')
        self.assertEqual((response.status_code, response.get_json()['error_code']), (404, 'not_found'))


if __name__ == '__main__':
    unittest.main()
