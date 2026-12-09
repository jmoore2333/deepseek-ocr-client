"""Queue: result files (F14), retry (F29), mid-run changes and cancel (F57), validation and folders (F60, F81)."""
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_fixtures import bomb_png_bytes, encrypted_pdf_bytes, png_bytes, raster_pdf_bytes
from engine_stub import Response, StubbedEngineTestCase
from isolated_backend import AUTH_HEADERS, ocr_server

CJK_NAME = '請求書' * 30 + '.png'


class QueueTestCase(StubbedEngineTestCase):
    def add(self, *files, **fields):
        return self.post('/queue/add', {'files': [self.upload(data, name) for data, name in files], **fields})

    def status(self):
        return self.get('/queue/status').get_json()

    def items(self):
        return {item['filename']: item for item in self.status()['items']}

    def process(self):
        response = self.post('/queue/process')
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def wait_for_call(self, count):
        deadline = time.monotonic() + 10
        while len(self.calls) < count:
            self.assertLess(time.monotonic(), deadline, 'inference was not called')
            time.sleep(0.01)


class AddTests(QueueTestCase):
    def test_add_reports_each_file(self):
        response = self.add((png_bytes(), 'a.png'), (raster_pdf_bytes(2), 'b.pdf'), (b'text', 'c.txt'),
                            (encrypted_pdf_bytes(), 'locked.pdf'), prompt_type='ocr', crop_mode='false')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body['added'], 2)
        self.assertEqual([entry['input_type'] for entry in body['files']], ['image', 'pdf'])
        self.assertEqual(body['files'][0]['applied_settings'], {'base_size': 1024, 'image_size': 1024,
                                                                'crop_mode': False})
        self.assertEqual({entry['filename']: entry['error_code'] for entry in body['skipped']},
                         {'c.txt': 'unsupported_file', 'locked.pdf': 'pdf_invalid'})
        self.assertEqual(self.status()['pending'], 2)

    def test_bad_parameters_are_rejected_up_front(self):
        for fields in ({'prompt_type': 'poem'}, {'base_size': '1e3'}, {'pdf_page_range': '3-1'}):
            response = self.add((png_bytes(), 'a.png'), **fields)
            with self.subTest(fields=fields):
                self.assertEqual((response.status_code, response.get_json()['error_code']), (400, 'invalid_parameter'))
        out_of_range = self.add((raster_pdf_bytes(2), 'b.pdf'), pdf_page_range='7')
        self.assertEqual(out_of_range.status_code, 400)
        self.assertEqual(out_of_range.get_json()['skipped'][0]['error_code'], 'invalid_parameter')
        self.assertEqual(self.post('/queue/add', {}).get_json()['error_code'], 'no_file')
        self.assertEqual(self.status()['total'], 0)
        self.assertEqual(self.scratch_entries('uploads') and os.listdir(
            os.path.join(ocr_server.SCRATCH.session_dir, 'uploads')), [])

    def test_queue_caps(self):
        with mock.patch.object(ocr_server, 'MAX_QUEUE_ITEMS', 1):
            self.assertEqual(self.add((png_bytes(), 'a.png')).status_code, 200)
            full = self.add((png_bytes(), 'b.png'))
        self.assertEqual((full.status_code, full.get_json()['error_code'], full.get_json()['queue_full']),
                         (413, 'too_large', True))
        with mock.patch.object(ocr_server, 'MAX_QUEUE_BYTES', 10):
            self.assertEqual(self.add((png_bytes(), 'c.png')).status_code, 413)
        with mock.patch.object(ocr_server, 'MAX_IMAGE_PIXELS', 100):
            too_big = self.add((png_bytes((50, 50)), 'd.png')).get_json()
        self.assertEqual((too_big['skipped'][0]['error_code'], too_big['queue_full']), ('too_large', False))
        self.assertIs(self.add((png_bytes(), 'e.png')).get_json()['queue_full'], False)

    def upload_dirs(self):
        uploads = os.path.join(ocr_server.SCRATCH.session_dir, 'uploads')
        return sorted(os.listdir(uploads)) if os.path.isdir(uploads) else []

    def test_a_decompression_bomb_is_skipped_and_the_rest_of_the_batch_is_added(self):
        # No patched limit: Pillow's own bomb check fires while the file is sniffed.
        response = self.add((png_bytes(), 'good.png'), (bomb_png_bytes(), 'bomb.png'), (png_bytes(), 'after.png'))
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual(([entry['filename'] for entry in body['files']], body['added']), (['good.png', 'after.png'], 2))
        self.assertEqual([(entry['filename'], entry['error_code']) for entry in body['skipped']],
                         [('bomb.png', 'too_large')])
        self.assertIs(body['queue_full'], False)
        self.assertEqual(sorted(self.items()), ['after.png', 'good.png'])
        self.assertEqual(len(self.upload_dirs()), 2)  # The bomb's copy is gone.

        only_bomb = self.add((bomb_png_bytes(), 'bomb.png'))
        self.assertEqual((only_bomb.status_code, only_bomb.get_json()['error_code']), (413, 'too_large'))

    def test_an_unexpected_error_skips_only_that_file(self):
        real_detect = ocr_server.ocr_inputs.detect_input_kind

        def detect(path, filename, *args, **kwargs):
            if filename == 'odd.png':
                raise RuntimeError('decoder exploded')
            return real_detect(path, filename, *args, **kwargs)

        with mock.patch.object(ocr_server.ocr_inputs, 'detect_input_kind', detect), \
                self.assertLogs(ocr_server.logger, 'ERROR'):
            body = self.add((png_bytes(), 'a.png'), (png_bytes(), 'odd.png'), (png_bytes(), 'b.png')).get_json()
            only_odd = self.add((png_bytes(), 'odd.png'))
        self.assertEqual(body['added'], 2)
        self.assertEqual(body['skipped'], [{'filename': 'odd.png', 'reason': 'decoder exploded',
                                            'error_code': 'internal_error'}])
        self.assertEqual(sorted(self.items()), ['a.png', 'b.png'])
        self.assertEqual(len(self.upload_dirs()), 2)
        self.assertEqual((only_odd.status_code, only_odd.get_json()['error_code']), (500, 'internal_error'))

    def test_concurrent_adds_cannot_pass_the_queue_limits_together(self):
        # Both requests pass the early check on an empty queue, then wait for each other before adding.
        both_checked = threading.Barrier(2, timeout=5)
        real_detect = ocr_server.ocr_inputs.detect_input_kind

        def detect(*args, **kwargs):
            try:
                both_checked.wait()
            except threading.BrokenBarrierError:
                pass  # An implementation that serializes whole adds is fine too.
            return real_detect(*args, **kwargs)

        responses = []

        def add(name):
            client = ocr_server.app.test_client()
            responses.append(client.post('/queue/add', data={'files': [self.upload(png_bytes(), name)]},
                                         headers=AUTH_HEADERS))

        with mock.patch.object(ocr_server, 'MAX_QUEUE_ITEMS', 1), \
                mock.patch.object(ocr_server.ocr_inputs, 'detect_input_kind', detect):
            threads = [threading.Thread(target=add, args=(name,)) for name in ('first.png', 'second.png')]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
        self.assertEqual(sorted(response.status_code for response in responses), [200, 413])
        refused = next(response.get_json() for response in responses if response.status_code == 413)
        self.assertEqual((refused['error_code'], refused['queue_full']), ('too_large', True))
        self.assertEqual(self.status()['total'], 1)
        self.assertEqual(len(self.upload_dirs()), 1)


class ProcessTests(QueueTestCase):
    def test_results_are_written_for_every_item(self):
        self.responses += [Response(), Response('Page one'), Response('Page two <|ref|>x', truncated=True)]
        self.add((png_bytes((400, 300)), CJK_NAME), (raster_pdf_bytes(2), 'Invoice .pdf'))
        body = self.process()
        self.assertEqual((body['completed'], body['failed'], body['total'], body['canceled']), (2, 0, 2, False))
        self.assertEqual(body['truncated'], 1)
        folder = Path(body['queue_folder'])
        self.assertTrue(folder.name.startswith('queue_'))
        self.assertEqual(folder.parent, Path(ocr_server.OUTPUT_DIR))
        item_dirs = sorted(path for path in folder.iterdir() if path.is_dir())
        self.assertEqual(len(item_dirs), 2)
        image_dir, pdf_dir = item_dirs
        self.assertRegex(image_dir.name, r'^file_\d{3,}_請求書')
        self.assertLessEqual(len(image_dir.name.encode('utf-8')), 80)
        self.assertEqual(sorted(os.listdir(image_dir)), ['images', 'metadata.json', 'raw_tokens.txt', 'result.mmd'])
        self.assertEqual((image_dir / 'result.mmd').read_text(encoding='utf-8'),
                         '# Title\n\n![](images/0.jpg)\n\nBody text.')
        raw_metadata = (image_dir / 'metadata.json').read_bytes()
        self.assertIn('請求書'.encode('utf-8'), raw_metadata)  # ensure_ascii=False
        metadata = json.loads(raw_metadata)
        self.assertEqual((metadata['filename'], metadata['status'], metadata['truncated']), (CJK_NAME, 'completed',
                                                                                            False))
        self.assertEqual(metadata['applied_settings']['image_size'], 768)
        self.assertEqual(metadata['result_files'], ['result.mmd', 'raw_tokens.txt'])
        self.assertRegex(pdf_dir.name, r'^file_\d{3,}_Invoice_[0-9a-f]{8}$')
        pdf_metadata = json.loads((pdf_dir / 'metadata.json').read_text(encoding='utf-8'))
        self.assertEqual(pdf_metadata['page_truncated'], [False, True])
        self.assertTrue(pdf_metadata['truncated'])
        self.assertIn('## Page 2\n\nPage two', (pdf_dir / 'result.mmd').read_text(encoding='utf-8'))
        summary = json.loads((folder / 'queue_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['completed'], 2)
        items = self.items()
        self.assertEqual(items['Invoice .pdf']['page_truncated'], [False, True])
        self.assertTrue(items['Invoice .pdf']['truncated'])
        self.assertTrue(any('token limit' in warning for warning in items['Invoice .pdf']['warnings']))
        self.assertEqual(os.listdir(os.path.join(ocr_server.SCRATCH.session_dir, 'uploads')), [])
        self.assertEqual(self.scratch_entries('queue-item-'), [])

    def test_progress_never_overshoots(self):
        self.add((raster_pdf_bytes(2), 'a.pdf'), (png_bytes(), 'b.png'), (raster_pdf_bytes(3), 'c.pdf'))
        self.process()
        percents = [entry['progress_percent'] for entry in self.progress_seen]
        self.assertEqual(len(percents), 12)
        self.assertEqual(percents, sorted(percents))
        self.assertLessEqual(max(percents), 100)
        self.assertEqual(self.get('/progress').get_json()['status'], 'idle')

    def test_empty_queue_creates_no_folder(self):
        body = self.process()
        self.assertEqual((body['total'], body['queue_folder']), (0, None))
        self.assertFalse(os.path.isdir(ocr_server.OUTPUT_DIR) and any(
            name.startswith('queue_') for name in os.listdir(ocr_server.OUTPUT_DIR)))

    def test_folders_are_unique_within_a_millisecond(self):
        frozen = ocr_server.datetime(2026, 1, 2, 3, 4, 5, 6000)
        with mock.patch.object(ocr_server, 'datetime', mock.Mock(now=mock.Mock(return_value=frozen))):
            first = ocr_server.create_queue_output_folder()
            second = ocr_server.create_queue_output_folder()
        self.assertEqual(os.path.basename(first), 'queue_20260102_030405_006')
        self.assertEqual(os.path.basename(second), 'queue_20260102_030405_006_1')


class FailureAndRetryTests(QueueTestCase):
    def test_failed_items_keep_their_input_for_retry(self):
        self.responses += [Response(error=RuntimeError('GPU hiccup')), Response()]
        self.add((png_bytes(), 'a.png'), (png_bytes(), 'b.png'))
        body = self.process()
        self.assertEqual((body['completed'], body['failed']), (1, 1))
        failed = next(result for result in body['results'] if result['status'] == 'failed')
        self.assertEqual(failed['error'], 'GPU hiccup')
        failed_dir = Path(failed['output_dir'])
        self.assertEqual(json.loads((failed_dir / 'metadata.json').read_text())['status'], 'failed')

        retry = self.post('/queue/retry_failed').get_json()
        self.assertEqual((retry['retried'], retry['missing']), (1, 0))
        second = self.process()
        self.assertEqual((second['completed'], second['failed'], second['total']), (1, 0, 1))
        self.assertEqual(self.status()['completed'], 2)

    def test_retry_reports_items_whose_input_is_gone(self):
        self.responses.append(Response(error=RuntimeError('boom')))
        self.add((png_bytes(), 'a.png'))
        self.process()
        with ocr_server.queue_lock:
            os.remove(ocr_server.processing_queue[0]['input_path'])
        retry = self.post('/queue/retry_failed').get_json()
        self.assertEqual((retry['retried'], retry['missing']), (0, 1))
        self.assertEqual(retry['missing_items'][0]['filename'], 'a.png')
        self.assertEqual(self.status()['failed'], 1)

    def test_remove_and_clear_delete_uploaded_copies(self):
        self.add((png_bytes(), 'a.png'), (png_bytes(), 'b.png'))
        with ocr_server.queue_lock:
            first_dir = ocr_server.processing_queue[0]['upload_dir']
        self.assertTrue(os.path.isdir(first_dir))
        self.assertEqual(self.client.delete('/queue/remove/9999', headers=self.auth()).status_code, 404)
        item_id = self.status()['items'][0]['id']
        self.assertEqual(self.client.delete(f'/queue/remove/{item_id}', headers=self.auth()).status_code, 200)
        self.assertFalse(os.path.exists(first_dir))
        self.post('/queue/clear')
        self.assertEqual(os.listdir(os.path.join(ocr_server.SCRATCH.session_dir, 'uploads')), [])

    @staticmethod
    def auth():
        from isolated_backend import AUTH_HEADERS
        return AUTH_HEADERS


class StatusFieldTests(QueueTestCase):
    def test_completed_items_name_their_result_folder_and_files(self):
        self.responses += [Response(), Response(error=RuntimeError('GPU hiccup'))]
        self.add((png_bytes(), 'done.png'), (png_bytes(), 'broken.png'), prompt_type='ocr')
        pending = self.items()['done.png']
        self.assertEqual((pending['output_dir'], pending['result_files']), (None, []))
        body = self.process()
        done = self.items()['done.png']
        reported = next(entry for entry in body['results'] if entry['filename'] == 'done.png')
        self.assertEqual(done['output_dir'], reported['output_dir'])
        self.assertEqual(Path(done['output_dir']).parent, Path(body['queue_folder']))
        self.assertEqual(done['result_files'], ['result.txt', 'raw_tokens.txt'])
        self.assertTrue(all((Path(done['output_dir']) / name).is_file() for name in done['result_files']))
        self.assertEqual(self.items()['broken.png']['result_files'], [])

        # Diagnostics leave out the result folders: they are named after the documents.
        diagnostics_items = self.get('/diagnostics').get_json()['queue']['items']
        self.assertEqual([key for item in diagnostics_items for key in ('output_dir', 'result_files') if key in item],
                         [])

    def test_the_current_file_reports_its_own_prompt_type(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((png_bytes(), 'figure.png'), prompt_type='figure')
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        current = self.status()['current_file']
        self.assertEqual((current['filename'], current['prompt_type']), ('figure.png', 'figure'))
        gate.set()
        thread.join(30)
        self.assertEqual(result['response'].status_code, 200)
        self.assertIsNone(self.status()['current_file'])


class RetryItemTests(QueueTestCase):
    def retry(self, item_id):
        return self.post(f'/queue/retry/{item_id}')

    def test_a_failed_item_goes_back_to_pending_and_runs_again(self):
        self.responses += [Response(error=RuntimeError('GPU hiccup')), Response(), Response()]
        self.add((png_bytes(), 'a.png'), (png_bytes(), 'b.png'))
        self.process()
        failed = self.items()['a.png']
        self.assertEqual(failed['status'], 'failed')

        response = self.retry(failed['id'])
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        item = response.get_json()['item']
        self.assertEqual((item['id'], item['status'], item['error'], item['output_dir']),
                         (failed['id'], 'pending', None, None))
        self.assertEqual(self.items()['b.png']['status'], 'completed')  # Only that item changed.
        second = self.process()
        self.assertEqual((second['completed'], second['failed'], second['total']), (1, 0, 1))
        self.assertEqual(self.items()['a.png']['status'], 'completed')

    def test_unknown_items_and_items_that_cannot_be_retried_are_refused(self):
        self.add((png_bytes(), 'waiting.png'))
        unknown = self.retry(9999)
        self.assertEqual((unknown.status_code, unknown.get_json()['error_code']), (404, 'not_found'))
        waiting = self.items()['waiting.png']
        refused = self.retry(waiting['id'])
        self.assertEqual((refused.status_code, refused.get_json()['error_code'], refused.get_json()['item_status']),
                         (409, 'not_retryable', 'pending'))
        self.process()
        completed = self.retry(waiting['id'])
        self.assertEqual((completed.status_code, completed.get_json()['error_code']), (409, 'not_retryable'))
        self.assertEqual(self.items()['waiting.png']['status'], 'completed')
        without_token = self.client.post(f"/queue/retry/{waiting['id']}", headers={'Host': AUTH_HEADERS['Host']})
        self.assertEqual(without_token.status_code, 401)

    def test_the_item_being_processed_is_busy(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((png_bytes(), 'slow.png'))
        thread, _result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        busy = self.retry(self.items()['slow.png']['id'])
        self.assertEqual((busy.status_code, busy.get_json()['error_code']), (409, 'busy'))
        gate.set()
        thread.join(30)
        self.assertEqual(self.items()['slow.png']['status'], 'completed')

    def test_a_failed_item_waits_for_the_run_to_end(self):
        # Like Retry Failed: during a run nothing is retried, so the run's summary lists each item once.
        gate = threading.Event()
        self.responses += [Response(error=RuntimeError('boom')), Response(gate=gate), Response()]
        self.add((png_bytes(), 'flaky.png'), (png_bytes(), 'slow.png'))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(2)
        busy = self.retry(self.items()['flaky.png']['id'])
        self.assertEqual((busy.status_code, busy.get_json()['error_code']), (409, 'busy'))
        self.assertEqual(self.items()['flaky.png']['status'], 'failed')
        gate.set()
        thread.join(30)
        body = result['response'].get_json()
        self.assertEqual([(entry['filename'], entry['status']) for entry in body['results']],
                         [('flaky.png', 'failed'), ('slow.png', 'completed')])
        self.assertEqual(self.retry(self.items()['flaky.png']['id']).status_code, 200)
        self.assertEqual(self.process()['completed'], 1)
        self.assertEqual(self.items()['flaky.png']['status'], 'completed')

    def test_an_item_whose_input_is_gone_stays_failed(self):
        self.responses.append(Response(error=RuntimeError('boom')))
        self.add((png_bytes(), 'a.png'))
        self.process()
        with ocr_server.queue_lock:
            os.remove(ocr_server.processing_queue[0]['input_path'])
        response = self.retry(self.items()['a.png']['id'])
        self.assertEqual((response.status_code, response.get_json()['error_code']), (409, 'input_missing'))
        item = self.items()['a.png']
        self.assertEqual(item['status'], 'failed')
        self.assertIn('no longer available', item['error'])


class MidRunTests(QueueTestCase):
    def test_items_added_or_removed_during_a_run(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((png_bytes(), 'first.png'), (png_bytes(), 'removed.png'))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        removed_id = self.items()['removed.png']['id']
        self.client.delete(f'/queue/remove/{removed_id}', headers=FailureAndRetryTests.auth())
        self.assertEqual(self.add((png_bytes(), 'late.png')).status_code, 200)
        self.assertEqual(self.post('/queue/process').status_code, 409)
        gate.set()
        thread.join(30)
        body = result['response'].get_json()
        self.assertEqual([entry['filename'] for entry in body['results']], ['first.png', 'late.png'])
        self.assertEqual((body['completed'], body['failed']), (2, 0))

    def test_cancel_keeps_the_item_that_finished(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((png_bytes(), 'first.png'), (png_bytes(), 'second.png'))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        self.assertEqual(self.post('/queue/cancel').status_code, 200)
        gate.set()
        thread.join(30)
        body = result['response'].get_json()
        self.assertTrue(body['canceled'])
        self.assertEqual(body['completed'], 1)
        items = self.items()
        self.assertEqual((items['first.png']['status'], items['second.png']['status']), ('completed', 'pending'))
        with ocr_server.queue_lock:
            pending = next(item for item in ocr_server.processing_queue if item['filename'] == 'second.png')
        self.assertTrue(os.path.isfile(pending['input_path']))
        self.assertEqual(len(self.calls), 1)

    def test_cancel_between_pdf_pages_returns_the_item_to_pending(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((raster_pdf_bytes(3), 'long.pdf'))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        self.post('/queue/cancel')
        gate.set()
        thread.join(30)
        body = result['response'].get_json()
        self.assertTrue(body['canceled'])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.items()['long.pdf']['status'], 'pending')
        item_dir = next(Path(body['queue_folder']).glob('file_*_long'))
        metadata = json.loads((item_dir / 'metadata.json').read_text())
        self.assertEqual((metadata['status'], metadata['figures'], metadata['result_files']), ('canceled', [], []))
        # Page 1 had a figure; the item runs again from page 1, so its folder keeps only metadata.json.
        self.assertEqual(sorted(path.name for path in item_dir.iterdir()), ['metadata.json'])

    def test_pause_and_resume(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.add((png_bytes(), 'a.png'), (png_bytes(), 'b.png'))
        thread, result = self.in_thread(self.post, '/queue/process')
        self.wait_for_call(1)
        self.assertEqual(self.post('/queue/pause').status_code, 200)
        gate.set()
        time.sleep(0.5)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.status()['paused'])
        self.assertEqual(self.post('/queue/resume').status_code, 200)
        thread.join(30)
        self.assertEqual(result['response'].get_json()['completed'], 2)
        self.assertEqual(self.post('/queue/pause').get_json()['error_code'], 'not_processing')


if __name__ == '__main__':
    unittest.main()
