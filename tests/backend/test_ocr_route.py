"""/ocr: result fields and files, truncation flags, input validation, upload limits and the job gate."""
import os
import re
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_fixtures import bomb_png_bytes, encrypted_pdf_bytes, png_bytes, raster_pdf_bytes
from engine_stub import Response, StubbedEngineTestCase
from isolated_backend import ocr_server

OUTPUT_DIR = Path(ocr_server.OUTPUT_DIR)
RUN_FOLDER = re.compile(r'single_\d{8}_\d{6}_\d{3}(_\d+)?')


def run_dir(body):
    """The new outputs/single_<timestamp> folder a successful /ocr answer names."""
    folder = Path(body['output_dir'])
    assert folder.parent == OUTPUT_DIR and folder.name == body['run_folder'], body
    assert RUN_FOLDER.fullmatch(folder.name), folder.name
    assert folder.is_dir() and not folder.is_symlink(), folder
    return folder


def single_runs():
    return sorted(entry for entry in os.listdir(OUTPUT_DIR) if entry.startswith('single_')) if OUTPUT_DIR.is_dir() else []


class OcrImageTests(StubbedEngineTestCase):
    def test_document_result_fields_and_files(self):
        # Files a 2.0 single run left loose in outputs/ are never touched.
        (OUTPUT_DIR / 'images').mkdir(parents=True)
        (OUTPUT_DIR / 'images' / 'old.jpg').write_bytes(b'previous run')
        (OUTPUT_DIR / 'result.txt').write_text('previous run')
        response = self.post('/ocr', {'image': self.upload(png_bytes((800, 600)), 'scan.png'),
                                      'prompt_type': 'document', 'base_size': '1024', 'image_size': '640',
                                      'crop_mode': 'true'})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual((body['status'], body['success'], body['is_pdf'], body['truncated']),
                         ('success', True, False, False))
        self.assertEqual(body['result'], '# Title\n\n![](images/0.jpg)\n\nBody text.')
        self.assertIn('<|ref|>', body['raw_tokens'])
        self.assertEqual(body['figures'], ['images/0.jpg'])
        self.assertEqual(body['applied_settings'], {'base_size': 1024, 'image_size': 768, 'crop_mode': True,
                                                    'max_new_tokens': ocr_server.IMAGE_MAX_NEW_TOKENS})
        self.assertEqual(body['requested_settings'], {'base_size': 1024, 'image_size': 640, 'crop_mode': True})
        self.assertTrue(any('image_size 640 -> 768' in warning for warning in body['warnings']))
        folder = run_dir(body)
        self.assertEqual(sorted(os.listdir(folder)), ['images', 'raw_tokens.txt', 'result.mmd'])
        self.assertEqual(os.listdir(folder / 'images'), ['0.jpg'])
        self.assertEqual((folder / 'result.mmd').read_text(encoding='utf-8'), body['result'])
        self.assertEqual(body['result_files'], ['result.mmd', 'raw_tokens.txt'])
        self.assertEqual(sorted(os.listdir(OUTPUT_DIR)), sorted(['images', 'result.txt', folder.name]))
        self.assertEqual(os.listdir(OUTPUT_DIR / 'images'), ['old.jpg'])
        self.assertEqual((OUTPUT_DIR / 'result.txt').read_text(), 'previous run')
        self.assertTrue(self.calls[0]['image_exists'])
        self.assertEqual(self.scratch_entries('ocr-'), [])  # The request's uploads and renders are gone.
        self.assertEqual(self.get('/progress').get_json()['status'], 'idle')

    def test_ocr_prompt_returns_the_recognized_text(self):
        self.responses.append(Response('<|ref|>STOP<|/ref|><|det|>[[1, 1, 5, 5]]<|/det|>\n'
                                       '<|ref|>Exit 12<|/ref|><|det|>[[6, 6, 9, 9]]<|/det|>'))
        body = self.post('/ocr', {'image': self.upload(png_bytes(), 'sign.png'), 'prompt_type': 'ocr'}).get_json()
        self.assertEqual(body['result'], 'STOP\nExit 12')
        self.assertEqual((run_dir(body) / 'result.txt').read_text(encoding='utf-8'), 'STOP\nExit 12')
        self.assertTrue((run_dir(body) / 'raw_tokens.txt').is_file())

    def test_every_run_gets_a_new_folder_and_older_results_stay(self):
        self.responses += [Response('First result'), Response('Second result')]
        first = self.post('/ocr', {'image': self.upload(png_bytes(), 'a.png'), 'prompt_type': 'free'}).get_json()
        second = self.post('/ocr', {'image': self.upload(png_bytes(), 'b.png'), 'prompt_type': 'free'}).get_json()
        self.assertNotEqual(run_dir(first), run_dir(second))
        self.assertEqual((run_dir(first) / 'result.txt').read_text(encoding='utf-8'), 'First result')
        self.assertEqual((run_dir(second) / 'result.txt').read_text(encoding='utf-8'), 'Second result')
        self.assertEqual(single_runs(), sorted([first['run_folder'], second['run_folder']]))

    def test_a_taken_name_gets_a_counter(self):
        with mock.patch.object(ocr_server, 'datetime') as clock:
            clock.now.return_value.strftime.return_value = '20261208_120000_123456'
            first = self.post('/ocr', {'image': self.upload(png_bytes(), 'a.png'), 'prompt_type': 'free'}).get_json()
            second = self.post('/ocr', {'image': self.upload(png_bytes(), 'b.png'), 'prompt_type': 'free'}).get_json()
        self.assertEqual((first['run_folder'], second['run_folder']),
                         ('single_20261208_120000_123', 'single_20261208_120000_123_1'))

    def test_truncated_output_is_flagged(self):
        self.responses.append(Response('Some text\n<|ref|>tex', truncated=True))
        body = self.post('/ocr', {'image': self.upload(png_bytes(), 'dense.png'), 'prompt_type': 'free'}).get_json()
        self.assertTrue(body['truncated'])
        self.assertEqual(body['result'], 'Some text')
        self.assertTrue(any('token limit' in warning for warning in body['warnings']))

    def test_inference_failure(self):
        self.responses.append(Response(error=RuntimeError('kernel failed')))
        response = self.post('/ocr', {'image': self.upload(png_bytes(), 'scan.png')})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json()['error_code'], 'ocr_failed')
        self.assertEqual(response.get_json()['message'], 'kernel failed')
        self.assertEqual(single_runs(), [])  # A failed request leaves no folder behind.
        self.assertEqual(self.scratch_entries('ocr-'), [])
        self.assertEqual(self.post('/ocr', {'image': self.upload(png_bytes(), 'scan.png')}).status_code, 200)
        self.assertEqual(len(single_runs()), 1)


class OcrPdfTests(StubbedEngineTestCase):
    def test_pages_are_processed_one_by_one(self):
        self.responses += [Response(), Response('Cut off <|ref|>te', truncated=True)]
        body = self.post('/ocr', {'image': self.upload(raster_pdf_bytes(2), 'two.pdf'),
                                  'prompt_type': 'document'}).get_json()
        self.assertTrue(body['is_pdf'])
        self.assertEqual((body['page_count'], body['page_labels']), (2, [1, 2]))
        self.assertEqual(body['page_truncated'], [False, True])
        self.assertTrue(body['truncated'])
        self.assertTrue(any('Page 2' in warning and 'token limit' in warning for warning in body['warnings']))
        self.assertEqual(body['page_texts'][1], 'Cut off')
        self.assertIn('<|ref|>', body['page_raw_tokens'][0])
        self.assertEqual(len(body['page_raw_tokens']), 2)
        # The renderer draws boxes from raw_tokens over the page it shows, so a PDF never sends all pages there.
        self.assertIsNone(body['raw_tokens'])
        self.assertTrue(body['result'].startswith('## Page 1\n\n# Title'))
        self.assertIn('## Page 2\n\nCut off', body['result'])
        self.assertEqual(body['figures'], ['images/p1_0.jpg'])
        self.assertEqual(body['applied_settings']['crop_mode'], False)
        self.assertEqual(body['applied_settings']['render_dpi'], ocr_server.PDF_RENDER_DPI)
        self.assertEqual([call['sizes'] for call in self.calls], [ocr_server.ocr_inputs.OcrSizes(1024, 1024, False)] * 2)
        self.assertTrue(all(call['token_cap'] == ocr_server.PDF_MAX_NEW_TOKENS for call in self.calls))
        self.assertEqual((run_dir(body) / 'result.mmd').read_text(encoding='utf-8'), body['result'])
        self.assertIn('--- Page 2 ---', (run_dir(body) / 'raw_tokens.txt').read_text(encoding='utf-8'))
        self.assertEqual(os.listdir(run_dir(body) / 'images'), ['p1_0.jpg'])
        self.assertEqual(self.scratch_entries('ocr-'), [])

    def test_plain_text_prompts_keep_the_page_separators(self):
        self.responses += [Response('<|ref|>First<|/ref|><|det|>[[1, 1, 5, 5]]<|/det|>'),
                           Response('<|ref|>Second<|/ref|><|det|>[[1, 1, 5, 5]]<|/det|>')]
        body = self.post('/ocr', {'image': self.upload(raster_pdf_bytes(2), 'two.pdf'),
                                  'prompt_type': 'ocr'}).get_json()
        self.assertEqual(body['result'], '--- Page 1 ---\nFirst\n\n--- Page 2 ---\nSecond')
        self.assertIsNone(body['raw_tokens'])
        self.assertEqual([('<|ref|>' in tokens) for tokens in body['page_raw_tokens']], [True, True])
        self.assertEqual((run_dir(body) / 'result.txt').read_text(encoding='utf-8'), body['result'])

    def test_page_range(self):
        body = self.post('/ocr', {'image': self.upload(raster_pdf_bytes(3), 'three.pdf'),
                                  'pdf_page_range': '2-'}).get_json()
        self.assertEqual(body['page_labels'], [2, 3])
        self.assertEqual(len(self.calls), 2)


class OcrValidationTests(StubbedEngineTestCase):
    def assert_rejected(self, data, status, error_code):
        response = self.post('/ocr', data)
        self.assertEqual(response.status_code, status, response.get_data(as_text=True))
        body = response.get_json()
        self.assertEqual((body['success'], body['error_code']), (False, error_code))
        self.assertTrue(body['error'])
        self.assertEqual(body['message'], body['error'])

    def test_bad_requests(self):
        self.assert_rejected({}, 400, 'no_file')
        self.assert_rejected({'image': self.upload(png_bytes(), 'a.png'), 'prompt_type': 'poem'}, 400,
                             'invalid_parameter')
        self.assert_rejected({'image': self.upload(png_bytes(), 'a.png'), 'base_size': 'big'}, 400,
                             'invalid_parameter')
        self.assert_rejected({'image': self.upload(png_bytes(), 'a.png'), 'crop_mode': 'maybe'}, 400,
                             'invalid_parameter')
        self.assert_rejected({'image': self.upload(b'hello', 'notes.txt')}, 400, 'unsupported_file')
        self.assert_rejected({'image': self.upload(png_bytes(), 'fake.pdf')}, 400, 'pdf_invalid')
        self.assert_rejected({'image': self.upload(encrypted_pdf_bytes(), 'locked.pdf')}, 400, 'pdf_invalid')
        self.assert_rejected({'image': self.upload(raster_pdf_bytes(2), 'two.pdf'), 'pdf_page_range': '5'}, 400,
                             'invalid_parameter')
        self.assert_rejected({'image': self.upload(raster_pdf_bytes(2), 'two.pdf'), 'pdf_page_range': 'x'}, 400,
                             'invalid_parameter')
        self.assertEqual(self.calls, [])
        self.assertEqual(self.scratch_entries('ocr-'), [])

    def test_upload_and_pixel_limits(self):
        with mock.patch.dict(ocr_server.app.config, {'MAX_CONTENT_LENGTH': 2048}):
            self.assert_rejected({'image': self.upload(b'\x89PNG' + b'0' * 4096, 'big.png')}, 413, 'too_large')
        with mock.patch.object(ocr_server, 'MAX_IMAGE_PIXELS', 1000):
            self.assert_rejected({'image': self.upload(png_bytes((100, 100)), 'big.png')}, 413, 'too_large')
        with mock.patch.object(ocr_server, 'PDF_MAX_PAGES', 1):
            self.assert_rejected({'image': self.upload(raster_pdf_bytes(2), 'two.pdf')}, 413, 'too_large')

    def test_decompression_bomb_is_too_large(self):
        # No patched limit: Pillow's own bomb check (twice MAX_IMAGE_PIXELS) fires while the upload is sniffed.
        self.assert_rejected({'image': self.upload(bomb_png_bytes(), 'bomb.png')}, 413, 'too_large')
        self.assertEqual(self.calls, [])
        self.assertEqual(self.scratch_entries('ocr-'), [])
        self.assertEqual(self.post('/ocr', {'image': self.upload(png_bytes(), 'next.png')}).status_code, 200)


class JobGateTests(StubbedEngineTestCase):
    def test_single_ocr_and_queue_never_overlap(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        thread, result = self.in_thread(self.post, '/ocr', {'image': self.upload(png_bytes(), 'slow.png')})
        self.assertTrue(self.call_started.wait(10))
        progress = self.get('/progress').get_json()
        self.assertEqual(progress['job_kind'], 'ocr')
        self.assertTrue(progress['job_id'])
        busy = self.post('/ocr', {'image': self.upload(png_bytes(), 'second.png')})
        self.assertEqual((busy.status_code, busy.get_json()['error_code']), (409, 'busy'))
        self.assertEqual(self.post('/queue/process').status_code, 409)
        self.assertEqual(self.get('/health').get_json()['active_job'], 'ocr')
        gate.set()
        thread.join(30)
        self.assertEqual(result['response'].status_code, 200)
        self.assertEqual(self.post('/queue/process').get_json()['total'], 0)

    def test_ocr_is_refused_while_the_queue_runs(self):
        gate = threading.Event()
        self.responses.append(Response(gate=gate))
        self.post('/queue/add', {'files': [self.upload(png_bytes(), 'queued.png')]})
        thread, result = self.in_thread(self.post, '/queue/process')
        self.assertTrue(self.call_started.wait(10))
        busy = self.post('/ocr', {'image': self.upload(png_bytes(), 'single.png')})
        self.assertEqual((busy.status_code, busy.get_json()['running_job']), (409, 'queue'))
        gate.set()
        thread.join(30)
        self.assertEqual(result['response'].get_json()['completed'], 1)


if __name__ == '__main__':
    unittest.main()
