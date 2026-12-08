"""A backend with a 'loaded' model whose inference is replaced by scripted responses.

Route and queue tests drive the real Flask app, upload handling, PDF rendering,
post-processing and result files; only the model call (run_inference) is
stubbed, so no weights are needed.
"""
import io
import os
import shutil
import threading
import unittest
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from isolated_backend import AUTH_HEADERS, ocr_server

DOCUMENT_OUTPUT = ('<|ref|>title<|/ref|><|det|>[[10, 10, 990, 100]]<|/det|>\n# Title\n\n'
                   '<|ref|>image<|/ref|><|det|>[[100, 200, 600, 800]]<|/det|>\n'
                   '<|ref|>text<|/ref|><|det|>[[10, 850, 990, 990]]<|/det|>\nBody text.')


class Response:
    """One scripted model answer; gate (an Event) makes the call wait until the test releases it."""

    def __init__(self, text=DOCUMENT_OUTPUT, truncated=False, error=None, gate=None):
        self.text = text
        self.truncated = truncated
        self.error = error
        self.gate = gate


class StubbedEngineTestCase(unittest.TestCase):
    def setUp(self):
        self.responses = []
        self.calls = []
        self.call_started = threading.Event()
        self.progress_seen = []
        self.client = ocr_server.app.test_client()
        saved_state = {name: getattr(ocr_server, name) for name in ('model', 'tokenizer', 'loading_thread')}
        self.addCleanup(lambda: [setattr(ocr_server, name, value) for name, value in saved_state.items()])
        ocr_server.model, ocr_server.tokenizer, ocr_server.loading_thread = object(), object(), None
        patcher = mock.patch.object(ocr_server, 'run_inference', self.fake_run_inference)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.reset_backend)
        self.reset_backend()

    def reset_backend(self):
        with ocr_server.queue_lock:
            for item in ocr_server.processing_queue:
                ocr_server.remove_queue_input(item)
            ocr_server.processing_queue.clear()
            ocr_server.queue_processing_active = False
            ocr_server.queue_paused = False
            ocr_server.queue_cancel_requested = False
        ocr_server.active_job = None
        ocr_server.update_progress('idle', '', '', 0, 0)
        shutil.rmtree(ocr_server.OUTPUT_DIR, ignore_errors=True)

    def fake_run_inference(self, image_path, prompt_type, sizes, token_cap, on_text=None, work_dir=None):
        response = self.responses.pop(0) if self.responses else Response()
        self.calls.append({'image_path': image_path, 'prompt_type': prompt_type, 'sizes': sizes,
                           'token_cap': token_cap, 'image_exists': os.path.isfile(image_path)})
        self.call_started.set()
        if response.gate is not None:
            assert response.gate.wait(20), 'test never released the inference call'
        if response.error:
            raise response.error
        if on_text is not None:
            on_text(response.text[:10])
            self.progress_seen.append(dict(ocr_server.progress_data))
            on_text(response.text)
            self.progress_seen.append(dict(ocr_server.progress_data))
        return ocr_server.InferenceResult(response.text, response.truncated, 42, token_cap, sizes)

    def post(self, path, data=None, **kwargs):
        return self.client.post(path, data=data, headers=AUTH_HEADERS, **kwargs)

    def get(self, path):
        return self.client.get(path, headers=AUTH_HEADERS)

    @staticmethod
    def upload(data, name):
        return (io.BytesIO(data), name)

    def in_thread(self, function, *args):
        result = {}

        def run():
            result['response'] = function(*args)

        thread = threading.Thread(target=run)
        thread.start()
        self.addCleanup(thread.join, 30)
        return thread, result

    def scratch_entries(self, prefix):
        session = ocr_server.SCRATCH.session_dir
        if not os.path.isdir(session):
            return []
        return [name for name in os.listdir(session) if name.startswith(prefix)]
