"""The e2e mock backend answers like the real backend (docs/backend-api.md).

tests/e2e/mock_backend.js stands in for backend/ocr_server.py in the e2e tests
and the MCP smoke test. Each scenario below sends the same requests to both:
the real Flask app with its inference stubbed (as in the other route tests) and
the mock, run with Node on an OS-assigned port with its own data folder and
token. For every step it compares the HTTP status, error_code, the JSON shape
(every key and the JSON type of every value, recursively; a list by its first
item) and the values the step names. At the end of a scenario it compares the
files each side wrote under outputs/ (run folders with their time stamps
masked, JSON files by shape too), the uploaded copies in the scratch folder
and what is left of the scratch folder.

The stub answers with the mock's texts and follows the mock's file-name rules
('mock-fail', 'mock-fail-once', 'mock-truncated'), and the PDF fixtures have
the 3 pages the mock reads in every PDF. Intentional differences are listed in
ALLOWED_DIFFERENCES, each with its reason; anything else is a drift to fix in
the mock, or in the backend where it contradicts docs/backend-api.md.

Node.js runs the mock. Without it the tests are skipped with a message, unless
DEEPSEEK_OCR_REQUIRE_CONTRACT_TESTS=1 (CI sets it), which makes a missing Node
a failure. DEEPSEEK_OCR_TEST_NODE names a Node binary other than the one on PATH.
"""
import collections
import fnmatch
import http.client
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from unittest import mock

import flask

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend_fixtures import encrypted_pdf_bytes, png_bytes, raster_pdf_bytes
from engine_stub import DOCUMENT_OUTPUT, StubbedEngineTestCase
from isolated_backend import APP_VERSION, PROJECT_ROOT, ocr_server

MOCK_BACKEND = PROJECT_ROOT / 'tests' / 'e2e' / 'mock_backend.js'
NODE = os.environ.get('DEEPSEEK_OCR_TEST_NODE') or shutil.which('node')
REQUIRE_NODE = os.environ.get('DEEPSEEK_OCR_REQUIRE_CONTRACT_TESTS') == '1'
TIMEOUT = 30

# What the mock's simulated model writes (tests/e2e/mock_backend.js); the stub here writes the same.
GROUNDED_TEXT = ('<|ref|>title<|/ref|><|det|>[[70, 70, 930, 180]]<|/det|>DeepSeek OCR Mock\n'
                 '<|ref|>text<|/ref|><|det|>[[90, 230, 910, 380]]<|/det|>'
                 'This is a synthetic OCR response for end-to-end testing.')
PLAIN_TEXT = 'Mock plain-text OCR output for image input.'
INFERENCE_FAILURE = 'Simulated inference failure (mock)'
PDF_PAGES = 3  # The mock reads every PDF as 3 pages; the PDF fixtures have 3 real pages.

PNG = png_bytes((64, 32))
PDF = raster_pdf_bytes(PDF_PAGES)
LOCKED_PDF = encrypted_pdf_bytes()
RUN_STAMP = re.compile(r'(queue|single)_\d{8}_\d{6}_\d{3}(?:_\d+)?')
MISSING = '<missing>'


# ---------------------------------------------------------------------------
# Intentional differences
# ---------------------------------------------------------------------------
# (scenario, step, path) patterns (fnmatch) of differences that are expected, with the reason.
ALLOWED_DIFFERENCES = [
    ('*', '*', '$.runtime.torch_import_error',
     'Depends on the Python packages installed where the backend runs; the mock has no Python.'),
    ('*', '*', '$.runtime.mlx_import_error',
     'Depends on the Python packages installed where the backend runs; the mock has no Python.'),
    ('*', '*', '*.cuda_memory', 'Reported on CUDA machines only.'),
    ('*', '*', '$.gpu_name', 'Reported on CUDA machines only.'),
    ('*', '*', 'content-type (.mmd)',
     "Python's mimetypes has no built-in type for .mmd; the backend sends the type of the system's mime.types "
     "(if any), the mock application/octet-stream."),
    *[(scenario, '*', path, "The mock's simulated load failures have their own messages, marked (mock).")
      for scenario in ('load-failure', 'load-unsupported-hardware')
      for path in ('$.error', '$.message', '$.model.last_load_error.error')],
    ('load-cancel', '*wait for the download*', '$.message',
     "The download progress message counts the mock's simulated download, not the real model's file sizes."),
]


# ---------------------------------------------------------------------------
# Requests and replies
# ---------------------------------------------------------------------------


@dataclass
class Form:
    fields: Dict[str, str] = field(default_factory=dict)
    files: List[Tuple[str, str, bytes]] = field(default_factory=list)  # (field, file name, content)


def image(name, data=PNG, **fields):
    return Form(dict(fields), [('image', name, data)])


def queue_files(*entries, **fields):
    """entries: (file name, content) pairs, sent as 'files' parts."""
    return Form(dict(fields), [('files', name, data) for name, data in entries])


def pdf_part(name, data=PDF, **fields):
    return Form(dict(fields), [('pdf', name, data)])


def encode_multipart(form):
    boundary = f'contract-{uuid.uuid4().hex}'
    chunks = []
    for name, value in form.fields.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode('utf-8'))
        chunks.append(str(value).encode('utf-8') + b'\r\n')
    for name, filename, content in form.files:
        quoted = filename.replace('"', '%22')
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{quoted}"\r\n'
                      'Content-Type: application/octet-stream\r\n\r\n'.encode('utf-8'))
        chunks.append(content + b'\r\n')
    chunks.append(f'--{boundary}--\r\n'.encode('utf-8'))
    return b''.join(chunks), f'multipart/form-data; boundary={boundary}'


@dataclass
class Reply:
    status: int
    headers: Dict[str, str]  # Lower-case names.
    body: bytes

    @property
    def content_type(self):
        return self.headers.get('content-type', '').split(';')[0].strip()

    @property
    def json(self):
        if self.content_type != 'application/json':
            return None
        return json.loads(self.body.decode('utf-8'))

    def describe(self):
        return f'{self.status} {self.content_type} {self.body[:300]!r}'


def attachment_filename(disposition):
    """The file name of a Content-Disposition header (filename* preferred), or None."""
    match = re.search(r"filename\*=UTF-8''([^;]+)", disposition or '')
    if match:
        from urllib.parse import unquote
        return unquote(match.group(1))
    match = re.search(r'filename=(?:"((?:[^"\\]|\\.)*)"|([^;\s]+))', disposition or '')
    if not match:
        return None
    return match.group(1).replace('\\"', '"') if match.group(1) is not None else match.group(2)


# ---------------------------------------------------------------------------
# The two sides
# ---------------------------------------------------------------------------


class BackendSide:
    """The real Flask app through its test client; inference is the test case's stub."""

    name = 'backend'

    def __init__(self, case):
        self.case = case
        self.saved = {}
        self.background = {}

    def request(self, method, path, form=None):
        kwargs = {}
        if form is not None:
            # The same bytes as the mock gets (and an in-memory body: no spooled temporary file to leak).
            body, content_type = encode_multipart(form)
            kwargs = {'data': body, 'content_type': content_type}
        response = self.case.client.open(path, method=method, headers=isolated_backend.AUTH_HEADERS, **kwargs)
        try:
            return Reply(response.status_code, {key.lower(): value for key, value in response.headers.items()},
                         response.get_data())
        finally:
            response.close()

    def hold(self):
        self.case.released.clear()

    def release(self):
        self.case.released.set()

    def remove_upload(self, item_id):
        with ocr_server.queue_lock:
            item = next(entry for entry in ocr_server.processing_queue if entry['id'] == item_id)
        os.remove(item['input_path'])

    @property
    def data_dir(self):
        return Path(ocr_server.DATA_DIR)

    @property
    def outputs_dir(self):
        return Path(ocr_server.OUTPUT_DIR)

    @property
    def session_dir(self):
        return Path(ocr_server.SCRATCH.session_dir)


class MockSide:
    """tests/e2e/mock_backend.js in a temporary data folder, reached over HTTP."""

    name = 'mock'

    def __init__(self, env):
        self.saved = {}
        self.background = {}
        self.root = Path(tempfile.mkdtemp(prefix='deepseek-ocr-mock-contract-'))
        self.data = self.root / 'data'
        self.hold_file = self.root / 'hold-inference'
        self.token = secrets.token_hex(32)
        discovery = self.root / 'backend.json'
        child_env = {key: value for key, value in os.environ.items()
                     if not key.startswith(('DEEPSEEK_', 'MOCK_', 'HF_'))}
        child_env.update({
            'DEEPSEEK_OCR_HOST': '127.0.0.1',
            'DEEPSEEK_OCR_PORT': '0',
            'DEEPSEEK_OCR_API_TOKEN': self.token,
            'DEEPSEEK_OCR_INSTANCE_ID': isolated_backend.INSTANCE_ID,
            'DEEPSEEK_OCR_APP_VERSION': APP_VERSION,
            'DEEPSEEK_OCR_DATA_DIR': str(self.data),
            'DEEPSEEK_OCR_DISCOVERY_FILE': str(discovery),
            'MOCK_INFERENCE_HOLD_FILE': str(self.hold_file),
        })
        child_env.update(env)
        self.log = open(self.root / 'mock.log', 'wb')
        # The mock exits when its stdin closes (it was "started by the app").
        self.process = subprocess.Popen([NODE, str(MOCK_BACKEND)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=self.log, env=child_env, cwd=str(PROJECT_ROOT))
        deadline = time.monotonic() + TIMEOUT
        self.port = None
        while self.port is None:
            if self.process.poll() is not None:
                raise AssertionError(f'The mock backend exited early: {self.log_text()}')
            if time.monotonic() > deadline:
                raise AssertionError('The mock backend did not write its discovery file in time')
            try:
                self.port = json.loads(discovery.read_text(encoding='utf-8'))['port']
            except (OSError, ValueError, KeyError):
                time.sleep(0.05)

    def log_text(self):
        self.log.flush()
        return (self.root / 'mock.log').read_text(encoding='utf-8', errors='replace')[-3000:]

    def request(self, method, path, form=None):
        body, content_type = encode_multipart(form) if form is not None else (b'', None)
        headers = {'Host': f'127.0.0.1:{self.port}', 'X-DeepSeek-Token': self.token, 'Content-Length': str(len(body))}
        if content_type:
            headers['Content-Type'] = content_type
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=TIMEOUT * 2)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return Reply(response.status, {key.lower(): value for key, value in response.getheaders()},
                         response.read())
        finally:
            connection.close()

    def hold(self):
        self.hold_file.write_text('held\n', encoding='utf-8')

    def release(self):
        self.hold_file.unlink(missing_ok=True)

    def remove_upload(self, item_id):
        copies = list(self.session_dir.glob(f'uploads/item-{item_id}/input*'))
        assert copies, f'the mock has no uploaded copy of item {item_id}'
        for path in copies:
            path.unlink()

    def load_model(self):
        self.request('POST', '/load_model')
        deadline = time.monotonic() + TIMEOUT
        while self.request('GET', '/progress').json['status'] != 'loaded':
            if time.monotonic() > deadline:
                raise AssertionError(f'The mock did not load its model: {self.log_text()}')
            time.sleep(0.05)

    @property
    def data_dir(self):
        return self.data

    @property
    def outputs_dir(self):
        return self.data / 'outputs'

    @property
    def session_dir(self):
        sessions = sorted((self.data / 'tmp').glob('session-*'))
        return sessions[0] if sessions else self.data / 'tmp' / 'session-none'

    def stop(self):
        self.release()
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(10)
        self.log.close()
        shutil.rmtree(self.root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def json_type(value):
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, (int, float)):
        return 'number'
    if value is None:
        return 'null'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'list'
    return 'object'


def compare_shapes(backend, mocked, path, differences):
    """Keys and JSON types, recursively; a list by its first item."""
    backend_type, mock_type = json_type(backend), json_type(mocked)
    if backend_type != mock_type:
        differences.append((path, f'{backend_type} in the backend, {mock_type} in the mock'))
        return
    if backend_type == 'object':
        for key in sorted(set(backend) | set(mocked)):
            child = f'{path}.{key}'
            if key not in mocked:
                differences.append((child, 'missing in the mock'))
            elif key not in backend:
                differences.append((child, 'only in the mock'))
            else:
                compare_shapes(backend[key], mocked[key], child, differences)
    elif backend_type == 'list':
        if bool(backend) != bool(mocked):
            differences.append((f'{path}[0]', f'{len(backend)} items in the backend, {len(mocked)} in the mock'))
        elif backend:
            compare_shapes(backend[0], mocked[0], f'{path}[0]', differences)


def resolve(value, path):
    """The value at '$.a.b[*].c' ([*]: every item), or MISSING."""
    return _resolve(value, re.findall(r'\.([^.\[\]]+)|\[(\*|\d+)\]', path[1:]))


def _resolve(value, parts):
    if not parts:
        return value
    (key, index), rest = parts[0], parts[1:]
    if key:
        if not isinstance(value, dict) or key not in value:
            return MISSING
        return _resolve(value[key], rest)
    if not isinstance(value, list):
        return MISSING
    if index == '*':
        return [_resolve(item, rest) for item in value]
    position = int(index)
    return _resolve(value[position], rest) if position < len(value) else MISSING


# Values compared in every JSON answer (when present).
DEFAULT_VALUES = ('$.status', '$.success', '$.error_code', '$.error', '$.message', '$.running_job', '$.requested_job')


def compare_replies(backend, mocked, values, headers, differences, request_path=''):
    if backend.status != mocked.status:
        differences.append(('status', f'{backend.status} in the backend, {mocked.status} in the mock '
                                      f'(backend: {backend.describe()}; mock: {mocked.describe()})'))
    if backend.content_type != mocked.content_type:
        extension = os.path.splitext(request_path.split('?')[0])[1]
        differences.append((f'content-type ({extension})' if extension else 'content-type',
                            f'{backend.content_type!r} in the backend, {mocked.content_type!r} in the mock'))
    for name in ('cache-control', 'x-content-type-options', *headers):
        backend_value, mock_value = backend.headers.get(name), mocked.headers.get(name)
        if name == 'content-disposition':
            backend_value, mock_value = attachment_filename(backend_value), attachment_filename(mock_value)
        if backend_value != mock_value:
            differences.append((f'header {name}', f'{backend_value!r} in the backend, {mock_value!r} in the mock'))
    backend_json, mock_json = backend.json, mocked.json
    if backend_json is None or mock_json is None:
        return
    compare_shapes(backend_json, mock_json, '$', differences)
    for path in (*DEFAULT_VALUES, *values):
        backend_value, mock_value = resolve(backend_json, path), resolve(mock_json, path)
        if backend_value != mock_value:
            differences.append((path, f'{backend_value!r} in the backend, {mock_value!r} in the mock'))


def json_file_shape(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return MISSING


def tree(root, masked=True):
    """Relative paths below root ('/' after folders), run folder stamps masked."""
    if not root.is_dir():
        return []
    entries = []
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root).as_posix()
        if masked:
            relative = RUN_STAMP.sub(r'\1_*', relative)
        entries.append(relative + '/' if path.is_dir() else relative)
    return sorted(entries)


def compare_files(backend_side, mock_side, differences):
    """outputs/ by file names (JSON files by shape too), uploaded copies and the scratch folder's leftovers."""
    backend_files, mock_files = tree(backend_side.outputs_dir), tree(mock_side.outputs_dir)
    backend_count, mock_count = collections.Counter(backend_files), collections.Counter(mock_files)
    for name in sorted(set(backend_count) | set(mock_count)):
        if backend_count[name] != mock_count[name]:
            differences.append((f'outputs/{name}', f'{backend_count[name]} in the backend, '
                                                   f'{mock_count[name]} in the mock'))
    backend_json = {}
    for path in sorted(backend_side.outputs_dir.rglob('*.json')) if backend_side.outputs_dir.is_dir() else []:
        backend_json.setdefault(RUN_STAMP.sub(r'\1_*', path.relative_to(backend_side.outputs_dir).as_posix()),
                                json_file_shape(path))
    mock_json = {}
    for path in sorted(mock_side.outputs_dir.rglob('*.json')) if mock_side.outputs_dir.is_dir() else []:
        mock_json.setdefault(RUN_STAMP.sub(r'\1_*', path.relative_to(mock_side.outputs_dir).as_posix()),
                             json_file_shape(path))
    for name in sorted(set(backend_json) & set(mock_json)):
        compare_shapes(backend_json[name], mock_json[name], f'outputs/{name} $', differences)
    for folder in ('uploads',):
        backend_entries = tree(backend_side.session_dir / folder, masked=False)
        mock_entries = tree(mock_side.session_dir / folder, masked=False)
        if backend_entries != mock_entries:
            differences.append((f'scratch {folder}/', f'{backend_entries} in the backend, {mock_entries} in the mock'))
    leftovers = []
    for side in (backend_side, mock_side):
        session = side.session_dir
        left = sorted(entry.name for entry in session.iterdir()
                      if entry.name not in ('owner.json', 'uploads')) if session.is_dir() else []
        leftovers.append(left)
    if leftovers[0] or leftovers[1]:
        differences.append(('scratch', f'request folders left behind: {leftovers[0]} in the backend, '
                                       f'{leftovers[1]} in the mock'))


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def output_paths(value, outputs_dir, path='$'):
    """Every string in a reply that names something in outputs/, as (JSON path, relative path).

    The two sides use different outputs folders, so these are compared by
    their place below outputs/ (run stamps masked): a queue item's output_dir
    must name the item's own folder in the same run on both sides.
    """
    roots = {str(outputs_dir), os.path.realpath(outputs_dir)}
    found = []
    if isinstance(value, dict):
        for key in sorted(value):
            found += output_paths(value[key], outputs_dir, f'{path}.{key}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += output_paths(item, outputs_dir, f'{path}[{index}]')
    elif isinstance(value, str):
        for root in roots:
            if value == root or value.startswith(root + os.sep):
                relative = os.path.relpath(value, root).replace(os.sep, '/')
                found.append((path, RUN_STAMP.sub(r'\1_*', relative)))
                break
    return found


def compare_output_paths(sides, replies, differences):
    found = [dict(output_paths(reply.json, side.outputs_dir)) if reply.json is not None else {}
             for side, reply in zip(sides, replies)]
    for path in sorted(set(found[0]) | set(found[1])):
        backend_value, mock_value = found[0].get(path, MISSING), found[1].get(path, MISSING)
        if backend_value != mock_value:
            differences.append((f'{path} (below outputs/)', f'{backend_value!r} in the backend, '
                                                             f'{mock_value!r} in the mock'))


def saved_reply(reply):
    """A reply's JSON for later {name[key]} paths, plus the folder names of its absolute output paths."""
    body = reply.json or {}
    if not isinstance(body, dict):
        return {}
    if isinstance(body.get('queue_folder'), str):
        body['queue_folder_name'] = os.path.basename(body['queue_folder'])
    for entry in body.get('results') or []:
        if isinstance(entry, dict) and isinstance(entry.get('output_dir'), str):
            entry['output_dir_name'] = os.path.basename(entry['output_dir'])
    return body


@dataclass
class Call:
    """One request on both sides; the replies are compared. name: keep the JSON for later {name[key]} paths."""

    method: str
    path: str
    form: Optional[Form] = None
    values: Tuple[str, ...] = ()
    headers: Tuple[str, ...] = ()
    name: Optional[str] = None

    @property
    def label(self):
        return f'{self.method} {self.path}'

    def run(self, sides, differences):
        paths = [self.path.format_map(side.saved) for side in sides]
        replies = [side.request(self.method, path, self.form) for side, path in zip(sides, paths)]
        compare_replies(*replies, self.values, self.headers, differences, paths[0])
        compare_output_paths(sides, replies, differences)
        if self.name:
            for side, reply in zip(sides, replies):
                side.saved[self.name] = saved_reply(reply)


@dataclass
class Start:
    """A request that runs in the background (a held OCR or a queue run) until Finish."""

    name: str
    method: str
    path: str
    form: Optional[Form] = None

    @property
    def label(self):
        return f'start {self.method} {self.path}'

    def run(self, sides, differences):
        for side in sides:
            result = {}

            def work(side=side, result=result):
                try:
                    result['reply'] = side.request(self.method, self.path, self.form)
                except Exception as exc:  # Reported by Finish.
                    result['error'] = exc

            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            side.background[self.name] = (thread, result)


@dataclass
class Finish:
    name: str
    values: Tuple[str, ...] = ()

    @property
    def label(self):
        return f'finish {self.name}'

    def run(self, sides, differences):
        replies = []
        for side in sides:
            thread, result = side.background.pop(self.name)
            thread.join(TIMEOUT * 2)
            if thread.is_alive() or 'error' in result:
                raise AssertionError(f'{side.name}: {self.name} did not finish: {result.get("error")}')
            replies.append(result['reply'])
        compare_replies(*replies, self.values, (), differences)
        for side, reply in zip(sides, replies):
            side.saved[self.name] = saved_reply(reply)


@dataclass
class WaitFor:
    """Poll path on each side until until(json) is true, then compare the last replies."""

    path: str
    until: Callable[[dict], bool]
    values: Tuple[str, ...] = ()
    what: str = ''

    @property
    def label(self):
        return f'wait for {self.what or self.path}'

    def run(self, sides, differences):
        replies = []
        for side in sides:
            deadline = time.monotonic() + TIMEOUT
            while True:
                reply = side.request('GET', self.path)
                if reply.json is not None and self.until(reply.json):
                    break
                if time.monotonic() > deadline:
                    raise AssertionError(f'{side.name}: {self.label} timed out; last answer {reply.describe()}')
                time.sleep(0.05)
            replies.append(reply)
        compare_replies(*replies, self.values, (), differences)


@dataclass
class Hold:
    """From now on every inference call waits until Release (the mock's MOCK_INFERENCE_HOLD_FILE)."""

    label = 'hold inference'

    def run(self, sides, differences):
        for side in sides:
            side.hold()


@dataclass
class Release:
    label = 'release inference'

    def run(self, sides, differences):
        for side in sides:
            side.release()


@dataclass
class RemoveUpload:
    """Delete a queue item's uploaded copy (as a cleanup of the scratch folder would)."""

    item_id: int

    @property
    def label(self):
        return f'remove the uploaded copy of item {self.item_id}'

    def run(self, sides, differences):
        for side in sides:
            side.remove_upload(self.item_id)


@dataclass
class WriteFile:
    """A file below each side's data folder (relative path)."""

    relative: str
    content: bytes

    @property
    def label(self):
        return f'write {self.relative}'

    def run(self, sides, differences):
        for side in sides:
            target = side.data_dir / self.relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.content)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    name: str
    steps: list
    mock_env: Dict[str, str] = field(default_factory=dict)
    # Extra backend setup (patches through case.patch); runs before the steps.
    backend: Optional[Callable[['MockContractTests'], None]] = None
    model_loaded: bool = True
    backend_text: Optional[str] = None  # The stub's text for the grounding prompts (default GROUNDED_TEXT).


def limit(variable, value, *attributes):
    """The same limit for both sides: the mock's environment variable and the backend's module attributes."""
    def backend(case):
        for attribute in attributes:
            case.patch(ocr_server, attribute, value)
    return {variable: str(value)}, backend


def upload_limit_backend(case):
    case.patch(ocr_server, 'MAX_UPLOAD_BYTES', 1024 * 1024)
    patcher = mock.patch.dict(ocr_server.app.config, {'MAX_CONTENT_LENGTH': 1024 * 1024})
    patcher.start()
    case.addCleanup(patcher.stop)


def processing(count=1):
    """count items processing, and the current one is reading a page.

    The backend marks an item 'processing' (with progress detail "Page 1/1") a
    moment before it creates the item's folder and sets the page image; the
    mock does it all at once. The page image is set last, and together with
    the page's progress detail, so once it is there both sides agree.
    """
    def reading(status):
        current = status.get('current_file') or {}
        return status['processing'] == count and bool(current.get('image_path'))
    return reading


def completed(count):
    return lambda status: status['completed'] == count


def progress(**expected):
    return lambda body: all(body.get(key) == value for key, value in expected.items())


RESULT_VALUES = ('$.prompt_type', '$.is_pdf', '$.truncated', '$.warnings', '$.figures', '$.result_files',
                 '$.applied_settings', '$.requested_settings', '$.page_count', '$.source_page_count',
                 '$.page_labels', '$.page_truncated', '$.boxes_image_path')
STATUS_VALUES = ('$.total', '$.pending', '$.processing', '$.completed', '$.failed', '$.paused', '$.cancel_requested',
                 '$.is_processing', '$.can_retry_failed', '$.items[*].id', '$.items[*].filename',
                 '$.items[*].input_type', '$.items[*].status', '$.items[*].progress', '$.items[*].progress_detail',
                 '$.items[*].error', '$.items[*].truncated', '$.items[*].warnings', '$.items[*].page_truncated',
                 '$.items[*].page_labels', '$.items[*].result_files', '$.current_file.id', '$.current_file.filename',
                 '$.current_file.prompt_type', '$.current_file.progress', '$.current_file.progress_detail')
RUN_VALUES = ('$.completed', '$.failed', '$.total', '$.canceled', '$.truncated', '$.results[*].id',
              '$.results[*].filename', '$.results[*].status', '$.results[*].error', '$.results[*].result_files',
              '$.results[*].truncated', '$.results[*].warnings', '$.results[*].page_truncated',
              '$.results[*].pages_completed')
ADD_VALUES = ('$.added', '$.files', '$.skipped', '$.queue_length', '$.queue_full', '$.requested_settings')
PROGRESS_VALUES = ('$.stage', '$.progress_percent', '$.chars_generated', '$.raw_token_stream', '$.job_kind')
PDF_HEADERS = ('content-disposition', 'x-text-layer-pages', 'x-skipped-text-pages', 'x-tesseract-language')


def status_call():
    return Call('GET', '/queue/status', values=STATUS_VALUES)


def ocr_scenarios():
    scenarios = []
    for prompt in ('document', 'ocr', 'free', 'figure', 'describe'):
        scenarios.append(Scenario(f'ocr-image-{prompt}', [
            Call('POST', '/ocr', image('scan.png', prompt_type=prompt), values=RESULT_VALUES, name='ocr'),
            Call('GET', '/outputs/{ocr[run_folder]}/{ocr[result_files][0]}'),
            Call('GET', '/progress', values=PROGRESS_VALUES),
        ]))
    for prompt in ('document', 'ocr', 'free', 'figure', 'describe'):
        scenarios.append(Scenario(f'ocr-pdf-{prompt}', [
            Call('POST', '/ocr', image('report.pdf', PDF, prompt_type=prompt), values=RESULT_VALUES),
        ]))
    scenarios += [
        Scenario('ocr-settings', [
            Call('POST', '/ocr', image('scan.png', base_size='640', image_size='1280', crop_mode='true'),
                 values=RESULT_VALUES),
            Call('POST', '/ocr', image('scan.png', base_size='768', crop_mode='off'), values=RESULT_VALUES),
            Call('POST', '/ocr', image('scan.png', prompt_type=' OCR ', crop_mode='0'), values=RESULT_VALUES),
            Call('POST', '/ocr', image('report.pdf', PDF, base_size='1024', crop_mode='false'), values=RESULT_VALUES),
        ]),
        Scenario('ocr-pdf-page-range', [
            Call('POST', '/ocr', image('report.pdf', PDF, pdf_page_range='2-3'), values=RESULT_VALUES),
            Call('POST', '/ocr', image('report.pdf', PDF, pdf_page_range='3, 1'), values=RESULT_VALUES),
            Call('POST', '/ocr', image('report.pdf', PDF, pdf_page_range='2-'), values=RESULT_VALUES),
        ]),
        Scenario('ocr-bad-page-range', [
            Call('POST', '/ocr', image('report.pdf', PDF, pdf_page_range=text)) for text in
            ('abc', '0', '3-1', '-', '5', '2-9', ',', '1,x')
        ]),
        Scenario('ocr-truncated', [
            Call('POST', '/ocr', image('mock-truncated.png'), values=RESULT_VALUES),
            Call('POST', '/ocr', image('mock-truncated.pdf', PDF, prompt_type='ocr'), values=RESULT_VALUES),
        ]),
        Scenario('ocr-failure', [
            Call('POST', '/ocr', image('mock-fail.png')),
            Call('POST', '/ocr', image('mock-fail.pdf', PDF)),
            Call('GET', '/progress', values=PROGRESS_VALUES),
        ]),
        Scenario('ocr-figures', [
            Call('POST', '/ocr', image('scan.png'), values=RESULT_VALUES, name='ocr'),
            Call('GET', '/outputs/{ocr[run_folder]}/images/0.jpg'),
        ], mock_env={'MOCK_DOCUMENT_FIGURES_DIR': '<figures>'}, backend_text=DOCUMENT_OUTPUT),
        Scenario('ocr-invalid-input', [
            Call('POST', '/ocr', Form({'prompt_type': 'document'})),
            Call('POST', '/ocr', Form({}, [('image', '', PNG)])),
            Call('POST', '/ocr', Form({}, [('file', 'scan.png', PNG)])),
            Call('POST', '/ocr', image('notes.txt', b'just text')),
            Call('POST', '/ocr', image('scan.tif', b'II*\x00')),
            Call('POST', '/ocr', image('empty.png', b'')),
            Call('POST', '/ocr', image('fake.pdf', PNG)),
            Call('POST', '/ocr', image('report.png', PDF)),
            Call('POST', '/ocr', image('broken.png', b'not an image at all')),
            Call('POST', '/ocr', image('locked.pdf', LOCKED_PDF)),
            Call('POST', '/ocr', image('scan', PNG), values=RESULT_VALUES),
            Call('POST', '/ocr', image('report', PDF), values=RESULT_VALUES),
            Call('POST', '/ocr', image('photo.jpg', PNG), values=RESULT_VALUES),
        ]),
        Scenario('ocr-invalid-parameters', [
            Call('POST', '/ocr', image('scan.png', prompt_type='poem')),
            Call('POST', '/ocr', image('scan.png', base_size='1e3')),
            Call('POST', '/ocr', image('scan.png', base_size='big')),
            Call('POST', '/ocr', image('scan.png', image_size='32')),
            Call('POST', '/ocr', image('scan.png', image_size='9000')),
            Call('POST', '/ocr', image('scan.png', crop_mode='maybe')),
            Call('POST', '/ocr', image('scan.png', base_size=' 1024 ', crop_mode='YES'), values=RESULT_VALUES),
        ]),
        Scenario('ocr-upload-too-large', [
            Call('POST', '/ocr', image('big.png', b'\x89PNG' + b'0' * (1024 * 1024 + 100))),
            Call('POST', '/queue/add', queue_files(('big.png', b'\x89PNG' + b'0' * (1024 * 1024 + 100)))),
            Call('POST', '/searchable_pdf', pdf_part('big.pdf', b'%PDF-1.4' + b'0' * (1024 * 1024 + 100))),
        ], mock_env={'DEEPSEEK_OCR_MAX_UPLOAD_MB': '1'}, backend=upload_limit_backend),
    ]
    env, backend = limit('DEEPSEEK_OCR_MAX_IMAGE_PIXELS', 1_000_000, 'MAX_IMAGE_PIXELS')

    def pixel_limit_backend(case, backend=backend):
        backend(case)
        case.patch(ocr_server.Image, 'MAX_IMAGE_PIXELS', 1_000_000)  # Pillow's bomb limit follows it at import.
        case.enterContext(warnings.catch_warnings())
        warnings.simplefilter('ignore', ocr_server.Image.DecompressionBombWarning)  # Pillow warns past 1x.

    scenarios.append(Scenario('ocr-too-many-pixels', [
        Call('POST', '/ocr', image('wide.png', png_bytes((1001, 1000)))),
        Call('POST', '/ocr', image('huge.png', png_bytes((1500, 1500)))),
        Call('POST', '/ocr', image('fits.png', png_bytes((1000, 1000))), values=RESULT_VALUES),
    ], mock_env=env, backend=pixel_limit_backend))
    env, backend = limit('DEEPSEEK_OCR_PDF_MAX_PAGES', 2, 'PDF_MAX_PAGES')
    scenarios.append(Scenario('ocr-too-many-pages', [
        Call('POST', '/ocr', image('report.pdf', PDF)),
        Call('POST', '/ocr', image('report.pdf', PDF, pdf_page_range='1-2'), values=RESULT_VALUES),
    ], mock_env=env, backend=backend))
    env, backend = limit('DEEPSEEK_OCR_MAX_IMAGE_SIDE', 1024, 'MAX_MODEL_IMAGE_SIDE')
    scenarios.append(Scenario('ocr-downscaled-image', [
        Call('POST', '/ocr', image('tall.png', png_bytes((300, 2049))), values=RESULT_VALUES),
    ], mock_env=env, backend=backend))
    scenarios += [
        Scenario('ocr-busy-and-page-image', [
            Hold(),
            Start('ocr', 'POST', '/ocr', image('slow.png')),
            WaitFor('/progress', progress(status='processing', message='Starting OCR...'), PROGRESS_VALUES),
            Call('GET', '/health', values=('$.active_job', '$.model_loaded')),
            Call('POST', '/ocr', image('second.png')),
            Call('POST', '/queue/process'),
            Call('GET', '/current_page_image'),
            Release(),
            Finish('ocr', RESULT_VALUES),
            Call('GET', '/progress', values=PROGRESS_VALUES),
        ]),
        Scenario('ocr-pdf-page-image', [
            Hold(),
            Start('ocr', 'POST', '/ocr', image('report.pdf', PDF)),
            WaitFor('/progress', lambda body: bool(body['current_page_image']), PROGRESS_VALUES, 'a page image'),
            Call('GET', '/current_page_image'),
            Call('GET', '/current_page_image?t=1'),
            Release(),
            Finish('ocr', RESULT_VALUES),
            Call('GET', '/current_page_image'),
        ]),
    ]
    return scenarios


def model_scenarios():
    return [
        Scenario('health-and-info', [
            Call('GET', '/health', values=('$.instance', '$.app_version', '$.model_loaded', '$.model_initialized',
                                           '$.loading_in_progress', '$.active_job', '$.torch_compile_enabled')),
            Call('GET', '/model_info', values=('$.model_loaded', '$.model_initialized', '$.model_pinned')),
            Call('GET', '/progress', values=PROGRESS_VALUES),
            Call('POST', '/load_model', values=('$.status',)),
            Call('GET', '/progress', values=PROGRESS_VALUES),
            Call('POST', '/load_model/cancel'),
            Call('GET', '/diagnostics', values=('$.model.loaded', '$.model.initialized', '$.model.loading_in_progress',
                                                '$.model.last_load_error', '$.model.model_pinned',
                                                '$.cache.sizes_complete', '$.queue.total')),
        ]),
        Scenario('load-from-scratch', [
            Call('GET', '/health', values=('$.model_loaded', '$.loading_in_progress')),
            Call('POST', '/load_model', values=('$.status',)),
            WaitFor('/progress', progress(status='loaded'), ('$.stage',)),
            Call('GET', '/health', values=('$.model_loaded', '$.loading_in_progress')),
            Call('POST', '/load_model', values=('$.status',)),
        ], model_loaded=False, backend=lambda case: case.fake_model_load()),
        Scenario('load-cancel', [
            Call('POST', '/load_model', values=('$.status',)),
            WaitFor('/progress', lambda body: body['stage'] == 'downloading' and 'download_bytes' in body,
                    ('$.status', '$.stage'), 'the download'),
            Call('GET', '/health', values=('$.model_loaded', '$.loading_in_progress')),
            Call('POST', '/load_model', values=('$.status',)),
            Call('POST', '/load_model/cancel'),
            WaitFor('/progress', progress(status='error'), ('$.stage',)),
            Call('POST', '/load_model/cancel'),
            Call('GET', '/diagnostics', values=('$.model.last_load_error.error_code',)),
        ], mock_env={'MOCK_SLOW_DOWNLOAD': '1'}, model_loaded=False,
            backend=lambda case: case.fake_model_load(wait_for_cancel=True)),
        Scenario('load-failure', [
            Call('POST', '/load_model', values=('$.status',)),
            WaitFor('/progress', progress(status='error'), ('$.stage',)),
            Call('GET', '/diagnostics', values=('$.model.last_load_error.error_code', '$.model.loaded')),
            Call('POST', '/ocr', image('scan.png')),
            Call('GET', '/progress', values=('$.stage',)),
            Call('POST', '/queue/add', queue_files(('scan.png', PNG)), values=ADD_VALUES),
            Call('POST', '/queue/process'),
        ], mock_env={'MOCK_LOAD_ERROR_CODE': 'download_failed'}, model_loaded=False,
            backend=lambda case: case.fake_model_load(error=('download_failed', 'connection reset'))),
        Scenario('load-unsupported-hardware', [
            Call('POST', '/load_model'),
            Call('GET', '/progress', values=('$.stage',)),
            Call('POST', '/ocr', image('scan.png')),
            Call('GET', '/health', values=('$.model_loaded', '$.loading_in_progress')),
        ], mock_env={'MOCK_LOAD_ERROR_CODE': 'unsupported_hardware'}, model_loaded=False,
            backend=lambda case: case.fake_model_load(unsupported=True)),
        Scenario('ocr-loads-the-model', [
            Call('POST', '/ocr', image('scan.png'), values=RESULT_VALUES),
            Call('GET', '/health', values=('$.model_loaded',)),
        ], model_loaded=False, backend=lambda case: case.fake_model_load()),
    ]


def queue_scenarios():
    scenarios = [
        Scenario('queue-add-process', [
            # Dotted names: the item folders get the hash, never a name ending in '.app' (safe_output_stem).
            Call('POST', '/queue/add', queue_files(('scan.app.png', PNG), ('report.v2.pdf', PDF), ('notes.txt', b'text'),
                                                   ('empty.png', b'')), values=ADD_VALUES),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES, name='run'),
            status_call(),
            Call('GET', '/outputs/{run[queue_folder_name]}/queue_summary.json'),
            Call('GET', '/outputs/{run[queue_folder_name]}/{run[results][0][output_dir_name]}/metadata.json'),
            Call('POST', '/queue/process', values=RUN_VALUES),
            Call('GET', '/diagnostics', values=('$.queue.total', '$.queue.completed')),
        ]),
        Scenario('queue-add-settings', [
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.pdf', PDF), prompt_type='free',
                                                   base_size='640', image_size='512', crop_mode='true',
                                                   pdf_page_range='2'), values=ADD_VALUES),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-add-invalid', [
            Call('POST', '/queue/add', Form({'prompt_type': 'document'})),
            Call('POST', '/queue/add', queue_files(('scan.png', PNG), prompt_type='poem')),
            Call('POST', '/queue/add', queue_files(('scan.png', PNG), pdf_page_range='x')),
            Call('POST', '/queue/add', queue_files(('notes.txt', b'text'), ('fake.pdf', PNG)), values=ADD_VALUES),
            Call('POST', '/queue/add', queue_files(('report.pdf', PDF), pdf_page_range='7'), values=ADD_VALUES),
            Call('POST', '/queue/add', queue_files(('locked.pdf', LOCKED_PDF), ('scan.png', PNG)), values=ADD_VALUES),
            status_call(),
        ]),
        Scenario('queue-empty-run', [
            Call('POST', '/queue/process', values=RUN_VALUES + ('$.queue_folder',)),
            status_call(),
        ]),
        Scenario('queue-controls-without-a-run', [
            Call('POST', '/queue/pause'),
            Call('POST', '/queue/resume'),
            Call('POST', '/queue/cancel'),
            Call('POST', '/queue/retry_failed', values=('$.retried', '$.missing', '$.missing_items')),
            Call('POST', '/queue/clear'),
            Call('DELETE', '/queue/remove/0'),
        ]),
        Scenario('queue-truncated', [
            Call('POST', '/queue/add', queue_files(('mock-truncated.png', PNG), ('mock-truncated.pdf', PDF)),
                 values=ADD_VALUES),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-failure-and-retry', [
            Call('POST', '/queue/add', queue_files(('mock-fail-once.png', PNG), ('ok.png', PNG),
                                                   ('mock-fail-once.pdf', PDF)), values=ADD_VALUES),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
            Call('POST', '/queue/retry_failed', values=('$.retried', '$.missing', '$.missing_items')),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
            Call('POST', '/queue/retry_failed', values=('$.retried', '$.missing', '$.missing_items')),
        ]),
        Scenario('queue-retry-without-the-upload', [
            Call('POST', '/queue/add', queue_files(('mock-fail.png', PNG), ('mock-fail.pdf', PDF)), values=ADD_VALUES),
            Call('POST', '/queue/process', values=RUN_VALUES),
            RemoveUpload(0),
            Call('POST', '/queue/retry_failed', values=('$.retried', '$.missing', '$.missing_items')),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-remove-and-clear', [
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG), ('c.pdf', PDF)), values=ADD_VALUES),
            Call('DELETE', '/queue/remove/1'),
            Call('DELETE', '/queue/remove/1'),
            Call('DELETE', '/queue/remove/99'),
            Call('DELETE', '/queue/remove/abc'),
            Call('POST', '/queue/remove/0'),
            status_call(),
            Call('POST', '/queue/clear'),
            status_call(),
        ]),
        Scenario('queue-pause-and-resume', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG)), values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first item'),
            Call('GET', '/progress', values=PROGRESS_VALUES),
            Call('POST', '/queue/pause'),
            Call('POST', '/queue/pause'),
            status_call(),
            Release(),
            WaitFor('/queue/status', completed(1), STATUS_VALUES, 'the first item to finish'),
            WaitFor('/progress', progress(message='Queue paused - waiting to resume...'), PROGRESS_VALUES),
            status_call(),
            Call('POST', '/queue/resume'),
            Finish('run', RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-pause-between-pdf-pages', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('report.pdf', PDF), ('after.png', PNG)), values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first page'),
            Call('GET', '/current_page_image'),
            Call('POST', '/queue/pause'),
            Release(),
            WaitFor('/progress', progress(message='Queue paused - waiting to resume...'), PROGRESS_VALUES),
            status_call(),
            Call('POST', '/queue/resume'),
            Finish('run', RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-cancel-during-an-image', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG)), values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first item'),
            Call('POST', '/queue/cancel'),
            status_call(),
            Release(),
            Finish('run', RUN_VALUES),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-cancel-between-pdf-pages', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('report.pdf', PDF), ('b.png', PNG)), values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first page'),
            Call('POST', '/queue/pause'),
            Call('POST', '/queue/cancel'),
            status_call(),
            Release(),
            Finish('run', RUN_VALUES),
            status_call(),
        ]),
        Scenario('queue-changes-during-a-run', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG), ('c.png', PNG)), values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first item'),
            Call('DELETE', '/queue/remove/0'),
            Call('DELETE', '/queue/remove/1'),
            Call('POST', '/queue/add', queue_files(('late.png', PNG)), values=ADD_VALUES),
            Call('POST', '/queue/clear'),
            Call('POST', '/queue/retry_failed'),
            Call('POST', '/queue/process'),
            Call('POST', '/ocr', image('single.png')),
            Call('GET', '/current_page_image'),
            Call('GET', '/health', values=('$.active_job',)),
            Call('GET', '/diagnostics', values=('$.queue.total', '$.queue.is_processing', '$.progress.stage',
                                                '$.progress.job_kind')),
            Release(),
            Finish('run', RUN_VALUES),
            status_call(),
        ]),
    ]
    env, backend = limit('DEEPSEEK_OCR_MAX_QUEUE_ITEMS', 2, 'MAX_QUEUE_ITEMS')
    scenarios.append(Scenario('queue-full', [
        Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG), ('c.png', PNG)), values=ADD_VALUES),
        Call('POST', '/queue/add', queue_files(('d.png', PNG)), values=ADD_VALUES),
        status_call(),
    ], mock_env=env, backend=backend))
    env, backend = limit('DEEPSEEK_OCR_PDF_MAX_PAGES', 2, 'PDF_MAX_PAGES')
    scenarios.append(Scenario('queue-too-many-pages', [
        Call('POST', '/queue/add', queue_files(('report.pdf', PDF)), values=ADD_VALUES),
        Call('POST', '/queue/add', queue_files(('report.pdf', PDF), ('scan.png', PNG)), values=ADD_VALUES),
    ], mock_env=env, backend=backend))
    return scenarios


def searchable_scenarios():
    env, backend = limit('DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PAGES', 2, 'SEARCHABLE_PDF_MAX_PAGES')
    capabilities = ('$.tesseract_available', '$.tesseract_version', '$.tesseract_path', '$.languages',
                    '$.default_language', '$.install_hint')
    return [
        Scenario('searchable-export', [
            Call('GET', '/searchable_pdf/capabilities', values=capabilities),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf'), headers=PDF_HEADERS),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', language='deu+eng',
                                                    page_labels_json='[2, "3"]'), headers=PDF_HEADERS),
            Call('POST', '/searchable_pdf', pdf_part('Q3 "final" report.pdf'), headers=PDF_HEADERS),
            Call('POST', '/searchable_pdf', pdf_part('résumé.pdf'), headers=PDF_HEADERS),
            Call('POST', '/searchable_pdf', pdf_part('noext'), headers=PDF_HEADERS),
        ]),
        Scenario('searchable-errors', [
            Call('POST', '/searchable_pdf', Form({'language': 'eng'})),
            Call('POST', '/searchable_pdf', pdf_part('scan.png')),
            Call('POST', '/searchable_pdf', pdf_part('fake.pdf', PNG)),
            Call('POST', '/searchable_pdf', pdf_part('locked.pdf', LOCKED_PDF)),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', language='fra')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', language='eng;rm -rf')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='[1,')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='{"page": 1}')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='[9]')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='[0]')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='["two"]')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='[null]')),
        ]),
        Scenario('searchable-default-language', [
            Call('GET', '/searchable_pdf/capabilities', values=capabilities),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf'), headers=PDF_HEADERS),
        ], mock_env={'DEEPSEEK_OCR_TESSERACT_LANG': 'deu'},
            backend=lambda case: case.patch_env({'DEEPSEEK_OCR_TESSERACT_LANG': 'deu'})),
        Scenario('searchable-tesseract-missing', [
            Call('GET', '/searchable_pdf/capabilities', values=capabilities),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf')),
            Call('POST', '/searchable_pdf', pdf_part('fake.pdf', PNG)),
        ], mock_env={'MOCK_TESSERACT_MISSING': '1'},
            backend=lambda case: case.patch(ocr_server.searchable_pdf, 'find_tesseract', lambda *args, **kwargs: None)),
        Scenario('searchable-tesseract-fails', [
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf')),
        ], mock_env={'MOCK_TESSERACT_FAILURE': '1'}, backend=lambda case: case.fail_tesseract()),
        Scenario('searchable-too-many-pages', [
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf')),
            Call('POST', '/searchable_pdf', pdf_part('scan.pdf', page_labels_json='[1, 3]'), headers=PDF_HEADERS),
        ], mock_env=env, backend=backend),
    ]


def route_scenarios():
    traversal = ('/outputs/../secret.txt', '/outputs/%2e%2e/secret.txt', '/outputs/..%2fsecret.txt',
                 '/outputs/%2E%2E%2Fsecret.txt', '/outputs/{ocr[run_folder]}/..%2f..%2fsecret.txt',
                 '/outputs/{ocr[run_folder]}/../../secret.txt', '/outputs/%2fetc%2fpasswd',
                 '/outputs/C:%5cWindows%5cwin.ini', '/outputs/..%5csecret.txt', '/outputs/secret.txt%00.png',
                 '/outputs/%252e%252e/secret.txt', '/outputs/missing.txt', '/outputs/{ocr[run_folder]}',
                 '/outputs/{ocr[run_folder]}/', '/outputs/', '/outputs')
    return [
        Scenario('outputs-files-and-traversal', [
            WriteFile('secret.txt', b'top secret'),
            WriteFile('outputs/notes.json', b'{"kept": true}'),
            Call('POST', '/ocr', image('scan.png'), values=RESULT_VALUES, name='ocr'),
            Call('GET', '/outputs/{ocr[run_folder]}/result.mmd'),
            Call('GET', '/outputs/{ocr[run_folder]}/raw_tokens.txt'),
            Call('GET', '/outputs/{ocr[run_folder]}/./result.mmd'),
            Call('GET', '/outputs/{ocr[run_folder]}/images/../result.mmd'),
            Call('GET', '/outputs/notes.json'),
            Call('GET', '/outputs/{ocr[run_folder]}/result.mmd?t=5'),
            Call('POST', '/outputs/{ocr[run_folder]}/result.mmd'),
            *(Call('GET', path) for path in traversal),
        ]),
        Scenario('unknown-routes', [
            Call('GET', '/nope'),
            Call('GET', '/'),
            Call('POST', '/health'),
            Call('GET', '/ocr'),
            Call('GET', '/queue/process'),
            Call('PUT', '/queue/add'),
            Call('GET', '/queue/remove/1'),
            Call('DELETE', '/queue/remove/-1'),
            Call('GET', '/current_page_image/x'),
            Call('GET', '/searchable_pdf'),
            Call('POST', '/diagnostics'),
        ]),
        Scenario('current-page-image-idle', [
            Call('GET', '/current_page_image'),
            Call('GET', '/current_page_image?t=1'),
        ]),
    ]


RETRY_ITEM_VALUES = ('$.item.id', '$.item.filename', '$.item.status', '$.item.progress', '$.item.error',
                     '$.item.result_files', '$.item.truncated', '$.item.warnings', '$.item.page_truncated')


def retry_item_scenarios():
    """POST /queue/retry/<item_id>: one failed (or canceled) item back to pending."""
    return [
        Scenario('queue-retry-one-item', [
            Call('POST', '/queue/add', queue_files(('mock-fail-once.png', PNG), ('ok.png', PNG),
                                                   ('mock-fail-once.pdf', PDF)), values=ADD_VALUES),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
            Call('POST', '/queue/retry/1', values=('$.item_status',)),
            Call('POST', '/queue/retry/99'),
            Call('POST', '/queue/retry/0', values=RETRY_ITEM_VALUES),
            Call('POST', '/queue/retry/0', values=('$.item_status',)),
            status_call(),
            Call('POST', '/queue/process', values=RUN_VALUES),
            status_call(),
            Call('POST', '/queue/retry/2', values=RETRY_ITEM_VALUES),
            Call('POST', '/queue/retry/abc'),
            Call('POST', '/queue/retry/-1'),
            Call('GET', '/queue/retry/2'),
            Call('GET', '/diagnostics', values=('$.queue.total', '$.queue.pending', '$.queue.failed')),
        ]),
        Scenario('queue-retry-one-item-without-the-upload', [
            Call('POST', '/queue/add', queue_files(('mock-fail.png', PNG)), values=ADD_VALUES),
            Call('POST', '/queue/process', values=RUN_VALUES),
            RemoveUpload(0),
            Call('POST', '/queue/retry/0'),
            status_call(),
        ]),
        Scenario('queue-retry-one-item-during-a-run', [
            Hold(),
            Call('POST', '/queue/add', queue_files(('a.png', PNG), ('b.png', PNG), prompt_type='free'),
                 values=ADD_VALUES),
            Start('run', 'POST', '/queue/process'),
            WaitFor('/queue/status', processing(), STATUS_VALUES, 'the first item'),
            Call('POST', '/queue/retry/0'),
            Call('POST', '/queue/retry/1'),
            Release(),
            Finish('run', RUN_VALUES),
            status_call(),
        ]),
    ]


MERGE_SCENARIOS: List[Scenario] = retry_item_scenarios()


SCENARIOS = ocr_scenarios() + model_scenarios() + queue_scenarios() + searchable_scenarios() + route_scenarios() \
    + MERGE_SCENARIOS


def allowed(scenario, step, path):
    for scenario_pattern, step_pattern, path_pattern, _reason in ALLOWED_DIFFERENCES:
        if fnmatch.fnmatchcase(scenario, scenario_pattern) and fnmatch.fnmatchcase(step, step_pattern) \
                and fnmatch.fnmatchcase(path, path_pattern):
            return True
    return False


# ---------------------------------------------------------------------------
# The test case
# ---------------------------------------------------------------------------


class MockContractTests(StubbedEngineTestCase):
    """One test per scenario (test_<scenario name>)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if NODE is None:
            message = ('Node.js was not found, so the mock backend (tests/e2e/mock_backend.js) cannot run: '
                       'install Node.js or set DEEPSEEK_OCR_TEST_NODE to a node binary.')
            if REQUIRE_NODE:
                raise AssertionError(message + ' DEEPSEEK_OCR_REQUIRE_CONTRACT_TESTS=1 forbids skipping.')
            raise unittest.SkipTest(message)

    def setUp(self):
        super().setUp()
        self.released = threading.Event()
        self.released.set()
        self.inference_work_dirs = set()
        self.failed_once = set()
        self.backend_text = None
        self.patch(ocr_server, 'RUNTIME_BACKEND', 'torch')  # Sizes without the MLX base_size rule.
        self.patch(ocr_server, 'queue_next_id', 0)
        self.patch(ocr_server, 'last_load_error', None)
        self.patch(ocr_server.searchable_pdf, 'find_tesseract', lambda *args, **kwargs: '/mock/bin/tesseract')
        self.patch(ocr_server.searchable_pdf, 'tesseract_info',
                   lambda path: ocr_server.searchable_pdf.TesseractInfo(path, '5.5.0', ['deu', 'eng', 'osd']))
        self.patch(ocr_server.searchable_pdf, '_run_tesseract', self.fake_run_tesseract)
        self.patch_env({}, remove=('DEEPSEEK_OCR_GPU_TARGET', 'DEEPSEEK_OCR_TESSERACT_LANG', 'DEVICE'))
        self.addCleanup(self.released.set)

    def patch(self, target, attribute, value):
        patcher = mock.patch.object(target, attribute, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def patch_env(self, values, remove=()):
        patcher = mock.patch.dict(os.environ, values)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in remove:
            os.environ.pop(name, None)

    # --- The stubbed model, following the mock's rules -------------------------------------

    def current_upload(self):
        """(file name, key for 'mock-fail-once') of the upload being read: the processing queue item, or /ocr's."""
        with ocr_server.queue_lock:
            item = next((entry for entry in ocr_server.processing_queue if entry['status'] == 'processing'), None)
        if item is not None:
            return item['filename'], f"queue-{item['id']}"
        if flask.has_request_context():
            upload = flask.request.files.get('image')
            if upload is not None:
                return upload.filename, f'ocr-{upload.filename}'
        return '', ''

    def fake_run_inference(self, image_path, prompt_type, sizes, token_cap, on_text=None, work_dir=None):
        name, once_key = self.current_upload()
        self.calls.append({'image_path': image_path, 'prompt_type': prompt_type, 'name': name})
        self.call_started.set()
        assert self.released.wait(TIMEOUT), 'the scenario never released the inference call'
        first_call = work_dir not in self.inference_work_dirs  # A new request or queue item attempt.
        self.inference_work_dirs.add(work_dir)
        if first_call:
            if 'mock-fail-once' in name:
                if once_key not in self.failed_once:
                    self.failed_once.add(once_key)
                    raise RuntimeError(INFERENCE_FAILURE)
            elif 'mock-fail' in name:
                raise RuntimeError(INFERENCE_FAILURE)
        page = re.search(r'page_(\d+)\.png$', image_path)
        truncated = 'mock-truncated' in name and (page is None or int(page.group(1)) == PDF_PAGES)
        if prompt_type in ('document', 'ocr'):
            text = self.backend_text or GROUNDED_TEXT
        else:
            text = PLAIN_TEXT
        if on_text is not None:
            on_text(text[:10])
            on_text(text)
        return ocr_server.InferenceResult(text, truncated, 42, token_cap, sizes)

    @staticmethod
    def fake_run_tesseract(tesseract_path, work_dir, image_path, language, dpi, psm):
        """An empty text layer page, as Tesseract's textonly_pdf output would be."""
        from pypdf import PdfWriter
        output = os.path.join(work_dir, os.path.splitext(os.path.basename(image_path))[0] + '.pdf')
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with open(output, 'wb') as handle:
            writer.write(handle)
        return output

    def fail_tesseract(self):
        error = ocr_server.searchable_pdf.SearchablePdfError('tesseract_failed',
                                                             'Tesseract failed: simulated crash (mock)', 500)
        self.patch(ocr_server.searchable_pdf, '_run_tesseract', mock.Mock(side_effect=error))

    def fake_model_load(self, wait_for_cancel=False, error=None, unsupported=False):
        """A model load without weights: the stages, download progress and outcome the mock simulates."""
        ocr_server.model = ocr_server.tokenizer = None
        ocr_server.update_progress('idle', '', '', 0, 0)
        if unsupported:
            failure = ocr_server.ModelLoadError(
                'unsupported_hardware', 'No usable NVIDIA GPU was found (CPU-only computers are not supported).')
            self.patch(ocr_server, 'check_supported_hardware', mock.Mock(side_effect=failure))
            return
        self.patch(ocr_server, 'check_supported_hardware',
                   lambda: ocr_server.HardwareProfile('torch', 'cuda', 'bf16', (8, 6), 'Test GPU'))
        self.patch(ocr_server, '_load_torch_model', lambda path, hardware: (object(), object()))
        self.addCleanup(self.join_loader)
        store = ocr_server.model_store

        def ensure_model(cache_dir, spec, *, on_stage, on_download_progress, cancel_event, stall_seconds):
            on_stage('resolving')
            on_stage('downloading')
            on_download_progress(store.DownloadProgress(64 * 1024 * 1024, spec.total_bytes, 1,
                                                        len(spec.files) if spec.files else None))
            if wait_for_cancel:
                cancel_event.wait(TIMEOUT)
                raise store.ModelStoreError('cancelled', 'Model download was cancelled.')
            if error:
                raise store.ModelStoreError(*error)
            return cache_dir

        self.patch(store, 'ensure_model', ensure_model)

    @staticmethod
    def join_loader():
        thread = ocr_server.loading_thread
        if thread is not None:
            thread.join(TIMEOUT)

    # --- Running a scenario ----------------------------------------------------------------

    def run_scenario(self, scenario):
        mock_env = dict(scenario.mock_env)
        if mock_env.get('MOCK_DOCUMENT_FIGURES_DIR') == '<figures>':
            figures = Path(tempfile.mkdtemp(prefix='deepseek-ocr-contract-figures-'))
            self.addCleanup(shutil.rmtree, figures, True)
            (figures / '0.jpg').write_bytes(b'\xff\xd8\xff\xe0figure')
            mock_env['MOCK_DOCUMENT_FIGURES_DIR'] = str(figures)
        if scenario.backend is not None:
            scenario.backend(self)
        self.backend_text = scenario.backend_text
        if scenario.model_loaded:
            ocr_server.update_progress('loaded', 'complete', 'Model ready!', 100)
        secret = Path(ocr_server.DATA_DIR) / 'secret.txt'
        self.addCleanup(lambda: secret.unlink(missing_ok=True))

        backend_side = BackendSide(self)
        mock_side = MockSide(mock_env)
        self.addCleanup(mock_side.stop)
        if scenario.model_loaded:
            mock_side.load_model()
        sides = (backend_side, mock_side)
        found = []
        for index, step in enumerate(scenario.steps, start=1):
            label = f'step {index} ({step.label})'
            differences = []
            try:
                step.run(sides, differences)
            except Exception as exc:
                raise AssertionError(f'{scenario.name}, {label}: {exc}\nmock log:\n{mock_side.log_text()}') from exc
            found += [(label, path, what) for path, what in differences]
        differences = []
        compare_files(backend_side, mock_side, differences)
        found += [('files', path, what) for path, what in differences]
        drift = [f'  {label} {path}: {what}' for label, path, what in found if not allowed(scenario.name, label, path)]
        if drift:
            self.fail(f'The mock differs from the backend in scenario {scenario.name}:\n' + '\n'.join(drift))


def _make_test(scenario):
    def test(self):
        self.run_scenario(scenario)
    test.__doc__ = f'Mock contract: {scenario.name}'
    return test


for _scenario in SCENARIOS:
    _test_name = 'test_' + re.sub(r'\W', '_', _scenario.name)
    assert not hasattr(MockContractTests, _test_name), _test_name
    setattr(MockContractTests, _test_name, _make_test(_scenario))


class ComparisonTests(unittest.TestCase):
    """The comparison itself, so a broken comparison cannot pass every scenario."""

    def test_shapes_compare_keys_and_types_recursively(self):
        differences = []
        compare_shapes({'a': 1, 'b': [{'c': 'x'}], 'd': None, 'e': True},
                       {'a': 1.5, 'b': [{'c': 2}], 'd': 'text', 'f': False}, '$', differences)
        self.assertEqual(differences, [
            ('$.b[0].c', 'string in the backend, number in the mock'),
            ('$.d', 'null in the backend, string in the mock'),
            ('$.e', 'missing in the mock'),
            ('$.f', 'only in the mock'),
        ])
        differences = []
        compare_shapes({'items': []}, {'items': [1]}, '$', differences)
        self.assertEqual(differences, [('$.items[0]', '0 items in the backend, 1 in the mock')])

    def test_values_and_paths(self):
        body = {'items': [{'status': 'a'}, {'status': 'b'}], 'current_file': None}
        self.assertEqual(resolve(body, '$.items[*].status'), ['a', 'b'])
        self.assertEqual(resolve(body, '$.items[1].status'), 'b')
        self.assertEqual(resolve(body, '$.current_file.id'), MISSING)
        self.assertEqual(attachment_filename('attachment; filename=scan-searchable.pdf'), 'scan-searchable.pdf')
        self.assertEqual(attachment_filename('attachment; filename="a \\"b\\".pdf"'), 'a "b".pdf')
        self.assertEqual(attachment_filename("attachment; filename=r.pdf; filename*=UTF-8''r%C3%A9.pdf"), 'ré.pdf')

    def test_every_scenario_has_a_unique_name_and_the_routes_are_covered(self):
        names = [scenario.name for scenario in SCENARIOS]
        self.assertEqual(len(names), len(set(names)))
        routes = {(step.method, step.path.split('?')[0]) for scenario in SCENARIOS for step in scenario.steps
                  if isinstance(step, (Call, Start))}
        for route in [('GET', '/health'), ('GET', '/progress'), ('POST', '/load_model'),
                      ('POST', '/load_model/cancel'), ('GET', '/model_info'), ('GET', '/diagnostics'),
                      ('POST', '/ocr'), ('POST', '/queue/add'), ('GET', '/queue/status'), ('POST', '/queue/process'),
                      ('POST', '/queue/pause'), ('POST', '/queue/resume'), ('POST', '/queue/cancel'),
                      ('POST', '/queue/retry_failed'), ('POST', '/queue/retry/0'), ('POST', '/queue/clear'),
                      ('DELETE', '/queue/remove/0'),
                      ('GET', '/current_page_image'), ('POST', '/searchable_pdf'),
                      ('GET', '/searchable_pdf/capabilities')]:
            self.assertIn(route, routes)
        self.assertTrue(any(path.startswith('/outputs/') for _method, path in routes))


if __name__ == '__main__':
    unittest.main()
