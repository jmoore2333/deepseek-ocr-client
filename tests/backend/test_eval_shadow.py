"""Regression tests for F02: DeepSeek-OCR's remote code must never eval() model output.

upstream_deepseek_ocr2.py holds the upstream post-processing code verbatim. Each
test loads a fresh copy of it as a module (as transformers loads remote code),
applies the backend's guard the way the model loader does, and feeds it model
output. Needs Pillow and numpy (backend dependencies); the loader test also needs
torch. Run from the repository root:

    python -m unittest discover -s tests/backend -v

Set DEEPSEEK_OCR_UPSTREAM_MODELING_FILE to a downloaded modeling_deepseekocr2.py
to also check that the fixture still matches upstream statement for statement.
"""
import ast
import importlib.util
import os
import shlex
import sys
import tempfile
import threading
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from isolated_backend import ocr_server

try:
    import numpy  # noqa: F401
    from PIL import Image
except ImportError:  # pragma: no cover - the backend environment always has both.
    Image = None

FIXTURE_PATH = Path(__file__).with_name('upstream_deepseek_ocr2.py')
UPSTREAM_MODELING_FILE = os.environ.get('DEEPSEEK_OCR_UPSTREAM_MODELING_FILE')
requires_imaging = unittest.skipIf(Image is None, 'Pillow and numpy are required')


def load_upstream_module():
    name = f'upstream_deepseek_ocr2_{uuid.uuid4().hex}'
    spec = importlib.util.spec_from_file_location(name, FIXTURE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def model_class_in(module):
    """A stand-in model class that lives in `module`, like the remote model class does."""
    return type('DeepseekOCR2ForCausalLM', (), {'__module__': module.__name__})


def command_creating(path):
    if os.name == 'nt':
        return f'type nul > "{path}"'
    return f'touch {shlex.quote(str(path))}'


def code_creating(path):
    """Model output that runs a shell command if it ever reaches eval()."""
    return f"__import__('os').system({command_creating(path)!r})"


class _Tokenizer:
    def __init__(self, text):
        self.text = text

    def decode(self, _token_ids):
        return self.text


class _InputIds:
    shape = (1, 0)

    def unsqueeze(self, _dim):
        return self

    def cuda(self):
        return self


class _OutputIds:
    def __getitem__(self, _index):
        return self


def run_save_results(module, model_output, output_dir):
    """Run upstream infer()'s save_results branch on `model_output`."""
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)  # infer() creates these first.
    image = Image.new('RGB', (200, 100), 'white')
    module.run_save_results_branch(_Tokenizer(model_output), _OutputIds(), _InputIds(), image, output_dir)


class _RecordingAxes:
    def __init__(self, calls):
        self.calls = calls

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args))


def recording_matplotlib():
    """Stand-in for matplotlib.pyplot that records calls and writes empty images."""
    calls = []
    pyplot = types.ModuleType('matplotlib.pyplot')
    pyplot.subplots = lambda **_kwargs: (object(), _RecordingAxes(calls))
    pyplot.savefig = lambda path: Path(path).write_bytes(b'')
    pyplot.close = lambda *args: None
    package = types.ModuleType('matplotlib')
    package.pyplot = pyplot
    return calls, mock.patch.dict(sys.modules, {'matplotlib': package, 'matplotlib.pyplot': pyplot})


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.output_dir = str(self.root / 'output')
        self.marker = self.root / 'executed-marker'


@requires_imaging
class UnguardedUpstreamTests(TempDirTestCase):
    """Controls: without the guard the harness reproduces the upstream code execution."""

    def test_line_type_output_is_executed(self):
        module = load_upstream_module()
        # os.system() returns an int, which upstream then indexes.
        with recording_matplotlib()[1], self.assertRaises(TypeError):
            run_save_results(module, code_creating(self.marker) + '#line_type', self.output_dir)
        self.assertTrue(self.marker.exists())

    def test_grounding_box_output_is_executed(self):
        module = load_upstream_module()
        run_save_results(module, f'<|ref|>title<|/ref|><|det|>{code_creating(self.marker)}<|/det|>',
                         self.output_dir)
        self.assertTrue(self.marker.exists())


@requires_imaging
class GuardedUpstreamTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.module = load_upstream_module()
        ocr_server.disable_remote_code_eval(model_class_in(self.module)())

    def output_file(self, name):
        return Path(self.output_dir) / name

    def test_guard_replaces_eval_in_the_model_module(self):
        self.assertIs(self.module.eval, ocr_server._literal_only_eval)

    def test_line_type_payload_is_not_executed_and_ocr_still_completes(self):
        payload = code_creating(self.marker) + '#line_type'
        with recording_matplotlib()[1]:
            run_save_results(self.module, payload, self.output_dir)
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.output_file('result.mmd').read_text(encoding='utf-8'), payload)
        self.assertTrue(self.output_file('result_with_boxes.jpg').is_file())

    def test_grounding_box_payload_is_not_executed(self):
        run_save_results(self.module, f'Text<|ref|>title<|/ref|><|det|>{code_creating(self.marker)}<|/det|>',
                         self.output_dir)
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.output_file('result.mmd').read_text(encoding='utf-8'), 'Text')
        self.assertTrue(self.output_file('result_with_boxes.jpg').is_file())

    def test_literal_boxes_still_parse(self):
        boxes = '[[78, 321, 465, 349], [532, 134, 888, 172]]'
        ref = (f'<|ref|>title<|/ref|><|det|>{boxes}<|/det|>', 'title', boxes)
        self.assertEqual(self.module.extract_coordinates_and_label(ref, 1000, 1000),
                         ('title', [[78, 321, 465, 349], [532, 134, 888, 172]]))

    def test_literal_figure_boxes_still_crop_figures(self):
        run_save_results(self.module, 'Intro\n<|ref|>image<|/ref|><|det|>[[0, 0, 499, 999]]<|/det|>\nOutro',
                         self.output_dir)
        self.assertTrue(self.output_file('images/0.jpg').is_file())
        self.assertIn('![](images/0.jpg)', self.output_file('result.mmd').read_text(encoding='utf-8'))

    def test_literal_geometry_still_parses(self):
        geometry = {'Line': {'line': ['(0, 0) -- (3, -4)'], 'line_type': ['--'],
                             'line_endpoint': ['A: (0, 0)', 'B: (3, -4)']}}
        calls, patch_matplotlib = recording_matplotlib()
        with patch_matplotlib:
            run_save_results(self.module, repr(geometry), self.output_dir)
        self.assertIn(('plot', ([0, 3], [0, -4])), calls)
        self.assertIn(('annotate', ('B', (3, -4))), calls)
        self.assertTrue(self.output_file('geo.jpg').is_file())

    def test_unparseable_values_become_empty(self):
        value = ocr_server._literal_only_eval("__import__('os').getcwd()")
        self.assertEqual(len(value), 0)
        self.assertEqual(list(value['Line']['line']), [])


class GuardInstallationTests(unittest.TestCase):
    @requires_imaging
    def test_compiled_models_are_unwrapped(self):
        module = load_upstream_module()
        compiled = types.SimpleNamespace(_orig_mod=model_class_in(module)())
        ocr_server.disable_remote_code_eval(compiled)
        self.assertIs(module.eval, ocr_server._literal_only_eval)

    def test_unknown_model_module_fails_closed(self):
        orphan = type('Orphan', (), {'__module__': f'not_loaded_{uuid.uuid4().hex}'})()
        with self.assertRaises(RuntimeError):
            ocr_server.disable_remote_code_eval(orphan)


@requires_imaging
@unittest.skipIf(ocr_server.torch is None, 'torch is required')
class ModelLoaderTests(TempDirTestCase):
    """The torch loader guards remote code before the model is placed or run, on pre-Ampere CUDA too."""

    def setUp(self):
        super().setUp()
        self.module = load_upstream_module()
        self.events = []
        saved = {name: getattr(ocr_server, name) for name in ('model', 'tokenizer', 'device', 'dtype', 'last_load_error')}
        self.addCleanup(lambda: [setattr(ocr_server, name, value) for name, value in saved.items()])
        self.addCleanup(ocr_server.update_progress, 'idle', '', '', 0, 0)

        def record(step):
            def method(model, *_args, **_kwargs):
                self.events.append((step, self.module.eval is ocr_server._literal_only_eval))
                return model
            return method

        inner_model = types.SimpleNamespace(forward=lambda *args, **kwargs: 'forward-result')
        model_class = model_class_in(self.module)
        model_class.eval = record('eval')
        model_class.cuda = record('cuda')
        self.fake_model = model_class()
        self.fake_model.model = inner_model
        self.original_forward = inner_model.forward

        torch = ocr_server.torch
        self.hardware = ocr_server.HardwareProfile('torch', 'cuda', torch.float16, (7, 5), 'Test GPU (7.5)')
        self.spec = ocr_server.model_store.ModelSpec('deepseek-ai/DeepSeek-OCR-2', 'a' * 40, [])
        self.auto_model = mock.Mock(**{'from_pretrained.return_value': self.fake_model})
        patches = [
            mock.patch.object(ocr_server, 'AutoTokenizer', mock.Mock(**{'from_pretrained.return_value': object()})),
            mock.patch.object(ocr_server, 'AutoModel', self.auto_model),
            mock.patch.object(ocr_server.model_store, 'ensure_model', return_value=str(self.root)),
            mock.patch.dict(os.environ, {'DEEPSEEK_OCR_ENABLE_WARMUP': '0'}),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def load(self):
        ocr_server._load_model_worker(self.hardware, self.spec, threading.Event())

    def test_remote_code_is_guarded_before_the_model_is_placed(self):
        self.load()

        self.assertEqual(ocr_server.progress_data['status'], 'loaded', ocr_server.progress_data['message'])
        self.assertEqual(self.events, [('eval', True), ('cuda', True)])
        self.assertIs(ocr_server.model, self.fake_model)
        self.assertEqual(ocr_server.dtype, ocr_server.torch.float16)
        _args, kwargs = self.auto_model.from_pretrained.call_args
        self.assertEqual(kwargs['torch_dtype'], ocr_server.torch.float16)
        self.assertTrue(kwargs['local_files_only'])
        self.assertNotEqual(self.fake_model.model.forward, self.original_forward)  # Pre-Ampere fix.
        self.assertEqual(self.fake_model.model.forward(), 'forward-result')

        with recording_matplotlib()[1]:
            run_save_results(self.module, code_creating(self.marker) + '#line_type', self.output_dir)
        self.assertFalse(self.marker.exists())

    def test_model_is_not_kept_when_the_guard_cannot_be_installed(self):
        with mock.patch.object(ocr_server, 'disable_remote_code_eval', side_effect=RuntimeError('no module')):
            self.load()

        self.assertEqual(ocr_server.progress_data['status'], 'error')
        self.assertEqual(ocr_server.progress_data['error_code'], 'load_failed')
        self.assertIsNone(ocr_server.model)
        self.assertEqual(self.events, [])


@unittest.skipUnless(UPSTREAM_MODELING_FILE, 'DEEPSEEK_OCR_UPSTREAM_MODELING_FILE is not set')
class FixtureFidelityTests(unittest.TestCase):
    def test_fixture_matches_upstream(self):
        upstream = ast.parse(Path(UPSTREAM_MODELING_FILE).read_text(encoding='utf-8'))
        fixture = ast.parse(FIXTURE_PATH.read_text(encoding='utf-8'))
        upstream_functions = {node.name: node for node in upstream.body if isinstance(node, ast.FunctionDef)}
        fixture_functions = {node.name: node for node in fixture.body if isinstance(node, ast.FunctionDef)}
        for name in ('re_match', 'extract_coordinates_and_label', 'draw_bounding_boxes', 'process_image_with_refs'):
            with self.subTest(function=name):
                self.assertEqual(ast.dump(fixture_functions[name]), ast.dump(upstream_functions[name]))

        infer = next(node for cls in upstream.body if isinstance(cls, ast.ClassDef)
                     for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'infer')
        branch = next(node for node in ast.walk(infer) if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "'<image>' in conversation[0]['content'] and save_results")
        self.assertEqual([ast.dump(statement) for statement in fixture_functions['run_save_results_branch'].body],
                         [ast.dump(statement) for statement in branch.body])


if __name__ == '__main__':
    unittest.main()
