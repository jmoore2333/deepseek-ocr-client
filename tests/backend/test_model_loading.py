"""Model loading: supported hardware (D7), the /load_model contract, bf16 loading and atomic state (F30r)."""
import io
import os
import tempfile
import threading
import unittest
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend_fixtures import png_bytes
from isolated_backend import AUTH_HEADERS, ocr_server

torch = ocr_server.torch
requires_torch = unittest.skipIf(torch is None, 'torch is required')


class LoaderStateTestCase(unittest.TestCase):
    """Saves and restores the backend's model and load state around each test."""

    STATE = ('model', 'tokenizer', 'device', 'dtype', 'loading_thread', 'load_cancel_event', 'last_load_error')

    def setUp(self):
        saved = {name: getattr(ocr_server, name) for name in self.STATE}
        self.addCleanup(lambda: [setattr(ocr_server, name, value) for name, value in saved.items()])
        self.addCleanup(ocr_server.update_progress, 'idle', '', '', 0, 0)
        ocr_server.model = ocr_server.tokenizer = None
        ocr_server.loading_thread = None
        self.client = ocr_server.app.test_client()

    def join_loader(self):
        thread = ocr_server.loading_thread
        if thread is not None:
            thread.join(30)
            self.assertFalse(thread.is_alive())

    def progress(self):
        return self.client.get('/progress', headers=AUTH_HEADERS).get_json()


@requires_torch
class HardwareTests(unittest.TestCase):
    def check(self, *, runtime='torch', system='Linux', machine='x86_64', mac_version='', cuda=True,
              capability=(8, 6), probe_error=None, environ=None):
        real_ones = torch.ones

        def ones(*args, **kwargs):
            if probe_error:
                raise RuntimeError(probe_error)
            kwargs.pop('device', None)
            return real_ones(*args, **kwargs)

        with mock.patch.object(ocr_server, 'RUNTIME_BACKEND', runtime), \
                mock.patch('platform.system', return_value=system), \
                mock.patch('platform.machine', return_value=machine), \
                mock.patch('platform.mac_ver', return_value=(mac_version, ('', '', ''), '')), \
                mock.patch.object(torch.cuda, 'is_available', return_value=cuda), \
                mock.patch.object(torch.cuda, 'get_device_capability', return_value=capability), \
                mock.patch.object(torch.cuda, 'get_device_name', return_value='Test GPU'), \
                mock.patch.object(torch, 'ones', ones), \
                mock.patch.dict(os.environ, environ or {}):
            return ocr_server.check_supported_hardware()

    def assert_unsupported(self, **kwargs):
        with self.assertRaises(ocr_server.ModelLoadError) as caught:
            self.check(**kwargs)
        self.assertEqual(caught.exception.error_code, 'unsupported_hardware')
        return str(caught.exception)

    def test_cuda_dtype_follows_compute_capability(self):
        self.assertEqual(self.check(capability=(8, 6)).dtype, torch.bfloat16)
        profile = self.check(capability=(7, 5), system='Windows')
        self.assertEqual((profile.runtime, profile.device, profile.dtype), ('torch', 'cuda', torch.float16))
        self.assertEqual(self.check(capability=(6, 0)).compute_capability, (6, 0))

    def test_unsupported_torch_setups(self):
        self.assertIn('5.2', self.assert_unsupported(capability=(5, 2)))
        self.assertIn('CPU-only', self.assert_unsupported(cuda=False))
        self.assertIn('DEVICE=cpu', self.assert_unsupported(environ={'DEVICE': 'cpu'}))
        self.assertIn('driver', self.assert_unsupported(probe_error='no kernel image is available'))
        self.assertIn('Intel', self.assert_unsupported(system='Darwin', machine='x86_64'))
        self.assert_unsupported(system='Darwin', machine='arm64')  # torch on a Mac: MLX is required.

    def test_mlx_needs_apple_silicon_and_macos_14(self):
        profile = self.check(runtime='mlx', system='Darwin', machine='arm64', mac_version='14.2.1')
        self.assertEqual((profile.runtime, profile.device), ('mlx', 'mps'))
        self.assertIn('13.6', self.assert_unsupported(runtime='mlx', system='Darwin', machine='arm64',
                                                      mac_version='13.6'))
        self.assert_unsupported(runtime='mlx', system='Linux', machine='aarch64')

    def test_no_runtime_installed(self):
        with self.assertRaises(ocr_server.ModelLoadError) as caught:
            self.check(runtime='unavailable')
        self.assertEqual(caught.exception.error_code, 'load_failed')

    def test_forced_torch_on_a_mac_names_the_cause(self):
        with mock.patch.object(ocr_server, 'is_mlx_available', return_value=True):
            self.assertIn('DEEPSEEK_OCR_BACKEND', self.assert_unsupported(system='Darwin', machine='arm64'))
        with mock.patch.object(ocr_server, 'is_mlx_available', return_value=False):
            self.assertIn('run setup again', self.assert_unsupported(system='Darwin', machine='arm64'))


class RuntimeSelectionTests(unittest.TestCase):
    def resolve(self, *, system, machine, mlx=True, torch_installed=True, environ=None):
        with mock.patch('platform.system', return_value=system), \
                mock.patch('platform.machine', return_value=machine), \
                mock.patch.object(ocr_server, 'is_mlx_available', return_value=mlx), \
                mock.patch.object(ocr_server, 'is_torch_available', return_value=torch_installed), \
                mock.patch.dict(os.environ, environ or {}):
            for name in ('DEEPSEEK_OCR_BACKEND', 'DEEPSEEK_OCR_GPU_TARGET'):
                if name not in (environ or {}):
                    os.environ.pop(name, None)
            return ocr_server.resolve_runtime_backend()

    def test_apple_silicon_uses_mlx_without_the_setup_hint(self):
        self.assertEqual(self.resolve(system='Darwin', machine='arm64'), 'mlx')
        self.assertEqual(self.resolve(system='Darwin', machine='arm64',
                                      environ={'DEEPSEEK_OCR_GPU_TARGET': 'mps'}), 'mlx')

    def test_other_computers_use_torch(self):
        self.assertEqual(self.resolve(system='Linux', machine='x86_64', mlx=False), 'torch')
        self.assertEqual(self.resolve(system='Windows', machine='amd64', mlx=False), 'torch')
        self.assertEqual(self.resolve(system='Darwin', machine='arm64', mlx=False), 'torch')  # Refused at load.

    def test_explicit_backend_wins(self):
        self.assertEqual(self.resolve(system='Darwin', machine='arm64', environ={'DEEPSEEK_OCR_BACKEND': 'torch'}),
                         'torch')
        self.assertEqual(self.resolve(system='Linux', machine='x86_64', mlx=False, torch_installed=False), 'unavailable')


class LoadRouteTests(LoaderStateTestCase):
    def supported(self):
        dtype = torch.bfloat16 if torch is not None else 'bf16'
        return mock.patch.object(ocr_server, 'check_supported_hardware',
                                 return_value=ocr_server.HardwareProfile('torch', 'cuda', dtype, (8, 6), 'Test GPU'))

    def test_unsupported_hardware_is_refused_before_any_download(self):
        error = ocr_server.ModelLoadError('unsupported_hardware', 'No usable NVIDIA GPU was found.')
        with mock.patch.object(ocr_server, 'check_supported_hardware', side_effect=error), \
                mock.patch.object(ocr_server.model_store, 'ensure_model') as ensure_model:
            response = self.client.post('/load_model', headers=AUTH_HEADERS)
        self.assertEqual(response.status_code, 422)
        body = response.get_json()
        self.assertEqual((body['success'], body['error_code']), (False, 'unsupported_hardware'))
        self.assertEqual(body['error'], 'No usable NVIDIA GPU was found.')
        ensure_model.assert_not_called()
        self.assertIsNone(ocr_server.loading_thread)
        progress = self.progress()
        self.assertEqual((progress['status'], progress['error_code']), ('error', 'unsupported_hardware'))

    def test_missing_model_offline(self):
        with self.supported():
            response = self.client.post('/load_model', headers=AUTH_HEADERS)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()['status'], 'loading')
            self.join_loader()
            progress = self.progress()
            self.assertEqual((progress['status'], progress['error_code']), ('error', 'offline_model_missing'))
            self.assertIn('offline', progress['error'])
            ocr = self.client.post('/ocr', headers=AUTH_HEADERS,
                                   data={'image': (io.BytesIO(png_bytes()), 'scan.png')})
        self.assertEqual(ocr.status_code, 503)
        self.assertEqual(ocr.get_json()['error_code'], 'offline_model_missing')

    def test_download_progress_and_cancel(self):
        ready = threading.Event()

        def fake_ensure_model(cache_dir, spec, *, on_stage, on_download_progress, cancel_event, stall_seconds):
            on_stage('resolving')
            on_stage('downloading')
            on_download_progress(ocr_server.model_store.DownloadProgress(1024, 4096, 1, 3))
            ready.set()
            cancel_event.wait(20)
            raise ocr_server.model_store.ModelStoreError('cancelled', 'Model download was cancelled.')

        with self.supported(), mock.patch.object(ocr_server.model_store, 'ensure_model', fake_ensure_model):
            self.assertEqual(self.client.post('/load_model', headers=AUTH_HEADERS).get_json()['status'], 'loading')
            self.assertTrue(ready.wait(10))
            first_thread = ocr_server.loading_thread
            progress = self.progress()
            self.assertEqual((progress['status'], progress['stage']), ('loading', 'downloading'))
            self.assertEqual((progress['download_bytes'], progress['download_total_bytes']), (1024, 4096))
            self.assertEqual((progress['download_files_done'], progress['download_files_total']), (1, 3))
            self.assertEqual(self.client.post('/load_model', headers=AUTH_HEADERS).get_json()['status'], 'loading')
            self.assertIs(ocr_server.loading_thread, first_thread)
            cancel = self.client.post('/load_model/cancel', headers=AUTH_HEADERS)
            self.assertEqual(cancel.get_json()['status'], 'cancelling')
            self.join_loader()
        progress = self.progress()
        self.assertEqual((progress['status'], progress['error_code']), ('error', 'cancelled'))
        self.assertNotIn('download_bytes', progress)
        not_loading = self.client.post('/load_model/cancel', headers=AUTH_HEADERS)
        self.assertEqual((not_loading.status_code, not_loading.get_json()['error_code']), (409, 'not_loading'))

    def test_invalid_model_override_fails_without_a_thread(self):
        with self.supported(), mock.patch.object(ocr_server, 'MODEL_SPEC', None), \
                mock.patch.object(ocr_server, 'MODEL_SPEC_ERROR', 'A custom model needs a revision.'):
            response = self.client.post('/load_model', headers=AUTH_HEADERS)
        self.assertEqual((response.status_code, response.get_json()['error_code']), (500, 'load_failed'))
        self.assertIsNone(ocr_server.loading_thread)


@requires_torch
class TorchLoaderTests(LoaderStateTestCase):
    """A tiny real checkpoint, loaded the way the DeepSeek model is (placement stubbed: no GPU in CI)."""

    @classmethod
    def setUpClass(cls):
        from transformers import LlamaConfig, LlamaModel
        cls.temp_dir = tempfile.TemporaryDirectory()
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
        LlamaModel(config).to(torch.bfloat16).save_pretrained(cls.temp_dir.name, safe_serialization=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        super().setUp()
        self.steps = []
        self.hardware = ocr_server.HardwareProfile('torch', 'cuda', torch.bfloat16, (8, 6), 'Test GPU')
        guard = mock.Mock(side_effect=lambda model: self.steps.append('guard'))
        patches = [
            mock.patch.object(ocr_server, 'AutoTokenizer', mock.Mock(**{'from_pretrained.return_value': object()})),
            mock.patch.object(ocr_server, 'disable_remote_code_eval', guard),
            mock.patch.object(ocr_server.importlib.util, 'find_spec', return_value=None),
            mock.patch.object(ocr_server.model_store, 'ensure_model', return_value=self.temp_dir.name),
            mock.patch.dict(os.environ, {'DEEPSEEK_OCR_ENABLE_WARMUP': '0'}),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def placement(self, error=None):
        def cuda(module, *_args, **_kwargs):
            self.steps.append('cuda')
            if error:
                raise RuntimeError(error)
            return module
        return mock.patch.object(torch.nn.Module, 'cuda', cuda)

    def test_bf16_checkpoint_loads_in_bf16(self):
        from transformers import AutoModel
        self.assertEqual(next(AutoModel.from_pretrained(self.temp_dir.name).parameters()).dtype, torch.float32,
                         'control: without torch_dtype transformers loads float32')
        with self.placement():
            ocr_server._load_model_worker(self.hardware, ocr_server.MODEL_SPEC, threading.Event())
        self.assertEqual(self.progress()['status'], 'loaded')
        self.assertTrue(ocr_server.is_model_ready())
        self.assertEqual({parameter.dtype for parameter in ocr_server.model.parameters()}, {torch.bfloat16})
        self.assertEqual(self.steps, ['guard', 'cuda'])
        self.assertEqual(ocr_server.dtype, torch.bfloat16)

    def test_failed_placement_leaves_no_model(self):
        with self.placement('CUDA out of memory. Tried to allocate 12.6 GiB'):
            ocr_server._load_model_worker(self.hardware, ocr_server.MODEL_SPEC, threading.Event())
        self.assertIsNone(ocr_server.model)
        self.assertFalse(ocr_server.is_model_ready())
        progress = self.progress()
        self.assertEqual((progress['status'], progress['error_code']), ('error', 'load_failed'))
        self.assertIn('out of memory', progress['error'])
        self.assertEqual(ocr_server.last_load_error['error_code'], 'load_failed')

    def test_flash_attention_only_when_installed(self):
        auto_model = mock.Mock()
        auto_model.from_pretrained.side_effect = [ImportError('flash_attn is broken'), mock.MagicMock()]
        with mock.patch.object(ocr_server, 'AutoModel', auto_model), \
                mock.patch.object(ocr_server.importlib.util, 'find_spec', return_value=object()), self.placement():
            ocr_server._load_torch_model(self.temp_dir.name, self.hardware)
        first, second = auto_model.from_pretrained.call_args_list
        self.assertEqual(first.kwargs['_attn_implementation'], 'flash_attention_2')
        self.assertNotIn('_attn_implementation', second.kwargs)
        self.assertEqual(second.kwargs['torch_dtype'], torch.bfloat16)
        self.assertTrue(second.kwargs['local_files_only'])

        auto_model = mock.Mock()
        pre_ampere = ocr_server.HardwareProfile('torch', 'cuda', torch.float16, (7, 5), 'Old GPU')
        with mock.patch.object(ocr_server, 'AutoModel', auto_model), mock.patch.object(
                ocr_server, '_apply_cuda_vision_dtype_fix') as dtype_fix:
            ocr_server._load_torch_model(self.temp_dir.name, pre_ampere)
        self.assertEqual(auto_model.from_pretrained.call_count, 1)
        self.assertNotIn('_attn_implementation', auto_model.from_pretrained.call_args.kwargs)
        dtype_fix.assert_called_once()

    def test_warmup_uses_an_encodable_size_and_cleans_up(self):
        calls = []

        def fake_infer(model_obj, tokenizer_obj, image_path, prompt, sizes, token_cap, on_text, work_dir, **kwargs):
            calls.append((sizes, token_cap, os.path.isfile(image_path), work_dir))
            raise RuntimeError('warmup failed')

        with mock.patch.object(ocr_server, '_infer_torch', fake_infer):
            with self.assertRaises(RuntimeError):
                ocr_server._warmup(object(), object(), self.hardware)
        (sizes, token_cap, image_existed, work_dir), = calls
        self.assertEqual(sizes, ocr_server.ocr_inputs.OcrSizes(1024, 1024, False))
        self.assertTrue(image_existed)
        self.assertLessEqual(token_cap, 64)
        self.assertFalse(os.path.exists(work_dir))


if __name__ == '__main__':
    unittest.main()
