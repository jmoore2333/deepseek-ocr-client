"""Inference wrappers: token caps and truncation (F31), sizes (F13/F32), device passing (F93), OOM retry."""
import tempfile
import types
import unittest
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from isolated_backend import ocr_server

torch = ocr_server.torch
requires_torch = unittest.skipIf(torch is None, 'torch is required')
OcrSizes = ocr_server.ocr_inputs.OcrSizes
EOS_ID = 2


class FakeTokenizer:
    eos_token_id = EOS_ID

    def decode(self, token_ids, **_kwargs):
        return ''.join(chr(ord('a') + int(token) % 26) for token in token_ids)


class FakeTorchModel:
    """Calls self.generate the way upstream infer() does, with save_results=False and eval_mode=True."""

    def __init__(self, generated_ids):
        self.generated_ids = generated_ids
        self.generate_kwargs = []
        self.infer_kwargs = None

    def generate(self, input_ids, **kwargs):
        self.generate_kwargs.append(kwargs)
        new_tokens = torch.tensor([self.generated_ids[:kwargs['max_new_tokens']]])
        streamer = kwargs.get('streamer')
        if streamer is not None:
            streamer.put(input_ids)
            for token in new_tokens[0]:
                streamer.put(token.reshape(1))
            streamer.end()
        return torch.cat([input_ids, new_tokens], dim=1)

    def infer(self, tokenizer, prompt='', image_file='', output_path='', base_size=1024, image_size=640,
              crop_mode=True, test_compress=False, save_results=False, eval_mode=False):
        self.infer_kwargs = dict(prompt=prompt, base_size=base_size, image_size=image_size, crop_mode=crop_mode,
                                 test_compress=test_compress, save_results=save_results, eval_mode=eval_mode,
                                 output_path=output_path)
        input_ids = torch.tensor([[7, 8, 9]])
        output = self.generate(input_ids, max_new_tokens=8192, eos_token_id=tokenizer.eos_token_id,
                               no_repeat_ngram_size=35)
        return tokenizer.decode(output[0, input_ids.shape[1]:].tolist())


class PortedModel(FakeTorchModel):
    """A port whose infer() takes device and dtype and hands device to torch.autocast (F93)."""

    def infer(self, tokenizer, prompt='', image_file='', output_path='', base_size=1024, image_size=640,
              crop_mode=True, test_compress=False, save_results=False, eval_mode=False, device='cuda', dtype=None):
        self.received = (device, dtype)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            return super().infer(tokenizer, prompt, image_file, output_path, base_size, image_size, crop_mode,
                                 test_compress, save_results, eval_mode)


@requires_torch
class TorchInferenceTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.work_dir = temp_dir.name

    def infer(self, model, token_cap, on_text=None, **kwargs):
        return ocr_server._infer_torch(model, FakeTokenizer(), 'page.png', ocr_server.PROMPTS['document'],
                                       OcrSizes(1024, 768, True), token_cap, on_text, self.work_dir, **kwargs)

    def test_cap_hit_without_eos_is_truncated(self):
        model = FakeTorchModel(list(range(10, 30)))
        streamed = []
        result = self.infer(model, 5, on_text=streamed.append)
        self.assertTrue(result.truncated)
        self.assertEqual((result.generated_tokens, result.token_cap, len(result.text)), (5, 5, 5))
        self.assertEqual(model.generate_kwargs[0]['max_new_tokens'], 5)
        self.assertEqual(streamed[-1], result.text)
        self.assertEqual(model.infer_kwargs['save_results'], False)
        self.assertEqual(model.infer_kwargs['eval_mode'], True)
        self.assertEqual(model.infer_kwargs['output_path'], self.work_dir)
        self.assertNotIn('generate', vars(model))  # The per-call wrapper is removed again.

    def test_eos_within_the_cap_is_complete(self):
        self.assertFalse(self.infer(FakeTorchModel([10, 11, EOS_ID]), 5).truncated)
        self.assertFalse(self.infer(FakeTorchModel([10, 11, 12, 13, EOS_ID]), 5).truncated)

    def test_device_is_passed_as_a_string_when_infer_accepts_it(self):
        model = PortedModel([10, EOS_ID])
        self.infer(model, 5, infer_device=torch.device('cpu'), infer_dtype=torch.bfloat16)
        self.assertEqual(model.received, ('cpu', torch.bfloat16))
        plain = FakeTorchModel([10, EOS_ID])
        self.infer(plain, 5, infer_device=torch.device('cpu'), infer_dtype=torch.bfloat16)  # No TypeError.


class FakeMlxResult(types.SimpleNamespace):
    pass


class MlxInferenceTests(unittest.TestCase):
    def run_mlx(self, tokens, token_cap):
        calls = []

        def stream_generate(model, processor, prompt, image=None, **kwargs):
            calls.append(kwargs)
            for index, token in enumerate(tokens[:kwargs['max_tokens']], start=1):
                yield FakeMlxResult(text='' if token == EOS_ID else 'x', token=token, generation_tokens=index)

        processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            eos_token_id=EOS_ID, stopping_criteria=types.SimpleNamespace(eos_token_ids=[EOS_ID, 99])))
        with mock.patch.object(ocr_server, 'mlx_stream_generate', stream_generate), \
                mock.patch.object(ocr_server, 'mlx_apply_chat_template', lambda *args, **kwargs: 'prompt'):
            result = ocr_server._infer_mlx(types.SimpleNamespace(config=None), processor, 'page.png',
                                           ocr_server.PROMPTS['ocr'], OcrSizes(1024, 1024, False), token_cap, None)
        return result, calls[0]

    def test_sizes_and_cap_reach_generation(self):
        result, kwargs = self.run_mlx([5, 6, EOS_ID], 10)
        self.assertEqual(kwargs['max_tokens'], 10)
        self.assertEqual((kwargs['base_size'], kwargs['image_size'], kwargs['cropping']), (1024, 1024, False))
        self.assertEqual(kwargs['temperature'], 0.0)
        self.assertFalse(result.truncated)
        self.assertEqual(result.text, 'xx')

    def test_cap_hit_is_truncated(self):
        result, _kwargs = self.run_mlx([5] * 20, 4)
        self.assertTrue(result.truncated)
        self.assertEqual(result.generated_tokens, 4)
        result, _kwargs = self.run_mlx([5, 5, 5, 99], 4)  # Stopped by a stop token exactly at the cap.
        self.assertFalse(result.truncated)


class SizeSelectionTests(unittest.TestCase):
    def options(self, base=768, image=640, crop=True):
        return ocr_server.OcrOptions('document', base, image, crop, None)

    def test_torch_and_mlx_sizes(self):
        with mock.patch.object(ocr_server, 'RUNTIME_BACKEND', 'torch'):
            sizes, notes = ocr_server.applied_sizes_for(self.options(), is_pdf=False)
        self.assertEqual(sizes, OcrSizes(768, 768, True))
        self.assertTrue(notes)
        with mock.patch.object(ocr_server, 'RUNTIME_BACKEND', 'mlx'):
            sizes, notes = ocr_server.applied_sizes_for(self.options(), is_pdf=False)
        self.assertEqual(sizes, OcrSizes(1024, 768, True))
        self.assertIn('base_size 768 -> 1024', notes[0])
        with mock.patch.object(ocr_server, 'RUNTIME_BACKEND', 'mlx'):
            self.assertEqual(ocr_server.applied_sizes_for(self.options(1024, 768), is_pdf=False), (
                OcrSizes(1024, 768, True), []))

    def test_pdf_fast_mode(self):
        with mock.patch.object(ocr_server, 'PDF_FAST_MODE', True):
            sizes, notes = ocr_server.applied_sizes_for(self.options(1024, 768, True), is_pdf=True)
        self.assertEqual(sizes, OcrSizes(1024, 1024, False))
        self.assertIn('fast mode', notes[0])
        with mock.patch.object(ocr_server, 'PDF_FAST_MODE', False):
            self.assertEqual(ocr_server.applied_sizes_for(self.options(1024, 768, True), is_pdf=True)[0],
                             OcrSizes(1024, 768, True))


class OomRetryTests(unittest.TestCase):
    def test_linux_cuda_oom_retries_with_one_view_and_a_lower_cap(self):
        calls = []

        def fake_infer(model_obj, tokenizer_obj, image_path, prompt, sizes, token_cap, on_text, work_dir, **kw):
            calls.append((sizes, token_cap))
            if len(calls) == 1:
                raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
            return ocr_server.InferenceResult('text', False, 10, token_cap, sizes)

        with mock.patch.object(ocr_server, 'RUNTIME_BACKEND', 'torch'), \
                mock.patch.object(ocr_server, 'model', object()), mock.patch.object(ocr_server, 'tokenizer', object()), \
                mock.patch.object(ocr_server, 'device', 'cuda'), \
                mock.patch('platform.system', return_value='Linux'), \
                mock.patch.object(ocr_server, '_infer_torch', fake_infer):
            result = ocr_server.run_inference('page.png', 'document', OcrSizes(1024, 768, True), 4096)
        self.assertEqual(calls[1], (OcrSizes(1024, 1024, False), ocr_server.LINUX_CUDA_OOM_RETRY_MAX_NEW_TOKENS))
        self.assertIn('ran out of memory', result.warnings[0])

    def test_no_model_is_a_load_error(self):
        with mock.patch.object(ocr_server, 'model', None):
            with self.assertRaises(ocr_server.ModelLoadError):
                ocr_server.run_inference('page.png', 'document', OcrSizes(1024, 768, True), 100)


if __name__ == '__main__':
    unittest.main()
