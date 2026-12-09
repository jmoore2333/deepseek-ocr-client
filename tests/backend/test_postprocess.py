"""F33: one post-processor for both runtimes, strict about grounding tokens, never eval()."""
import os
import tempfile
import unittest
from pathlib import Path

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import ocr_postprocess as post
from PIL import Image

EOS = post.END_OF_SENTENCE
MULTI_BOX = (
    'Before\n'
    '<|ref|>Important Safeguards<|/ref|><|det|>[[78, 321, 465, 349], [532, 134, 888, 172]]<|/det|>\n'
    'After'
)


class DocumentOutputTests(unittest.TestCase):
    def test_blocks_are_removed_and_their_text_kept(self):
        raw = ('<|ref|>title<|/ref|><|det|>[[10, 20, 900, 60]]<|/det|>\n# Annual report\n\n'
               '<|ref|>text<|/ref|><|det|>[[10, 80, 900, 200]]<|/det|>\nRevenue grew 5% (a < b).' + EOS)
        result = post.postprocess_output('document', raw)
        self.assertEqual(result.text, '# Annual report\n\nRevenue grew 5% (a < b).')
        self.assertEqual(result.raw_tokens, raw[:-len(EOS)])
        self.assertEqual([block.label for block in result.blocks], ['title', 'text'])

    def test_multi_box_block(self):
        result = post.postprocess_output('document', MULTI_BOX)
        self.assertEqual(result.text, 'Before\n\nAfter')
        self.assertEqual(result.blocks[0].boxes, [[78, 321, 465, 349], [532, 134, 888, 172]])

    def test_a_malformed_block_does_not_swallow_the_text_after_it(self):
        raw = ('<|ref|>text<|/ref|><|det|>[[1, 2, oops]]<|/det|>\nFirst paragraph.\n'
               '<|ref|>text<|/ref|><|det|>[[10, 80, 900, 200]]<|/det|>\nSecond paragraph.')
        result = post.postprocess_output('document', raw)
        self.assertIn('First paragraph.', result.text)
        self.assertIn('Second paragraph.', result.text)
        self.assertNotIn('<|', result.text)

    def test_figures_are_cropped_and_linked(self):
        image = Image.new('RGB', (1000, 500), 'white')
        raw = ('Intro\n<|ref|>image<|/ref|><|det|>[[100, 100, 500, 500], [600, 0, 999, 999]]<|/det|>\n'
               '<|ref|>image<|/ref|><|det|>[[5, 5, 5, 5]]<|/det|>\nOutro')
        with tempfile.TemporaryDirectory() as output_dir:
            result = post.postprocess_output('document', raw, image=image, output_dir=output_dir, figure_prefix='p2_')
            self.assertEqual(result.figures, ['images/p2_0.jpg', 'images/p2_1.jpg'])
            self.assertIn('![](images/p2_0.jpg)', result.text)
            self.assertIn('![](images/p2_1.jpg)', result.text)
            with Image.open(os.path.join(output_dir, 'images', 'p2_0.jpg')) as crop:
                self.assertEqual(crop.size, (400, 200))
            self.assertEqual(sorted(os.listdir(os.path.join(output_dir, 'images'))), ['p2_0.jpg', 'p2_1.jpg'])
        self.assertTrue(result.text.startswith('Intro'))
        self.assertTrue(result.text.endswith('Outro'))

    def test_latex_colon_equals_is_normalized(self):
        raw = '<|ref|>equation<|/ref|><|det|>[[1, 1, 9, 9]]<|/det|>\n$a \\coloneqq b \\eqqcolon c$'
        self.assertEqual(post.postprocess_output('document', raw).text, '$a := b =: c$')

    def test_truncated_output_drops_the_unfinished_block(self):
        raw = 'Line one\n<|ref|>text<|/ref|><|det|>[[1, 2, 3, 4]]<|/det|>\nLine two\n<|ref|>tab'
        result = post.postprocess_output('document', raw, truncated=True)
        self.assertEqual(result.text, 'Line one\n\nLine two')
        cut_in_token = 'Line one\n<|ref|>text<|/ref|><|det|>[[1, 2'
        self.assertEqual(post.postprocess_output('document', cut_in_token, truncated=True).text, 'Line one')

    def test_model_output_is_never_evaluated(self):
        marker = Path(tempfile.gettempdir()) / f'postprocess-marker-{os.getpid()}'
        payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"
        raw = f'<|ref|>{payload}<|/ref|><|det|>[[{payload}]]<|/det|>\n<|ref|>line_type<|/ref|><|det|>{payload}<|/det|>'
        for prompt_type in ('document', 'ocr', 'free'):
            post.postprocess_output(prompt_type, raw)
        self.assertFalse(marker.exists())


class OcrOutputTests(unittest.TestCase):
    def test_text_comes_from_the_labels(self):
        result = post.postprocess_output('ocr', MULTI_BOX)
        self.assertEqual(result.text, 'Important Safeguards')
        self.assertEqual(result.raw_tokens, MULTI_BOX)

    def test_labels_without_boxes_keep_their_text(self):
        self.assertEqual(post.postprocess_output('ocr', 'A <|ref|>B<|/ref|> C').text, 'A B C')

    def test_one_line_per_block(self):
        raw = ('<|ref|>STOP<|/ref|><|det|>[[1, 1, 2, 2]]<|/det|>\n'
               '<|ref|>No parking<|/ref|><|det|>[[3, 3, 4, 4]]<|/det|>')
        self.assertEqual(post.postprocess_output('ocr', raw).text, 'STOP\nNo parking')


class OtherOutputTests(unittest.TestCase):
    def test_free_text_is_kept_and_stray_tokens_removed(self):
        result = post.postprocess_output('free', 'Plain text <|/det|> here' + EOS)
        self.assertEqual(result.text, 'Plain text  here')
        self.assertIsNotNone(result.raw_tokens)

    def test_box_coordinates_are_clamped(self):
        self.assertEqual(post.parse_boxes('[[0, 5, 1200, 99999]]'), [[0, 5, 999, 999]])


class ResultFileTests(unittest.TestCase):
    def test_page_texts_are_combined(self):
        self.assertEqual(post.combine_page_texts(['A', ''], 'document', [3, 4]),
                         '## Page 3\n\nA\n\n## Page 4\n\n(No text extracted)')
        self.assertEqual(post.combine_page_texts(['A', 'B'], 'free', [1, 2]), '--- Page 1 ---\nA\n\n--- Page 2 ---\nB')
        self.assertIsNone(post.combine_page_raw_tokens([None, None], [1, 2]))

    def test_write_and_clear(self):
        with tempfile.TemporaryDirectory() as output_dir:
            os.makedirs(os.path.join(output_dir, 'images'))
            Path(output_dir, 'images', 'old.jpg').write_bytes(b'x')
            Path(output_dir, 'keep.txt').write_text('user file')
            post.clear_result_files(output_dir)
            self.assertEqual(os.listdir(os.path.join(output_dir, 'images')), [])
            written = post.write_result_files(output_dir, 'document', 'Text ü', '<|ref|>x<|/ref|>')
            self.assertEqual(written, ['result.mmd', 'raw_tokens.txt'])
            self.assertEqual(Path(output_dir, 'result.mmd').read_text(encoding='utf-8'), 'Text ü')
            self.assertEqual(post.write_result_files(output_dir, 'free', 'T', 'raw'), ['result.txt'])
            post.clear_result_files(output_dir)
            self.assertEqual(sorted(os.listdir(output_dir)), ['images', 'keep.txt'])


if __name__ == '__main__':
    unittest.main()
