"""Input checks (F37), image normalization (F59), encodable sizes (F13) and output names (F81)."""
import errno
import ntpath
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import ocr_inputs
from backend_fixtures import BOMB_SIZE, bomb_png_bytes, png_bytes, raster_pdf_bytes
from PIL import Image

ENCODABLE = {(1024, 768, True), (768, 768, True), (1024, 1024, False)}


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return str(path)


class InputKindTests(TempDirTestCase):
    def assert_refused(self, name, data, error_code):
        with self.assertRaises(ocr_inputs.InputError) as caught:
            ocr_inputs.detect_input_kind(self.write('upload', data), name)
        self.assertEqual(caught.exception.error_code, error_code)
        self.assertEqual(caught.exception.status, 400)

    def test_accepts_images_and_pdfs_by_content(self):
        self.assertEqual(ocr_inputs.detect_input_kind(self.write('a', png_bytes()), 'scan.PNG'), 'image')
        self.assertEqual(ocr_inputs.detect_input_kind(self.write('b', raster_pdf_bytes(1)), 'doc.pdf'), 'pdf')
        self.assertEqual(ocr_inputs.detect_input_kind(self.write('c', raster_pdf_bytes(1)), 'no-extension'), 'pdf')

    def test_refuses_unknown_empty_and_mislabeled_files(self):
        self.assert_refused('notes.txt', b'hello', 'unsupported_file')
        self.assert_refused('scan.png', b'', 'unsupported_file')
        self.assert_refused('doc.pdf', png_bytes(), 'pdf_invalid')
        self.assert_refused('scan.png', raster_pdf_bytes(1), 'unsupported_file')
        self.assert_refused('scan.jpg', b'not an image at all', 'unsupported_file')

    def test_refuses_formats_outside_the_whitelist(self):
        buffer = self.root / 'image.tiff'
        Image.new('RGB', (8, 8), 'white').save(buffer, format='TIFF')
        self.assert_refused('scan.jpg', buffer.read_bytes(), 'unsupported_file')

    def assert_too_large(self, function, *args, **kwargs):
        with self.assertRaises(ocr_inputs.InputError) as caught:
            function(*args, **kwargs)
        self.assertEqual((caught.exception.error_code, caught.exception.status), ('too_large', 413))
        return caught.exception

    def test_decompression_bombs_are_too_large(self):
        # Pillow's real limit (set from the backend's MAX_IMAGE_PIXELS at import), nothing patched: Pillow
        # refuses the image while opening it, before its size can be read.
        self.assertLess(Image.MAX_IMAGE_PIXELS * 2, BOMB_SIZE[0] * BOMB_SIZE[1])
        bomb = self.write('bomb', bomb_png_bytes())
        self.assert_too_large(ocr_inputs.detect_input_kind, bomb, 'bomb.png')
        self.assert_too_large(ocr_inputs.detect_input_kind, bomb, 'no-extension', max_pixels=10**8)
        self.assert_too_large(ocr_inputs.normalize_image, bomb, str(self.root / 'model.png'),
                              max_pixels=10**9, max_side=4096)

    def test_pixel_limit_is_checked_from_the_header(self):
        path = self.write('wide', png_bytes((400, 300)))
        self.assertEqual(ocr_inputs.detect_input_kind(path, 'wide.png', max_pixels=120_000), 'image')
        error = self.assert_too_large(ocr_inputs.detect_input_kind, path, 'wide.png', max_pixels=119_999)
        self.assertIn('400x300', str(error))


class NormalizeImageTests(TempDirTestCase):
    def normalize(self, image, **kwargs):
        source = self.root / 'source.png'
        image.save(source)
        target = self.root / 'model.png'
        options = {'max_pixels': 10_000_000, 'max_side': 4096}
        options.update(kwargs)
        result = ocr_inputs.normalize_image(str(source), str(target), **options)
        with Image.open(result.path) as normalized:
            normalized.load()
            return result, normalized.copy()

    def test_transparent_black_pixels_become_white(self):
        rgba = Image.new('RGBA', (20, 10), (0, 0, 0, 0))
        rgba.putpixel((5, 5), (0, 0, 0, 255))
        _result, image = self.normalize(rgba)
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(image.getpixel((5, 5)), (0, 0, 0))

    def test_la_and_palette_transparency(self):
        _result, image = self.normalize(Image.new('LA', (8, 8), (0, 0)))
        self.assertEqual(image.getpixel((1, 1)), (255, 255, 255))
        palette = Image.new('P', (8, 8), 0)
        palette.putpalette([0, 0, 0] * 256)
        palette.info['transparency'] = 0
        _result, image = self.normalize(palette)
        self.assertEqual(image.getpixel((1, 1)), (255, 255, 255))

    def test_16_bit_grayscale_is_scaled(self):
        scan = Image.new('I;16', (16, 4), 0)
        for x in range(16):
            for y in range(4):
                scan.putpixel((x, y), 1000 + x * 100)  # Dark 16-bit values that a plain convert clips to black.
        _result, image = self.normalize(scan)
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(image.getpixel((15, 0)), (255, 255, 255))

    def test_exif_orientation_is_applied(self):
        source = self.root / 'rotated.jpg'
        exif = Image.Exif()
        exif[0x0112] = 6  # Rotate 90 degrees clockwise for display.
        Image.new('RGB', (40, 20), 'white').save(source, format='JPEG', exif=exif)
        result = ocr_inputs.normalize_image(str(source), str(self.root / 'out.png'), max_pixels=10_000, max_side=4096)
        self.assertEqual((result.width, result.height), (20, 40))

    def test_large_images_are_downscaled_with_a_warning(self):
        result, image = self.normalize(Image.new('RGB', (3000, 1000), 'white'), max_side=1500)
        self.assertEqual(image.size, (1500, 500))
        self.assertTrue(result.warnings)

    def test_pixel_cap(self):
        with self.assertRaises(ocr_inputs.InputError) as caught:
            self.normalize(Image.new('RGB', (200, 200), 'white'), max_pixels=10_000)
        self.assertEqual((caught.exception.error_code, caught.exception.status), ('too_large', 413))


class SizeTests(unittest.TestCase):
    def test_every_offered_size_maps_to_an_encodable_view(self):
        ui_and_mcp_sizes = (384, 448, 512, 640, 768, 1024, 1280, 1536, 2048)
        for base in ui_and_mcp_sizes:
            for image in ui_and_mcp_sizes:
                for crop in (True, False):
                    applied, notes = ocr_inputs.normalize_ocr2_sizes(base, image, crop)
                    with self.subTest(base=base, image=image, crop=crop):
                        self.assertIn((applied.base_size, applied.image_size, applied.crop_mode), ENCODABLE)
                        self.assertEqual(bool(notes), (applied.base_size, applied.image_size) != (base, image))

    def test_defaults_are_unchanged(self):
        applied, notes = ocr_inputs.normalize_ocr2_sizes(1024, 768, True)
        self.assertEqual((applied, notes), (ocr_inputs.OcrSizes(1024, 768, True), []))

    def test_parameter_parsing(self):
        self.assertEqual(ocr_inputs.parse_size(' 640 ', 1024, 'base_size'), 640)
        self.assertEqual(ocr_inputs.parse_size('', 1024, 'base_size'), 1024)
        self.assertTrue(ocr_inputs.parse_bool('on', False))
        self.assertFalse(ocr_inputs.parse_bool('false', True))
        for bad in ('abc', '12.5', '10', '99999'):
            with self.assertRaises(ocr_inputs.InputError):
                ocr_inputs.parse_size(bad, 1024, 'base_size')
        with self.assertRaises(ocr_inputs.InputError):
            ocr_inputs.parse_bool('maybe', True)

    def test_env_int_clamps_and_ignores_garbage(self):
        environ = {'A': '99999', 'B': 'x', 'C': ' 7 '}
        self.assertEqual(ocr_inputs.env_int(environ, 'A', 5, 1, 100), 100)
        self.assertEqual(ocr_inputs.env_int(environ, 'B', 5, 1, 100), 5)
        self.assertEqual(ocr_inputs.env_int(environ, 'C', 5, 1, 100), 7)
        self.assertEqual(ocr_inputs.env_int(environ, 'D', 5, 1, 100), 5)


class OutputStemTests(TempDirTestCase):
    def test_names(self):
        stem = ocr_inputs.safe_output_stem
        self.assertEqual(stem('report.pdf'), 'report')
        self.assertEqual(stem('a%22b.png'), 'a%22b')
        self.assertEqual(stem('.png'), 'file')
        self.assertEqual(stem(''), 'file')
        self.assertTrue(stem('CON.png').startswith('_CON_'))
        self.assertTrue(stem('Invoice .pdf').startswith('Invoice_'))
        self.assertNotEqual(stem('Invoice .pdf'), stem('Invoice.pdf'))
        self.assertTrue(stem('a:b?.png').startswith('a_b_'))
        self.assertEqual(stem(r'C:\Users\x\scan.png'), 'scan')
        # A dot left in the stem gets the hash: never a folder ending in '.app' or another extension.
        self.assertRegex(stem('Invoice.app.pdf'), r'^Invoice\.app_[0-9a-f]{8}$')
        self.assertRegex(stem('report.v2.png'), r'^report\.v2_[0-9a-f]{8}$')
        self.assertNotEqual(stem('a.b.png'), stem('a.b.pdf'))

    def test_names_are_the_same_on_every_system(self):
        # Windows' os.path reads 'a:' in 'a:b.png' as a drive; the stem must not.
        names = ('a:b?.png', 'C:scan.png', r'C:\Users\x\scan.png', 'report.v2.png')
        here = [ocr_inputs.safe_output_stem(name) for name in names]
        with mock.patch.object(ocr_inputs.os, 'path', ntpath):
            self.assertEqual([ocr_inputs.safe_output_stem(name) for name in names], here)
        self.assertTrue(here[1].startswith('C_scan_'))
        self.assertEqual(here[2], 'scan')

    def test_long_cjk_names_fit_every_file_system(self):
        for length in (83, 250):
            name = '漢' * length + '.pdf'
            result = ocr_inputs.safe_output_stem(name)
            with self.subTest(length=length):
                self.assertLessEqual(len(result.encode('utf-8')), 60)
                self.assertTrue(result.startswith('漢'))
                folder = self.root / f'file_001_{result}'
                folder.mkdir()  # Must be creatable here (APFS/ext4 NAME_MAX is 255 bytes).
                (folder / 'result.mmd').write_text('ok', encoding='utf-8')
        self.assertNotEqual(ocr_inputs.safe_output_stem('漢' * 250 + 'a.pdf'),
                            ocr_inputs.safe_output_stem('漢' * 250 + 'b.pdf'))

    def test_path_errors_are_described(self):
        self.assertIn('too long', ocr_inputs.describe_path_error(OSError(errno.ENAMETOOLONG, 'File name too long')))
        windows_error = OSError(2, 'path')
        windows_error.winerror = 206
        self.assertIn('too long', ocr_inputs.describe_path_error(windows_error))
        self.assertIsNone(ocr_inputs.describe_path_error(OSError(errno.EACCES, 'denied')))


if __name__ == '__main__':
    unittest.main()
