"""Searchable PDF export (F35/F36): capabilities, errors and a text layer over the untouched original pages."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import searchable_pdf
from backend_fixtures import encrypted_pdf_bytes, raster_pdf_bytes, text_image, text_pdf_bytes
from isolated_backend import AUTH_HEADERS, ocr_server

TESSERACT = searchable_pdf.find_tesseract()
requires_tesseract = unittest.skipUnless(TESSERACT, 'Tesseract is not installed')


def scanned_pdf_bytes(text='HELLO WORLD'):
    buffer = io.BytesIO()
    text_image(text).save(buffer, format='PDF', resolution=100)
    return buffer.getvalue()


def page_texts(pdf_bytes):
    from pypdf import PdfReader
    return [page.extract_text() or '' for page in PdfReader(io.BytesIO(pdf_bytes)).pages]


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def export(self, data, **kwargs):
        source = self.root / 'source.pdf'
        source.write_bytes(data)
        output = self.root / 'output.pdf'
        work = self.root / 'work'
        work.mkdir(exist_ok=True)
        options = {'language': 'eng', 'dpi': 150}
        options.update(kwargs)
        result = searchable_pdf.create_searchable_pdf(str(source), str(output), work_dir=str(work), **options)
        return result, output.read_bytes()


class CapabilityTests(unittest.TestCase):
    def test_missing_tesseract(self):
        with mock.patch.object(searchable_pdf, 'find_tesseract', return_value=None):
            caps = searchable_pdf.capabilities({'DEEPSEEK_OCR_TESSERACT_LANG': 'deu+eng'}, system='Windows')
        self.assertEqual(caps['tesseract_available'], False)
        self.assertEqual((caps['languages'], caps['default_language']), ([], 'deu+eng'))
        self.assertIn('UB Mannheim', caps['install_hint'])
        self.assertEqual(searchable_pdf.default_language({'DEEPSEEK_OCR_TESSERACT_LANG': 'eng; rm -rf'}), 'eng')

    def test_windows_install_folders_are_searched(self):
        environ = {'ProgramFiles': r'C:\Program Files', 'LOCALAPPDATA': r'C:\Users\me\AppData\Local'}
        with mock.patch('shutil.which', return_value=None):
            candidates = searchable_pdf.candidate_tesseract_paths(environ, system='Windows')
        self.assertIn(os.path.join(r'C:\Program Files', 'Tesseract-OCR', 'tesseract.exe'), candidates)
        self.assertIn(os.path.join(r'C:\Users\me\AppData\Local', 'Programs', 'Tesseract-OCR', 'tesseract.exe'),
                      candidates)

    @requires_tesseract
    def test_installed_tesseract(self):
        caps = searchable_pdf.capabilities({})
        self.assertTrue(caps['tesseract_available'])
        self.assertTrue(caps['tesseract_version'])
        self.assertIn('eng', caps['languages'])
        self.assertNotIn('osd', caps['languages'])
        self.assertEqual(caps['default_language'], 'eng')

    def test_route(self):
        client = ocr_server.app.test_client()
        body = client.get('/searchable_pdf/capabilities', headers=AUTH_HEADERS).get_json()
        self.assertLessEqual({'tesseract_available', 'tesseract_version', 'languages', 'default_language'},
                             set(body))


class ExportErrorTests(TempDirTestCase):
    def assert_error(self, error_code, data, **kwargs):
        with self.assertRaises(searchable_pdf.SearchablePdfError) as caught:
            self.export(data, **kwargs)
        self.assertEqual(caught.exception.error_code, error_code)
        return caught.exception

    def test_tesseract_missing(self):
        with mock.patch.object(searchable_pdf, 'find_tesseract', return_value=None):
            error = self.assert_error('tesseract_missing', raster_pdf_bytes(1), system='Linux')
        self.assertEqual(error.status, 503)
        self.assertIn('apt install', str(error))

    @requires_tesseract
    def test_bad_inputs(self):
        self.assert_error('language_missing', raster_pdf_bytes(1), language='xyz')
        self.assert_error('language_missing', raster_pdf_bytes(1), language='eng;ls')
        self.assert_error('pdf_invalid', b'not a pdf at all')
        self.assert_error('pdf_invalid', encrypted_pdf_bytes())
        self.assert_error('pdf_invalid', raster_pdf_bytes(2), page_labels=[3])
        # pypdf opens this file, but its page box is not four numbers.
        self.assert_error('pdf_invalid', raster_pdf_bytes(2).replace(b'/MediaBox', b'/MediaBox [0 0 a b] /X'))
        self.assertEqual(self.assert_error('too_large', raster_pdf_bytes(3), max_pages=2).status, 413)


@requires_tesseract
class ExportTests(TempDirTestCase):
    def test_text_layer_is_added_without_rasterizing(self):
        scanned = scanned_pdf_bytes()
        source = text_pdf_bytes(['Already searchable'])
        from pypdf import PdfReader, PdfWriter
        writer = PdfWriter()
        writer.append(PdfReader(io.BytesIO(scanned)))
        writer.append(PdfReader(io.BytesIO(source)))
        combined = io.BytesIO()
        writer.write(combined)

        result, output = self.export(combined.getvalue())
        self.assertEqual((result.pages_with_new_text, result.pages_skipped_existing_text), ([1], [2]))
        texts = page_texts(output)
        self.assertIn('HELLO', texts[0].upper())
        self.assertEqual(texts[1].strip(), 'Already searchable')
        self.assertLess(len(output), len(combined.getvalue()) * 2 + 20_000)  # The original image is reused.
        reader = PdfReader(io.BytesIO(output))
        images = reader.pages[0]['/Resources']['/XObject']
        self.assertEqual(len(images), 1)  # Still just the scan; no re-rendered copy of the page.

    def test_pages_are_rendered_one_at_a_time(self):
        work = self.root / 'work'
        run_tesseract = searchable_pdf._run_tesseract
        renders_on_disk = []

        def counting_tesseract(tesseract_path, work_dir, image_path, *args):
            renders_on_disk.append(sorted(path.name for path in work.glob('*.png')))
            return run_tesseract(tesseract_path, work_dir, image_path, *args)

        with mock.patch.object(searchable_pdf, '_run_tesseract', counting_tesseract):
            result, _ = self.export(raster_pdf_bytes(3))
        self.assertEqual(result.pages_with_new_text, [1, 2, 3])
        self.assertEqual(renders_on_disk, [['page-00001.png'], ['page-00002.png'], ['page-00003.png']])
        self.assertEqual(sorted(path.name for path in work.iterdir()), [])

    def test_selected_pages_only(self):
        result, output = self.export(raster_pdf_bytes(2), page_labels=[2])
        self.assertEqual(result.pages, 1)
        self.assertEqual(len(page_texts(output)), 1)

    def test_route_returns_the_pdf(self):
        client = ocr_server.app.test_client()
        response = client.post('/searchable_pdf', headers=AUTH_HEADERS, data={
            'pdf': (io.BytesIO(scanned_pdf_bytes()), 'scan.pdf'), 'language': 'eng'})
        self.assertEqual(response.status_code, 200, response.data[:300])
        self.assertEqual(response.mimetype, 'application/pdf')
        self.assertEqual(response.headers['X-Text-Layer-Pages'], '1')
        self.assertEqual(response.headers['X-Tesseract-Language'], 'eng')
        self.assertIn('HELLO', page_texts(response.get_data())[0].upper())
        bad = client.post('/searchable_pdf', headers=AUTH_HEADERS, data={
            'pdf': (io.BytesIO(scanned_pdf_bytes()), 'scan.pdf'), 'language': 'klingon'})
        self.assertEqual((bad.status_code, bad.get_json()['error_code']), (400, 'language_missing'))
        session = ocr_server.SCRATCH.session_dir
        self.assertEqual([name for name in os.listdir(session) if name.startswith('searchable-')], [])


if __name__ == '__main__':
    unittest.main()
