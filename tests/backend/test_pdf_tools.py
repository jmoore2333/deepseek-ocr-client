"""PDF helpers: page ranges, protected PDFs, render limits and thread safety (F28)."""
import tempfile
import threading
import unittest
from pathlib import Path

import isolated_backend  # noqa: F401  (isolates the backend before it is imported)
from backend import pdf_tools
from backend.ocr_inputs import InputError
from backend_fixtures import encrypted_pdf_bytes, raster_pdf_bytes
from PIL import Image

SETTINGS = pdf_tools.RenderSettings(dpi=144, min_long_side=1024, max_long_side=1400)


class PdfToolsTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.pdf = self.root / 'two.pdf'
        self.pdf.write_bytes(raster_pdf_bytes(2))

    def test_page_ranges(self):
        self.assertEqual(pdf_tools.parse_page_range('', 3), [1, 2, 3])
        self.assertEqual(pdf_tools.parse_page_range('3, 1-2, 2', 3), [1, 2, 3])
        self.assertEqual(pdf_tools.parse_page_range('2-', 3), [2, 3])
        for bad in ('4', '3-1', '0'):
            with self.assertRaises(ValueError):
                pdf_tools.parse_page_range(bad, 3)
        pdf_tools.validate_page_range_syntax('1-3, 5, 7-')
        for bad in ('x', '-', '1-a', '0', '5-2'):
            with self.assertRaises(ValueError):
                pdf_tools.validate_page_range_syntax(bad)

    def test_page_count_and_protected_pdfs(self):
        self.assertEqual(pdf_tools.get_page_count(str(self.pdf)), 2)
        protected = self.root / 'protected.pdf'
        protected.write_bytes(encrypted_pdf_bytes())
        with self.assertRaises(InputError) as caught:
            pdf_tools.get_page_count(str(protected))
        self.assertEqual(caught.exception.error_code, 'pdf_invalid')
        self.assertIn('password', str(caught.exception))
        broken = self.root / 'broken.pdf'
        broken.write_bytes(b'%PDF-1.4\nnot really')
        with self.assertRaises(InputError):
            pdf_tools.get_page_count(str(broken))

    def test_render_respects_the_side_limits(self):
        pages = pdf_tools.render_pages(str(self.pdf), str(self.root / 'pages'), [2], SETTINGS, max_pages=10)
        self.assertEqual([page.number for page in pages], [2])
        with Image.open(pages[0].path) as image:
            self.assertEqual(max(image.size), 1024)  # 300x200 pt at 144 dpi is below the minimum long side.
        with self.assertRaises(InputError) as caught:
            pdf_tools.render_pages(str(self.pdf), str(self.root / 'pages'), [1, 2], SETTINGS, max_pages=1)
        self.assertEqual(caught.exception.error_code, 'too_large')

    def test_concurrent_renders_do_not_crash(self):
        errors = []

        def render(index):
            try:
                for _ in range(5):
                    pdf_tools.render_pages(str(self.pdf), str(self.root / f'pages-{index}'), [1, 2], SETTINGS, 10)
                    pdf_tools.get_page_count(str(self.pdf))
            except Exception as exc:  # Collected and asserted below.
                errors.append(exc)

        threads = [threading.Thread(target=render, args=(index,)) for index in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertEqual(errors, [])


if __name__ == '__main__':
    unittest.main()
