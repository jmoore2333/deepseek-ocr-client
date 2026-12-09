"""PDF helpers built on pypdfium2.

PDFium is not thread-safe, and the backend serves requests on several threads
(OCR, queue, searchable PDF export), so every pypdfium2 call in the backend
runs under PDFIUM_LOCK: opening, counting, rendering, text inspection and
closing. Rendering a page is quick compared with inference, so the lock costs
little.
"""
import os
import threading
from dataclasses import dataclass
from typing import List

try:
    from .ocr_inputs import InputError
except ImportError:  # Run as a script: backend/ is on sys.path.
    from ocr_inputs import InputError

PDFIUM_LOCK = threading.RLock()


def _pdfium():
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError('PDF support requires pypdfium2. Please reinstall dependencies.') from exc
    return pdfium


def open_pdf(path):
    """Open a PDF with PDFium; the caller must hold PDFIUM_LOCK and close it."""
    pdfium = _pdfium()
    try:
        return pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        text = str(exc).lower()
        if 'password' in text:
            raise InputError('The PDF is password-protected. Remove the password and try again.',
                             'pdf_invalid') from exc
        raise InputError(f'The PDF could not be opened: {exc}', 'pdf_invalid') from exc


def get_page_count(path):
    """Page count of a PDF, validating that PDFium can open it (InputError otherwise)."""
    with PDFIUM_LOCK:
        document = open_pdf(path)
        try:
            count = len(document)
        finally:
            document.close()
    if count <= 0:
        raise InputError('The PDF has no pages.', 'pdf_invalid')
    return count


def parse_page_range(page_range_text, page_count):
    """'1-3,5,7-' -> sorted unique page numbers within 1..page_count (ValueError when invalid)."""
    if page_count <= 0:
        return []
    text = (page_range_text or '').strip()
    if not text:
        return list(range(1, page_count + 1))
    selected = set()
    for token in text.split(','):
        part = token.strip()
        if not part:
            continue
        if '-' in part:
            start_text, end_text = (value.strip() for value in part.split('-', 1))
            start = int(start_text) if start_text else 1
            end = int(end_text) if end_text else page_count
            if start > end:
                raise ValueError(f'Invalid page range token: "{part}"')
            for page_number in range(start, end + 1):
                if page_number < 1 or page_number > page_count:
                    raise ValueError(f'Page {page_number} is out of range (1-{page_count})')
                selected.add(page_number)
        else:
            page_number = int(part)
            if page_number < 1 or page_number > page_count:
                raise ValueError(f'Page {page_number} is out of range (1-{page_count})')
            selected.add(page_number)
    if not selected:
        raise ValueError('No pages selected from page range.')
    return sorted(selected)


def validate_page_range_syntax(page_range_text):
    """Reject malformed page ranges before any PDF work is queued (ValueError)."""
    text = (page_range_text or '').strip()
    if not text:
        return
    for token in text.split(','):
        part = token.strip()
        if not part:
            continue
        if '-' in part:
            start_text, end_text = (value.strip() for value in part.split('-', 1))
            if not start_text and not end_text:
                raise ValueError(f'Invalid page range token: "{part}"')
            if start_text and (not start_text.isdigit() or int(start_text) < 1):
                raise ValueError(f'Invalid page number: "{start_text}"')
            if end_text and (not end_text.isdigit() or int(end_text) < 1):
                raise ValueError(f'Invalid page number: "{end_text}"')
            if start_text and end_text and int(start_text) > int(end_text):
                raise ValueError(f'Invalid page range token: "{part}"')
        elif not part.isdigit() or int(part) < 1:
            raise ValueError(f'Invalid page number: "{part}"')


@dataclass
class RenderSettings:
    dpi: float
    min_long_side: int
    max_long_side: int


@dataclass
class RenderedPage:
    number: int
    path: str
    width: int
    height: int


def render_scale_for(page_width_pt, page_height_pt, settings):
    """Scale (pixels per point) giving settings.dpi, kept within the long-side bounds."""
    scale = settings.dpi / 72.0
    longest = max(page_width_pt, page_height_pt)
    if longest <= 0:
        return scale
    if longest * scale > settings.max_long_side:
        scale = settings.max_long_side / longest
    if longest * scale < settings.min_long_side:
        scale = settings.min_long_side / longest
    return scale


def render_pages(pdf_path, output_dir, page_numbers, settings, max_pages):
    """Render the given 1-based pages to PNG files in output_dir."""
    if len(page_numbers) > max_pages:
        raise InputError(
            f'The PDF selection has {len(page_numbers)} pages; the limit is {max_pages}. '
            'Choose a page range.', 'too_large', 413)
    os.makedirs(output_dir, exist_ok=True)
    rendered: List[RenderedPage] = []
    for page_number in page_numbers:
        with PDFIUM_LOCK:
            document = open_pdf(pdf_path)
            try:
                page = document[page_number - 1]
                try:
                    width_pt, height_pt = page.get_size()
                    bitmap = page.render(scale=render_scale_for(width_pt, height_pt, settings))
                    try:
                        # A copy: the bitmap's buffer must not outlive the lock.
                        image = bitmap.to_pil().convert('RGB')
                    finally:
                        bitmap.close()
                finally:
                    page.close()
            finally:
                document.close()
        path = os.path.join(output_dir, f'page_{page_number:04d}.png')
        image.save(path, format='PNG')
        rendered.append(RenderedPage(page_number, path, image.width, image.height))
    if not rendered:
        raise InputError('The PDF does not contain any renderable pages.', 'pdf_invalid')
    return rendered
