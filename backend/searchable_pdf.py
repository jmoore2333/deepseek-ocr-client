"""Searchable PDF export: a Tesseract text layer merged onto the original pages.

The original pages are kept as they are (vector text, images and quality
untouched). Each page without a text layer is rendered once, Tesseract turns
that image into an invisible-text-only PDF page (textonly_pdf=1), and the
invisible text is placed over the original page with a transform that maps the
rendered page frame back to the page's own coordinates (crop box and /Rotate
included). Pages that already contain text are copied unchanged.
"""
import os
import platform
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from typing import List, Optional

try:
    from .ocr_inputs import InputError, has_pdf_header
    from .pdf_tools import PDFIUM_LOCK, open_pdf
except ImportError:  # Run as a script: backend/ is on sys.path.
    from ocr_inputs import InputError, has_pdf_header
    from pdf_tools import PDFIUM_LOCK, open_pdf

LANGUAGE_SPEC = re.compile(r'^[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*$')
DEFAULT_LANGUAGE = 'eng'
TESSERACT_TIMEOUT_SECONDS = 300


class SearchablePdfError(Exception):
    """Export failure with an error_code from the /searchable_pdf contract."""

    def __init__(self, error_code, message, status=400):
        super().__init__(message)
        self.error_code = error_code
        self.status = status


# ---------------------------------------------------------------------------
# Tesseract discovery
# ---------------------------------------------------------------------------


def candidate_tesseract_paths(environ=os.environ, system=None):
    system = system or platform.system()
    candidates = []
    for name in ('TESSERACT_CMD', 'TESSERACT_PATH'):
        if environ.get(name):
            candidates.append(environ[name])
    found = shutil.which('tesseract')
    if found:
        candidates.append(found)
    if system == 'Windows':
        for base in (environ.get('ProgramFiles'), environ.get('ProgramFiles(x86)'),
                     os.path.join(environ['LOCALAPPDATA'], 'Programs') if environ.get('LOCALAPPDATA') else None):
            if base:
                candidates.append(os.path.join(base, 'Tesseract-OCR', 'tesseract.exe'))
    else:
        candidates.extend(['/opt/homebrew/bin/tesseract', '/usr/local/bin/tesseract', '/usr/bin/tesseract'])
    return candidates


def find_tesseract(environ=os.environ, system=None):
    seen = set()
    for candidate in candidate_tesseract_paths(environ, system):
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def install_hint(system=None):
    system = system or platform.system()
    if system == 'Darwin':
        return 'Install Tesseract with Homebrew: brew install tesseract (more languages: brew install tesseract-lang).'
    if system == 'Windows':
        return ('Install Tesseract from the UB Mannheim installer (github.com/UB-Mannheim/tesseract/wiki) into its '
                'default folder, or set TESSERACT_CMD to the full path of tesseract.exe.')
    return ('Install Tesseract with your package manager, for example: sudo apt install tesseract-ocr '
            '(more languages: tesseract-ocr-<code>, such as tesseract-ocr-deu).')


def language_hint(missing, system=None):
    system = system or platform.system()
    names = ', '.join(missing)
    if system == 'Darwin':
        return f'Install the language data for {names}: brew install tesseract-lang.'
    if system == 'Windows':
        return f'Run the Tesseract installer again and select the language data for {names}.'
    return f'Install the language data for {names}, for example: sudo apt install tesseract-ocr-{missing[0]}.'


def _run_quiet(command, timeout=20):
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False,
                          creationflags=creationflags)


def _decode(data):
    return (data or b'').decode('utf-8', 'replace')


_capability_cache = {}
_capability_lock = threading.Lock()


@dataclass
class TesseractInfo:
    path: str
    version: Optional[str]
    languages: List[str] = field(default_factory=list)


def tesseract_info(path):
    """Version and installed languages of a Tesseract binary, cached until the binary changes."""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        key = (path, None)
    with _capability_lock:
        cached = _capability_cache.get(key)
    if cached:
        return cached
    version = None
    languages = []
    try:
        result = _run_quiet([path, '--version'])
        text = _decode(result.stdout) + _decode(result.stderr)
        match = re.search(r'tesseract\s+v?([0-9][^\s]*)', text, re.IGNORECASE)
        version = match.group(1) if match else None
        result = _run_quiet([path, '--list-langs'])
        lines = (_decode(result.stdout) + '\n' + _decode(result.stderr)).splitlines()
        languages = sorted({line.strip() for line in lines
                            if line.strip() and not line.lower().startswith('list of') and ' ' not in line.strip()})
    except (OSError, subprocess.SubprocessError):
        pass
    info = TesseractInfo(path, version, languages)
    with _capability_lock:
        _capability_cache[key] = info
    return info


def default_language(environ=os.environ):
    value = (environ.get('DEEPSEEK_OCR_TESSERACT_LANG') or '').strip()
    return value if value and LANGUAGE_SPEC.match(value) else DEFAULT_LANGUAGE


def capabilities(environ=os.environ, system=None):
    path = find_tesseract(environ, system)
    info = tesseract_info(path) if path else None
    return {
        'tesseract_available': info is not None,
        'tesseract_version': info.version if info else None,
        'tesseract_path': path,
        'languages': [name for name in info.languages if name != 'osd'] if info else [],
        'default_language': default_language(environ),
        'install_hint': None if info else install_hint(system),
    }


def validate_language(spec, info, system=None):
    spec = (spec or '').strip()
    if not LANGUAGE_SPEC.match(spec):
        raise SearchablePdfError('language_missing', f'Invalid Tesseract language {spec!r}; use codes such as '
                                                     '"eng" or "eng+deu".')
    if info.languages:
        missing = [code for code in spec.split('+') if code not in info.languages]
        if missing:
            raise SearchablePdfError('language_missing',
                                     f'Tesseract has no language data for {", ".join(missing)}. '
                                     + language_hint(missing, system))
    return spec


# ---------------------------------------------------------------------------
# Page geometry
# ---------------------------------------------------------------------------


def text_layer_transform(crop_box, rotation, layer_width, layer_height):
    """Matrix (a, b, c, d, e, f) mapping the rendered (displayed) page frame onto the page's user space.

    crop_box: (x0, y0, x1, y1) of the original page; rotation: its /Rotate;
    layer_width/height: size of Tesseract's page, which covers the displayed page.
    """
    x0, y0, x1, y1 = (float(value) for value in crop_box)
    width, height = x1 - x0, y1 - y0
    rotation = int(rotation or 0) % 360
    if rotation == 90:
        return (0.0, height / layer_width, -width / layer_height, 0.0, x1, y0)
    if rotation == 180:
        return (-width / layer_width, 0.0, 0.0, -height / layer_height, x1, y1)
    if rotation == 270:
        return (0.0, -height / layer_width, width / layer_height, 0.0, x0, y1)
    return (width / layer_width, 0.0, 0.0, height / layer_height, x0, y0)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


@dataclass
class ExportResult:
    pages: int
    pages_with_new_text: List[int]
    pages_skipped_existing_text: List[int]
    language: str


def _normalize_page_labels(page_labels, page_count):
    labels = []
    for label in page_labels or []:
        try:
            number = int(label)
        except (TypeError, ValueError):
            raise SearchablePdfError('pdf_invalid', f'Invalid page number {label!r}.') from None
        if number < 1 or number > page_count:
            raise SearchablePdfError('pdf_invalid', f'Page {number} is outside the PDF (1-{page_count}).')
        labels.append(number)
    return labels or list(range(1, page_count + 1))


def _inspect_and_render_page(source_path, number, work_dir, dpi, max_pixels):
    """(has_text, image_path or None, image_dpi) for one page. Holds the PDFium lock while it reads the page."""
    image = None
    scale = dpi / 72.0
    with PDFIUM_LOCK:
        document = open_pdf(source_path)
        try:
            page = document[number - 1]
            try:
                textpage = page.get_textpage()
                try:
                    has_text = bool(textpage.get_text_range().strip())
                finally:
                    textpage.close()
                if not has_text:
                    width_pt, height_pt = page.get_size()
                    pixels = width_pt * height_pt * scale * scale
                    if pixels > max_pixels:
                        scale *= (max_pixels / pixels) ** 0.5
                    bitmap = page.render(scale=scale)
                    try:
                        image = bitmap.to_pil().convert('RGB')  # A copy: the bitmap is freed under the lock.
                    finally:
                        bitmap.close()
            finally:
                page.close()
        finally:
            document.close()
    image_path = None
    image_dpi = max(1, round(scale * 72))
    if image is not None:
        image_path = os.path.join(work_dir, f'page-{number:05d}.png')
        image.save(image_path, format='PNG', dpi=(image_dpi, image_dpi))
        image.close()
    return has_text, image_path, image_dpi


def _remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _run_tesseract(tesseract_path, work_dir, image_path, language, dpi, psm):
    image_name = os.path.basename(image_path)
    output_base = os.path.splitext(image_name)[0]
    command = [tesseract_path, image_name, output_base, '-l', language, '--dpi', str(dpi)]
    if psm:
        command += ['--psm', str(psm)]
    command += ['-c', 'textonly_pdf=1', 'pdf']
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    try:
        result = subprocess.run(command, cwd=work_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=TESSERACT_TIMEOUT_SECONDS, check=False, creationflags=creationflags)
    except subprocess.TimeoutExpired as exc:
        raise SearchablePdfError('tesseract_failed', 'Tesseract took too long on a page.', 500) from exc
    output_path = os.path.join(work_dir, output_base + '.pdf')
    if result.returncode != 0 or not os.path.isfile(output_path):
        detail = (_decode(result.stderr) or _decode(result.stdout)).strip()[-500:]
        raise SearchablePdfError('tesseract_failed', f'Tesseract failed: {detail or "no output"}', 500)
    return output_path


def create_searchable_pdf(source_path, output_path, *, work_dir, language, page_labels=None, dpi=300,
                          psm=None, max_pages=500, max_pixels=40_000_000, environ=os.environ, system=None):
    """Write a copy of the selected pages of source_path with an invisible text layer to output_path."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.errors import PdfReadError, PyPdfError

    tesseract_path = find_tesseract(environ, system)
    if not tesseract_path:
        raise SearchablePdfError('tesseract_missing', 'Searchable PDF export needs Tesseract OCR. '
                                 + install_hint(system), 503)
    info = tesseract_info(tesseract_path)
    language = validate_language(language or default_language(environ), info, system)

    if not has_pdf_header(source_path):
        raise SearchablePdfError('pdf_invalid', 'The file is not a PDF.')
    try:
        reader = PdfReader(source_path, strict=False)
        if reader.is_encrypted and not reader.decrypt(''):
            raise SearchablePdfError('pdf_invalid', 'The PDF is password-protected. Remove the password and try '
                                                    'again.')
        page_count = len(reader.pages)
    except SearchablePdfError:
        raise
    except (PdfReadError, ValueError, OSError, KeyError) as exc:
        raise SearchablePdfError('pdf_invalid', f'The PDF could not be read: {exc}') from exc
    labels = _normalize_page_labels(page_labels, page_count)
    if len(labels) > max_pages:
        raise SearchablePdfError('too_large', f'The PDF has {len(labels)} pages to process; the limit is '
                                              f'{max_pages}.', 413)

    # A file pypdf could open can still have pages it cannot use (a page box that is not four numbers).
    unreadable = (PdfReadError, PyPdfError, ValueError, KeyError)
    try:
        if labels == list(range(1, page_count + 1)):
            writer = PdfWriter(clone_from=reader)
            target_pages = list(writer.pages)
        else:
            writer = PdfWriter()
            target_pages = [writer.add_page(reader.pages[number - 1]) for number in labels]
    except unreadable as exc:
        raise SearchablePdfError('pdf_invalid', f'The PDF could not be read: {exc}') from exc

    # One page at a time: render, read with Tesseract, then delete the render, so the scratch folder holds
    # one page image (about 8 MB for a letter page at 300 dpi), not one for every page.
    added, skipped = [], []
    for number, target in zip(labels, target_pages):
        try:
            has_text, image_path, image_dpi = _inspect_and_render_page(source_path, number, work_dir, dpi,
                                                                       max_pixels)
        except InputError as exc:
            raise SearchablePdfError('pdf_invalid', str(exc)) from exc
        if has_text or image_path is None:
            skipped.append(number)
            continue
        try:
            layer_path = _run_tesseract(tesseract_path, work_dir, image_path, language, image_dpi, psm)
        finally:
            _remove_quietly(image_path)
        layer_page = PdfReader(layer_path).pages[0]  # pypdf reads the whole (small) file into memory.
        _remove_quietly(layer_path)
        layer_width = float(layer_page.mediabox.width)
        layer_height = float(layer_page.mediabox.height)
        try:
            box = target.cropbox
            matrix = text_layer_transform((box.left, box.bottom, box.right, box.top), target.rotation,
                                          layer_width, layer_height)
            target.merge_transformed_page(layer_page, Transformation(matrix), over=True, expand=False)
        except unreadable as exc:
            raise SearchablePdfError('pdf_invalid', f'Page {number} of the PDF could not be read: {exc}') from exc
        added.append(number)

    with open(output_path, 'wb') as handle:
        writer.write(handle)
    return ExportResult(len(labels), added, skipped, language)
