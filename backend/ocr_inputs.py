"""Validation and normalization of OCR inputs (uploads, sizes, output names).

Every upload is untrusted. Its type is decided by its bytes, not its name: a
PDF must start with the %PDF- header and an image must decode with one of the
whitelisted Pillow formats, so no other Pillow plugin (TIFF, PSD, EPS, ...)
ever sees the data. Images are normalized before inference (EXIF rotation,
alpha composited onto white, 16-bit and float images scaled to 8 bits, every
mode converted to RGB, very large images downscaled) and handed to the model as
a fresh PNG.
"""
import hashlib
import os
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List

ALLOWED_IMAGE_FORMATS = ('PNG', 'JPEG', 'GIF', 'BMP', 'WEBP')
IMAGE_EXTENSIONS = frozenset({'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'})
PDF_EXTENSION = '.pdf'
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | {PDF_EXTENSION}
PDF_MAGIC = b'%PDF-'
PDF_HEADER_SEARCH_BYTES = 1024  # The PDF spec lets readers find the header within the first 1 KB.


class InputError(ValueError):
    """A request input the backend refuses; carries an error_code and an HTTP status."""

    def __init__(self, message, error_code='invalid_input', status=400):
        super().__init__(message)
        self.error_code = error_code
        self.status = status


# ---------------------------------------------------------------------------
# File type sniffing
# ---------------------------------------------------------------------------


def file_extension(filename):
    return os.path.splitext(str(filename or ''))[1].lower()


def has_pdf_header(path):
    with open(path, 'rb') as handle:
        return PDF_MAGIC in handle.read(PDF_HEADER_SEARCH_BYTES)


def _decompression_bomb_errors():
    """Pillow's own pixel-limit errors (the warning counts too when warnings are turned into errors)."""
    from PIL import Image
    return (Image.DecompressionBombError, Image.DecompressionBombWarning)


def too_many_pixels_error(max_pixels, width=None, height=None):
    limit = f'the limit is {max_pixels // 1_000_000} megapixels' if max_pixels else 'it is over the pixel limit'
    size = f'{width}x{height} pixels; ' if width and height else ''
    return InputError(f'The image is too large ({size}{limit}).', 'too_large', 413)


def sniff_image_format(path, max_pixels=None):
    """The Pillow format name if the file is a whitelisted image, else None (headers only).

    An image with more than max_pixels pixels is InputError('too_large', 413).
    So is one past Pillow's decompression-bomb limit (Image.MAX_IMAGE_PIXELS),
    which Pillow refuses while opening, before the size can be read: a few
    kilobytes of PNG can declare billions of pixels.
    """
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path, formats=ALLOWED_IMAGE_FORMATS) as image:
            image_format = image.format
            width, height = image.size
    except _decompression_bomb_errors() as exc:
        raise too_many_pixels_error(max_pixels) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None
    if max_pixels is not None and width * height > max_pixels:
        raise too_many_pixels_error(max_pixels, width, height)
    return image_format


def detect_input_kind(path, filename, max_pixels=None):
    """'pdf' or 'image' for an upload saved at path, decided by content.

    An unknown extension is refused outright; a missing extension is allowed
    and the content decides. A file whose content does not match its
    extension (an image named .pdf, a PDF named .png, a TIFF named .jpg) is
    refused, since it is either mislabeled or crafted. An image over
    max_pixels (read from its header, nothing is decoded) is 'too_large'.
    """
    extension = file_extension(filename)
    if extension and extension not in SUPPORTED_EXTENSIONS:
        raise InputError(
            f'Unsupported file type "{extension}". Supported: PDF, PNG, JPEG, GIF, BMP and WebP.',
            'unsupported_file')
    if os.path.getsize(path) == 0:
        raise InputError('The file is empty.', 'unsupported_file')
    is_pdf = has_pdf_header(path)
    if extension == PDF_EXTENSION or (not extension and is_pdf):
        if not is_pdf:
            raise InputError('The file is not a valid PDF (it has no %PDF- header).', 'pdf_invalid')
        return 'pdf'
    if sniff_image_format(path, max_pixels) is None:
        if is_pdf:
            raise InputError('The file is a PDF but its name does not end in .pdf.', 'unsupported_file')
        raise InputError('Unsupported or corrupt image. Supported: PNG, JPEG, GIF, BMP and WebP.',
                         'unsupported_file')
    return 'image'


# ---------------------------------------------------------------------------
# Image normalization
# ---------------------------------------------------------------------------


@dataclass
class NormalizedImage:
    path: str
    width: int
    height: int
    source_width: int
    source_height: int
    warnings: List[str] = field(default_factory=list)


def _scale_to_8bit(image):
    """Map 16-bit integer ('I;16*', 'I') and float ('F') images onto 0..255 by their real range."""
    from PIL import Image
    if image.mode.startswith('I;16'):
        image = image.convert('I')
    low, high = image.getextrema()
    if high <= low:
        return Image.new('L', image.size, 255 if high > 0 else 0)
    scale = 255.0 / (high - low)
    offset = -low * scale
    if image.mode == 'F':
        return image.point(lambda value: value * scale + offset).convert('L')
    return image.point(lambda value: value * scale + offset, 'F').convert('L')


def _composite_on_white(image):
    from PIL import Image
    rgba = image.convert('RGBA')
    background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    return background.convert('RGB')


def to_model_rgb(image):
    """RGB for the model: alpha composited onto white, high bit depth scaled, palettes expanded."""
    if image.mode in ('I', 'F') or image.mode.startswith('I;16'):
        image = _scale_to_8bit(image)
    if image.mode == 'P':
        image = image.convert('RGBA' if 'transparency' in image.info else 'RGB')
    elif image.mode in ('L', 'RGB') and 'transparency' in image.info:
        image = image.convert('RGBA')
    if image.mode in ('RGBA', 'LA', 'La', 'RGBa', 'PA'):
        return _composite_on_white(image)
    if image.mode != 'RGB':
        return image.convert('RGB')
    return image


def normalize_image(source_path, target_path, *, max_pixels, max_side):
    """Decode a whitelisted image, normalize it and save it as PNG at target_path."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(source_path, formats=ALLOWED_IMAGE_FORMATS) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise InputError('The image has no pixels.', 'unsupported_file')
            if width * height > max_pixels:
                raise too_many_pixels_error(max_pixels, width, height)
            image.seek(0)  # First frame of animated GIF/WebP.
            image.load()
            oriented = ImageOps.exif_transpose(image)
            rgb = to_model_rgb(oriented)
    except InputError:
        raise
    except _decompression_bomb_errors() as exc:
        raise too_many_pixels_error(max_pixels) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InputError(f'Unsupported or corrupt image: {exc}', 'unsupported_file') from exc

    warnings = []
    longest = max(rgb.size)
    if longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        warnings.append(f'The image was downscaled from {width}x{height} to {new_size[0]}x{new_size[1]} pixels.')
    rgb.save(target_path, format='PNG')
    return NormalizedImage(target_path, rgb.width, rgb.height, width, height, warnings)


# ---------------------------------------------------------------------------
# DeepSeek-OCR-2 view sizes
# ---------------------------------------------------------------------------

OCR2_VIEW_SIZES = (768, 1024)
OCR2_TILE_SIZE = 768
OCR2_GLOBAL_VIEW = 1024


@dataclass(frozen=True)
class OcrSizes:
    base_size: int
    image_size: int
    crop_mode: bool


def parse_bool(value, default):
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ('1', 'true', 'yes', 'on'):
        return True
    if text in ('0', 'false', 'no', 'off'):
        return False
    raise InputError(f'Invalid boolean value {value!r}.', 'invalid_parameter')


def parse_size(value, default, name):
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        number = int(str(value).strip())
    except ValueError:
        raise InputError(f'{name} must be a whole number, got {value!r}.', 'invalid_parameter') from None
    if not 64 <= number <= 8192:
        raise InputError(f'{name} must be between 64 and 8192, got {number}.', 'invalid_parameter')
    return number


def normalize_ocr2_sizes(base_size, image_size, crop_mode):
    """Coerce requested sizes to views the DeepSeek-OCR-2 encoder can encode.

    The encoder produces features only for 768 and 1024 pixel views, and
    upstream infer() tiles at 768 whatever image_size says. So:
    - crop on: a 1024 global view (768 if 768 or less was requested) plus
      768 tiles, i.e. image_size 768;
    - crop off: one 1024 view (a 768 view would be square-resized and distorted).
    Returns (OcrSizes, notes) where notes describe every change.
    """
    notes = []
    if crop_mode:
        applied = OcrSizes(768 if base_size <= 768 else OCR2_GLOBAL_VIEW, OCR2_TILE_SIZE, True)
    else:
        applied = OcrSizes(OCR2_GLOBAL_VIEW, OCR2_GLOBAL_VIEW, False)
    if applied.base_size != base_size:
        notes.append(f'base_size {base_size} -> {applied.base_size}')
    if applied.image_size != image_size:
        notes.append(f'image_size {image_size} -> {applied.image_size}')
    return applied, notes


# ---------------------------------------------------------------------------
# Output folder names
# ---------------------------------------------------------------------------

_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_WINDOWS_RESERVED = frozenset(
    ['CON', 'PRN', 'AUX', 'NUL'] + [f'COM{n}' for n in range(1, 10)] + [f'LPT{n}' for n in range(1, 10)]
)
OUTPUT_STEM_MAX_BYTES = 48


def safe_output_stem(filename, max_bytes=OUTPUT_STEM_MAX_BYTES):
    """A short, portable folder-name stem for an input file name.

    NFC-normalized, characters Windows forbids replaced with '_', at most
    max_bytes UTF-8 bytes (cut on a character boundary), no leading or
    trailing dots and spaces, never a reserved Windows device name, and an
    8-hex hash of the original name appended whenever anything had to
    change, so distinct inputs stay distinct. Falls back to 'file'.

    A stem that still contains a dot gets the hash too, so the folder name
    never ends in what looks like an extension: macOS treats a folder named
    'file_001_Invoice.app' (from 'Invoice.app.pdf') as an application.
    """
    # posixpath, not os.path: on Windows os.path reads 'a:' in 'a:b.png' as a
    # drive, so the same name would get another folder name there.
    base = posixpath.basename(str(filename or '').replace('\\', '/'))
    stem, _extension = posixpath.splitext(base)
    if stem == base and base.startswith('.') and '.' not in base[1:]:
        stem = ''  # '.png': only an extension.
    stem = unicodedata.normalize('NFC', stem)
    cleaned = _UNSAFE_NAME_CHARS.sub('_', stem)
    cleaned = cleaned.encode('utf-8')[:max_bytes].decode('utf-8', 'ignore').strip(' .')
    if cleaned.split('.')[0].upper() in _WINDOWS_RESERVED:
        cleaned = f'_{cleaned}'
    if not cleaned:
        return 'file'
    if cleaned != stem or '.' in cleaned:
        digest = hashlib.sha1(base.encode('utf-8', 'surrogatepass')).hexdigest()[:8]
        cleaned = f'{cleaned}_{digest}'
    return cleaned


def describe_path_error(exc):
    """A friendly message for path errors caused by long or unusual output names, else None."""
    import errno
    winerror = getattr(exc, 'winerror', None)
    if getattr(exc, 'errno', None) == errno.ENAMETOOLONG or winerror in (3, 206):
        return 'The file name is too long for the output folder.'
    return None


def clamp_int(value, low, high):
    return max(low, min(high, value))


def env_int(environ, name, default, low, high):
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return clamp_int(int(str(raw).strip()), low, high)
    except ValueError:
        return default


def optional_text(value):
    text = str(value).strip() if value is not None else ''
    return text or None
