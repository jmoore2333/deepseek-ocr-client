"""Small input files for backend tests: images in edge-case modes and PDFs with or without text."""
import functools
import io

from PIL import Image, ImageDraw

BOMB_SIZE = (15000, 15000)  # 225 megapixels: past twice the backend's 100 MP default, Pillow's own bomb limit.


def png_bytes(size=(64, 32), color='white', mode='RGB'):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format='PNG')
    return buffer.getvalue()


@functools.lru_cache(maxsize=1)
def bomb_png_bytes():
    """A decompression bomb: a 1-bit PNG of about 60 KB that declares 225 million pixels."""
    return png_bytes(BOMB_SIZE, color=1, mode='1')


def text_image(text='HELLO', size=(600, 200), font_size=64):
    """White image with large black text (for Tesseract)."""
    from PIL import ImageFont
    image = Image.new('RGB', size, 'white')
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 has no sized default font.
        font = ImageFont.load_default()
    draw.text((40, size[1] // 3), text, fill='black', font=font)
    return image


def raster_pdf_bytes(pages=2, size=(300, 200)):
    """A PDF whose pages are images only (no text layer)."""
    images = [Image.new('RGB', size, (255, 255, 255 - 40 * index)) for index in range(pages)]
    buffer = io.BytesIO()
    images[0].save(buffer, format='PDF', save_all=True, append_images=images[1:], resolution=72)
    return buffer.getvalue()


def text_pdf_bytes(page_texts, width=300, height=200):
    """A PDF with one line of Helvetica text per page (a real text layer)."""
    objects = []
    page_count = len(page_texts)
    kids = ' '.join(f'{4 + 2 * index} 0 R' for index in range(page_count))
    objects.append('<< /Type /Catalog /Pages 2 0 R >>')
    objects.append(f'<< /Type /Pages /Kids [{kids}] /Count {page_count} >>')
    objects.append('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    for index, text in enumerate(page_texts):
        content = f'BT /F1 18 Tf 20 {height // 2} Td ({text}) Tj ET'
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] '
                       f'/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * index} 0 R >>')
        objects.append(f'<< /Length {len(content)} >>\nstream\n{content}\nendstream')
    output = io.BytesIO()
    output.write(b'%PDF-1.4\n')
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(output.tell())
        output.write(f'{number} 0 obj\n{body}\nendobj\n'.encode('latin-1'))
    xref = output.tell()
    output.write(f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'.encode('latin-1'))
    for offset in offsets:
        output.write(f'{offset:010d} 00000 n \n'.encode('latin-1'))
    output.write(f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode('latin-1'))
    return output.getvalue()


def encrypted_pdf_bytes(password='secret'):
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(raster_pdf_bytes(1))).pages:
        writer.add_page(page)
    writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
