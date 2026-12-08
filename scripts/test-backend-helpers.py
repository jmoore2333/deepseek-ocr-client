#!/usr/bin/env python3
"""Focused regression tests for backend helper behavior."""

import unittest
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tests" / "backend"))

# Points the backend's data, model cache, discovery file and API token at a
# throwaway directory before ocr_server reads them at import time.
from isolated_backend import ocr_server  # noqa: E402
from backend import ocr_postprocess, searchable_pdf  # noqa: E402


MULTI_BOX_TOKEN_TEXT = (
    "Before\n"
    "<|ref|>Important Safeguards<|/ref|>"
    "<|det|>[[78, 321, 465, 349], [532, 134, 888, 172]]<|/det|>\n"
    "After"
)


class GroundingOutputTests(unittest.TestCase):
    def test_document_output_strips_grounding_tokens_with_multiple_boxes(self):
        result = ocr_postprocess.postprocess_output("document", MULTI_BOX_TOKEN_TEXT)

        self.assertEqual(result.raw_tokens, MULTI_BOX_TOKEN_TEXT)
        self.assertEqual(result.text, "Before\n\nAfter")
        self.assertNotIn("<|ref|>", result.text)
        self.assertNotIn("<|det|>", result.text)

    def test_ocr_output_extracts_ref_text_from_multiple_box_grounding_token(self):
        result = ocr_postprocess.postprocess_output("ocr", MULTI_BOX_TOKEN_TEXT)

        self.assertEqual(result.raw_tokens, MULTI_BOX_TOKEN_TEXT)
        self.assertEqual(result.text, "Important Safeguards")

    def test_backend_prompts_use_the_shared_post_processor(self):
        self.assertIs(ocr_server.ocr_postprocess, ocr_postprocess)
        self.assertIn("<|grounding|>", ocr_server.PROMPTS["document"])
        self.assertIn("<|grounding|>", ocr_server.PROMPTS["ocr"])


def make_text_image(text="MOSCOW"):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (600, 300), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    if font_path.exists():
        font = ImageFont.truetype(str(font_path), 48)
    else:
        try:
            font = ImageFont.load_default(size=48)
        except TypeError:
            font = ImageFont.load_default()
    draw.text((330, 205), text, fill="black", font=font)
    return image


def word_boxes(pdftotext, pdf_path, bbox_path):
    subprocess.run([pdftotext, "-bbox", str(pdf_path), str(bbox_path)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Our own pdftotext output for a file we just generated, so plain ElementTree is fine.
    root = ET.parse(bbox_path).getroot()
    namespace = {"x": "http://www.w3.org/1999/xhtml"}
    page = root.find(".//x:page", namespace)
    words = {"".join(word.itertext()).upper(): {key: float(value) for key, value in word.attrib.items()}
             for word in root.findall(".//x:word", namespace)}
    return page, words


@unittest.skipUnless(searchable_pdf.find_tesseract(), "Tesseract is not installed")
class SearchablePdfTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_dir, True)

    def export(self, source_pdf, name):
        output_pdf = self.tmp_dir / f"{name}-searchable.pdf"
        work_dir = self.tmp_dir / f"{name}-work"
        work_dir.mkdir()
        searchable_pdf.create_searchable_pdf(str(source_pdf), str(output_pdf), work_dir=str(work_dir),
                                             language="eng", dpi=200, psm=6)
        return output_pdf

    def test_create_searchable_pdf_adds_positioned_text_layer(self):
        from pypdf import PdfReader

        source_pdf = self.tmp_dir / "source.pdf"
        make_text_image().save(source_pdf, "PDF", resolution=150)
        output_pdf = self.export(source_pdf, "plain")

        reader = PdfReader(str(output_pdf))
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("MOSCOW", extracted.upper())

        pdftotext = shutil.which("pdftotext")
        if not pdftotext:
            return
        page, words = word_boxes(pdftotext, output_pdf, self.tmp_dir / "bbox.html")
        moscow = next(box for word, box in words.items() if "MOSCOW" in word)
        self.assertGreater(moscow["xMin"], float(page.attrib["width"]) * 0.45)
        self.assertGreater(moscow["yMin"], float(page.attrib["height"]) * 0.55)

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext (poppler) is not installed")
    def test_text_layer_follows_page_rotation(self):
        """Whatever the page's /Rotate, the word lands where it is displayed."""
        from pypdf import PdfReader, PdfWriter

        image = make_text_image()
        positions = {}
        for rotation in (0, 90, 180, 270):
            # Store the content turned the other way, so that /Rotate shows it upright.
            source_pdf = self.tmp_dir / f"stored-{rotation}.pdf"
            image.rotate(rotation, expand=True).save(source_pdf, "PDF", resolution=150)
            writer = PdfWriter()
            page = writer.add_page(PdfReader(str(source_pdf)).pages[0])
            if rotation:
                page.rotate(rotation)
            rotated_pdf = self.tmp_dir / f"rotated-{rotation}.pdf"
            with open(rotated_pdf, "wb") as handle:
                writer.write(handle)
            output_pdf = self.export(rotated_pdf, f"rotated-{rotation}")
            _page, words = word_boxes(shutil.which("pdftotext"), output_pdf, self.tmp_dir / f"bbox-{rotation}.html")
            box = next(box for word, box in words.items() if "MOSCOW" in word)
            positions[rotation] = tuple(round(box[key]) for key in ("xMin", "yMin", "xMax", "yMax"))
            self.assertLess(output_pdf.stat().st_size, rotated_pdf.stat().st_size * 3)
        reference = positions[0]
        for rotation, position in positions.items():
            with self.subTest(rotation=rotation):
                for actual, expected in zip(position, reference):
                    self.assertAlmostEqual(actual, expected, delta=4)


if __name__ == "__main__":
    unittest.main()
