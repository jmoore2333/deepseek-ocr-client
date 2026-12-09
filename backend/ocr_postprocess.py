"""Post-processing of DeepSeek-OCR-2 output, shared by the torch and MLX runtimes.

The model answers grounding prompts with blocks like

    <|ref|>title<|/ref|><|det|>[[78, 32, 912, 80]]<|/det|>
    # Annual report

where the box coordinates are normalized to 0-999. Upstream's own
post-processing (infer(save_results=True)) eval()s that output and drops the
text of 'OCR this image' results, so the backend never runs it: inference
always uses save_results=False and this module turns the raw text into the
result instead.

The patterns are strict on purpose: a block's label cannot cross a special
token or a line break and the box list may only contain numbers, so one
malformed block never swallows the real text around it. Leftover fragments
(a label without boxes, boxes without a label, a lone token, a block cut off
by the token limit) are removed one at a time. Coordinates are parsed as
integers, never evaluated.
"""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

COORDINATE_SCALE = 999  # Box coordinates are normalized to 0..999.
END_OF_SENTENCE = '<｜end▁of▁sentence｜>'
GROUNDING_TOKENS = ('<|ref|>', '<|/ref|>', '<|det|>', '<|/det|>')
DOCUMENT_PROMPT_TYPE = 'document'
OCR_PROMPT_TYPE = 'ocr'
GROUNDING_PROMPT_TYPES = frozenset({DOCUMENT_PROMPT_TYPE, OCR_PROMPT_TYPE})
FIGURE_LABELS = frozenset({'image'})

# Label: any characters on one line that do not start a special token.
_LABEL = r'((?:(?!<\|).)*?)'
_BOX_LIST = r'(\[\s*\[[0-9,\s\[\]]*\]\s*\])'
GROUNDING_BLOCK_PATTERN = re.compile(
    r'<\|ref\|>' + _LABEL + r'<\|/ref\|>[ \t]*<\|det\|>[ \t]*' + _BOX_LIST + r'[ \t]*<\|/det\|>'
)
BOX_PATTERN = re.compile(r'\[\s*(\d{1,6})\s*,\s*(\d{1,6})\s*,\s*(\d{1,6})\s*,\s*(\d{1,6})\s*\]')
_REF_WITHOUT_BOXES = re.compile(r'<\|ref\|>' + _LABEL + r'<\|/ref\|>')
_BOXES_WITHOUT_REF = re.compile(r'<\|det\|>[^<\n]*<\|/det\|>')
_LONE_TOKEN = re.compile(r'<\|/?(?:ref|det)\|>')
_BLANK_RUNS = re.compile(r'\n{3,}')


@dataclass
class GroundingBlock:
    label: str
    boxes: List[List[int]]
    start: int
    end: int


@dataclass
class PostProcessResult:
    text: str
    raw_tokens: Optional[str]
    blocks: List[GroundingBlock] = field(default_factory=list)
    figures: List[str] = field(default_factory=list)  # Paths relative to the output folder.


def contains_grounding_tokens(text):
    return bool(text) and any(token in text for token in GROUNDING_TOKENS)


def parse_boxes(box_text):
    """Numeric boxes from a '[[x1, y1, x2, y2], ...]' list, clamped to the 0..999 grid."""
    boxes = []
    for match in BOX_PATTERN.finditer(box_text or ''):
        x1, y1, x2, y2 = (min(COORDINATE_SCALE, int(value)) for value in match.groups())
        boxes.append([x1, y1, x2, y2])
    return boxes


def parse_grounding_blocks(text):
    blocks = []
    for match in GROUNDING_BLOCK_PATTERN.finditer(text or ''):
        blocks.append(GroundingBlock(
            label=match.group(1).strip(),
            boxes=parse_boxes(match.group(2)),
            start=match.start(),
            end=match.end(),
        ))
    return blocks


def strip_end_of_sentence(text):
    text = text or ''
    while text.rstrip().endswith(END_OF_SENTENCE):
        text = text.rstrip()[:-len(END_OF_SENTENCE)]
    return text


def _strip_partial_trailing_token(text):
    """Drop a special token cut off at the very end ('<|re', '<|/de', ...)."""
    stripped = text.rstrip()
    for token in GROUNDING_TOKENS:
        for length in range(len(token) - 1, 1, -1):
            if stripped.endswith(token[:length]):
                return stripped[:-length]
    return text


def _strip_trailing_open_block(text):
    """Drop a block the token limit cut off: the last opening token on the last line without its closing token."""
    tail_start = text.rfind('\n') + 1
    tail = text[tail_start:]
    position = max(tail.rfind('<|ref|>'), tail.rfind('<|det|>'))
    if position < 0:
        return text
    closing = '<|/ref|>' if tail.startswith('<|ref|>', position) else '<|/det|>'
    if closing in tail[position:]:
        return text
    return text[:tail_start + position]


def remove_stray_fragments(text, *, truncated=False, keep_ref_labels=False):
    """Remove grounding fragments left after the complete blocks were handled.

    Each fragment is removed on its own, so text between two broken blocks
    survives. With keep_ref_labels, a label without boxes keeps its text
    (in 'OCR this image' output the label IS the recognized text).
    """
    if truncated:
        text = _strip_trailing_open_block(_strip_partial_trailing_token(text))
    text = _REF_WITHOUT_BOXES.sub(lambda match: match.group(1) if keep_ref_labels else '', text)
    text = _BOXES_WITHOUT_REF.sub('', text)
    text = _LONE_TOKEN.sub('', text)
    return text


def _tidy(text):
    lines = [line.rstrip() for line in text.split('\n')]
    return _BLANK_RUNS.sub('\n\n', '\n'.join(lines)).strip()


def box_to_pixels(box, width, height):
    x1, y1, x2, y2 = box
    left = int(x1 / COORDINATE_SCALE * width)
    top = int(y1 / COORDINATE_SCALE * height)
    right = int(x2 / COORDINATE_SCALE * width)
    bottom = int(y2 / COORDINATE_SCALE * height)
    left, right = max(0, min(left, width)), max(0, min(right, width))
    top, bottom = max(0, min(top, height)), max(0, min(bottom, height))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _save_figure(image, box, images_dir, name):
    pixels = box_to_pixels(box, image.width, image.height)
    if pixels is None:
        return False
    os.makedirs(images_dir, exist_ok=True)
    crop = image.crop(pixels)
    if crop.mode not in ('RGB', 'L'):
        crop = crop.convert('RGB')
    crop.save(os.path.join(images_dir, name), format='JPEG', quality=92)
    return True


def postprocess_output(prompt_type, raw_text, *, image=None, output_dir=None,
                       figure_prefix='', truncated=False):
    """Turn raw model output into the result text.

    prompt_type 'document': grounding blocks are removed and their content
    kept; 'image' blocks become figure crops saved as
    <output_dir>/images/<figure_prefix><n>.jpg (when an image and an output
    folder are given) and linked as ![](images/<name>).
    prompt_type 'ocr': the text is built from the blocks' labels, one per line.
    Other prompt types have no grounding; stray tokens are still removed.
    """
    normalized_type = str(prompt_type or '').strip().lower()
    text = strip_end_of_sentence(raw_text or '')
    raw_tokens = text if contains_grounding_tokens(text) else None
    blocks = parse_grounding_blocks(text)
    figures = []

    if normalized_type == OCR_PROMPT_TYPE:
        lines = [block.label for block in blocks if block.label]
        if lines:
            cleaned = '\n'.join(lines)
        else:
            cleaned = remove_stray_fragments(text, truncated=truncated, keep_ref_labels=True)
        return PostProcessResult(_tidy(cleaned), raw_tokens, blocks, figures)

    pieces = []
    cursor = 0
    images_dir = os.path.join(output_dir, 'images') if output_dir else None
    for block in blocks:
        pieces.append(text[cursor:block.start])
        cursor = block.end
        if normalized_type != DOCUMENT_PROMPT_TYPE or block.label.lower() not in FIGURE_LABELS:
            continue
        if image is None or images_dir is None:
            continue
        for box in block.boxes:
            name = f'{figure_prefix}{len(figures)}.jpg'
            if _save_figure(image, box, images_dir, name):
                figures.append(f'images/{name}')
                pieces.append(f'\n![](images/{name})\n')
    pieces.append(text[cursor:])
    cleaned = remove_stray_fragments(''.join(pieces), truncated=truncated)
    if normalized_type == DOCUMENT_PROMPT_TYPE and blocks:
        cleaned = cleaned.replace('\\coloneqq', ':=').replace('\\eqqcolon', '=:')
    return PostProcessResult(_tidy(cleaned), raw_tokens, blocks, figures)


def result_filename(prompt_type):
    return 'result.mmd' if str(prompt_type or '').strip().lower() == DOCUMENT_PROMPT_TYPE else 'result.txt'


def combine_page_texts(page_texts, prompt_type, page_labels):
    """One result for a multi-page PDF: '## Page N' sections (document) or '--- Page N ---'."""
    chunks = []
    for index, page_text in enumerate(page_texts):
        label = page_labels[index] if index < len(page_labels) else index + 1
        cleaned = (page_text or '').strip()
        if str(prompt_type or '').strip().lower() == DOCUMENT_PROMPT_TYPE:
            chunks.append(f'## Page {label}\n\n{cleaned or "(No text extracted)"}')
        else:
            chunks.append(f'--- Page {label} ---\n{cleaned}')
    return '\n\n'.join(chunks).strip()


def combine_page_raw_tokens(page_raw_tokens, page_labels):
    if not any(page_raw_tokens):
        return None
    chunks = []
    for index, raw in enumerate(page_raw_tokens):
        label = page_labels[index] if index < len(page_labels) else index + 1
        chunks.append(f'--- Page {label} ---\n{(raw or "").strip()}')
    return '\n\n'.join(chunks).strip()


def clear_result_files(output_dir):
    """Remove the files a previous result left in output_dir (results and figure crops)."""
    for name in ('result.txt', 'result.mmd', 'raw_tokens.txt', 'result_with_boxes.jpg'):
        target = os.path.join(output_dir, name)
        if os.path.isfile(target) and not os.path.islink(target):
            os.remove(target)
    images_dir = os.path.join(output_dir, 'images')
    if os.path.isdir(images_dir) and not os.path.islink(images_dir):
        for entry in os.scandir(images_dir):
            if entry.is_file(follow_symlinks=False):
                os.remove(entry.path)


def write_result_files(output_dir, prompt_type, text, raw_tokens=None):
    """Write the result text (and the raw grounding tokens) into output_dir; returns the file names."""
    os.makedirs(output_dir, exist_ok=True)
    written = []
    name = result_filename(prompt_type)
    with open(os.path.join(output_dir, name), 'w', encoding='utf-8') as handle:
        handle.write(text or '')
    written.append(name)
    if raw_tokens and str(prompt_type or '').strip().lower() in GROUNDING_PROMPT_TYPES:
        with open(os.path.join(output_dir, 'raw_tokens.txt'), 'w', encoding='utf-8') as handle:
            handle.write(raw_tokens)
        written.append('raw_tokens.txt')
    return written
