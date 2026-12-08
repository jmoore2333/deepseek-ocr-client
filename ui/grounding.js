// DeepSeek grounding tokens (<|ref|>text<|/ref|><|det|>[[x1,y1,x2,y2], ...]<|/det|>)
// for overlays and live previews (classic script: window.OcrUi.grounding;
// CommonJS for unit tests).
//
// The pattern is strict like the backend's post-processor: a ref's text never
// crosses a <|ref|>/<|det|> boundary or a line break, so one malformed block
// cannot swallow the text after it, and text may contain '<'. Every
// [x1,y1,x2,y2] group of a ref is a box. For the 'ocr' prompt type every ref
// is text: the layout-type filter applies to the other prompt types only.
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi = root.OcrUi || {};
    root.OcrUi.grounding = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const KNOWN_TYPES = Object.freeze([
    'title', 'sub_title', 'text', 'table', 'image', 'image_caption', 'figure', 'caption', 'formula', 'list'
  ]);

  const GROUNDING_SOURCE = String.raw`<\|ref\|>((?:(?!<\|\/?(?:ref|det)\|>).)*?)<\|\/ref\|><\|det\|>\s*(\[\s*\[[^\[\]<>|]*\](?:\s*,\s*\[[^\[\]<>|]*\])*\s*\])\s*<\|\/det\|>`;
  const NUMBER = String.raw`\s*(-?\d+(?:\.\d+)?)\s*`;
  const BOX_SOURCE = String.raw`\[${NUMBER},${NUMBER},${NUMBER},${NUMBER}\]`;

  function matchAll(source, text) {
    return Array.from(String(text ?? '').matchAll(new RegExp(source, 'g')));
  }

  /**
   * Boxes in token order. Each box: {content, textContent, isType, type,
   * x1, y1, x2, y2, isComplete}. textContent is the text between this ref
   * and the next (document mode), isComplete whether that text is final.
   */
  function parseGroundingBoxes(tokenText, { promptType = '', isOcrComplete = false } = {}) {
    const text = String(tokenText ?? '');
    const matches = matchAll(GROUNDING_SOURCE, text);
    const boxes = [];
    matches.forEach((match, index) => {
      const content = match[1].trim();
      const matchEnd = match.index + match[0].length;
      const isLast = index === matches.length - 1;
      const following = text.substring(matchEnd, isLast ? text.length : matches[index + 1].index).trim();
      const isType = promptType !== 'ocr' && KNOWN_TYPES.includes(content);
      for (const box of matchAll(BOX_SOURCE, match[2])) {
        const [x1, y1, x2, y2] = box.slice(1, 5).map(Number);
        boxes.push({
          content,
          textContent: following,
          isType,
          type: isType ? content : 'text',
          x1,
          y1,
          x2,
          y2,
          isComplete: following.length > 0 && (!isLast || isOcrComplete)
        });
      }
    });
    return boxes;
  }

  // The refs' text, one per line (what the backend returns for 'ocr').
  function extractGroundingText(tokenText) {
    return matchAll(GROUNDING_SOURCE, tokenText)
      .map((match) => match[1].trim())
      .filter(Boolean)
      .join('\n');
  }

  // Backend placeholders for "no text was produced" (backend/ocr_server.py).
  const NO_TEXT_RESULTS = Object.freeze([
    'OCR completed but no text file was generated',
    'OCR completed but no text was generated'
  ]);

  /**
   * The text to show and copy for the 'ocr' prompt type. The backend's
   * normalized result is used whenever it has text. The refs' text from the
   * raw tokens is the fallback for a result that is blank or a no-text
   * placeholder: the torch path writes result.mmd with every grounded line
   * removed, so for 'ocr' it holds only line breaks until the backend
   * normalizes it (F33).
   */
  function selectOcrText(resultText, rawTokens) {
    const backendText = typeof resultText === 'string' ? resultText : '';
    const trimmed = backendText.trim();
    if (trimmed && !NO_TEXT_RESULTS.includes(trimmed)) {
      return backendText;
    }
    const fromTokens = rawTokens ? extractGroundingText(rawTokens) : '';
    return fromTokens || backendText;
  }

  return {
    KNOWN_TYPES,
    extractGroundingText,
    parseGroundingBoxes,
    selectOcrText
  };
}));
