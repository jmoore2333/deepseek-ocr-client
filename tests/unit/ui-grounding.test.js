'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { extractGroundingText, parseGroundingBoxes } = require('../../ui/grounding');

// Shared shapes with the backend's post-processor fixtures (F33/F34): text
// containing '<', several boxes for one ref, a malformed block, and layout
// type labels.
const OCR_TOKENS = [
  '<|ref|>Total < 100 EUR<|/ref|><|det|>[[10, 20, 300, 40]]<|/det|>',
  '<|ref|>a<b and c>d<|/ref|><|det|>[[10, 50, 300, 70]]<|/det|>',
  '<|ref|>Two-column line<|/ref|><|det|>[[10, 80, 150, 100], [160, 80, 300, 100]]<|/det|>',
  '<|ref|>broken<|/ref|><|det|>[[1, 2]]<|/det|>',
  '<|ref|>title<|/ref|><|det|>[[10, 110, 300, 130]]<|/det|>'
].join('\n');

describe('parseGroundingBoxes', () => {
  it("keeps every line in 'ocr' mode, including '<' and multi-box lines", () => {
    const boxes = parseGroundingBoxes(OCR_TOKENS, { promptType: 'ocr', isOcrComplete: true });
    assert.deepEqual(boxes.map((box) => [box.content, box.x1, box.x2, box.isType]), [
      ['Total < 100 EUR', 10, 300, false],
      ['a<b and c>d', 10, 300, false],
      ['Two-column line', 10, 150, false],
      ['Two-column line', 160, 300, false],
      ['title', 10, 300, false]
    ]);
  });

  it('treats layout labels as types outside ocr mode and pairs them with the following text', () => {
    const tokens = '<|ref|>title<|/ref|><|det|>[[70, 70, 930, 180]]<|/det|>Report\n<|ref|>text<|/ref|><|det|>[[90,\n230,\n910,\n380]]<|/det|>Body';
    const streaming = parseGroundingBoxes(tokens, { promptType: 'document', isOcrComplete: false });
    assert.deepEqual(streaming.map((box) => [box.type, box.isType, box.textContent, box.isComplete, box.y2]), [
      ['title', true, 'Report', true, 180],
      ['text', true, 'Body', false, 380]
    ]);
    const done = parseGroundingBoxes(tokens, { promptType: 'document', isOcrComplete: true });
    assert.equal(done[1].isComplete, true);
  });

  it('does not let a malformed block swallow the text after it', () => {
    const tokens = '<|ref|>bad<|det|>[[1,2,3,4]]<|/det|><|ref|>good<|/ref|><|det|>[[5,6,7,8]]<|/det|>';
    assert.deepEqual(parseGroundingBoxes(tokens).map((box) => box.content), ['good']);
    assert.deepEqual(parseGroundingBoxes('').length, 0);
    assert.deepEqual(parseGroundingBoxes(null).length, 0);
  });
});

describe('extractGroundingText', () => {
  it('returns the refs one per line, like the backend for the ocr prompt', () => {
    assert.equal(
      extractGroundingText(OCR_TOKENS),
      ['Total < 100 EUR', 'a<b and c>d', 'Two-column line', 'broken', 'title'].join('\n')
    );
    assert.equal(extractGroundingText('plain text without tokens'), '');
  });
});
