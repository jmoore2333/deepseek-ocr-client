'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { extractGroundingText, parseGroundingBoxes, selectOcrText } = require('../../ui/grounding');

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

describe('selectOcrText', () => {
  const tokens = [
    '<|ref|>Hello line one<|/ref|><|det|>[[10, 20, 300, 40]]<|/det|>',
    '<|ref|>Second < line<|/ref|><|det|>[[10, 50, 300, 70]]<|/det|>'
  ].join('\n');

  it("uses the backend's normalized result whenever it has text", () => {
    assert.equal(selectOcrText('Normalized one\nNormalized two', tokens), 'Normalized one\nNormalized two');
    assert.equal(selectOcrText('  padded line  ', tokens), '  padded line  ');
    assert.equal(selectOcrText('No refs at all', null), 'No refs at all');
  });

  it('falls back to the refs for a blank result (torch result.mmd with every grounded line removed)', () => {
    for (const blank of ['', '\n', '\n\n \t\n', null, undefined]) {
      assert.equal(selectOcrText(blank, tokens), 'Hello line one\nSecond < line', JSON.stringify(blank));
    }
  });

  it("falls back to the refs for the backend's no-text placeholders", () => {
    assert.equal(selectOcrText('OCR completed but no text file was generated', tokens), 'Hello line one\nSecond < line');
    assert.equal(selectOcrText('OCR completed but no text was generated\n', tokens), 'Hello line one\nSecond < line');
  });

  it('keeps the backend text when the raw tokens have no refs either', () => {
    assert.equal(selectOcrText('\n', null), '\n');
    assert.equal(selectOcrText('\n', 'plain tokens'), '\n');
    assert.equal(selectOcrText('OCR completed but no text was generated', null), 'OCR completed but no text was generated');
  });
});
