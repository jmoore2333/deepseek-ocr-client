'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  buildResultNotes,
  describeSettingChanges,
  describeTruncation,
  hasNotes,
  listWarnings,
  truncatedPages
} = require('../../ui/result-notes');

describe('result notes', () => {
  it('names the cut-off PDF pages by their page numbers', () => {
    const data = { truncated: true, page_truncated: [false, true, false, true], page_labels: [3, 4, 7, 9] };
    assert.deepEqual(truncatedPages(data), ['4', '9']);
    assert.equal(describeTruncation(data),
      'The text of pages 4 and 9 may be incomplete: the model stopped at its output limit on those pages.');
    assert.equal(describeTruncation({ truncated: true, page_truncated: [true], page_labels: [12] }),
      'The text of page 12 may be incomplete: the model stopped at its output limit on that page.');
    // Without labels, pages count from 1.
    assert.equal(describeTruncation({ page_truncated: [true, false, true, true] }),
      'The text of pages 1, 3 and 4 may be incomplete: the model stopped at its output limit on those pages.');
  });

  it('shortens a long list of pages', () => {
    const flags = Array(20).fill(true);
    const text = describeTruncation({ page_truncated: flags, page_labels: flags.map((_, index) => index + 1) });
    assert.match(text, /^The text of pages 1, 2, .*, 12 and 8 more may be incomplete/);
  });

  it('notes a cut-off image, and nothing when the text is whole', () => {
    assert.equal(describeTruncation({ truncated: true }), 'The text may be incomplete: the model stopped at its output limit.');
    for (const data of [null, {}, { truncated: false }, { truncated: 'yes' }, { page_truncated: [false, false] }]) {
      assert.equal(describeTruncation(data), '', JSON.stringify(data));
    }
  });

  it('lists every warning as plain text, without duplicates', () => {
    const warnings = listWarnings({ warnings: ['<img src=x onerror=alert(1)>', ' Adjusted sizes. ', 'Adjusted sizes.', 7, '', null] });
    assert.deepEqual(warnings, ['<img src=x onerror=alert(1)>', 'Adjusted sizes.']);
    assert.deepEqual(listWarnings({ warnings: 'not a list' }), []);
    const many = listWarnings({ warnings: Array.from({ length: 25 }, (_, index) => `Warning ${index}`) });
    assert.equal(many.length, 21);
    assert.equal(many[20], '5 more warnings not shown.');
  });

  it('shows settings the backend changed', () => {
    const data = {
      requested_settings: { base_size: 1280, image_size: 1280, crop_mode: true },
      applied_settings: { base_size: 1024, image_size: 1280, crop_mode: false, max_new_tokens: 8192 }
    };
    assert.deepEqual(describeSettingChanges(data), [
      { label: 'Base', requested: '1280', applied: '1024' },
      { label: 'Crop', requested: 'on', applied: 'off' }
    ]);
    assert.deepEqual(describeSettingChanges({ requested_settings: data.requested_settings }), []);
    assert.deepEqual(describeSettingChanges({
      requested_settings: { base_size: 1024, image_size: 768, crop_mode: true },
      applied_settings: { base_size: 1024, image_size: 768, crop_mode: true }
    }), []);
  });

  it('builds all notes at once', () => {
    const notes = buildResultNotes({ truncated: true, warnings: ['W'] });
    assert.deepEqual(notes, {
      truncation: 'The text may be incomplete: the model stopped at its output limit.',
      warnings: ['W'],
      settings: []
    });
    assert.equal(hasNotes(notes), true);
    assert.equal(hasNotes(buildResultNotes({})), false);
    assert.equal(hasNotes(null), false);
  });

  it('lists changed settings only when the user could choose them', () => {
    // A Basic-mode PDF: the defaults went in, PDF fast mode read 1024 px without crop.
    const pdf = {
      requested_settings: { base_size: 1024, image_size: 768, crop_mode: true },
      applied_settings: { base_size: 1024, image_size: 1024, crop_mode: false },
      warnings: ['PDF fast mode: each page is read as one 1024 px view with Crop mode off.']
    };
    assert.equal(buildResultNotes(pdf).settings.length, 2);
    const basic = buildResultNotes(pdf, { settingsChosen: false });
    assert.deepEqual(basic.settings, []);
    assert.deepEqual(basic.warnings, pdf.warnings);
  });
});
