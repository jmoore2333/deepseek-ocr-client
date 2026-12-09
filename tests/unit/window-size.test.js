'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { DEFAULT_SIZE, MIN_SIZE, windowSizeFor } = require('../../lib/window-size');

describe('windowSizeFor', () => {
  it('opens at 1440x900 with a 1024x700 minimum on a large screen', () => {
    assert.deepEqual(DEFAULT_SIZE, { width: 1440, height: 900 });
    assert.deepEqual(MIN_SIZE, { width: 1024, height: 700 });
    assert.deepEqual(windowSizeFor({ width: 2560, height: 1415 }),
      { width: 1440, height: 900, minWidth: 1024, minHeight: 700 });
    assert.deepEqual(windowSizeFor({ width: 1440, height: 900 }),
      { width: 1440, height: 900, minWidth: 1024, minHeight: 700 });
  });

  it('fits a smaller work area', () => {
    // A 1366x768 laptop with a taskbar.
    assert.deepEqual(windowSizeFor({ width: 1366, height: 728 }),
      { width: 1366, height: 728, minWidth: 1024, minHeight: 700 });
    // A 1280x720 screen: the window opens at the minimum height that fits.
    assert.deepEqual(windowSizeFor({ width: 1280, height: 680 }),
      { width: 1280, height: 680, minWidth: 1024, minHeight: 680 });
    // Below the minimum, the minimum shrinks to the screen.
    assert.deepEqual(windowSizeFor({ width: 800, height: 560 }),
      { width: 800, height: 560, minWidth: 800, minHeight: 560 });
  });

  it('uses the defaults when the work area is unknown', () => {
    for (const area of [null, undefined, {}, { width: 0, height: -5 }, { width: 'wide', height: NaN }]) {
      assert.deepEqual(windowSizeFor(area), { width: 1440, height: 900, minWidth: 1024, minHeight: 700 }, JSON.stringify(area));
    }
  });
});
