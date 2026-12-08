'use strict';

// The app window's size: 1440x900 when it opens and at least 1024x700, which
// the layout is built for. Both are limited to the screen's work area, so the
// window always fits, also on a small screen.

const DEFAULT_SIZE = Object.freeze({ width: 1440, height: 900 });
const MIN_SIZE = Object.freeze({ width: 1024, height: 700 });

function positiveInteger(value) {
  const number = Math.floor(Number(value));
  return Number.isFinite(number) && number > 0 ? number : null;
}

/**
 * BrowserWindow size options for a work area { width, height } (the primary
 * display's workAreaSize): { width, height, minWidth, minHeight }.
 */
function windowSizeFor(workArea) {
  const areaWidth = positiveInteger(workArea && workArea.width);
  const areaHeight = positiveInteger(workArea && workArea.height);
  const fit = (wanted, available) => (available ? Math.min(wanted, available) : wanted);
  const minWidth = fit(MIN_SIZE.width, areaWidth);
  const minHeight = fit(MIN_SIZE.height, areaHeight);
  return {
    width: Math.max(minWidth, fit(DEFAULT_SIZE.width, areaWidth)),
    height: Math.max(minHeight, fit(DEFAULT_SIZE.height, areaHeight)),
    minWidth,
    minHeight
  };
}

module.exports = {
  DEFAULT_SIZE,
  MIN_SIZE,
  windowSizeFor
};
