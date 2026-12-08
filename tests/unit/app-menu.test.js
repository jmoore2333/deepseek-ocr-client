'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { ISSUES_URL, PROJECT_URL, buildApplicationMenuTemplate } = require('../../lib/app-menu');
const { isTrustedExternalUrl, toSafeExternalUrl } = require('../../lib/window-security');

function roles(template) {
  return template.flatMap((item) => [item.role, ...(item.submenu || []).map((entry) => entry.role)]).filter(Boolean);
}

function build(overrides = {}) {
  const opened = [];
  const template = buildApplicationMenuTemplate({
    appName: 'DeepSeek OCR',
    isPackaged: true,
    platform: 'darwin',
    openUrl: (url) => opened.push(url),
    ...overrides
  });
  return { template, opened };
}

describe('buildApplicationMenuTemplate', () => {
  it('has no reload or developer tools in packaged builds', () => {
    for (const platform of ['darwin', 'win32', 'linux']) {
      const menuRoles = roles(build({ platform }).template);
      for (const role of ['reload', 'forceReload', 'toggleDevTools']) {
        assert.equal(menuRoles.includes(role), false, `${platform}: ${role}`);
      }
      for (const role of ['copy', 'paste', 'selectAll', 'zoomIn', 'help']) {
        assert.equal(menuRoles.includes(role), true, `${platform}: ${role}`);
      }
    }
  });

  it('keeps reload and developer tools for development runs', () => {
    const menuRoles = roles(build({ isPackaged: false }).template);
    for (const role of ['reload', 'forceReload', 'toggleDevTools']) {
      assert.equal(menuRoles.includes(role), true, role);
    }
  });

  it('has a macOS app menu only on macOS', () => {
    assert.equal(build({ platform: 'darwin' }).template[0].label, 'DeepSeek OCR');
    assert.equal(roles(build({ platform: 'darwin' }).template).includes('about'), true);
    assert.equal(build({ platform: 'win32' }).template[0].label, 'File');
    assert.deepEqual(build({ platform: 'win32' }).template[0].submenu, [{ role: 'quit' }]);
  });

  it('points Help at the project, through the safe link opener', () => {
    const { template, opened } = build();
    const help = template.find((item) => item.role === 'help');
    help.submenu.forEach((item) => item.click());
    assert.deepEqual(opened, [PROJECT_URL, ISSUES_URL]);
    for (const url of opened) {
      assert.equal(toSafeExternalUrl(url), url);
      assert.equal(isTrustedExternalUrl(url), true);
    }
  });
});
