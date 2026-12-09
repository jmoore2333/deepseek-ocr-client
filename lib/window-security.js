'use strict';

// Policy for the app window, kept free of Electron so it can be unit tested:
// which links may leave the app, which file: URLs the window may load, the
// Content-Security-Policy of the app document, and the permissions web
// content gets. main.js wires these into the session and the window.

const path = require('path');
const { fileURLToPath } = require('url');

const { BACKEND_PROTOCOL_SCHEME } = require('./backend-protocol');

const APP_ENTRY_FILE = 'index.html';
const MAX_EXTERNAL_URL_LENGTH = 2048;
// Sites the app links to itself (Help menu, model pages). Links to any other
// host, e.g. from OCR text, open only after the user confirms the full URL.
const TRUSTED_EXTERNAL_HOSTS = Object.freeze(['github.com', 'huggingface.co']);
// The app's own UI: these files and everything under these folders. Nothing
// else in the app directory (main.js, lib/, node_modules/, tests/ in dev) is
// served to the window.
const APP_UI_FILES = Object.freeze(['index.html', 'renderer.js', 'styles.css']);
const APP_UI_DIRECTORIES = Object.freeze(['assets', 'ui', 'vendor']);
// Copy buttons use navigator.clipboard.writeText; nothing else is granted.
const ALLOWED_PERMISSIONS = Object.freeze(['clipboard-sanitized-write']);

// The renderer reaches the backend only over IPC and the ocr-backend: image
// scheme, so it gets no network access at all ('self' never matches http:).
const CONTENT_SECURITY_POLICY = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  `img-src 'self' data: blob: ${BACKEND_PROTOCOL_SCHEME}:`,
  "connect-src 'none'",
  "object-src 'none'",
  "frame-src 'none'",
  "worker-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'"
].join('; ');

function pathApiFor(platform) {
  return platform === 'win32' ? path.win32 : path.posix;
}

/**
 * The key a local path is compared by: absolute, '.'/'..' resolved, and on
 * Windows backslashes only and lower-cased (drive letters and NTFS names are
 * case-insensitive). null for anything that is not an absolute local path.
 */
function normalizePathKey(value, platform = process.platform) {
  if (typeof value !== 'string' || !value || value.includes('\0')) {
    return null;
  }
  if (platform === 'win32') {
    // A drive path (C:\...) or a UNC path (\\server\share\...); a rooted path
    // without a drive would resolve against the current drive.
    if (!/^[a-zA-Z]:[\\/]/.test(value) && !/^[\\/]{2}[^\\/]/.test(value)) {
      return null;
    }
    return path.win32.resolve(value).toLowerCase();
  }
  if (!path.posix.isAbsolute(value)) {
    return null;
  }
  return path.posix.resolve(value);
}

/** True when `childKey` is `parentKey` or lies below it (both normalized keys). */
function isKeyInside(childKey, parentKey, platform = process.platform) {
  if (!childKey || !parentKey) {
    return false;
  }
  const pathApi = pathApiFor(platform);
  const relative = pathApi.relative(parentKey, childKey);
  return relative === '' || (
    relative !== '..' && !relative.startsWith(`..${pathApi.sep}`) && !pathApi.isAbsolute(relative)
  );
}

/**
 * The local path of a file: URL, or null (other schemes, remote hosts on
 * POSIX, encoded separators).
 *
 * Decoded the way Chromium's file loader decodes it: a '%' that does not
 * start a %XX escape is a literal '%'. Such URLs are common: loadFile() of
 * '/x/100% app/index.html' gives 'file:///x/100%%20app/index.html', and an
 * <img> whose src is the raw path '/x/Invoice 100% paid.png' requests
 * 'file:///x/Invoice%20100%%20paid.png'. Node's fileURLToPath throws on them,
 * so that '%' is escaped first. %2F and %5C are still refused by fileURLToPath.
 */
function fileUrlToLocalPath(rawUrl, platform = process.platform) {
  let url;
  try {
    url = new URL(String(rawUrl));
  } catch (error) {
    return null;
  }
  if (url.protocol !== 'file:') {
    return null;
  }
  try {
    const href = url.href.replace(/%(?![0-9A-Fa-f]{2})/g, '%25');
    return fileURLToPath(href, { windows: platform === 'win32' });
  } catch (error) {
    return null;
  }
}

/**
 * True when `rawUrl` is the app's own document: a file: URL of
 * <appRoot>/index.html without a query (a #fragment is allowed).
 */
function isAppEntryUrl(rawUrl, appRoot, platform = process.platform) {
  let url;
  try {
    url = new URL(String(rawUrl));
  } catch (error) {
    return false;
  }
  if (url.protocol !== 'file:' || url.search) {
    return false;
  }
  const entryKey = normalizePathKey(pathApiFor(platform).join(appRoot, APP_ENTRY_FILE), platform);
  return Boolean(entryKey) && normalizePathKey(fileUrlToLocalPath(url.href, platform), platform) === entryKey;
}

/**
 * Classify a file: URL the window asks for.
 *   { kind: 'app', filePath, isDocument } - one of the app's UI files;
 *   { kind: 'local', filePath } - any other local file (served only when the
 *     user chose it in the app);
 *   null - not a usable local file URL.
 */
function classifyFileRequest(rawUrl, appRoot, platform = process.platform) {
  const filePath = fileUrlToLocalPath(rawUrl, platform);
  const fileKey = normalizePathKey(filePath, platform);
  if (!fileKey) {
    return null;
  }
  const pathApi = pathApiFor(platform);
  const rootKey = normalizePathKey(appRoot, platform);
  if (isKeyInside(fileKey, rootKey, platform)) {
    const relative = pathApi.relative(rootKey, fileKey).split(pathApi.sep);
    const fileKeys = APP_UI_FILES.map((name) => (platform === 'win32' ? name.toLowerCase() : name));
    const dirKeys = APP_UI_DIRECTORIES.map((name) => (platform === 'win32' ? name.toLowerCase() : name));
    const isUiFile = relative.length === 1 && fileKeys.includes(relative[0]);
    const isInUiDirectory = relative.length > 1 && dirKeys.includes(relative[0]);
    if (isUiFile || isInUiDirectory) {
      return { kind: 'app', filePath, isDocument: /\.html?$/i.test(filePath) };
    }
  }
  return { kind: 'local', filePath };
}

/**
 * The URL to pass to shell.openExternal, or null: https only, a host, no user
 * name or password (https://github.com@evil.example/), no control characters.
 */
function toSafeExternalUrl(rawUrl) {
  if (typeof rawUrl !== 'string' || !rawUrl || rawUrl.length > MAX_EXTERNAL_URL_LENGTH) {
    return null;
  }
  // new URL() silently strips tabs and line breaks; refuse them instead.
  if (/[\u0000-\u0020\u007f]/.test(rawUrl)) {
    return null;
  }
  let url;
  try {
    url = new URL(rawUrl);
  } catch (error) {
    return null;
  }
  if (url.protocol !== 'https:' || !url.hostname || url.username || url.password) {
    return null;
  }
  return url.href;
}

/** True for https URLs on the app's own trusted sites (and their subdomains). */
function isTrustedExternalUrl(safeUrl) {
  let hostname;
  try {
    hostname = new URL(safeUrl).hostname.toLowerCase();
  } catch (error) {
    return false;
  }
  return TRUSTED_EXTERNAL_HOSTS.some((host) => hostname === host || hostname.endsWith(`.${host}`));
}

/** Only the app document may use the clipboard-write permission; everything else is denied. */
function isPermissionAllowed({ permission, requestingUrl, appRoot, platform = process.platform }) {
  return ALLOWED_PERMISSIONS.includes(permission) && isAppEntryUrl(requestingUrl, appRoot, platform);
}

/** DevTools navigate inside their own devtools: pages. */
function isDevToolsUrl(rawUrl) {
  return typeof rawUrl === 'string' && /^devtools:/i.test(rawUrl);
}

module.exports = {
  ALLOWED_PERMISSIONS,
  APP_ENTRY_FILE,
  APP_UI_DIRECTORIES,
  APP_UI_FILES,
  CONTENT_SECURITY_POLICY,
  TRUSTED_EXTERNAL_HOSTS,
  classifyFileRequest,
  fileUrlToLocalPath,
  isAppEntryUrl,
  isDevToolsUrl,
  isKeyInside,
  isPermissionAllowed,
  isTrustedExternalUrl,
  normalizePathKey,
  toSafeExternalUrl
};
