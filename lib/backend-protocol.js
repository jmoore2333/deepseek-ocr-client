'use strict';

// The renderer never talks to the backend over HTTP. It loads page previews
// and result figures through the privileged ocr-backend: scheme, whose main
// process handler forwards exactly two kinds of URL to the backend (with the
// API token) and answers everything else with 404:
//   ocr-backend://local/current_page_image?t=<n>
//   ocr-backend://local/outputs/<relative path>?t=<n>

const BACKEND_PROTOCOL_SCHEME = 'ocr-backend';
const BACKEND_PROTOCOL_HOST = 'local';
const BACKEND_PROTOCOL_PRIVILEGES = Object.freeze({
  standard: true,
  secure: true,
  supportFetchAPI: true,
  stream: true
});

const CURRENT_PAGE_IMAGE_PATH = '/current_page_image';
const OUTPUTS_PREFIX = '/outputs/';
const CACHE_BUSTER_PATTERN = /^\d{1,20}$/;
// Separators, drive/stream colons and control characters never belong in a segment.
const UNSAFE_SEGMENT_CHARACTERS = /[/\\:\u0000-\u001f\u007f]/;

function hasOnlyCacheBuster(searchParams) {
  const keys = [...searchParams.keys()];
  if (keys.length === 0) {
    return true;
  }
  return keys.length === 1 && keys[0] === 't' && CACHE_BUSTER_PATTERN.test(searchParams.get('t'));
}

function decodeSafeSegment(segment) {
  let decoded;
  try {
    decoded = decodeURIComponent(segment);
  } catch (error) {
    return null;
  }
  if (!decoded || decoded === '.' || decoded === '..' || UNSAFE_SEGMENT_CHARACTERS.test(decoded)) {
    return null;
  }
  return decoded;
}

/**
 * Map an ocr-backend: URL to the backend path it may fetch, or null when the
 * URL is not on the allowlist. The returned path is re-encoded per segment.
 */
function resolveBackendProtocolPath(rawUrl) {
  let url;
  try {
    url = new URL(String(rawUrl));
  } catch (error) {
    return null;
  }
  if (
    url.protocol !== `${BACKEND_PROTOCOL_SCHEME}:` ||
    url.hostname !== BACKEND_PROTOCOL_HOST ||
    url.port ||
    url.username ||
    url.password ||
    !hasOnlyCacheBuster(url.searchParams)
  ) {
    return null;
  }
  // Backslashes are path separators on Windows, whatever the URL parser made of them.
  if (url.pathname.includes('\\')) {
    return null;
  }
  if (url.pathname === CURRENT_PAGE_IMAGE_PATH) {
    return CURRENT_PAGE_IMAGE_PATH;
  }
  if (!url.pathname.startsWith(OUTPUTS_PREFIX)) {
    return null;
  }
  const segments = url.pathname.slice(OUTPUTS_PREFIX.length).split('/');
  const decoded = segments.map(decodeSafeSegment);
  if (decoded.some((segment) => segment === null)) {
    return null;
  }
  return OUTPUTS_PREFIX + decoded.map((segment) => encodeURIComponent(segment)).join('/');
}

module.exports = {
  BACKEND_PROTOCOL_HOST,
  BACKEND_PROTOCOL_PRIVILEGES,
  BACKEND_PROTOCOL_SCHEME,
  resolveBackendProtocolPath
};
