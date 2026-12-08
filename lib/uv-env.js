'use strict';

// Environment and arguments for the bundled uv during first-run setup.
//
// Setup must install exactly the hash lock, whatever the user's own uv set-up
// says: a user-level uv.toml or UV_* variables (link mode, extra indexes,
// offline mode, resolution strategy, ...) could otherwise change what gets
// installed or produce a venv of symlinks into the cache. So every uv call
// runs with --no-config, an explicit --link-mode, and an environment without
// UV_* variables except a small allowlist. Proxy and CA settings (which are
// not UV_* variables) pass through, the OS certificate store is used, and a
// proxy the OS is configured with (but which a Finder/Dock launch does not see
// as HTTPS_PROXY) is passed on explicitly.

const UV_ENV_ALLOWLIST = new Set([
  'UV_HTTP_TIMEOUT',
  'UV_HTTP_CONNECT_TIMEOUT',
  'UV_HTTP_RETRIES',
  'UV_CONCURRENT_DOWNLOADS',
  // A Python download mirror; uv still checks each download's sha256.
  'UV_PYTHON_INSTALL_MIRROR'
]);

// Would change which interpreter or packages the managed venv sees.
const STRIPPED_ENV_VARS = new Set([
  'PYTHONHOME',
  'PYTHONPATH',
  'PYTHONSTARTUP',
  'PYTHONUSERBASE',
  'VIRTUAL_ENV',
  'CONDA_PREFIX',
  'CONDA_DEFAULT_ENV',
  'TRANSFORMERS_CACHE'
]);

const PROXY_ENV_VARS = ['HTTPS_PROXY', 'HTTP_PROXY', 'ALL_PROXY'];
const DEFAULT_HTTP_TIMEOUT_SECONDS = '180';

function findEnvKey(env, name) {
  const upper = name.toUpperCase();
  return Object.keys(env).find((key) => key.toUpperCase() === upper);
}

/** True when any proxy variable is set (in any casing; Windows has one spelling per name). */
function hasProxyEnv(env) {
  return Object.keys(env).some((key) =>
    PROXY_ENV_VARS.includes(key.toUpperCase()) && typeof env[key] === 'string' && env[key].trim());
}

/**
 * Turn a Chromium proxy resolution ("PROXY host:3128; DIRECT") into a proxy
 * URL uv understands, or null for DIRECT and anything unusable.
 */
function proxyUrlFromPacResult(result) {
  for (const entry of String(result || '').split(';')) {
    const match = /^\s*(PROXY|HTTPS|SOCKS5|SOCKS)\s+([^\s;]+)\s*$/i.exec(entry);
    if (!match) {
      if (/^\s*DIRECT\s*$/i.test(entry)) {
        return null;
      }
      continue;
    }
    const scheme = { PROXY: 'http', HTTPS: 'https', SOCKS5: 'socks5', SOCKS: 'socks5' }[match[1].toUpperCase()];
    return `${scheme}://${match[2]}`;
  }
  return null;
}

/** Link mode that never points the venv into the cache: APFS clones on macOS, hard links elsewhere. */
function getUvLinkMode(platform) {
  return platform === 'darwin' ? 'clone' : 'hardlink';
}

/**
 * Environment for every uv (and verification Python) process of setup.
 * The result never contains UV_* variables outside UV_ENV_ALLOWLIST except
 * the ones set here.
 */
function buildUvSetupEnv({
  baseEnv,
  uvCacheDir,
  pipCacheDir,
  pythonInstallDir,
  systemProxyUrl = null
}) {
  const env = {};
  for (const [key, value] of Object.entries(baseEnv)) {
    const upper = key.toUpperCase();
    if (value === undefined) {
      continue;
    }
    if (upper.startsWith('UV_') && !UV_ENV_ALLOWLIST.has(upper)) {
      continue;
    }
    if (STRIPPED_ENV_VARS.has(upper)) {
      continue;
    }
    env[key] = value;
  }

  const set = (name, value) => {
    const existing = findEnvKey(env, name);
    if (existing && existing !== name) {
      delete env[existing];
    }
    env[name] = value;
  };
  set('UV_NO_CONFIG', '1');
  set('UV_CACHE_DIR', uvCacheDir);
  set('UV_PYTHON_INSTALL_DIR', pythonInstallDir);
  // `uv python install` must not put python3.11 into ~/.local/bin, edit the
  // Windows registry (PEP 514) or download interpreters on its own elsewhere.
  set('UV_PYTHON_INSTALL_BIN', '0');
  set('UV_PYTHON_INSTALL_REGISTRY', '0');
  set('UV_PYTHON_DOWNLOADS', 'manual');
  // Trust the OS certificate store (corporate TLS inspection CAs).
  set('UV_SYSTEM_CERTS', '1');
  set('UV_NO_PROGRESS', '1');
  if (!findEnvKey(env, 'UV_HTTP_TIMEOUT')) {
    set('UV_HTTP_TIMEOUT', DEFAULT_HTTP_TIMEOUT_SECONDS);
  }
  set('PIP_CACHE_DIR', pipCacheDir);
  set('PYTHONUTF8', '1');
  set('PYTHONIOENCODING', 'utf-8');
  if (systemProxyUrl && !hasProxyEnv(env)) {
    set('HTTPS_PROXY', systemProxyUrl);
    set('HTTP_PROXY', systemProxyUrl);
  }
  return env;
}

/**
 * Global uv options used on every invocation. `--color never`: setup reads
 * uv's output through pipes, and FORCE_COLOR or CLICOLOR_FORCE inherited from
 * the user's environment would otherwise make uv wrap every word in ANSI
 * escapes, which defeats the progress parser and garbles the error output.
 */
function uvGlobalArgs() {
  return ['--no-config', '--color', 'never'];
}

// CSI sequences (colours, cursor movement) and OSC sequences (hyperlinks).
const ANSI_PATTERN = /\u001b\[[0-?]*[ -/]*[@-~]|\u001b\][^\u0007\u001b]*(?:\u0007|\u001b\\)/g;

/** `text` without ANSI escape sequences. */
function stripAnsi(text) {
  return String(text || '').replace(ANSI_PATTERN, '');
}

/**
 * Classify a failed setup command from its output, so the user gets a fix
 * instead of a generic "check your internet". Returns { code, hint }.
 */
function classifySetupFailure(text) {
  const output = stripAnsi(text);
  if (/c10\.dll|msvcp140|vcruntime140|WinError 126|WinError 1114|WinError 127/i.test(output)) {
    return {
      code: 'vcredist_missing',
      hint: 'PyTorch could not load its DLLs. Install the Microsoft Visual C++ 2015-2022 Redistributable (x64) ' +
        'from https://aka.ms/vs/17/release/vc_redist.x64.exe, then restart DeepSeek OCR.'
    };
  }
  if (/No space left on device|not enough space on the disk|ENOSPC|os error 28|os error 112/i.test(output)) {
    return {
      code: 'insufficient_disk_space',
      hint: 'The disk ran out of space during setup. Free up space, then choose Restart OCR engine.'
    };
  }
  if (/invalid peer certificate|certificate verify failed|UnknownIssuer|self[- ]signed certificate|CERTIFICATE_VERIFY_FAILED|tls handshake/i.test(output)) {
    return {
      code: 'tls_error',
      hint: 'A secure connection could not be verified. If your network inspects HTTPS traffic, make sure its ' +
        'root certificate is installed in the system certificate store (or point SSL_CERT_FILE at it), then choose Restart OCR engine.'
    };
  }
  if (/hash mismatch|hashes do not match|doesn't match the expected hash/i.test(output)) {
    return {
      code: 'hash_mismatch',
      hint: 'A downloaded package did not match the expected checksum, so it was not installed. ' +
        'This can be caused by a proxy that modifies downloads. Choose Restart OCR engine, or try another network.'
    };
  }
  if (/proxy|407 Proxy Authentication/i.test(output) && /error|failed/i.test(output)) {
    return {
      code: 'network_error',
      hint: 'The download failed at the proxy. Check the system proxy settings (or set HTTPS_PROXY), then choose Restart OCR engine.'
    };
  }
  if (/Failed to (download|fetch)|error sending request|dns error|Connection (refused|reset)|timed out|operation timed out|Could not connect|network is unreachable|offline/i.test(output)) {
    return {
      code: 'network_error',
      hint: 'First-run setup downloads Python and its packages (several GB). Check the internet connection ' +
        '(and proxy settings), then choose Restart OCR engine.'
    };
  }
  return { code: null, hint: null };
}

/**
 * Turn uv's line output into short status messages:
 *   "Resolved 82 packages" / "Downloading torch (2.3GiB)" / " Downloaded torch" /
 *   "Prepared 22 packages" / "Installed 82 packages".
 * onUpdate receives { message, fraction } where fraction (0..1) estimates the
 * install step's progress. The fraction never goes down: uv announces large
 * downloads as it starts them, so done/started can drop when a new download
 * begins after another one finished.
 */
function createUvProgressParser(onUpdate) {
  const state = { downloadsStarted: 0, downloadsDone: 0, current: null, highest: 0 };
  const emit = (message, fraction) => {
    state.highest = Math.max(state.highest, Math.max(0, Math.min(1, fraction)));
    onUpdate({ message, fraction: state.highest });
  };
  const downloadFraction = () => (state.downloadsStarted === 0 ? 0.1 : 0.1 + 0.75 * (state.downloadsDone / state.downloadsStarted));
  return {
    push(rawLine) {
      const line = stripAnsi(rawLine).trim();
      let match;
      if ((match = /^Resolved (\d+) packages?/.exec(line))) {
        emit(`Resolved ${match[1]} packages`, 0.05);
      } else if ((match = /^Downloading (\S+) \(([^)]+)\)/.exec(line))) {
        state.downloadsStarted += 1;
        state.current = `${match[1]} (${match[2]})`;
        emit(`Downloading ${state.current}...`, downloadFraction());
      } else if ((match = /^Downloaded (\S+)/.exec(line))) {
        state.downloadsDone += 1;
        emit(`Downloaded ${match[1]} (${state.downloadsDone} of ${Math.max(state.downloadsStarted, state.downloadsDone)} large packages)`, downloadFraction());
      } else if ((match = /^Prepared (\d+) packages?/.exec(line))) {
        emit(`Installing ${match[1]} packages...`, 0.9);
      } else if ((match = /^(Installed|Uninstalled) (\d+) packages?/.exec(line))) {
        emit(`${match[1]} ${match[2]} packages`, 0.95);
      } else if ((match = /^Audited (\d+) packages?/.exec(line))) {
        emit(`All ${match[1]} packages are up to date`, 1);
      }
    }
  };
}

module.exports = {
  STRIPPED_ENV_VARS,
  UV_ENV_ALLOWLIST,
  buildUvSetupEnv,
  classifySetupFailure,
  createUvProgressParser,
  getUvLinkMode,
  hasProxyEnv,
  proxyUrlFromPacResult,
  stripAnsi,
  uvGlobalArgs
};
