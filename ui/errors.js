// Readable error messages for the renderer (classic script: window.OcrUi.errors;
// CommonJS for unit tests). The original text is always kept as details.
(function (root, factory) {
  'use strict';
  const format = (typeof module === 'object' && module && module.exports)
    ? require('./format')
    : root.OcrUi.format;
  const api = factory(format);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.errors = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (format) {
  'use strict';

  const SUMMARY_MAX_GRAPHEMES = 200;
  const RESTART_BACKEND = 'restart-backend';

  // First match wins. action: what the UI can offer next to the message.
  const ERROR_RULES = [
    {
      // Connection refused/reset, or a server that rejects our token or
      // origin or lacks the route (main passes the backend's own message
      // when it has one): whatever answers is not the running OCR backend.
      pattern: /ECONNREFUSED|ECONNRESET|socket hang up|backend is not running|Backend unavailable|status code 40[134]\b/i,
      summary: "The OCR engine isn't running. Restart it, then try again.",
      action: RESTART_BACKEND
    },
    {
      pattern: /cannot identify image file|UnidentifiedImageError|image file is truncated|broken data stream|Unsupported image/i,
      summary: "This image can't be read. It may be damaged or in an unsupported format."
    },
    {
      pattern: /PDFium|PdfiumError|Data format error|Failed to load (?:the )?document|EOF marker not found|password[- ]protected|incorrect password/i,
      summary: "This PDF can't be read. It may be damaged or password-protected."
    },
    {
      pattern: /ENOENT|no such file or directory/i,
      summary: 'The file was moved or deleted. Select it again.'
    },
    {
      pattern: /EACCES|EPERM|permission denied/i,
      summary: "The app isn't allowed to read or write this file (permission denied)."
    },
    {
      pattern: /ENOSPC|no space left on device/i,
      summary: 'The disk is full. Free up some space, then try again.'
    },
    {
      pattern: /out of memory|OutOfMemoryError|MemoryError/i,
      summary: 'The GPU or computer ran out of memory. Try a smaller page or Size setting, or close other apps.'
    },
    {
      pattern: /timeout of \d+ms exceeded|ETIMEDOUT|timed out/i,
      summary: 'The OCR engine did not answer in time. Try again; if it keeps happening, restart the engine.',
      action: RESTART_BACKEND
    },
    {
      pattern: /status code 5\d\d\b/i,
      summary: 'The OCR engine reported an internal error. Export Diagnostics has the details.'
    }
  ];

  function toText(error) {
    if (error === null || error === undefined) {
      return '';
    }
    if (typeof error === 'string') {
      return error.trim();
    }
    if (typeof error.message === 'string') {
      return error.message.trim();
    }
    return String(error).trim();
  }

  function firstLine(text) {
    const line = text.split(/\r?\n/).find((entry) => entry.trim()) || '';
    return format.truncateGraphemes(line.trim(), SUMMARY_MAX_GRAPHEMES);
  }

  /**
   * {summary, details, action} for an error string or Error. summary is one
   * readable sentence; details is the original text whenever it says more
   * than the summary (else ''); action is 'restart-backend' or null.
   */
  function describeError(error) {
    const text = toText(error);
    if (!text) {
      return { summary: 'Something went wrong.', details: '', action: null };
    }
    const rule = ERROR_RULES.find((entry) => entry.pattern.test(text));
    const summary = rule ? rule.summary : firstLine(text);
    return {
      summary,
      details: text === summary ? '' : text,
      action: rule && rule.action ? rule.action : null
    };
  }

  const STARTUP_SHORT_MAX = 240;
  // First match wins, so specific causes come before the generic download rule.
  const STARTUP_RULES = [
    {
      test: (text) => /torch|pytorch/i.test(text) && /timed? ?out|timeout/i.test(text),
      summary: "Couldn't download PyTorch (timed out). Check your internet connection or proxy, then restart the OCR engine."
    },
    {
      test: (text) => /no space left on device|ENOSPC/i.test(text),
      summary: 'Setup ran out of disk space. Free up space, then restart the OCR engine.'
    },
    {
      test: (text) => /invalid peer certificate|certificate verify failed|CERTIFICATE_VERIFY_FAILED|unable to get local issuer certificate|self[- ]signed certificate|UnknownIssuer/i.test(text),
      summary: "Couldn't download the required Python packages: the secure connection was refused because of a certificate problem. A proxy or security software may be intercepting HTTPS. Check it, then restart the OCR engine."
    },
    {
      test: (text) => /hash mismatch|do(?:es)? not match the hashes|hashes? (?:do(?:es)? not|don't) match/i.test(text),
      summary: 'A downloaded Python package failed its integrity check, so setup stopped. Restart the OCR engine to download it again. If this keeps happening, a proxy may be changing downloads.'
    },
    {
      test: (text) => /failed to (?:download|fetch)|error sending request|dns error|tcp connect error|could not resolve host|connection (?:refused|reset)|network is unreachable|timed? ?out/i.test(text),
      summary: "Couldn't download the required Python packages. Check your internet connection or proxy, then restart the OCR engine."
    },
    {
      test: (text) => /No solution found when resolving dependencies|ResolutionImpossible/i.test(text),
      summary: "Setup couldn't find versions of the OCR engine's Python packages that work on this computer. Export Diagnostics and report the problem."
    },
    {
      test: (text) => /could not load its Python packages|ModuleNotFoundError|ImportError|DLL load failed/i.test(text),
      summary: "The OCR engine's Python packages are missing or broken. Restart the OCR engine, or export diagnostics if it keeps failing."
    }
  ];

  // Failures of a setup step (main's runCommand and Python lookup). Their raw
  // first line is a command line with absolute paths, never a readable summary.
  const SETUP_STEP_FAILURE = /^(?:Command failed|Could not locate standalone Python|Python install directory not found|requirements\.txt not found)/i;
  const SETUP_STEP_SUMMARY = "Setup couldn't finish preparing the OCR engine's Python environment. Open Details or export diagnostics, then restart the OCR engine.";

  /**
   * One-line summary of a startup failure plus the full text as details.
   * Short single-line messages are shown as they are, except failed setup
   * steps, which always get a classified summary.
   */
  function describeStartupFailure(message) {
    const text = toText(message).replace(/^Startup failed:\s*/i, '');
    if (!text) {
      return { summary: 'The OCR engine could not start.', details: '' };
    }
    const isSetupStep = SETUP_STEP_FAILURE.test(text);
    const isShort = text.length <= STARTUP_SHORT_MAX && !/\r?\n/.test(text);
    if (isShort && !isSetupStep) {
      return { summary: text, details: '' };
    }
    const rule = STARTUP_RULES.find((entry) => entry.test(text));
    let summary = firstLine(text);
    if (rule) {
      summary = rule.summary;
    } else if (isSetupStep) {
      summary = SETUP_STEP_SUMMARY;
    }
    return { summary, details: text };
  }

  return {
    RESTART_BACKEND,
    describeError,
    describeStartupFailure
  };
}));
