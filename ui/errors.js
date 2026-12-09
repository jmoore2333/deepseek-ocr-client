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
  const EXPORT_DIAGNOSTICS = 'export-diagnostics';
  const DEFAULT_TYPES_LABEL = 'JPG, JPEG, PNG, GIF, BMP, WEBP or PDF';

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
      summary: 'The GPU or computer ran out of memory. Close other apps, then try again.'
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
    // An IPC failure: {success: false, error, error_code, data}.
    if (typeof error.error === 'string') {
      return error.error.trim();
    }
    return typeof error === 'object' ? '' : String(error).trim();
  }

  function firstLine(text) {
    const line = text.split(/\r?\n/).find((entry) => entry.trim()) || '';
    return format.truncateGraphemes(line.trim(), SUMMARY_MAX_GRAPHEMES);
  }

  // 'Page 9 is out of range' -> 'Page 9 is out of range.'
  function asSentence(text) {
    return /[.!?:…]$/.test(text) ? text : `${text}.`;
  }

  // The backend's own first line followed by what to do, or `fallback`.
  function withBackendText(text, next, fallback) {
    const line = firstLine(text);
    return line ? [asSentence(line), next].filter(Boolean).join(' ') : fallback;
  }

  // error_code (the backend's, see docs/backend-api.md, or main's IPC codes)
  // -> what the user can do. summary(ctx) gets {text, data, typesLabel}.
  // generic: the text rules above are tried first, as the code says little.
  const CODE_RULES = {
    no_file: {
      summary: () => 'No file reached the OCR engine. Select the file again, then try again.'
    },
    invalid_parameter: {
      summary: ({ text }) => withBackendText(text, 'Change the setting, then try again.',
        'A setting is not valid. Check the OCR settings, then try again.')
    },
    // The backend's own reason when it names one ("The file is empty.", "The file is a PDF but its name
    // does not end in .pdf."); the supported types for an unknown type or an unreadable image.
    unsupported_file: {
      summary: ({ text, typesLabel }) => {
        const line = firstLine(text);
        return !line || /^unsupported\b/i.test(line)
          ? `This file is not a supported image or PDF. Use a ${typesLabel} file.`
          : asSentence(line);
      }
    },
    pdf_invalid: {
      summary: () => "This PDF can't be read. It may be damaged or password-protected. Remove the password or use another copy."
    },
    invalid_input: {
      summary: () => "The OCR engine couldn't store or read the upload. Make sure the disk has free space, then try again."
    },
    too_large: {
      summary: ({ text, data }) => ((data && data.queue_full) || /\bqueue is full\b/i.test(text)
        ? 'The queue is full. Process or clear it, then add the rest.'
        : withBackendText(text, 'Use a smaller file or fewer pages.',
          'The file is over a size limit. Use a smaller file or fewer pages.'))
    },
    busy: {
      summary: ({ data }) => (data && data.running_job === 'ocr'
        ? 'Another OCR run is in progress. Wait for it to finish, then try again.'
        : 'The queue is running. Wait for it to finish or cancel it, then try again.')
    },
    not_processing: {
      summary: () => 'The queue is not running anymore.'
    },
    not_loading: {
      summary: () => 'The model is not loading anymore.'
    },
    not_found: {
      summary: () => 'This item is no longer in the queue.'
    },
    not_retryable: {
      summary: () => 'Only failed or canceled items can be retried.'
    },
    input_missing: {
      summary: () => "The uploaded copy of this file is gone, so it can't run again. Remove it and add the file to the queue again."
    },
    unsupported_hardware: {
      summary: () => "This computer can't run the OCR model. It needs an Apple Silicon Mac with macOS 14 or later, " +
        'or a Windows or Linux PC with an NVIDIA GPU.'
    },
    offline_model_missing: {
      summary: () => "The model isn't downloaded yet and huggingface.co can't be reached. " +
        'Connect to the internet, then load the model again.'
    },
    download_failed: {
      summary: () => 'The model download failed. Check the internet connection, any proxy, and free disk space, ' +
        'then load the model again.'
    },
    load_failed: {
      generic: true,
      summary: () => "The model couldn't be loaded. Close other apps to free memory, then try again. " +
        'If it keeps failing, export diagnostics and report an issue.',
      action: EXPORT_DIAGNOSTICS
    },
    cancelled: {
      summary: () => 'Model loading was canceled. Choose Load Model to start it again.'
    },
    ocr_failed: {
      generic: true,
      summary: () => 'OCR failed on this file. Try again; if it keeps failing, export diagnostics and report an issue.',
      action: EXPORT_DIAGNOSTICS
    },
    queue_failed: {
      generic: true,
      summary: () => 'The queue run stopped because of an error. Export Diagnostics has the details.',
      action: EXPORT_DIAGNOSTICS
    },
    // The backend's message says how to install Tesseract on this platform.
    tesseract_missing: {
      summary: ({ text }) => withBackendText(text, '', 'Searchable PDFs need Tesseract OCR, which is not installed.')
    },
    language_missing: {
      summary: ({ text }) => withBackendText(text, 'Choose another language, or install its Tesseract language data.',
        'Tesseract has no data for this language. Choose another language, or install its language data.')
    },
    tesseract_failed: {
      generic: true,
      summary: () => "Tesseract couldn't add the text layer. Try again; if it keeps failing, export diagnostics.",
      action: EXPORT_DIAGNOSTICS
    },
    internal_error: {
      generic: true,
      summary: () => 'The OCR engine reported an internal error. Export Diagnostics has the details.',
      action: EXPORT_DIAGNOSTICS
    },
    // Codes from main: lib/backend-requests.js, lib/queue-item-results.js and
    // the queue item actions in main.js.
    backend_unreachable: {
      generic: true,
      summary: () => "The OCR engine isn't running. Restart it, then try again.",
      action: RESTART_BACKEND
    },
    request_failed: {
      generic: true,
      summary: ({ text }) => withBackendText(text, 'Try again.', 'The OCR engine refused the request. Try again.')
    },
    file_missing: {
      summary: ({ text }) => (/^The result file\b/.test(text)
        ? 'The result file of this item was moved or deleted.'
        : 'The file was moved or deleted. Select it again.')
    },
    file_unreadable: {
      generic: true,
      summary: () => "The file can't be read. Check that it still exists and that the app may open it."
    },
    folder_missing: {
      summary: () => 'The results folder of this item was moved or deleted.'
    },
    no_results: {
      summary: () => 'This item has no saved results yet.'
    },
    result_too_large: {
      summary: () => 'This result is too large to copy. Open its folder instead.'
    }
  };

  function errorCodeOf(error) {
    return error && typeof error === 'object' && typeof error.error_code === 'string' ? error.error_code : '';
  }

  /**
   * {summary, details, action} for an error string, Error or IPC failure
   * ({error, error_code, data}). summary is a readable sentence that says
   * what to do next; details is the original text whenever it says more than
   * the summary (else ''); action is 'restart-backend', 'export-diagnostics'
   * or null. options.typesLabel names the supported file types.
   */
  function describeError(error, { typesLabel = DEFAULT_TYPES_LABEL } = {}) {
    const text = toText(error);
    const code = errorCodeOf(error);
    const codeRule = Object.prototype.hasOwnProperty.call(CODE_RULES, code) ? CODE_RULES[code] : null;
    const textRule = text && (!codeRule || codeRule.generic)
      ? ERROR_RULES.find((entry) => entry.pattern.test(text))
      : null;
    let summary;
    let action = null;
    if (textRule) {
      summary = textRule.summary;
      action = textRule.action || null;
    } else if (codeRule) {
      const data = error.data && typeof error.data === 'object' ? error.data : null;
      summary = codeRule.summary({ text, data, typesLabel });
      action = codeRule.action || null;
    } else if (text) {
      summary = firstLine(text);
    } else {
      return { summary: 'Something went wrong.', details: '', action: null };
    }
    return {
      summary,
      details: !text || text === summary ? '' : text,
      action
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
    CODE_RULES,
    EXPORT_DIAGNOSTICS,
    RESTART_BACKEND,
    describeError,
    describeStartupFailure
  };
}));
