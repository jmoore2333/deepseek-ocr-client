// First-run setup in the startup panel: when Cancel Setup applies, and what a
// failed setup's error code means (classic script: window.OcrUi.setupStatus;
// CommonJS for unit tests). Codes come from lib/runtime-setup.js,
// lib/setup-process.js, lib/uv-env.js and lib/python-env.js.
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi = root.OcrUi || {};
    root.OcrUi.setupStatus = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  // Phases during which main runs a setup step that cancel-setup can stop.
  const CANCELLABLE_SETUP_PHASES = Object.freeze([
    'setup-detect-hardware',
    'setup-check',
    'setup-init',
    'setup-install-python',
    'setup-create-venv',
    'setup-install-deps',
    'setup-update',
    'setup-verify'
  ]);

  const RESTART_LABEL = 'Restart OCR engine';

  // code -> {summary, hint}: hint is used when the error brought none.
  const SETUP_ERRORS = {
    setup_cancelled: {
      summary: 'Setup was canceled.',
      hint: `To start it again, choose ${RESTART_LABEL}.`
    },
    unsupported_hardware: {
      summary: "This computer can't run the OCR model.",
      hint: 'It needs an Apple Silicon Mac with macOS 14 or later, or a Windows or Linux PC with an NVIDIA GPU.'
    },
    gpu_detection_failed: {
      summary: 'Setup could not check the NVIDIA GPU.',
      hint: `Make sure the NVIDIA driver works (nvidia-smi lists the GPU), then choose ${RESTART_LABEL}.`
    },
    vcredist_missing: {
      summary: 'Setup needs the Microsoft Visual C++ Redistributable.',
      hint: `Install the Microsoft Visual C++ 2015-2022 Redistributable (x64), then choose ${RESTART_LABEL}.`
    },
    insufficient_disk_space: {
      summary: 'There is not enough free disk space for setup.',
      hint: `Free up disk space, then choose ${RESTART_LABEL}.`
    },
    tls_error: {
      summary: 'Setup could not verify a secure connection.',
      hint: `If your network inspects HTTPS traffic, allow the download sites, then choose ${RESTART_LABEL}.`
    },
    hash_mismatch: {
      summary: 'A downloaded package failed its checksum, so setup stopped.',
      hint: `Choose ${RESTART_LABEL} to download it again. If it keeps happening, a proxy may be changing downloads.`
    },
    network_error: {
      summary: 'Setup could not download what it needs.',
      hint: `Check the internet connection and any proxy, then choose ${RESTART_LABEL}.`
    },
    setup_timeout: {
      summary: 'A setup step took too long.',
      hint: `Check the internet connection, then choose ${RESTART_LABEL}.`
    },
    setup_failed: {
      summary: 'Setup could not finish.',
      hint: `Choose ${RESTART_LABEL} to try again. If it keeps failing, export diagnostics and report an issue.`
    },
    setup_command_failed: {
      summary: 'A setup step failed.',
      hint: `Choose ${RESTART_LABEL} to try again. If it keeps failing, export diagnostics and report an issue.`
    },
    runtime_invalid: {
      summary: 'Files the app needs for setup are missing or damaged.',
      hint: 'Reinstall DeepSeek OCR.'
    },
    runtime_verification_failed: {
      summary: 'The installed Python runtime failed its check.',
      hint: `Choose ${RESTART_LABEL} to set it up again. If it keeps failing, export diagnostics and report an issue.`
    },
    setup_locked: {
      summary: 'Another copy of the app is setting up the OCR engine.',
      hint: `Wait for it to finish or close it, then choose ${RESTART_LABEL}.`
    },
    venv_in_use: {
      summary: 'Another program is using the Python environment.',
      hint: `Close programs that use it (for example an MCP client), then choose ${RESTART_LABEL}.`
    }
  };

  /** True while a first-run setup step runs that Cancel Setup can stop. */
  function canCancelSetup(startupStatus) {
    return Boolean(startupStatus && startupStatus.state === 'running'
      && CANCELLABLE_SETUP_PHASES.includes(startupStatus.phase));
  }

  /**
   * For a failed start whose backend state carries a setup error code:
   * {code, summary, hint}; else null (not a setup error).
   */
  function describeSetupError(backendState) {
    const code = backendState && typeof backendState.code === 'string' ? backendState.code : '';
    if (!code || !Object.prototype.hasOwnProperty.call(SETUP_ERRORS, code)) {
      return null;
    }
    const known = SETUP_ERRORS[code];
    const hint = code === 'setup_cancelled'
      ? known.hint
      : (typeof backendState.hint === 'string' && backendState.hint.trim()) || known.hint;
    return { code, summary: known.summary, hint };
  }

  return {
    CANCELLABLE_SETUP_PHASES,
    SETUP_ERRORS,
    canCancelSetup,
    describeSetupError
  };
}));
