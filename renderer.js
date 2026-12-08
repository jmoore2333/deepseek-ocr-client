const api = window.appAPI;
// Shared helpers from ui/*.js (loaded before this script).
const uiFormat = window.OcrUi.format;
const uiErrors = window.OcrUi.errors;
const uiGrounding = window.OcrUi.grounding;
const uiControls = window.OcrUi.controls;
const uiRetention = window.OcrUi.retention;
const uiQueueSummary = window.OcrUi.queueSummary;

// DOM Elements
const dropZone = document.getElementById('drop-zone');
const selectBtn = document.getElementById('select-btn');
const clearBtn = document.getElementById('clear-btn');
const viewBoxesBtn = document.getElementById('view-boxes-btn');
const viewTokensBtn = document.getElementById('view-tokens-btn');
const downloadZipBtn = document.getElementById('download-zip-btn');
const downloadSearchablePdfBtn = document.getElementById('download-searchable-pdf-btn');
const ocrBtn = document.getElementById('ocr-btn');
const ocrBtnText = document.getElementById('ocr-btn-text');
const loadModelBtn = document.getElementById('load-model-btn');
const copyBtn = document.getElementById('copy-btn');
const previewSection = document.getElementById('preview-section');
const imagePreview = document.getElementById('image-preview');
const selectedFileLabel = document.getElementById('selected-file-label');
const resultsContent = document.getElementById('results-content');
const ocrPreviewImage = document.getElementById('ocr-preview-image');
const ocrBoxesOverlay = document.getElementById('ocr-boxes-overlay');
const progressInline = document.getElementById('progress-inline');
const progressStatus = document.getElementById('progress-status');
const preflightBtn = document.getElementById('preflight-btn');
const diagnosticsBtn = document.getElementById('diagnostics-btn');
const preflightPanel = document.getElementById('preflight-panel');
const preflightSummary = document.getElementById('preflight-summary');
const preflightDetails = document.getElementById('preflight-details');
const preflightCloseBtn = document.getElementById('preflight-close-btn');
const messageBanner = document.getElementById('message-banner');
const uiModeBasicBtn = document.getElementById('ui-mode-basic-btn');
const uiModeAdvancedBtn = document.getElementById('ui-mode-advanced-btn');

// Lightbox elements
const lightbox = document.getElementById('lightbox');
const lightboxImage = document.getElementById('lightbox-image');
const lightboxText = document.getElementById('lightbox-text');
const lightboxClose = document.querySelector('.lightbox-close');

// Status elements
const serverStatus = document.getElementById('server-status');
const modelStatus = document.getElementById('model-status');
const gpuStatus = document.getElementById('gpu-status');
const startupPanel = document.getElementById('startup-panel');
const startupPhase = document.getElementById('startup-phase');
const startupMessage = document.getElementById('startup-message');
const startupPercent = document.getElementById('startup-percent');
const startupProgressBar = document.getElementById('startup-progress-bar');
const startupDetails = document.getElementById('startup-details');
const startupDetailsText = document.getElementById('startup-details-text');
const startupActions = document.getElementById('startup-actions');
const restartBackendBtn = document.getElementById('restart-backend-btn');
const copyStartupDetailsBtn = document.getElementById('copy-startup-details-btn');
const startupDiagnosticsBtn = document.getElementById('startup-diagnostics-btn');

// Form elements
const promptType = document.getElementById('prompt-type');
const baseSize = document.getElementById('base-size');
const imageSize = document.getElementById('image-size');
const cropMode = document.getElementById('crop-mode');
const pdfPageRange = document.getElementById('pdf-page-range');
const pdfPageRangeHint = document.getElementById('pdf-page-range-hint');
const customSettingsChip = document.getElementById('custom-settings-chip');
const resetSettingsBtn = document.getElementById('reset-settings-btn');

// Queue elements
const queueCount = document.getElementById('queue-count');
const addFilesBtn = document.getElementById('add-files-btn');
const addFolderBtn = document.getElementById('add-folder-btn');
const processQueueBtn = document.getElementById('process-queue-btn');
const pauseQueueBtn = document.getElementById('pause-queue-btn');
const resumeQueueBtn = document.getElementById('resume-queue-btn');
const cancelQueueBtn = document.getElementById('cancel-queue-btn');
const retryFailedBtn = document.getElementById('retry-failed-btn');
const clearQueueBtn = document.getElementById('clear-queue-btn');
const openOutputBtn = document.getElementById('open-output-btn');
const queueList = document.getElementById('queue-list');
const queueProgressText = document.getElementById('queue-progress-text');
const queueProgressBar = document.getElementById('queue-progress-bar');

// Retention elements
const retentionPanel = document.getElementById('retention-panel');
const retentionOutputDays = document.getElementById('retention-output-days');
const retentionMaxRuns = document.getElementById('retention-max-runs');
const retentionOutputDaysHint = document.getElementById('retention-output-days-hint');
const retentionMaxRunsHint = document.getElementById('retention-max-runs-hint');
const retentionCleanupStartup = document.getElementById('retention-cleanup-startup');
const retentionSummary = document.getElementById('retention-summary');
const saveRetentionBtn = document.getElementById('save-retention-btn');
const runCleanupBtn = document.getElementById('run-cleanup-btn');
const retentionStatus = document.getElementById('retention-status');
const retentionDialog = document.getElementById('retention-dialog');
const retentionDialogTitle = document.getElementById('retention-dialog-title');
const retentionDialogIntro = document.getElementById('retention-dialog-intro');
const retentionDialogList = document.getElementById('retention-dialog-list');
const retentionDialogRows = document.getElementById('retention-dialog-rows');
const retentionDialogTotal = document.getElementById('retention-dialog-total');
const retentionDialogNote = document.getElementById('retention-dialog-note');
const retentionDialogCancel = document.getElementById('retention-dialog-cancel');
const retentionDialogConfirm = document.getElementById('retention-dialog-confirm');

// Constants
const DEEPSEEK_COORD_MAX = 999;
const STARTUP_PHASE_LABELS = {
    booting: 'Starting',
    'setup-check': 'Checking Python environment',
    'setup-ready': 'Using existing environment',
    'setup-init': 'Initializing setup',
    'setup-detect-hardware': 'Detecting hardware',
    'setup-hardware-change': 'Refreshing for hardware',
    'setup-install-python': 'Installing Python',
    'setup-create-venv': 'Creating virtual environment',
    'setup-install-deps': 'Installing dependencies',
    'setup-verify': 'Verifying environment',
    'setup-complete': 'Setup complete',
    cleanup: 'Cleaning up results',
    'backend-init': 'Preparing backend',
    'dev-env': 'Using development environment',
    'backend-launch': 'Launching backend',
    'backend-exited': 'OCR engine stopped',
    ready: 'Ready',
    error: 'Startup error'
};

const TYPE_COLORS = {
    'title': '#8B5CF6',
    'sub_title': '#A78BFA',
    'text': '#3B82F6',
    'table': '#F59E0B',
    'image': '#EC4899',
    'figure': '#06B6D4',
    'caption': '#10B981',
    'image_caption': '#4EC483',
    'formula': '#EF4444',
    'list': '#6366F1'
};

// What Basic mode always sends, and what Reset restores in Advanced mode.
// Image size 768 with crop on keeps the torch path within the model's tile size.
const DEFAULT_OCR_SETTINGS = Object.freeze({
    baseSize: '1024',
    imageSize: '768',
    cropMode: true,
    pdfPageRange: ''
});
const QUEUE_STATUSES = ['pending', 'processing', 'completed', 'failed'];
const UI_MODE_STORAGE_KEY = 'deepseek-ocr-ui-mode';
const LABEL_FONT = '500 12px system-ui, -apple-system, "Segoe UI", sans-serif';
const LABEL_PADDING = 4;
const LABEL_HEIGHT = 18;
const MESSAGE_LIMIT = 4;
const SKIPPED_NAMES_SHOWN = 5;

// Backend, model, OCR and queue state; every control is rendered from it.
const appState = {
    backend: { state: 'starting', message: '', code: null, stderrTail: '' },
    startup: null,
    health: null,
    modelLoadInFlight: false,
    ocrState: 'idle',
    queue: { active: false, paused: false, pending: 0, total: 0, canRetryFailed: false },
    queueRunInFlight: false
};

// The selected input, and the output the inspector shows: {source: 'single'|'queue',
// runId, inputPath, promptType, resultText, rawTokens, isPdf, pageLabels}.
let currentImagePath = null;
let output = null;
let runCounter = 0;
let modelLoadPromise = null;
let lastBoxCount = 0;

// Queue state
let queueItems = [];
let currentQueueFolder = null;
let lastProcessedFileId = null;
let lastQueuePreviewImagePath = null;
let startupHideTimer = null;
let uiMode = 'basic';
let retentionPolicyState = null;
let retentionOutputsDir = '';
const progressBarStates = new WeakMap();

// Path helpers for POSIX and Windows paths alike (the renderer has no Node 'path').
function getBaseName(filePath) {
    return uiFormat.getBaseName(filePath);
}

function getExtension(filePath) {
    return uiFormat.getExtension(filePath);
}

function isPdfPath(filePath) {
    return getExtension(filePath) === '.pdf';
}

// Backend progress via main; the renderer never talks to the backend directly.
async function fetchProgress() {
    const data = await api.getProgress();
    if (!data || data.status === 'unavailable') {
        throw new Error(data?.error || 'Progress is unavailable');
    }
    return data;
}

// Document-mode results are untrusted model output rendered as HTML (DeepSeek
// emits HTML tables), so everything active is stripped before insertion.
const MARKDOWN_SANITIZE_CONFIG = {
    FORBID_TAGS: ['meta', 'base', 'link', 'style', 'iframe', 'frame', 'object', 'embed', 'form', 'input',
        'button', 'textarea', 'select', 'svg', 'math'],
    FORBID_ATTR: ['style', 'srcset', 'formaction', 'target']
};
const OUTPUT_IMAGE_SOURCE = /^images\/([^/\\?#]+)$/;
// The run folder a single result was saved in (the backend's run_folder).
const RUN_FOLDER_NAME = /^single_[A-Za-z0-9][A-Za-z0-9._-]*$/;
// Block elements whose direction follows their own text (Arabic, Hebrew, mixed).
const DIRECTIONAL_BLOCKS = 'p, h1, h2, h3, h4, h5, h6, li, pre, dt, dd, th, td, caption';
const DIRECTIONAL_CONTAINERS = 'ul, ol, blockquote, table, dl';

// images/<name> -> the figure in the run's folder, through the ocr-backend: scheme.
function toOutputImageUrl(source, cacheBuster, runFolder) {
    const match = OUTPUT_IMAGE_SOURCE.exec(source);
    if (!match || typeof runFolder !== 'string' || !RUN_FOLDER_NAME.test(runFolder)) {
        return null;
    }
    let name;
    try {
        name = decodeURIComponent(match[1]);
    } catch (error) {
        return null;
    }
    if (!name || name === '.' || name === '..' || /[/\\]/.test(name)) {
        return null;
    }
    return `ocr-backend://local/outputs/${runFolder}/images/${encodeURIComponent(name)}?t=${cacheBuster}`;
}

function renderMarkdownInto(container, markdownText, runFolder) {
    const html = window.marked.parse(markdownText || '', { breaks: true });
    const template = document.createElement('template');
    template.innerHTML = window.DOMPurify.sanitize(html, MARKDOWN_SANITIZE_CONFIG);
    const cacheBuster = Date.now();
    for (const image of template.content.querySelectorAll('img')) {
        const source = image.getAttribute('src') || '';
        const outputUrl = toOutputImageUrl(source, cacheBuster, runFolder);
        if (outputUrl) {
            image.setAttribute('src', outputUrl);
        } else if (!/^data:image\//i.test(source)) {
            image.remove();
        }
    }
    for (const block of template.content.querySelectorAll(DIRECTIONAL_BLOCKS)) {
        block.setAttribute('dir', 'auto');
    }
    // dir="auto" on a list, quote or table ignores children with their own dir,
    // so containers take the direction of their first letter instead.
    for (const block of template.content.querySelectorAll(DIRECTIONAL_CONTAINERS)) {
        block.setAttribute('dir', uiFormat.detectTextDirection(block.textContent) || 'auto');
    }
    container.replaceChildren(template.content);
}

// Links in results never navigate the app window.
function blockResultLinkNavigation(event) {
    if (event.target instanceof Element && event.target.closest('a[href], area[href]')) {
        event.preventDefault();
    }
}
resultsContent.addEventListener('click', blockResultLinkNavigation);
resultsContent.addEventListener('auxclick', blockResultLinkNavigation);

function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function clampPercent(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
        return 0;
    }
    return Math.max(0, Math.min(100, Math.round(numeric)));
}

// At most one width change per 80 ms, and the latest value always lands.
function setProgressBarWidth(barEl, percent) {
    if (!barEl) return;
    const state = progressBarStates.get(barEl) || { lastAt: 0, timer: null, pending: 0 };
    progressBarStates.set(barEl, state);
    state.pending = clampPercent(percent);
    const wait = 80 - (performance.now() - state.lastAt);
    if (wait <= 0) {
        if (state.timer) {
            clearTimeout(state.timer);
            state.timer = null;
        }
        state.lastAt = performance.now();
        barEl.style.width = `${state.pending}%`;
        return;
    }
    if (!state.timer) {
        state.timer = setTimeout(() => {
            state.timer = null;
            state.lastAt = performance.now();
            barEl.style.width = `${state.pending}%`;
        }, wait);
    }
}

function formatBytes(bytes) {
    return uiFormat.formatBytes(bytes);
}

function createElement(tag, { className, text, attrs } = {}) {
    const element = document.createElement(tag);
    if (className) {
        element.className = className;
    }
    if (text !== undefined && text !== null) {
        element.textContent = String(text);
    }
    for (const [name, value] of Object.entries(attrs || {})) {
        element.setAttribute(name, value);
    }
    return element;
}

// ============= Messages =============

function removeMessage(card) {
    if (card && card.parentNode) {
        card.remove();
    }
}

function addMessageCard(card, { autoHideMs = 0 } = {}) {
    while (messageBanner.children.length >= MESSAGE_LIMIT) {
        // Persistent notices (what startup cleanup did) go last.
        removeMessage(messageBanner.querySelector('.message-card:not(.is-persistent)') || messageBanner.firstElementChild);
    }
    messageBanner.appendChild(card);
    if (autoHideMs > 0) {
        setTimeout(() => removeMessage(card), autoHideMs);
    }
    return card;
}

function buildMessageCard(type, { title, summary, details, actions = [] }) {
    const card = createElement('div', { className: `message-card ${type}` });
    if (type === 'error') {
        card.setAttribute('role', 'alert');
    }
    const body = createElement('div', { className: 'message-body' });
    if (title) {
        body.appendChild(createElement('strong', { className: 'message-title', text: title }));
    }
    body.appendChild(createElement('span', { className: 'message-text', text: summary, attrs: { dir: 'auto' } }));
    if (details) {
        const detailsEl = createElement('details', { className: 'message-details' });
        detailsEl.appendChild(createElement('summary', { text: 'Details' }));
        detailsEl.appendChild(createElement('pre', { text: details, attrs: { dir: 'auto' } }));
        body.appendChild(detailsEl);
    }
    card.appendChild(body);
    const actionRow = createElement('div', { className: 'message-actions' });
    for (const action of actions) {
        const button = createElement('button', { className: 'btn btn-small', text: action.label });
        button.addEventListener('click', () => action.run(card));
        actionRow.appendChild(button);
    }
    const close = createElement('button', { className: 'message-close', text: '×', attrs: { 'aria-label': 'Dismiss message' } });
    close.addEventListener('click', () => removeMessage(card));
    actionRow.appendChild(close);
    card.appendChild(actionRow);
    return card;
}

// Success and info messages fade after a while; warnings and errors stay until closed.
function showMessage(message, type = 'info') {
    if (type === 'error') {
        showError(message);
        return;
    }
    const transient = type === 'success' || type === 'info';
    if (transient) {
        // A new status replaces the previous one instead of stacking up.
        for (const old of messageBanner.querySelectorAll('.message-card.success:not(.is-persistent), .message-card.info:not(.is-persistent)')) {
            removeMessage(old);
        }
    }
    const card = buildMessageCard(type, { summary: String(message ?? '') });
    addMessageCard(card, { autoHideMs: transient ? 6000 : 0 });
}

// A readable error with the original text as details and, for an engine that
// is not running, a Restart action.
function showError(error, { title = '' } = {}) {
    const described = uiErrors.describeError(error);
    const actions = [];
    if (described.action === uiErrors.RESTART_BACKEND) {
        actions.push({
            label: 'Restart OCR engine',
            run: (card) => {
                removeMessage(card);
                restartEngine();
            }
        });
    }
    const card = buildMessageCard('error', {
        title,
        summary: described.summary,
        details: described.details,
        actions
    });
    addMessageCard(card);
    return described;
}

// A notice that stays until it is dismissed, whatever other messages appear.
function showNotice(type, { title, summary, actions = [] }) {
    const card = buildMessageCard(type, { title, summary, actions });
    card.classList.add('is-persistent');
    return addMessageCard(card);
}

class InputError extends Error {}

// ============= State rendering =============

function setBadge(element, { text, tone }) {
    const className = `status-value ${tone || 'neutral'}`;
    if (element.textContent !== text) {
        element.textContent = text;
    }
    if (element.className !== className) {
        element.className = className;
    }
}

function applyControl(element, controlState) {
    if (!element) {
        return;
    }
    element.disabled = controlState.disabled;
    if (controlState.title) {
        element.title = controlState.title;
    } else {
        element.removeAttribute('title');
    }
    if (controlState.visible !== undefined) {
        element.hidden = !controlState.visible;
    }
}

function renderControls() {
    const controls = uiControls.computeControlState({
        backendState: appState.backend.state,
        health: appState.health,
        modelLoadInFlight: appState.modelLoadInFlight,
        ocrState: appState.ocrState,
        queue: appState.queue,
        queueRunInFlight: appState.queueRunInFlight,
        hasInput: Boolean(currentImagePath)
    });

    let server = controls.server;
    const startup = appState.startup;
    if (appState.backend.state === 'starting' && startup && startup.state === 'running') {
        server = { text: `Starting: ${formatStartupPhase(startup.phase)}`, tone: 'neutral' };
    }
    setBadge(serverStatus, server);
    setBadge(modelStatus, controls.model);
    if (!controls.backendReady || !(appState.health && appState.health.reachable)) {
        setBadge(gpuStatus, { text: 'Unknown', tone: 'neutral' });
    }

    applyControl(loadModelBtn, controls.loadModel);
    if (loadModelBtn.textContent !== controls.loadModel.label) {
        loadModelBtn.textContent = controls.loadModel.label;
    }
    loadModelBtn.classList.toggle('btn-loaded', controls.loadModel.loaded);

    applyControl(ocrBtn, controls.ocr);
    ocrBtnText.textContent = controls.ocr.label;
    ocrBtn.setAttribute('aria-busy', appState.ocrState === 'idle' ? 'false' : 'true');

    applyControl(selectBtn, controls.selectInput);
    applyControl(clearBtn, controls.clearInput);
    dropZone.classList.toggle('is-disabled', controls.selectInput.disabled);

    applyControl(addFilesBtn, controls.addFiles);
    applyControl(addFolderBtn, controls.addFolder);
    applyControl(processQueueBtn, controls.processQueue);
    processQueueBtn.textContent = controls.processQueue.label;
    applyControl(pauseQueueBtn, controls.pauseQueue);
    applyControl(resumeQueueBtn, controls.resumeQueue);
    applyControl(cancelQueueBtn, controls.cancelQueue);
    applyControl(retryFailedBtn, controls.retryFailed);
    applyControl(clearQueueBtn, controls.clearQueue);
    applyControl(downloadSearchablePdfBtn, controls.backendActions);

    const engineDown = appState.backend.state === 'exited' || appState.backend.state === 'error';
    const restarting = appState.backend.state === 'restarting';
    const startupFailed = Boolean(appState.startup && appState.startup.state === 'error');
    startupActions.hidden = !(engineDown || restarting || startupFailed);
    restartBackendBtn.disabled = restarting;
    restartBackendBtn.textContent = restarting ? 'Restarting…' : 'Restart OCR engine';
}

function setOcrState(nextState) {
    appState.ocrState = nextState;
    renderControls();
}

function showProgress(text) {
    progressInline.style.display = 'flex';
    progressStatus.textContent = text;
}

function hideProgress() {
    if (appState.ocrState === 'idle' && !appState.queueRunInFlight && !appState.modelLoadInFlight) {
        progressInline.style.display = 'none';
        progressStatus.textContent = '';
    }
}

// ============= Backend and model status =============

async function refreshStatus() {
    if (appState.backend.state !== 'ready') {
        appState.health = null;
        renderControls();
        return;
    }
    try {
        const result = await api.checkServerStatus();
        if (result.success && result.data) {
            appState.health = {
                reachable: true,
                modelLoaded: Boolean(result.data.model_loaded),
                loadingInProgress: Boolean(result.data.loading_in_progress)
            };
            renderGpuStatus(result.data);
        } else {
            appState.health = { reachable: false, modelLoaded: false, loadingInProgress: false };
        }
    } catch (error) {
        appState.health = { reachable: false, modelLoaded: false, loadingInProgress: false };
    }
    renderControls();
}

function renderGpuStatus(data) {
    const modelLoaded = Boolean(data.model_loaded);
    const preferredDevice = String(data.preferred_device || data.device_state || 'cpu').toLowerCase();
    const activeDevice = String(data.device_state || 'cpu').toLowerCase();
    const runtimeBackend = String(data.runtime_backend || '').toLowerCase();
    const effectiveDevice = modelLoaded ? activeDevice : preferredDevice;
    const hasGpuReady = effectiveDevice === 'cuda' || effectiveDevice === 'mps' || runtimeBackend === 'mlx';

    if (modelLoaded && activeDevice === 'cpu' && (preferredDevice === 'cuda' || preferredDevice === 'mps')) {
        setBadge(gpuStatus, { text: 'CPU (fallback)', tone: 'warning' });
    } else if (effectiveDevice === 'cuda') {
        setBadge(gpuStatus, { text: modelLoaded ? 'CUDA Active' : 'CUDA Ready', tone: 'success' });
    } else if (effectiveDevice === 'mps') {
        const label = runtimeBackend === 'mlx' ? 'Apple MLX' : 'Apple MPS';
        setBadge(gpuStatus, { text: `${label} ${modelLoaded ? 'Active' : 'Ready'}`, tone: 'success' });
    } else {
        setBadge(gpuStatus, { text: hasGpuReady ? 'Available' : 'CPU Only', tone: hasGpuReady ? 'success' : 'warning' });
    }
}

function applyBackendState(payload) {
    if (!payload || typeof payload !== 'object') {
        return;
    }
    const previous = appState.backend.state;
    appState.backend = {
        state: payload.state || 'starting',
        message: payload.message || '',
        code: payload.code ?? null,
        stderrTail: payload.stderrTail || ''
    };
    if (appState.backend.state !== 'ready') {
        appState.health = null;
    }
    renderControls();
    if (appState.startup) {
        renderStartupStatus(appState.startup);
    }
    if (appState.backend.state === 'ready' && previous !== 'ready') {
        refreshStatus();
        updateQueueDisplay();
    }
}

async function initializeBackendState() {
    api.onBackendState(applyBackendState);
    try {
        applyBackendState(await api.getBackendState());
    } catch (error) {
        console.error('Failed to get backend state:', error);
    }
}

async function restartEngine() {
    if (appState.backend.state === 'restarting') {
        return;
    }
    restartBackendBtn.disabled = true;
    restartBackendBtn.textContent = 'Restarting…';
    try {
        const result = await api.restartBackend();
        if (!result.success) {
            showError(result.error, { title: 'The OCR engine could not restart' });
        } else {
            showMessage('The OCR engine is running again.', 'success');
        }
        if (result.data) {
            applyBackendState(result.data);
        }
    } catch (error) {
        showError(error, { title: 'The OCR engine could not restart' });
    } finally {
        renderControls();
        await refreshStatus();
    }
}

// Polls /progress until the model is loaded, fails or the time is up.
async function waitForModelLoadCompletion(timeoutMs = 1200000, pollMs = 500) {
    const startedAt = Date.now();
    let lastPercent = 0;
    let loopCount = 0;

    while (Date.now() - startedAt < timeoutMs) {
        if (appState.backend.state !== 'ready') {
            throw new Error('The OCR backend is not running.');
        }
        loopCount += 1;
        try {
            const data = await fetchProgress();

            if (data.status === 'loading') {
                lastPercent = Math.max(lastPercent, clampPercent(data.progress_percent));
                const stageText = data.message || data.stage || 'Preparing model...';
                showProgress(`Loading model ${lastPercent}% - ${stageText}`);
            } else if (data.status === 'loaded') {
                return data;
            } else if (data.status === 'error') {
                return data;
            }
        } catch (error) {
            // Transient polling failures are expected while backend state changes.
        }

        // Some backends can report model loaded before progress leaves warmup.
        if (loopCount % 3 === 0) {
            try {
                const statusResult = await api.checkServerStatus();
                if (statusResult.success && statusResult.data?.model_loaded) {
                    return { status: 'loaded', message: 'Model loaded (health endpoint confirmed)' };
                }
            } catch (error) {
                // Ignore transient health-check failures while backend starts.
            }
        }

        await sleep(pollMs);
    }

    return { status: 'timeout', message: 'Timed out waiting for model loading progress' };
}

// One model load at a time: Load Model, Run OCR and Process Queue share it.
function startModelLoad() {
    if (modelLoadPromise) {
        return modelLoadPromise;
    }
    appState.modelLoadInFlight = true;
    renderControls();
    showProgress('Loading model…');
    const markLoaded = () => {
        // Keeps the badge and the button on 'Loaded' until the next health check.
        if (appState.health && appState.health.reachable) {
            appState.health = { ...appState.health, modelLoaded: true, loadingInProgress: false };
        }
    };
    modelLoadPromise = (async () => {
        const loadResult = await api.loadModel();
        if (!loadResult.success) {
            throw new Error(loadResult.error || 'The model could not start loading.');
        }
        const finalProgress = await waitForModelLoadCompletion(1200000, 600);
        if (finalProgress.status === 'loaded') {
            markLoaded();
            return;
        }
        if (finalProgress.status === 'error') {
            throw new Error(finalProgress.message || 'Model loading failed');
        }
        const finalStatus = await api.checkServerStatus().catch(() => null);
        if (finalStatus && finalStatus.success && finalStatus.data?.model_loaded) {
            markLoaded();
            return;
        }
        throw new Error('Model loading timed out. Check diagnostics and try again.');
    })().finally(() => {
        modelLoadPromise = null;
        appState.modelLoadInFlight = false;
        renderControls();
        refreshStatus();
    });
    return modelLoadPromise;
}

// Resolves once the model is loaded, loading it (or joining a load) first.
async function ensureModelLoaded(onWait) {
    const statusResult = await api.checkServerStatus();
    if (!statusResult.success) {
        throw new Error(statusResult.error || 'The OCR backend is not running.');
    }
    if (statusResult.data?.model_loaded) {
        return;
    }
    if (onWait) {
        onWait();
    }
    await startModelLoad();
}

async function loadModel() {
    try {
        await startModelLoad();
        showMessage('Model loaded.', 'success');
    } catch (error) {
        showError(error, { title: 'The model could not be loaded' });
    } finally {
        hideProgress();
    }
}

// ============= Startup =============

window.addEventListener('DOMContentLoaded', () => {
    initializeUiMode();
    setupEventListeners();
    renderControls();
    initializeBackendState();
    initializeStartupStatus();
    initializeRetentionPolicy();
    updateQueueDisplay();
    setInterval(refreshStatus, 5000);
});

function formatStartupPhase(phase) {
    if (!phase) {
        return 'Starting';
    }
    if (STARTUP_PHASE_LABELS[phase]) {
        return STARTUP_PHASE_LABELS[phase];
    }
    return phase
        .split('-')
        .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
        .join(' ');
}

function renderStartupStatus(status) {
    if (!startupPanel || !status) {
        return;
    }
    appState.startup = status;

    const state = status.state || 'running';
    const progress = clampPercent(status.progress);

    if (startupHideTimer) {
        clearTimeout(startupHideTimer);
        startupHideTimer = null;
    }

    startupPanel.style.display = 'block';
    startupPanel.setAttribute('data-state', state);
    startupPhase.textContent = formatStartupPhase(status.phase);
    startupPercent.textContent = `${progress}%`;
    setProgressBarWidth(startupProgressBar, progress);

    let summary = status.message || 'Preparing application...';
    let details = '';
    if (state === 'error') {
        const described = uiErrors.describeStartupFailure(status.message);
        summary = described.summary;
        details = described.details;
        const tail = appState.backend.stderrTail;
        if (tail && !details.includes(tail)) {
            details = [details, 'Last backend output:', tail].filter(Boolean).join('\n');
        }
    }
    if (startupMessage.textContent !== summary) {
        startupMessage.textContent = summary;
    }
    startupDetails.hidden = !details;
    startupDetailsText.textContent = details;
    copyStartupDetailsBtn.hidden = !details;
    if (!details) {
        startupDetails.open = false;
    }
    renderControls();

    if (state === 'ready') {
        startupHideTimer = setTimeout(() => {
            startupPanel.style.display = 'none';
        }, 1600);
    }
}

async function initializeStartupStatus() {
    api.onStartupStatus((status) => {
        renderStartupStatus(status);
    });

    try {
        const status = await api.getStartupStatus();
        renderStartupStatus(status);
    } catch (error) {
        console.error('Failed to get startup status:', error);
    }
}

async function copyText(text, button, doneLabel = 'Copied!') {
    try {
        await navigator.clipboard.writeText(text);
        const original = button.textContent;
        button.textContent = doneLabel;
        setTimeout(() => {
            button.textContent = original;
        }, 1500);
    } catch (error) {
        showError(error, { title: 'Could not copy to the clipboard' });
    }
}

function setupEventListeners() {
    // Image selection
    selectBtn.addEventListener('click', (e) => {
        e.stopPropagation(); // Prevent triggering dropZone click
        selectImage();
    });
    clearBtn.addEventListener('click', clearImage);
    viewBoxesBtn.addEventListener('click', viewBoxesImage);
    viewTokensBtn.addEventListener('click', viewRawTokens);
    imagePreview.addEventListener('click', viewOriginalImage);
    imagePreview.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            viewOriginalImage();
        }
    });
    imagePreview.addEventListener('error', () => {
        if (imagePreview.getAttribute('src')) {
            imagePreview.style.display = 'none';
            selectedFileLabel.textContent = `${getBaseName(currentImagePath)} (no preview available)`;
        }
    });

    // Make entire drop zone clickable
    dropZone.addEventListener('click', selectImage);

    // Drag and drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('is-drag-over');
    });

    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dropZone.classList.remove('is-drag-over');
    });

    dropZone.addEventListener('drop', async (e) => {
        e.preventDefault();
        dropZone.classList.remove('is-drag-over');

        const file = e.dataTransfer.files[0];
        if (!file) {
            return;
        }
        if (!(file.type.startsWith('image/') || file.type === 'application/pdf' || isPdfPath(file.name))) {
            showMessage('Please drop an image or PDF file', 'error');
            return;
        }
        // File objects carry no path; the preload resolves it (and main
        // approves it for OCR) only for a file the user really dropped.
        const filePath = await api.getPathForFile(file);
        if (!filePath) {
            showMessage('The dropped file could not be opened. Choose it with the file picker instead.', 'error');
            return;
        }
        loadImage(filePath);
    });

    // OCR
    ocrBtn.addEventListener('click', performOCR);

    // Load model
    loadModelBtn.addEventListener('click', loadModel);

    // Copy results
    copyBtn.addEventListener('click', copyResults);

    // Download zip
    downloadZipBtn.addEventListener('click', downloadZip);
    downloadSearchablePdfBtn.addEventListener('click', downloadSearchablePdf);

    // Lightbox: a modal <dialog> (Escape closes it and focus returns).
    lightboxClose.addEventListener('click', closeLightbox);
    lightbox.addEventListener('click', (e) => {
        if (e.target === lightbox) {
            closeLightbox();
        }
    });
    lightbox.addEventListener('close', restoreFocusAfterDialog);

    // Settings
    pdfPageRange.addEventListener('input', () => {
        validatePageRangeField();
        updateCustomSettingsChip();
    });
    pdfPageRange.addEventListener('blur', () => {
        const parsed = validatePageRangeField();
        if (!parsed.error && pdfPageRange.value !== parsed.value) {
            pdfPageRange.value = parsed.value;
            validatePageRangeField();
        }
    });
    for (const control of [baseSize, imageSize, cropMode]) {
        control.addEventListener('change', updateCustomSettingsChip);
    }
    resetSettingsBtn.addEventListener('click', resetAdvancedSettings);

    // Startup panel
    restartBackendBtn.addEventListener('click', restartEngine);
    copyStartupDetailsBtn.addEventListener('click', () => copyText(startupDetailsText.textContent, copyStartupDetailsBtn));
    startupDiagnosticsBtn.addEventListener('click', () => exportDiagnosticsBundle(startupDiagnosticsBtn));
    preflightCloseBtn.addEventListener('click', () => {
        preflightPanel.style.display = 'none';
        preflightBtn.focus();
    });

    // Queue operations
    addFilesBtn.addEventListener('click', addFilesToQueue);
    addFolderBtn.addEventListener('click', addFolderToQueue);
    processQueueBtn.addEventListener('click', processQueue);
    pauseQueueBtn.addEventListener('click', pauseQueue);
    resumeQueueBtn.addEventListener('click', resumeQueue);
    cancelQueueBtn.addEventListener('click', cancelQueue);
    retryFailedBtn.addEventListener('click', retryFailedQueueItems);
    clearQueueBtn.addEventListener('click', clearQueue);
    openOutputBtn.addEventListener('click', openOutputFolder);
    preflightBtn.addEventListener('click', runPreflightCheck);
    diagnosticsBtn.addEventListener('click', () => exportDiagnosticsBundle(diagnosticsBtn));
    uiModeBasicBtn.addEventListener('click', () => applyUiMode('basic'));
    uiModeAdvancedBtn.addEventListener('click', () => applyUiMode('advanced'));

    // Retention
    saveRetentionBtn.addEventListener('click', saveRetentionPolicy);
    runCleanupBtn.addEventListener('click', runRetentionCleanup);
    retentionCleanupStartup.addEventListener('change', onStartupCleanupToggle);
    for (const input of [retentionOutputDays, retentionMaxRuns]) {
        input.addEventListener('input', renderRetentionHints);
    }
}

// ============= Modes and settings =============

function applyUiMode(nextMode) {
    uiMode = nextMode === 'advanced' ? 'advanced' : 'basic';
    document.body.setAttribute('data-ui-mode', uiMode);
    uiModeBasicBtn.classList.toggle('active', uiMode === 'basic');
    uiModeAdvancedBtn.classList.toggle('active', uiMode === 'advanced');
    uiModeBasicBtn.setAttribute('aria-pressed', String(uiMode === 'basic'));
    uiModeAdvancedBtn.setAttribute('aria-pressed', String(uiMode === 'advanced'));
    localStorage.setItem(UI_MODE_STORAGE_KEY, uiMode);
    updateCustomSettingsChip();
    updateResultActions();
}

// New installs start in Basic; a mode chosen earlier is kept.
function initializeUiMode() {
    applyUiMode(localStorage.getItem(UI_MODE_STORAGE_KEY) || 'basic');
    validatePageRangeField();
}

function validatePageRangeField() {
    const parsed = uiFormat.normalizePageRange(pdfPageRange.value);
    pdfPageRange.setAttribute('aria-invalid', parsed.error ? 'true' : 'false');
    pdfPageRangeHint.classList.toggle('is-error', Boolean(parsed.error));
    if (parsed.error) {
        pdfPageRangeHint.textContent = parsed.error;
    } else if (parsed.value) {
        pdfPageRangeHint.textContent = `Pages ${parsed.value} of each PDF. Set before Add Files.`;
    } else {
        pdfPageRangeHint.textContent = 'PDFs only. Set before Add Files.';
    }
    return parsed;
}

function hasCustomSettings() {
    return baseSize.value !== DEFAULT_OCR_SETTINGS.baseSize
        || imageSize.value !== DEFAULT_OCR_SETTINGS.imageSize
        || cropMode.checked !== DEFAULT_OCR_SETTINGS.cropMode
        || pdfPageRange.value.trim() !== DEFAULT_OCR_SETTINGS.pdfPageRange;
}

function updateCustomSettingsChip() {
    customSettingsChip.hidden = uiMode !== 'advanced' || !hasCustomSettings();
}

function resetAdvancedSettings() {
    baseSize.value = DEFAULT_OCR_SETTINGS.baseSize;
    imageSize.value = DEFAULT_OCR_SETTINGS.imageSize;
    cropMode.checked = DEFAULT_OCR_SETTINGS.cropMode;
    pdfPageRange.value = DEFAULT_OCR_SETTINGS.pdfPageRange;
    validatePageRangeField();
    updateCustomSettingsChip();
    promptType.focus();
}

/**
 * The settings for a run. Basic mode always sends the defaults (all pages);
 * Advanced sends the visible controls. The page range is checked (and
 * normalized, e.g. full-width digits) only when PDFs are involved.
 */
function collectOcrSettings({ includesPdf }) {
    const type = promptType.value;
    if (uiMode !== 'advanced') {
        return {
            promptType: type,
            baseSize: Number(DEFAULT_OCR_SETTINGS.baseSize),
            imageSize: Number(DEFAULT_OCR_SETTINGS.imageSize),
            cropMode: DEFAULT_OCR_SETTINGS.cropMode,
            pdfPageRange: ''
        };
    }
    let pageRange = '';
    if (includesPdf) {
        const parsed = validatePageRangeField();
        if (parsed.error) {
            throw new InputError(`PDF Pages: ${parsed.error}`);
        }
        pageRange = parsed.value;
    }
    return {
        promptType: type,
        baseSize: parseInt(baseSize.value, 10),
        imageSize: parseInt(imageSize.value, 10),
        cropMode: cropMode.checked,
        pdfPageRange: pageRange
    };
}

function reportInputError(error) {
    if (error instanceof InputError) {
        showMessage(error.message, 'warning');
        pdfPageRange.focus();
        return true;
    }
    return false;
}

// ============= Retention =============

function parseLimit(input, max) {
    const text = String(input.value ?? '').trim();
    if (!/^\d+$/.test(text) || Number(text) > max) {
        return { error: `Enter a whole number from 0 (Unlimited) to ${max}.` };
    }
    return { value: Number(text) };
}

// The limits on screen, or {error}.
function readRetentionInputs() {
    const days = parseLimit(retentionOutputDays, 3650);
    const runs = parseLimit(retentionMaxRuns, 1000);
    retentionOutputDays.setAttribute('aria-invalid', days.error ? 'true' : 'false');
    retentionMaxRuns.setAttribute('aria-invalid', runs.error ? 'true' : 'false');
    if (days.error || runs.error) {
        return { error: days.error || runs.error };
    }
    return { outputRetentionDays: days.value, maxQueueRuns: runs.value };
}

function renderRetentionHints() {
    const days = parseLimit(retentionOutputDays, 3650);
    const runs = parseLimit(retentionMaxRuns, 1000);
    retentionOutputDaysHint.textContent = days.error ? days.error : (days.value === 0 ? '0 = Unlimited' : uiRetention.formatLimit(days.value, 'day'));
    retentionMaxRunsHint.textContent = runs.error ? runs.error : (runs.value === 0 ? '0 = Unlimited' : uiRetention.formatLimit(runs.value, 'run'));
    if (!days.error && !runs.error) {
        retentionSummary.textContent = uiRetention.describeRetentionLimits({
            outputRetentionDays: days.value,
            maxQueueRuns: runs.value
        });
    }
}

function applyRetentionPolicy(policy) {
    retentionPolicyState = policy || {};
    retentionOutputDays.value = String(retentionPolicyState.outputRetentionDays ?? 0);
    retentionMaxRuns.value = String(retentionPolicyState.maxQueueRuns ?? 0);
    retentionCleanupStartup.checked = Boolean(retentionPolicyState.cleanupOnStartup);
    renderRetentionHints();
}

async function initializeRetentionPolicy() {
    try {
        const result = await api.getRetentionPolicy();
        if (!result.success) {
            retentionStatus.textContent = `Couldn't read the retention policy: ${uiErrors.describeError(result.error).summary}`;
            return;
        }
        applyRetentionPolicy(result.data);
        const notices = result.notices || {};
        retentionOutputsDir = notices.outputsDir || '';
        const lines = [];
        if (notices.startupCleanupNeedsConfirmation) {
            lines.push('Cleanup at startup is off until you turn it on again and confirm what it deletes. Your earlier limits are filled in below.');
        }
        if (notices.lastStartupCleanup && notices.lastStartupCleanup.removedQueueRuns > 0) {
            lines.push(`At startup: ${uiRetention.describeCleanupReport(notices.lastStartupCleanup)}`);
        }
        retentionStatus.textContent = lines.join(' ');
        // The retention panel is Advanced-only; these notices reach Basic mode too.
        for (const notice of uiRetention.describeStartupNotices(notices)) {
            showNotice(notice.tone, {
                title: notice.title,
                summary: notice.text,
                actions: [{
                    label: 'Review retention settings',
                    run: (card) => {
                        removeMessage(card);
                        revealRetentionSettings();
                    }
                }]
            });
        }
    } catch (error) {
        console.error('Failed to load retention policy:', error);
    }
}

function revealRetentionSettings() {
    applyUiMode('advanced');
    retentionPanel.scrollIntoView({ block: 'nearest' });
    retentionOutputDays.focus();
}

// One retention action at a time: a second click while a preview or a
// confirmation is pending would otherwise replace (and cancel) its dialog.
// The buttons stay enabled so keyboard focus can return to them.
let retentionBusy = false;

function setRetentionBusy(busy) {
    retentionBusy = busy;
    retentionPanel.setAttribute('aria-busy', String(busy));
}

async function withRetentionLock(task) {
    if (retentionBusy) {
        return;
    }
    setRetentionBusy(true);
    try {
        await task();
    } finally {
        setRetentionBusy(false);
    }
}

let retentionDialogResolve = null;

function finishRetentionDialog(confirmed) {
    const resolve = retentionDialogResolve;
    retentionDialogResolve = null;
    if (retentionDialog.open) {
        retentionDialog.close();
    }
    if (resolve) {
        resolve(confirmed);
    }
}

retentionDialogConfirm.addEventListener('click', () => finishRetentionDialog(true));
retentionDialogCancel.addEventListener('click', () => finishRetentionDialog(false));
retentionDialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    finishRetentionDialog(false);
});
retentionDialog.addEventListener('close', () => {
    // The close event of a dialog that confirmWithDialog replaced arrives after
    // the new one opened; it must not cancel the new one.
    if (retentionDialog.open) {
        return;
    }
    finishRetentionDialog(false);
    restoreFocusAfterDialog();
});

// A modal confirmation; resolves true only when the confirm button is pressed.
// Cancel has the focus, so Enter or Escape never deletes anything.
function confirmWithDialog({ title, intro, rows = [], total = '', note = '', confirmLabel = '', cancelLabel = 'Cancel' }) {
    if (retentionDialogResolve) {
        finishRetentionDialog(false);
    }
    retentionDialogTitle.textContent = title;
    retentionDialogIntro.textContent = intro;
    retentionDialogRows.replaceChildren(...rows.map((row) => {
        const tr = document.createElement('tr');
        tr.dataset.runId = row.id;
        for (const value of [row.id, row.date, row.size, row.reason]) {
            tr.appendChild(createElement('td', { text: value }));
        }
        return tr;
    }));
    retentionDialogList.hidden = rows.length === 0;
    retentionDialogTotal.textContent = total;
    retentionDialogTotal.hidden = !total;
    retentionDialogNote.textContent = note;
    retentionDialogNote.hidden = !note;
    retentionDialogConfirm.textContent = confirmLabel;
    retentionDialogConfirm.hidden = !confirmLabel;
    retentionDialogCancel.textContent = cancelLabel;
    return new Promise((resolve) => {
        retentionDialogResolve = resolve;
        openModal(retentionDialog);
        retentionDialogCancel.focus();
    });
}

async function previewCleanup(criteria) {
    const preview = await api.previewRetentionCleanup(criteria);
    if (!preview.success) {
        throw new Error(preview.error || 'The cleanup preview failed.');
    }
    if (preview.data && preview.data.outputsDir) {
        retentionOutputsDir = preview.data.outputsDir;
    }
    return preview.data;
}

// Asks before cleanup at startup is turned on for these limits.
async function confirmStartupCleanup(criteria) {
    const preview = await previewCleanup(criteria);
    const text = uiRetention.describeStartupCleanup(criteria, retentionOutputsDir, preview);
    if (!text.allowed) {
        await confirmWithDialog({ title: text.heading, intro: text.body, cancelLabel: 'Close' });
        return false;
    }
    return confirmWithDialog({
        title: text.heading,
        intro: text.body,
        note: text.now,
        confirmLabel: 'Turn on cleanup at startup'
    });
}

function sameLimits(a, b) {
    return Boolean(a && b)
        && Number(a.outputRetentionDays) === Number(b.outputRetentionDays)
        && Number(a.maxQueueRuns) === Number(b.maxQueueRuns);
}

async function savePolicyRequest(request) {
    const result = await api.updateRetentionPolicy(request);
    if (!result.success) {
        retentionStatus.textContent = `Not saved: ${uiErrors.describeError(result.error).summary}`;
        return false;
    }
    applyRetentionPolicy(result.data);
    return true;
}

function onStartupCleanupToggle() {
    if (retentionBusy) {
        // Another retention action is pending: undo this click.
        retentionCleanupStartup.checked = !retentionCleanupStartup.checked;
        return Promise.resolve();
    }
    return withRetentionLock(toggleStartupCleanup);
}

async function toggleStartupCleanup() {
    const criteria = readRetentionInputs();
    if (criteria.error) {
        retentionCleanupStartup.checked = Boolean(retentionPolicyState && retentionPolicyState.cleanupOnStartup);
        retentionStatus.textContent = criteria.error;
        return;
    }
    if (!retentionCleanupStartup.checked) {
        if (await savePolicyRequest({ ...criteria, cleanupOnStartup: false })) {
            retentionStatus.textContent = 'Cleanup at startup is off. Nothing is deleted when the app starts.';
        }
        return;
    }
    // Stays off until the user confirms what each launch would delete.
    retentionCleanupStartup.checked = false;
    try {
        if (!(await confirmStartupCleanup(criteria))) {
            retentionStatus.textContent = 'Cleanup at startup stays off.';
            return;
        }
        if (await savePolicyRequest({ ...criteria, cleanupOnStartup: true, confirmStartupCleanup: true })) {
            retentionStatus.textContent = `Cleanup at startup is on. ${uiRetention.describeRetentionLimits(criteria)}`;
        }
    } catch (error) {
        retentionStatus.textContent = `Not saved: ${uiErrors.describeError(error).summary}`;
    }
}

function saveRetentionPolicy() {
    return withRetentionLock(saveRetentionPolicyNow);
}

async function saveRetentionPolicyNow() {
    const criteria = readRetentionInputs();
    if (criteria.error) {
        retentionStatus.textContent = criteria.error;
        return;
    }
    const request = { ...criteria, cleanupOnStartup: retentionCleanupStartup.checked };
    try {
        // New limits change what each launch deletes, so they are confirmed again.
        if (request.cleanupOnStartup && !sameLimits(criteria, retentionPolicyState)) {
            if (!(await confirmStartupCleanup(criteria))) {
                retentionStatus.textContent = 'Nothing was saved.';
                return;
            }
            request.confirmStartupCleanup = true;
        }
        retentionStatus.textContent = 'Saving…';
        if (await savePolicyRequest(request)) {
            retentionStatus.textContent = `Policy saved. ${uiRetention.describeRetentionLimits(criteria)}`;
        }
    } catch (error) {
        retentionStatus.textContent = `Not saved: ${uiErrors.describeError(error).summary}`;
    }
}

// Lists the runs the on-screen limits select and deletes exactly those, after confirmation.
function runRetentionCleanup() {
    return withRetentionLock(runRetentionCleanupNow);
}

async function runRetentionCleanupNow() {
    const criteria = readRetentionInputs();
    if (criteria.error) {
        retentionStatus.textContent = criteria.error;
        return;
    }
    retentionStatus.textContent = 'Listing the runs these limits select…';
    try {
        const preview = await previewCleanup(criteria);
        const view = uiRetention.describePreview(preview);
        if (view.empty) {
            retentionStatus.textContent = view.intro;
            await confirmWithDialog({ title: view.heading, intro: view.intro, cancelLabel: 'Close' });
            return;
        }
        retentionStatus.textContent = 'Waiting for you to confirm the list…';
        const confirmed = await confirmWithDialog({
            title: view.heading,
            intro: view.intro,
            rows: view.rows,
            total: view.total,
            confirmLabel: view.confirmLabel
        });
        if (!confirmed) {
            retentionStatus.textContent = 'Nothing was deleted.';
            return;
        }
        retentionStatus.textContent = 'Deleting the listed runs…';
        const result = await api.applyRetentionCleanup({
            runIds: preview.runs.map((run) => run.id),
            outputRetentionDays: preview.criteria.outputRetentionDays,
            maxQueueRuns: preview.criteria.maxQueueRuns
        });
        if (!result.success) {
            retentionStatus.textContent = `Cleanup failed: ${uiErrors.describeError(result.error).summary}`;
            return;
        }
        retentionStatus.textContent = uiRetention.describeCleanupReport(result.data);
    } catch (error) {
        retentionStatus.textContent = `Cleanup failed: ${uiErrors.describeError(error).summary}`;
    }
}

// ============= Preflight and diagnostics =============

async function runPreflightCheck() {
    preflightSummary.textContent = 'Checking...';
    preflightDetails.textContent = '';
    preflightPanel.style.display = 'block';

    const result = await api.runPreflightCheck();
    if (!result.success) {
        preflightSummary.textContent = 'Failed';
        preflightDetails.textContent = uiErrors.describeError(result.error || 'Preflight check failed').summary;
        return;
    }

    const data = result.data || {};
    const free = data.freeDiskBytes;
    const diskOk = data.diskOk;
    preflightSummary.textContent = diskOk === null ? 'Disk check unavailable' : (diskOk ? 'Disk OK' : 'Low disk');
    preflightDetails.textContent = [
        `Setup complete: ${data.setupComplete ? 'Yes' : 'No'}`,
        `Model cache present: ${data.modelCachePresent ? 'Yes' : 'No'}`,
        `Expected download: ${formatBytes(data.expectedDownloadBytes)}`,
        `Estimated required space: ${formatBytes(data.expectedRequiredBytes)}`,
        `Free disk space: ${free === null ? 'Unknown' : formatBytes(free)}`,
        `Estimated time @100 Mbps: ${data.estimatedMinutes?.fast_100mbps ?? 0} min`,
        `Estimated time @30 Mbps: ${data.estimatedMinutes?.typical_30mbps ?? 0} min`,
        `Estimated time @10 Mbps: ${data.estimatedMinutes?.slow_10mbps ?? 0} min`
    ].join('\n');
}

async function exportDiagnosticsBundle(button = diagnosticsBtn) {
    button.disabled = true;
    const original = button.textContent;
    button.textContent = 'Exporting...';
    try {
        const result = await api.exportDiagnostics();
        if (result.success) {
            button.textContent = 'Diagnostics Saved';
            showMessage(`Diagnostics exported: ${result.filePath}`, 'success');
        } else if (!result.canceled) {
            showError(result.error, { title: 'Diagnostics export failed' });
        }
    } catch (error) {
        showError(error, { title: 'Diagnostics export failed' });
    } finally {
        setTimeout(() => {
            button.textContent = original;
            button.disabled = false;
        }, 1200);
    }
}

// ============= Input =============

async function selectImage() {
    if (appState.ocrState !== 'idle') {
        return;
    }
    const result = await api.selectImage();

    if (result.success) {
        await loadImage(result.filePath);
    }
}

function setPlaceholder(text) {
    resultsContent.classList.remove('is-plain', 'is-document');
    resultsContent.removeAttribute('lang');
    resultsContent.replaceChildren(createElement('p', { className: 'placeholder-text', text, attrs: { dir: 'auto' } }));
}

function clearOverlay() {
    ocrBoxesOverlay.replaceChildren();
    ocrBoxesOverlay.removeAttribute('viewBox');
    lastBoxCount = 0;
}

function clearStage() {
    ocrPreviewImage.removeAttribute('src');
    ocrPreviewImage.style.display = 'none';
    clearOverlay();
}

// Forget the inspector's output: its actions disappear with it.
function clearOutput() {
    output = null;
    updateResultActions();
}

function updateResultActions() {
    const single = output && output.source === 'single' ? output : null;
    const show = (button, visible) => {
        button.style.display = visible ? 'inline-block' : 'none';
    };
    show(copyBtn, Boolean(single && single.resultText));
    show(downloadZipBtn, Boolean(single && single.promptType === 'document' && single.resultText));
    show(downloadSearchablePdfBtn, Boolean(single && single.isPdf && isPdfPath(single.inputPath)));
    const advanced = uiMode === 'advanced';
    show(viewTokensBtn, Boolean(single && single.rawTokens && advanced));
    show(viewBoxesBtn, Boolean(single && single.rawTokens && advanced && !isPdfPath(single.inputPath)));
}

async function loadImage(filePath) {
    if (appState.ocrState !== 'idle') {
        showMessage('Wait for the current OCR run to finish before choosing another file.', 'warning');
        return;
    }
    if (!filePath) {
        return;
    }
    currentImagePath = filePath;
    dropZone.classList.remove('is-drag-over');
    const isPdf = isPdfPath(filePath);
    const fileName = getBaseName(filePath);

    if (isPdf) {
        imagePreview.removeAttribute('src');
        imagePreview.style.display = 'none';
        selectedFileLabel.textContent = `PDF: ${fileName}`;
    } else {
        const fileUrl = uiFormat.toFileUrl(filePath);
        if (fileUrl) {
            imagePreview.src = fileUrl;
            imagePreview.style.display = 'block';
        } else {
            imagePreview.removeAttribute('src');
            imagePreview.style.display = 'none';
        }
        imagePreview.alt = `${fileName}. Activate to view full size.`;
        selectedFileLabel.textContent = fileName;
    }
    selectedFileLabel.title = filePath;
    selectedFileLabel.style.display = 'block';

    dropZone.style.display = 'none';
    previewSection.style.display = 'block';

    // A new input invalidates the previous single result; a running queue keeps its view.
    if (!appState.queueRunInFlight) {
        clearOutput();
        clearStage();
        setPlaceholder('Run OCR to read this file.');
    }

    renderControls();
    await refreshStatus();
}

function clearImage() {
    if (appState.ocrState !== 'idle') {
        return;
    }
    currentImagePath = null;
    dropZone.classList.remove('is-drag-over');
    imagePreview.removeAttribute('src');
    imagePreview.style.display = 'block';
    selectedFileLabel.textContent = '';
    selectedFileLabel.removeAttribute('title');
    selectedFileLabel.style.display = 'none';

    dropZone.style.display = 'block';
    previewSection.style.display = 'none';

    if (!appState.queueRunInFlight) {
        clearOutput();
        clearStage();
        setPlaceholder('OCR results will appear here.');
        hideProgress();
    }
    renderControls();
}

// ============= Lightbox =============

let focusBeforeDialog = null;

function openModal(dialog) {
    if (dialog.open) {
        return;
    }
    focusBeforeDialog = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog.showModal();
}

function restoreFocusAfterDialog() {
    const target = focusBeforeDialog;
    focusBeforeDialog = null;
    if (target && target.isConnected && !lightbox.open && !retentionDialog.open) {
        target.focus();
    }
}

function openLightbox(imageSrc, altText = 'Full size image') {
    lightboxImage.src = imageSrc;
    lightboxImage.alt = altText;
    lightboxImage.hidden = false;
    lightboxText.hidden = true;
    lightboxText.textContent = '';
    openModal(lightbox);
    lightboxClose.focus();
}

function openLightboxWithText(text) {
    lightboxText.textContent = text;
    const lang = uiFormat.detectCjkLanguage(text);
    if (lang) {
        lightboxText.setAttribute('lang', lang);
    } else {
        lightboxText.removeAttribute('lang');
    }
    lightboxText.hidden = false;
    lightboxImage.hidden = true;
    lightboxImage.removeAttribute('src');
    openModal(lightbox);
    lightboxText.focus();
}

function closeLightbox() {
    if (lightbox.open) {
        lightbox.close();
    }
}

function viewOriginalImage() {
    if (!currentImagePath) {
        return;
    }
    if (isPdfPath(currentImagePath)) {
        showMessage('Original preview is not available for PDF files', 'warning');
        return;
    }
    const fileUrl = uiFormat.toFileUrl(currentImagePath);
    if (fileUrl) {
        openLightbox(fileUrl, getBaseName(currentImagePath));
    }
}

function loadImageElement(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error('The image could not be loaded.'));
        img.src = url;
    });
}

function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function boxLabelText(box) {
    return box.isType ? box.type : uiFormat.truncateGraphemes(box.content, 30);
}

async function viewBoxesImage() {
    const run = output && output.source === 'single' ? output : null;
    if (!run || !run.inputPath) return;
    if (isPdfPath(run.inputPath)) {
        showMessage('Boxes image view is only available for image files', 'warning');
        return;
    }

    let img;
    try {
        img = await loadImageElement(uiFormat.toFileUrl(run.inputPath));
    } catch (error) {
        showError(`Couldn't open ${getBaseName(run.inputPath)} to draw the boxes. It may have been moved, renamed or deleted.`, {
            title: 'View Boxes Image'
        });
        return;
    }

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    ctx.drawImage(img, 0, 0);

    const boxes = run.rawTokens
        ? uiGrounding.parseGroundingBoxes(run.rawTokens, { promptType: run.promptType, isOcrComplete: true })
        : [];
    boxes.forEach((box) => {
        const x1 = (box.x1 / DEEPSEEK_COORD_MAX) * canvas.width;
        const y1 = (box.y1 / DEEPSEEK_COORD_MAX) * canvas.height;
        const x2 = (box.x2 / DEEPSEEK_COORD_MAX) * canvas.width;
        const y2 = (box.y2 / DEEPSEEK_COORD_MAX) * canvas.height;

        const color = TYPE_COLORS[box.type] || '#FF1493';
        const isUnknownType = !TYPE_COLORS[box.type];

        ctx.fillStyle = isUnknownType ? 'rgba(0, 255, 0, 0.3)' : hexToRgba(color, 0.1);
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);

        ctx.strokeStyle = color;
        ctx.lineWidth = isUnknownType ? 3 : 2;
        ctx.globalAlpha = 0.9;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.globalAlpha = 1.0;

        const displayText = boxLabelText(box);
        ctx.font = LABEL_FONT;
        const labelWidth = ctx.measureText(displayText).width + LABEL_PADDING * 2;
        const labelY = Math.max(0, y1 - LABEL_HEIGHT);

        ctx.fillStyle = color;
        ctx.globalAlpha = 0.95;
        ctx.fillRect(x1, labelY, labelWidth, LABEL_HEIGHT);
        ctx.globalAlpha = 1.0;

        ctx.fillStyle = isUnknownType ? '#00FF00' : 'white';
        ctx.fillText(displayText, x1 + LABEL_PADDING, labelY + 13);
    });

    openLightbox(canvas.toDataURL('image/png'), `${getBaseName(run.inputPath)} with detected boxes`);
}

function viewRawTokens() {
    if (output && output.rawTokens) {
        openLightboxWithText(output.rawTokens);
    }
}

// ============= Overlay =============

let measureCanvasContext = null;

function measureLabelWidth(text) {
    if (!measureCanvasContext) {
        measureCanvasContext = document.createElement('canvas').getContext('2d');
    }
    measureCanvasContext.font = LABEL_FONT;
    return measureCanvasContext.measureText(text).width;
}

function renderBoxes(boxes, imageWidth, imageHeight, runPromptType) {
    if (!imageWidth || !imageHeight || boxes.length === 0) {
        return;
    }

    // Set SVG viewBox to match image dimensions (only once)
    if (!ocrBoxesOverlay.hasAttribute('viewBox')) {
        ocrBoxesOverlay.setAttribute('viewBox', `0 0 ${imageWidth} ${imageHeight}`);
        ocrBoxesOverlay.setAttribute('preserveAspectRatio', 'none');
    }

    // OCR Text and Document modes have interactive boxes
    const isInteractive = runPromptType === 'ocr' || runPromptType === 'document';

    // Only add new boxes that haven't been rendered yet
    const newBoxes = boxes.slice(lastBoxCount);

    newBoxes.forEach((box) => {
        // Scale coordinates from 0-999 normalized space to actual image dimensions
        const scaledX1 = (box.x1 / DEEPSEEK_COORD_MAX) * imageWidth;
        const scaledY1 = (box.y1 / DEEPSEEK_COORD_MAX) * imageHeight;
        const scaledX2 = (box.x2 / DEEPSEEK_COORD_MAX) * imageWidth;
        const scaledY2 = (box.y2 / DEEPSEEK_COORD_MAX) * imageHeight;

        // Get color for this box type - use bright pink/green if unknown
        const color = TYPE_COLORS[box.type] || '#FF1493';
        const isUnknownType = !TYPE_COLORS[box.type];

        const group = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        group.setAttribute('class', 'ocr-box-group');

        const fillRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        fillRect.setAttribute('x', scaledX1);
        fillRect.setAttribute('y', scaledY1);
        fillRect.setAttribute('width', Math.max(0, scaledX2 - scaledX1));
        fillRect.setAttribute('height', Math.max(0, scaledY2 - scaledY1));
        fillRect.setAttribute('fill', isUnknownType ? '#00FF00' : color);
        fillRect.setAttribute('opacity', isUnknownType ? '0.3' : '0.1');
        fillRect.setAttribute('class', 'ocr-box-fill');

        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', scaledX1);
        rect.setAttribute('y', scaledY1);
        rect.setAttribute('width', Math.max(0, scaledX2 - scaledX1));
        rect.setAttribute('height', Math.max(0, scaledY2 - scaledY1));
        rect.setAttribute('fill', 'none');
        rect.setAttribute('stroke', color);
        rect.setAttribute('stroke-width', isUnknownType ? '3' : '2');
        rect.setAttribute('opacity', '0.9');
        rect.setAttribute('class', 'ocr-box-border');

        const displayText = boxLabelText(box);
        const labelY = Math.max(0, scaledY1 - LABEL_HEIGHT);

        const labelBg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        labelBg.setAttribute('x', scaledX1);
        labelBg.setAttribute('y', labelY);
        labelBg.setAttribute('height', LABEL_HEIGHT);
        labelBg.setAttribute('fill', color);
        labelBg.setAttribute('opacity', '0.95');
        labelBg.setAttribute('class', 'ocr-box-label-bg');

        const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        label.setAttribute('x', scaledX1 + LABEL_PADDING);
        label.setAttribute('y', labelY + 13);
        label.setAttribute('fill', isUnknownType ? '#00FF00' : 'white');
        label.setAttribute('font-size', '12');
        label.setAttribute('font-family', 'system-ui, -apple-system, "Segoe UI", sans-serif');
        label.setAttribute('font-weight', isUnknownType ? '700' : '500');
        label.setAttribute('class', 'ocr-box-label-text');
        const labelLang = uiFormat.detectCjkLanguage(displayText);
        if (labelLang) {
            label.setAttribute('lang', labelLang);
        }
        label.textContent = displayText;

        // OCR mode: text boxes copy their text; Document mode: type boxes copy the following text.
        let isClickable = false;
        let copyContent = '';

        if (runPromptType === 'ocr') {
            isClickable = !box.isType && isInteractive;
            copyContent = box.content;
        } else if (runPromptType === 'document') {
            isClickable = Boolean(box.isType && box.isComplete && box.textContent && isInteractive);
            copyContent = box.textContent;
        }

        if (isClickable) {
            group.classList.add('is-clickable');

            group.addEventListener('mouseenter', (e) => {
                fillRect.setAttribute('opacity', '0.3');
                rect.setAttribute('stroke-width', isUnknownType ? '4' : '3');
                labelBg.setAttribute('opacity', '1');
                e.stopPropagation();
            });

            group.addEventListener('mouseleave', (e) => {
                fillRect.setAttribute('opacity', isUnknownType ? '0.3' : '0.1');
                rect.setAttribute('stroke-width', isUnknownType ? '3' : '2');
                labelBg.setAttribute('opacity', '0.95');
                e.stopPropagation();
            });

            group.addEventListener('click', async (e) => {
                e.stopPropagation();
                try {
                    await navigator.clipboard.writeText(copyContent);
                    const originalBg = labelBg.getAttribute('fill');
                    const originalText = label.textContent;
                    labelBg.setAttribute('fill', '#10B981');
                    label.textContent = '✓ Copied!';
                    setTimeout(() => {
                        labelBg.setAttribute('fill', originalBg);
                        label.textContent = originalText;
                    }, 1000);
                } catch (err) {
                    console.error('Failed to copy text:', err);
                }
            });

            const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
            title.textContent = `Click to copy: ${uiFormat.truncateGraphemes(copyContent, 50)}`;
            group.appendChild(title);
        } else if (box.isType && runPromptType === 'document' && !box.isComplete) {
            group.classList.add('is-pending');
        }

        group.appendChild(fillRect);
        group.appendChild(rect);
        group.appendChild(labelBg);
        group.appendChild(label);
        ocrBoxesOverlay.appendChild(group);

        // Size the label background from the rendered text (CJK and emoji are wide).
        let textWidth = 0;
        try {
            textWidth = label.getComputedTextLength();
        } catch (error) {
            textWidth = 0;
        }
        textWidth = Math.max(textWidth, measureLabelWidth(displayText));
        labelBg.setAttribute('width', Math.ceil(textWidth + LABEL_PADDING * 2));
    });

    lastBoxCount = boxes.length;
}

function waitForPreviewImage(src, timeoutMs) {
    return new Promise((resolve) => {
        let settled = false;
        const finalize = () => {
            if (settled) {
                return;
            }
            settled = true;
            const width = ocrPreviewImage.naturalWidth;
            const height = ocrPreviewImage.naturalHeight;
            if (width > 0 && height > 0) {
                ocrPreviewImage.style.display = 'block';
            }
            resolve({ width, height });
        };
        ocrPreviewImage.style.display = 'none';
        ocrPreviewImage.onload = finalize;
        ocrPreviewImage.onerror = finalize;
        if (src) {
            ocrPreviewImage.src = src;
        } else {
            ocrPreviewImage.removeAttribute('src');
            finalize();
        }
        setTimeout(finalize, timeoutMs);
    });
}

// ============= Results =============

function setResultLanguage(element, text) {
    const lang = uiFormat.detectCjkLanguage(text);
    if (lang) {
        element.setAttribute('lang', lang);
    } else {
        element.removeAttribute('lang');
    }
}

// Plain text in the results panel; each line takes the direction of its own text.
function renderPlainText(text) {
    resultsContent.classList.remove('is-document');
    resultsContent.classList.add('is-plain');
    resultsContent.textContent = text;
    setResultLanguage(resultsContent, text);
}

function renderDocument(markdownText, runFolder) {
    resultsContent.classList.remove('is-plain');
    resultsContent.classList.add('is-document');
    renderMarkdownInto(resultsContent, markdownText, runFolder);
    setResultLanguage(resultsContent, markdownText);
}

// What the text panel shows while a run streams tokens.
function renderLiveText(tokenText, runPromptType) {
    if (runPromptType === 'ocr') {
        const lines = uiGrounding.extractGroundingText(tokenText);
        if (lines) {
            renderPlainText(lines);
        }
    } else {
        renderPlainText(tokenText);
    }
}

function textOf(value) {
    if (typeof value === 'string') {
        return value;
    }
    if (value === null || value === undefined) {
        return '';
    }
    return typeof value === 'object' ? JSON.stringify(value, null, 2) : String(value);
}

function showSingleResult(data, run) {
    const runPromptType = data.prompt_type || run.promptType;
    const rawTokens = typeof data.raw_tokens === 'string' && data.raw_tokens ? data.raw_tokens : null;
    let resultText;
    if (runPromptType === 'document') {
        resultText = textOf(data.result);
        renderDocument(resultText, data.run_folder);
    } else if (runPromptType === 'ocr') {
        // The backend's normalized text is complete; raw tokens feed the overlay,
        // and the text only when the result is blank (torch before F33).
        resultText = uiGrounding.selectOcrText(textOf(data.result), rawTokens);
        renderPlainText(resultText);
    } else {
        resultText = rawTokens || textOf(data.result);
        renderPlainText(resultText);
    }
    output = {
        source: 'single',
        runId: run.runId,
        inputPath: run.inputPath,
        promptType: runPromptType,
        resultText,
        rawTokens,
        isPdf: Boolean(data.is_pdf),
        pageLabels: Array.isArray(data.page_labels) ? data.page_labels : null
    };
    updateResultActions();
}

function showRunError(error) {
    clearOverlay();
    clearOutput();
    const described = showError(error, { title: 'OCR failed' });
    const box = createElement('div', { className: 'result-error', attrs: { role: 'note' } });
    box.appendChild(createElement('p', { className: 'result-error-title', text: 'OCR failed' }));
    box.appendChild(createElement('p', { text: described.summary, attrs: { dir: 'auto' } }));
    resultsContent.classList.remove('is-plain', 'is-document');
    resultsContent.replaceChildren(box);
}

async function performOCR() {
    if (!currentImagePath || appState.ocrState !== 'idle' || appState.queueRunInFlight) return;

    const inputPath = currentImagePath;
    const isCurrentPdf = isPdfPath(inputPath);
    let settings;
    try {
        settings = collectOcrSettings({ includesPdf: isCurrentPdf });
    } catch (error) {
        if (!reportInputError(error)) {
            showError(error);
        }
        return;
    }

    runCounter += 1;
    const run = { runId: runCounter, inputPath, promptType: settings.promptType };
    let tokenPollInterval = null;
    let imageNaturalWidth = 0;
    let imageNaturalHeight = 0;

    try {
        clearOutput();
        setOcrState('preparing');
        showProgress('Preparing OCR…');

        await ensureModelLoaded(() => {
            setOcrState('waiting-model');
            showProgress('Waiting for the model to load…');
        });

        setOcrState('processing');
        showProgress('Starting OCR…');
        const ocrStartedAt = Date.now();

        setPlaceholder(`Reading ${getBaseName(inputPath)}…`);
        clearStage();

        if (!isCurrentPdf) {
            const size = await waitForPreviewImage(uiFormat.toFileUrl(inputPath), 2000);
            imageNaturalWidth = size.width;
            imageNaturalHeight = size.height;
        }
        let lastPdfPageUrl = null;
        let pollBusy = false;

        tokenPollInterval = setInterval(async () => {
            if (pollBusy) {
                return;
            }
            pollBusy = true;
            try {
                const data = await fetchProgress();

                if (data.status === 'loading') {
                    const percent = clampPercent(data.progress_percent || 0);
                    const stageText = data.message || data.stage || 'Loading model...';
                    progressStatus.textContent = `Loading model ${percent}% - ${stageText}`;
                    return;
                }

                if (data.status === 'processing') {
                    const elapsedSeconds = Math.max(1, Math.floor((Date.now() - ocrStartedAt) / 1000));
                    if (data.chars_generated > 0) {
                        progressStatus.textContent = `${data.chars_generated} characters generated (${elapsedSeconds}s)`;
                    } else if (data.message) {
                        const hasElapsedInMessage = /\belapsed\b/i.test(data.message);
                        progressStatus.textContent = hasElapsedInMessage
                            ? data.message
                            : `${data.message} (${elapsedSeconds}s)`;
                    } else {
                        progressStatus.textContent = `Processing OCR... (${elapsedSeconds}s)`;
                    }

                    // For PDFs, show the page being read (served by the backend).
                    if (isCurrentPdf && data.current_page_image && lastPdfPageUrl !== data.current_page_image) {
                        lastPdfPageUrl = data.current_page_image;
                        clearOverlay();
                        const size = await waitForPreviewImage(`ocr-backend://local/current_page_image?t=${Date.now()}`, 2000);
                        imageNaturalWidth = size.width;
                        imageNaturalHeight = size.height;
                    }

                    if (data.raw_token_stream) {
                        const boxes = uiGrounding.parseGroundingBoxes(data.raw_token_stream, {
                            promptType: run.promptType,
                            isOcrComplete: false
                        });
                        renderBoxes(boxes, imageNaturalWidth, imageNaturalHeight, run.promptType);
                        renderLiveText(data.raw_token_stream, run.promptType);
                    }
                }
            } catch (error) {
                const elapsedSeconds = Math.max(1, Math.floor((Date.now() - ocrStartedAt) / 1000));
                progressStatus.textContent = `Processing OCR... (${elapsedSeconds}s)`;
            } finally {
                pollBusy = false;
            }
        }, 700); // Poll less frequently to reduce backend contention during long OCR runs

        const result = await api.performOCR({
            imagePath: inputPath,
            ...settings
        });

        clearInterval(tokenPollInterval);
        tokenPollInterval = null;

        if (result.success) {
            const rawTokens = result.data.raw_tokens;
            if (rawTokens && imageNaturalWidth && imageNaturalHeight) {
                clearOverlay();
                const boxes = uiGrounding.parseGroundingBoxes(rawTokens, {
                    promptType: result.data.prompt_type || run.promptType,
                    isOcrComplete: true
                });
                renderBoxes(boxes, imageNaturalWidth, imageNaturalHeight, result.data.prompt_type || run.promptType);
            }
            showSingleResult(result.data, run);
            showMessage('OCR completed.', 'success');
        } else {
            showRunError(result.error);
        }
    } catch (error) {
        if (!reportInputError(error)) {
            showRunError(error);
        }
    } finally {
        if (tokenPollInterval) {
            clearInterval(tokenPollInterval);
        }
        setOcrState('idle');
        hideProgress();
        await refreshStatus();
    }
}

function copyResults() {
    const text = output && output.source === 'single' ? output.resultText : '';
    if (!text) {
        return;
    }
    copyText(text, copyBtn);
}

async function downloadZip() {
    const run = output && output.source === 'single' ? output : null;
    if (!run || !run.resultText || run.promptType !== 'document') {
        showMessage('There is no document result to save.', 'warning');
        return;
    }

    const originalText = downloadZipBtn.textContent;
    try {
        downloadZipBtn.textContent = 'Saving ZIP...';
        downloadZipBtn.disabled = true;

        const result = await api.saveDocumentZip(run.resultText);
        if (result.success) {
            downloadZipBtn.textContent = 'Saved';
            showMessage('ZIP file saved.', 'success');
        } else if (!result.canceled) {
            showError(result.error || 'Unknown error', { title: 'The ZIP could not be saved' });
        }
    } catch (error) {
        showError(error, { title: 'The ZIP could not be saved' });
    } finally {
        setTimeout(() => {
            downloadZipBtn.textContent = originalText;
            downloadZipBtn.disabled = false;
        }, 1200);
    }
}

async function downloadSearchablePdf() {
    const run = output && output.source === 'single' ? output : null;
    if (!run || !isPdfPath(run.inputPath) || !run.resultText || !run.isPdf) {
        showMessage('There is no PDF result to save.', 'warning');
        return;
    }

    const originalText = downloadSearchablePdfBtn.textContent;
    try {
        downloadSearchablePdfBtn.textContent = 'Saving PDF...';
        downloadSearchablePdfBtn.disabled = true;

        const result = await api.saveSearchablePdf({
            sourcePdfPath: run.inputPath,
            pageLabels: run.pageLabels
        });

        if (result.success) {
            downloadSearchablePdfBtn.textContent = 'Saved';
            showMessage(`Searchable PDF saved: ${result.filePath}`, 'success');
        } else if (!result.canceled) {
            showError(result.error || 'Unknown error', { title: 'The searchable PDF could not be saved' });
        }
    } catch (error) {
        showError(error, { title: 'The searchable PDF could not be saved' });
    } finally {
        setTimeout(() => {
            downloadSearchablePdfBtn.textContent = originalText;
            renderControls();
        }, 1200);
    }
}

// ============= Queue Management Functions =============

async function addFilesToQueue() {
    const result = await api.selectImages();

    if (result.success && result.filePaths.length > 0) {
        await addToQueue(result.filePaths);
    }
}

// "Skipped 2 files: notes.txt (unsupported type), …" or ''.
function describeSkippedEntries(skipped, skippedFolders) {
    const entries = Array.isArray(skipped) ? skipped : [];
    const parts = [];
    const visible = entries.filter((entry) => entry.reason !== 'hidden');
    const hiddenCount = entries.length - visible.length;
    const reasonLabels = { 'unsupported-type': 'unsupported type', 'not-a-file': 'not a regular file' };
    if (visible.length > 0) {
        const named = visible.slice(0, SKIPPED_NAMES_SHOWN)
            .map((entry) => `${uiFormat.truncateGraphemes(entry.name, 60)} (${reasonLabels[entry.reason] || entry.reason})`);
        const more = visible.length > SKIPPED_NAMES_SHOWN ? `, and ${visible.length - SKIPPED_NAMES_SHOWN} more` : '';
        parts.push(`Skipped ${visible.length} ${visible.length === 1 ? 'file' : 'files'}: ${named.join(', ')}${more}.`);
    }
    if (hiddenCount > 0) {
        parts.push(`Ignored ${hiddenCount} hidden ${hiddenCount === 1 ? 'file' : 'files'}.`);
    }
    const folders = Number(skippedFolders) || 0;
    if (folders > 0) {
        parts.push(`${folders} ${folders === 1 ? 'subfolder was' : 'subfolders were'} not included.`);
    }
    return parts.join(' ');
}

async function addFolderToQueue() {
    const result = await api.selectFolder();
    if (!result.success) {
        return;
    }
    const listResult = await api.listFolderInputs(result.folderPath);
    if (!listResult.success) {
        showError(listResult.error, { title: "The folder couldn't be read" });
        return;
    }

    const skippedNote = describeSkippedEntries(listResult.skipped, listResult.skippedFolders);
    if (listResult.filePaths.length > 0) {
        await addToQueue(listResult.filePaths, { note: skippedNote });
    } else {
        showMessage(['No images or PDFs found in this folder.', skippedNote].filter(Boolean).join(' '), 'warning');
    }
}

async function addToQueue(filePaths, { note = '' } = {}) {
    try {
        const settings = collectOcrSettings({ includesPdf: filePaths.some(isPdfPath) });
        const result = await api.addToQueue({ filePaths, ...settings });

        if (result.success) {
            const added = Number(result.data?.added) || 0;
            showMessage([`Added ${added} ${added === 1 ? 'file' : 'files'} to the queue.`, note].filter(Boolean).join(' '), note ? 'warning' : 'success');
            await updateQueueDisplay();
        } else {
            showError(result.error, { title: "Files couldn't be added to the queue" });
        }
    } catch (error) {
        if (!reportInputError(error)) {
            showError(error, { title: "Files couldn't be added to the queue" });
        }
    }
}

async function updateQueueDisplay() {
    if (appState.backend.state !== 'ready') {
        return;
    }
    try {
        const result = await api.getQueueStatus();
        if (!result.success) {
            return;
        }
        const queueData = result.data || {};
        queueItems = Array.isArray(queueData.items) ? queueData.items : [];
        appState.queue = {
            active: Boolean(queueData.is_processing || queueData.processing > 0),
            paused: Boolean(queueData.paused),
            pending: Number(queueData.pending) || 0,
            total: Number(queueData.total) || queueItems.length,
            canRetryFailed: Boolean(queueData.can_retry_failed)
        };
        if (queueData.cancel_requested && appState.queueRunInFlight) {
            progressStatus.textContent = 'Cancellation requested...';
        }

        queueCount.textContent = String(appState.queue.total);

        if (queueItems.length === 0) {
            queueList.replaceChildren(createElement('p', { className: 'queue-empty', text: 'Queue is empty. Add files to begin.' }));
        } else {
            queueList.replaceChildren(...queueItems.map(createQueueItemElement));
        }

        const totalFiles = appState.queue.total;
        const completedFiles = (Number(queueData.completed) || 0) + (Number(queueData.failed) || 0);
        const processingProgress = queueItems
            .filter((item) => item.status === 'processing')
            .reduce((sum, item) => sum + (clampPercent(item.progress) / 100), 0);
        const activeItem = queueItems.find((item) => item.status === 'processing');
        const activeText = activeItem ? ` (active ${clampPercent(activeItem.progress)}%)` : '';
        const pausedText = appState.queue.paused ? ' (paused)' : '';
        const progressText = `${completedFiles}/${totalFiles}${activeText}${pausedText}`;
        if (queueProgressText.textContent !== progressText) {
            queueProgressText.textContent = progressText;
        }
        setProgressBarWidth(queueProgressBar, totalFiles > 0 ? ((completedFiles + processingProgress) / totalFiles) * 100 : 0);
        renderControls();
    } catch (error) {
        console.error('Error updating queue display:', error);
    }
}

function queueStatusText(item, status) {
    if (status === 'pending') {
        return 'Waiting...';
    }
    if (status === 'processing') {
        const detail = item.progress_detail ? ` (${item.progress_detail})` : '';
        return `Processing... ${clampPercent(item.progress)}%${detail}`;
    }
    if (status === 'completed') {
        return 'Completed ✓';
    }
    if (status === 'failed') {
        return `Failed: ${uiErrors.describeError(item.error || 'Unknown error').summary}`;
    }
    return 'Unknown';
}

function createQueueItemElement(item) {
    const status = QUEUE_STATUSES.includes(item.status) ? item.status : 'unknown';
    const fileName = String(item.filename ?? '');
    const div = createElement('div', { className: `queue-item ${status}` });
    div.dataset.id = String(item.id);

    const info = createElement('div', { className: 'queue-item-info' });
    info.appendChild(createElement('div', {
        className: 'queue-item-filename',
        text: fileName,
        attrs: { dir: 'auto', title: fileName }
    }));
    const statusEl = createElement('div', { className: 'queue-item-status' });
    const badge = createElement('span', { className: `status-badge ${status}`, text: queueStatusText(item, status) });
    if (status === 'failed' && item.error) {
        badge.title = String(item.error);
    }
    statusEl.appendChild(badge);
    info.appendChild(statusEl);

    const actions = createElement('div', { className: 'queue-item-actions' });
    if (status === 'pending' && !appState.queue.active) {
        const removeBtn = createElement('button', {
            className: 'queue-item-remove',
            text: 'Remove',
            attrs: { 'aria-label': `Remove ${fileName} from the queue` }
        });
        removeBtn.addEventListener('click', () => removeFromQueue(item.id));
        actions.appendChild(removeBtn);
    }

    div.appendChild(info);
    div.appendChild(actions);
    return div;
}

// The completion summary, built from text nodes in the app's theme.
function renderQueueSummary(data) {
    const summary = uiQueueSummary.summarizeQueueRun(data, retentionPolicyState);
    const box = createElement('section', { className: `queue-summary tone-${summary.tone}`, attrs: { 'aria-label': 'Queue summary' } });
    box.appendChild(createElement('h3', { className: 'queue-summary-title', text: summary.title }));
    const list = createElement('dl', { className: 'queue-summary-rows' });
    for (const row of summary.rows) {
        list.appendChild(createElement('dt', { text: row.label }));
        list.appendChild(createElement('dd', { className: row.tone ? `tone-${row.tone}` : '', text: row.value }));
    }
    box.appendChild(list);
    if (summary.location) {
        box.appendChild(createElement('p', { className: 'queue-summary-label', text: 'Results location' }));
        box.appendChild(createElement('code', { className: 'queue-summary-path', text: summary.location, attrs: { dir: 'ltr' } }));
    }
    box.appendChild(createElement('p', { className: 'queue-summary-note', text: summary.note }));
    resultsContent.classList.remove('is-plain', 'is-document');
    resultsContent.removeAttribute('lang');
    resultsContent.replaceChildren(box);
    return summary;
}

async function processQueue() {
    if (appState.queueRunInFlight || appState.ocrState !== 'idle') return;

    try {
        appState.queueRunInFlight = true;
        currentQueueFolder = null;
        openOutputBtn.hidden = true;
        // The inspector now belongs to the queue: single-result actions go away.
        clearOutput();
        clearStage();
        lastProcessedFileId = null;
        lastQueuePreviewImagePath = null;
        setPlaceholder('Queue processing. Watch here for a live preview.');
        renderControls();

        showProgress('Starting the queue…');
        await ensureModelLoaded(() => showProgress('Waiting for the model to load…'));
        showProgress('Processing the queue…');
        startQueuePolling();

        const result = await api.processQueue();
        stopQueuePolling();

        if (result.success) {
            const summary = renderQueueSummary(result.data);
            currentQueueFolder = summary.location;
            openOutputBtn.hidden = !currentQueueFolder;
            output = { source: 'queue', runId: ++runCounter, queueFolder: currentQueueFolder };
            clearStage();
        } else {
            showError(result.error, { title: 'The queue could not run' });
        }
    } catch (error) {
        showError(error, { title: 'The queue could not run' });
    } finally {
        stopQueuePolling();
        appState.queueRunInFlight = false;
        hideProgress();
        updateResultActions();
        await updateQueueDisplay();
        await refreshStatus();
    }
}

// Poll queue status during processing
let queueStatusInterval = null;
let queuePollBusy = false;

async function pollQueueOnce() {
    await updateQueueDisplay();
    const progressData = await fetchProgress();

    if (progressData.status === 'loading') {
        const percent = clampPercent(progressData.progress_percent || 0);
        progressStatus.textContent = `Loading model ${percent}% before processing queue...`;
        return;
    }
    if (progressData.status !== 'processing') {
        return;
    }
    const queueStatusResult = await api.getQueueStatus();
    if (!queueStatusResult.success) {
        throw new Error(queueStatusResult.error || 'Failed to fetch queue status');
    }
    const currentFile = queueStatusResult.data.current_file;

    if (progressData.message) {
        progressStatus.textContent = progressData.message;
    } else if (currentFile) {
        const detail = currentFile.progress_detail ? ` (${currentFile.progress_detail})` : '';
        progressStatus.textContent = `Processing ${currentFile.filename}${detail}`;
    } else {
        progressStatus.textContent = 'Processing...';
    }

    if (!currentFile || !currentFile.image_path) {
        return;
    }
    // The item's own prompt type when the backend reports it.
    const itemPromptType = currentFile.prompt_type || promptType.value;
    const previewPath = currentFile.image_path;
    if (lastProcessedFileId !== currentFile.id || lastQueuePreviewImagePath !== previewPath) {
        lastProcessedFileId = currentFile.id;
        lastQueuePreviewImagePath = previewPath;
        clearOverlay();
        const detail = currentFile.progress_detail ? ` (${currentFile.progress_detail})` : '';
        setPlaceholder(`Processing ${currentFile.filename}${detail}...`);
        await waitForPreviewImage(uiFormat.toFileUrl(previewPath), 1000);
    }

    if (progressData.raw_token_stream && ocrPreviewImage.naturalWidth > 0) {
        const boxes = uiGrounding.parseGroundingBoxes(progressData.raw_token_stream, {
            promptType: itemPromptType,
            isOcrComplete: false
        });
        renderBoxes(boxes, ocrPreviewImage.naturalWidth, ocrPreviewImage.naturalHeight, itemPromptType);
        renderLiveText(progressData.raw_token_stream, itemPromptType);
    }
}

function startQueuePolling() {
    if (queueStatusInterval) return;

    queueStatusInterval = setInterval(async () => {
        if (!appState.queueRunInFlight) {
            stopQueuePolling();
            return;
        }
        if (queuePollBusy) {
            return;
        }
        queuePollBusy = true;
        try {
            await pollQueueOnce();
        } catch (err) {
            console.error('Polling error:', err);
        } finally {
            queuePollBusy = false;
        }
    }, 500); // Poll every 500ms for smoother updates
}

function stopQueuePolling() {
    if (queueStatusInterval) {
        clearInterval(queueStatusInterval);
        queueStatusInterval = null;
    }
}

async function pauseQueue() {
    const result = await api.pauseQueue();
    if (!result.success) {
        showError(result.error, { title: 'The queue could not pause' });
        return;
    }
    progressStatus.textContent = 'Queue paused';
    await updateQueueDisplay();
}

async function resumeQueue() {
    const result = await api.resumeQueue();
    if (!result.success) {
        showError(result.error, { title: 'The queue could not resume' });
        return;
    }
    progressStatus.textContent = 'Queue resumed';
    await updateQueueDisplay();
}

async function cancelQueue() {
    if (!confirm('Cancel queue processing after the current step?')) {
        return;
    }
    const result = await api.cancelQueue();
    if (!result.success) {
        showError(result.error, { title: 'The queue could not be canceled' });
        return;
    }
    progressStatus.textContent = 'Queue cancellation requested...';
    await updateQueueDisplay();
}

async function retryFailedQueueItems() {
    const result = await api.retryFailedQueue();
    if (!result.success) {
        showError(result.error, { title: 'Retry failed' });
        return;
    }
    const retriedCount = Number(result.data?.retried || 0);
    showMessage(`Moved ${retriedCount} failed ${retriedCount === 1 ? 'item' : 'items'} back to pending.`, 'success');
    await updateQueueDisplay();
}

async function clearQueue() {
    if (appState.queueRunInFlight) return;

    if (!confirm('Remove every file from the queue? Results already saved are kept.')) {
        return;
    }

    try {
        const result = await api.clearQueue();

        if (result.success) {
            showMessage('Queue cleared.', 'success');
            await updateQueueDisplay();
        } else {
            showError(result.error, { title: 'The queue could not be cleared' });
        }
    } catch (error) {
        showError(error, { title: 'The queue could not be cleared' });
    }
}

async function removeFromQueue(itemId) {
    try {
        const result = await api.removeFromQueue(itemId);

        if (result.success) {
            await updateQueueDisplay();
        } else {
            showError(result.error, { title: 'The item could not be removed' });
        }
    } catch (error) {
        showError(error, { title: 'The item could not be removed' });
    }
}

async function openOutputFolder() {
    if (currentQueueFolder) {
        await api.openFolder(currentQueueFolder);
    }
}

// Poll queue status periodically when not processing
setInterval(() => {
    if (!appState.queueRunInFlight && queueItems.length > 0) {
        updateQueueDisplay();
    }
}, 5000); // Check every 5 seconds
