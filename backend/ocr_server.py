#!/usr/bin/env python3
"""
DeepSeek OCR Backend Server
Handles model loading, caching, and OCR inference.

The HTTP API is documented in docs/backend-api.md.
"""
import os
import sys
import ast
import atexit
import gc
import hmac
import importlib.util
import inspect
import io
import ipaddress
import logging
import re
import math
import secrets
import shutil
import platform
import signal
import socket
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

# Verify TLS against the operating system's certificate store, before any
# library creates an SSL context: the model download then works on networks
# that inspect HTTPS with a root CA installed in the OS (as setup's uv does
# with UV_SYSTEM_CERTS). A runtime from before 2.1 has no truststore and keeps
# certifi's bundle. hf-xet downloads use their own TLS client and are not
# covered by this.
TLS_TRUST = 'certifi'
try:
    import truststore
except ImportError:
    truststore = None
else:
    try:
        truststore.inject_into_ssl()
        TLS_TRUST = 'system'
    except Exception as exc:  # pragma: no cover - keep certifi rather than not start
        TLS_TRUST = f'certifi (truststore failed: {exc})'

from flask import Flask, request, jsonify, send_file, send_from_directory
from werkzeug.exceptions import HTTPException, MethodNotAllowed, NotFound, RequestEntityTooLarge
from werkzeug.serving import make_server
import tempfile
import time
import json
import functools
from collections import deque
from datetime import datetime
from threading import Thread, Lock, Event

# Linux CUDA fragmentation mitigation.
# Must be configured before importing torch.
if platform.system() == 'Linux':
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Hugging Face libraries read these when they are imported: no telemetry, and
# bounded timeouts for the only network use (downloading a missing model).
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '20')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')

TORCH_IMPORT_ERROR = None
try:
    import torch
except Exception as exc:  # pragma: no cover - depends on runtime platform/env.
    torch = None
    TORCH_IMPORT_ERROR = str(exc)

TRANSFORMERS_IMPORT_ERROR = None
try:
    from transformers import AutoModel, AutoTokenizer
except Exception as exc:  # pragma: no cover - depends on runtime platform/env.
    AutoModel = None
    AutoTokenizer = None
    TRANSFORMERS_IMPORT_ERROR = str(exc)

MLX_IMPORT_ERROR = None
try:
    from mlx_vlm import load as mlx_load, stream_generate as mlx_stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template as mlx_apply_chat_template
except Exception as exc:  # pragma: no cover - depends on runtime platform/env.
    mlx_load = None
    mlx_stream_generate = None
    mlx_apply_chat_template = None
    MLX_IMPORT_ERROR = str(exc)

try:
    from . import model_store, ocr_inputs, ocr_postprocess, pdf_tools, scratch_dirs, searchable_pdf
except ImportError:  # Run as a script (python backend/ocr_server.py): backend/ is on sys.path.
    import model_store
    import ocr_inputs
    import ocr_postprocess
    import pdf_tools
    import scratch_dirs
    import searchable_pdf

from PIL import Image

# Reduce noisy tokenizers fork warnings from child process startup/log streaming.
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def parse_env_flag(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress HTTP request logs from werkzeug
logging.getLogger('werkzeug').setLevel(logging.ERROR)

BACKEND_LOG_BUFFER = deque(maxlen=1200)


class InMemoryLogHandler(logging.Handler):
    """Capture recent backend logs for diagnostics export."""

    def emit(self, record):
        try:
            BACKEND_LOG_BUFFER.append(self.format(record))
        except Exception:
            # Logging must never break request processing.
            pass


_log_handler = InMemoryLogHandler()
_log_handler.setLevel(logging.INFO)
_log_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger.addHandler(_log_handler)

app = Flask(__name__)
# A path with '//' is no route (JSON 404 not_found); werkzeug would otherwise answer it with an HTML 308 redirect
# to the merged path, so '/outputs//etc/passwd' led to outputs/etc/passwd. Set before any route is added.
app.url_map.merge_slashes = False

# ---------------------------------------------------------------------------
# Local API contract
# ---------------------------------------------------------------------------
# The backend serves only the desktop app and the MCP server, on loopback.
# Every route requires the per-launch token, and rejects browser requests
# (any Origin header) and foreign Host names (DNS rebinding). No CORS headers
# are ever sent. The Electron main process passes DEEPSEEK_OCR_HOST/PORT/
# API_TOKEN/INSTANCE_ID; a standalone run binds an OS-assigned port and
# generates a token that is published only in the owner-only discovery file.
APP_DIR_NAME = 'deepseek-ocr-client'
API_TOKEN_HEADER = 'X-DeepSeek-Token'
BIND_ERROR_EXIT_CODE = 98


def default_user_data_dir():
    """The desktop app's default Electron userData folder (where backend.json lives)."""
    home = os.path.expanduser('~')
    system = platform.system()
    if system == 'Darwin':
        return os.path.join(home, 'Library', 'Application Support', APP_DIR_NAME)
    if system == 'Windows':
        return os.path.join(os.environ.get('APPDATA') or os.path.join(home, 'AppData', 'Roaming'), APP_DIR_NAME)
    return os.path.join(os.environ.get('XDG_CONFIG_HOME') or os.path.join(home, '.config'), APP_DIR_NAME)


def default_data_root():
    """The desktop app's default data root (models, outputs), used by standalone runs."""
    home = os.path.expanduser('~')
    system = platform.system()
    if system == 'Darwin':
        return os.path.join(default_user_data_dir(), 'ocr-data')
    if system == 'Windows':
        return os.path.join(os.environ.get('LOCALAPPDATA') or os.path.join(home, 'AppData', 'Local'), APP_DIR_NAME)
    return os.path.join(os.environ.get('XDG_DATA_HOME') or os.path.join(home, '.local', 'share'), APP_DIR_NAME)


def parse_listen_host(value):
    host = str(value or '').strip() or '127.0.0.1'
    try:
        if ipaddress.IPv4Address(host).is_loopback:
            return host
    except ValueError:
        pass
    raise ValueError(f'DEEPSEEK_OCR_HOST must be an IPv4 loopback address such as 127.0.0.1, got {value!r}')


def parse_listen_port(value):
    text = str(value or '').strip()
    if not text:
        return 0
    try:
        port = int(text)
    except ValueError:
        port = -1
    if not 0 <= port <= 65535:
        raise ValueError(f'DEEPSEEK_OCR_PORT must be an integer from 0 to 65535, got {value!r}')
    return port


API_HOST = parse_listen_host(os.environ.get('DEEPSEEK_OCR_HOST'))
API_PORT = parse_listen_port(os.environ.get('DEEPSEEK_OCR_PORT'))  # 0 = OS-assigned, updated after bind
API_TOKEN = os.environ.get('DEEPSEEK_OCR_API_TOKEN', '').strip() or secrets.token_hex(32)
INSTANCE_ID = os.environ.get('DEEPSEEK_OCR_INSTANCE_ID', '').strip() or str(uuid.uuid4())
APP_VERSION = os.environ.get('DEEPSEEK_OCR_APP_VERSION', '').strip() or None
DISCOVERY_FILE = os.path.abspath(
    os.environ.get('DEEPSEEK_OCR_DISCOVERY_FILE') or os.path.join(default_user_data_dir(), 'backend.json')
)
_API_TOKEN_BYTES = API_TOKEN.encode('utf-8')
ALLOWED_HOST_HEADERS = frozenset()


def set_listen_port(port):
    """Record the bound port so the Host allowlist names the real port."""
    global API_PORT, ALLOWED_HOST_HEADERS
    API_PORT = port
    ALLOWED_HOST_HEADERS = frozenset(f'{name}:{port}' for name in ('127.0.0.1', 'localhost', API_HOST))


set_listen_port(API_PORT)


def api_error(status_code, message):
    response = jsonify({'success': False, 'error': message})
    response.status_code = status_code
    return response


@app.before_request
def enforce_local_api_access():
    """Gate every route: no browser origin, no foreign Host name, valid token only."""
    if 'Origin' in request.headers:  # Any value, including 'null' from sandboxed or file pages.
        return api_error(403, 'cross-origin requests are not allowed')
    if request.headers.get('Host', '').lower() not in ALLOWED_HOST_HEADERS:
        return api_error(403, 'invalid host')
    supplied_token = request.headers.get(API_TOKEN_HEADER, '').encode('utf-8', 'surrogatepass')
    if not hmac.compare_digest(supplied_token, _API_TOKEN_BYTES):
        return api_error(401, 'unauthorized')
    return None


@app.after_request
def disable_response_caching(response):
    # Responses carry document text and page images: keep them out of every HTTP cache.
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


# ---------------------------------------------------------------------------
# Request size limits and error responses
# ---------------------------------------------------------------------------


def env_int(name, default, low, high):
    return ocr_inputs.env_int(os.environ, name, default, low, high)


MAX_UPLOAD_BYTES = env_int('DEEPSEEK_OCR_MAX_UPLOAD_MB', 512, 1, 16384) * 1024 * 1024
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_BYTES
app.config['MAX_FORM_PARTS'] = 200


def error_response(status_code, error_code, message, **extra):
    """An error body every client understands: error_code + error (contract) and status + message (legacy)."""
    body = {'success': False, 'status': 'error', 'error_code': error_code, 'error': message, 'message': message}
    body.update(extra)
    response = jsonify(body)
    response.status_code = status_code
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_exc):
    return error_response(413, 'too_large', f'The upload is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB '
                                            'limit (DEEPSEEK_OCR_MAX_UPLOAD_MB).')


@app.errorhandler(NotFound)
@app.errorhandler(MethodNotAllowed)
def handle_unknown_route(_exc):
    # An unknown route, a known route with another method or a missing output file: the JSON error body
    # (not Flask's HTML page), like every other failure.
    return error_response(404, 'not_found', 'Not found')


# Global variables for model and tokenizer. They are assigned together, and only
# once a model is fully loaded, placed and warmed up (see _load_model_worker).
model = None
tokenizer = None
device = 'cpu'
dtype = torch.float32 if torch is not None else 'float32'


def is_device_available(device_name):
    normalized = str(device_name or '').lower()
    if normalized == 'mlx':
        return is_mlx_available()
    if normalized == 'cuda':
        if not is_torch_available():
            return False
        return torch.cuda.is_available()
    if normalized == 'mps':
        if is_mlx_available():
            return True
        if not is_torch_available():
            return False
        return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    return normalized == 'cpu'


def detect_best_available_device():
    if is_mlx_available():
        return 'mps'
    if not is_torch_available():
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def map_gpu_target_to_device(gpu_target):
    normalized = str(gpu_target or '').strip().lower()
    if normalized == 'mlx':
        return 'mps'
    if normalized.startswith('cuda-'):
        return 'cuda'
    if normalized == 'mps':
        return 'mps'
    return 'cpu'


def is_torch_available():
    return torch is not None


def is_mlx_available():
    return mlx_load is not None and mlx_stream_generate is not None and mlx_apply_chat_template is not None


def is_apple_silicon():
    return platform.system() == 'Darwin' and platform.machine().lower() in ('arm64', 'aarch64')


def resolve_runtime_backend():
    forced_backend = str(os.environ.get('DEEPSEEK_OCR_BACKEND', '')).strip().lower()
    gpu_target_hint = str(os.environ.get('DEEPSEEK_OCR_GPU_TARGET', '')).strip().lower()
    prefer_mlx = gpu_target_hint == 'mlx'

    if forced_backend:
        if forced_backend not in ('torch', 'mlx'):
            logger.warning(
                "Unsupported DEEPSEEK_OCR_BACKEND=%r; expected 'torch' or 'mlx'",
                forced_backend
            )
        elif forced_backend == 'mlx':
            if is_mlx_available():
                return 'mlx'
            logger.warning("MLX backend requested but unavailable: %s", MLX_IMPORT_ERROR or 'mlx-vlm import failed')
        elif forced_backend == 'torch':
            if is_torch_available():
                return 'torch'
            logger.warning("Torch backend requested but unavailable: %s", TORCH_IMPORT_ERROR or 'torch import failed')

    if prefer_mlx or is_apple_silicon():  # Apple Silicon runs the model with MLX; torch is CUDA-only.
        if is_mlx_available():
            return 'mlx'
        logger.warning(
            "MLX is required here, but mlx-vlm is unavailable: %s.",
            MLX_IMPORT_ERROR or 'mlx-vlm import failed'
        )

    if is_torch_available():
        return 'torch'
    if is_mlx_available():
        return 'mlx'
    return 'unavailable'


RUNTIME_BACKEND = resolve_runtime_backend()


def get_preferred_device():
    """Select runtime device based on explicit overrides, then detected availability."""
    if RUNTIME_BACKEND == 'mlx':
        return 'mps'

    if 'DEVICE' in os.environ:
        forced_device = str(os.environ['DEVICE']).strip().lower()
        if forced_device in ('cpu', 'cuda', 'mps', 'mlx'):
            if forced_device == 'mlx':
                forced_device = 'mps'
            if is_device_available(forced_device):
                return forced_device
            fallback = detect_best_available_device()
            logger.warning(
                "DEVICE override %s is unavailable; falling back to %s",
                forced_device,
                fallback
            )
            return fallback

        fallback = detect_best_available_device()
        logger.warning(
            "Unsupported DEVICE override %r; expected cpu/cuda/mps/mlx. Falling back to %s",
            forced_device,
            fallback
        )
        return fallback

    gpu_target_hint = os.environ.get('DEEPSEEK_OCR_GPU_TARGET')
    if gpu_target_hint:
        hinted_device = map_gpu_target_to_device(gpu_target_hint)
        if is_device_available(hinted_device):
            return hinted_device
        fallback = detect_best_available_device()
        logger.warning(
            "GPU target hint %s mapped to %s, but that device is unavailable. Falling back to %s",
            gpu_target_hint,
            hinted_device,
            fallback
        )
        return fallback

    return detect_best_available_device()


# The model to load: the pinned revision for this runtime, or a deliberate,
# revision-pinned override (DEEPSEEK_OCR_MODEL_NAME + DEEPSEEK_OCR_MODEL_REVISION).
try:
    MODEL_SPEC = model_store.resolve_model_spec(RUNTIME_BACKEND)
    MODEL_SPEC_ERROR = None
    for _warning in MODEL_SPEC.warnings:
        logger.warning(_warning)
except model_store.ModelStoreError as _exc:
    MODEL_SPEC = None
    MODEL_SPEC_ERROR = str(_exc)
    logger.error("Model override rejected: %s", MODEL_SPEC_ERROR)
MODEL_NAME = MODEL_SPEC.repo_id if MODEL_SPEC else (
    os.environ.get('DEEPSEEK_OCR_MODEL_NAME') or os.environ.get('MODEL_NAME') or '')
MODEL_REVISION = MODEL_SPEC.revision if MODEL_SPEC else None
logger.info(
    "Runtime backend selected: %s (gpu_target_hint=%s, model=%s@%s)",
    RUNTIME_BACKEND,
    os.environ.get('DEEPSEEK_OCR_GPU_TARGET'),
    MODEL_NAME,
    MODEL_REVISION
)

# Queue processing state (guarded by queue_lock)
processing_queue = []
queue_lock = Lock()
current_queue_id = None
queue_next_id = 0
queue_paused = False
queue_cancel_requested = False
queue_processing_active = False

def resolve_data_dir(environ=os.environ):
    """Data root for models and outputs.

    The desktop app passes DEEPSEEK_OCR_DATA_DIR (DEEPSEEK_OCR_CACHE_DIR is the
    legacy name and still honoured); a standalone run uses the app's per-OS data
    root, never a folder inside the code checkout.
    """
    return os.path.abspath(
        environ.get('DEEPSEEK_OCR_DATA_DIR')
        or environ.get('DEEPSEEK_OCR_CACHE_DIR')
        or default_data_root()
    )


DATA_DIR = resolve_data_dir()
CACHE_DIR = DATA_DIR  # Legacy name, still used by diagnostics.
MODEL_CACHE_DIR = os.path.join(DATA_DIR, 'models')
model_cache_override = os.environ.get('DEEPSEEK_OCR_MODEL_CACHE_DIR')
if model_cache_override:
    MODEL_CACHE_DIR = os.path.abspath(model_cache_override)
OUTPUT_DIR = os.path.join(DATA_DIR, 'outputs')

# Keep HuggingFace internals aligned with the explicit model cache directory.
os.environ.setdefault('HF_HOME', MODEL_CACHE_DIR)
os.environ.setdefault('HF_HUB_CACHE', MODEL_CACHE_DIR)

# Scratch space for uploads and rendered pages (copies of user documents):
# <data root>/tmp/session-<instance>, removed on exit and swept at the next start.
SCRATCH = scratch_dirs.ScratchSpace(os.path.join(DATA_DIR, 'tmp'), INSTANCE_ID)


def init_scratch_space():
    try:
        removed = SCRATCH.sweep_stale_sessions()
        if removed:
            logger.info("Removed %d leftover scratch folder(s) of stopped backends", len(removed))
    except OSError as exc:
        logger.warning("Could not sweep the scratch folder: %s", exc)
    atexit.register(SCRATCH.remove_session)


init_scratch_space()

# ---------------------------------------------------------------------------
# Limits and defaults (environment overridable; see docs/backend-api.md)
# ---------------------------------------------------------------------------
PROMPTS = {
    'document': '<image>\n<|grounding|>Convert the document to markdown. ',
    'ocr': '<image>\n<|grounding|>OCR this image. ',
    'free': '<image>\nFree OCR. ',
    'figure': '<image>\nParse the figure. ',
    'describe': '<image>\nDescribe this image in detail. ',
}
UPSTREAM_MAX_NEW_TOKENS = 8192  # Upstream infer() generates up to 8192 tokens.


def _token_cap_default():
    legacy = 'DEEPSEEK_OCR_MAX_NEW_TOKENS_MPS' if RUNTIME_BACKEND == 'mlx' else 'DEEPSEEK_OCR_MAX_NEW_TOKENS_OTHER'
    name = 'DEEPSEEK_OCR_MAX_NEW_TOKENS' if os.environ.get('DEEPSEEK_OCR_MAX_NEW_TOKENS') else legacy
    return env_int(name, 4096, 256, UPSTREAM_MAX_NEW_TOKENS)


IMAGE_MAX_NEW_TOKENS = _token_cap_default()
PDF_MAX_NEW_TOKENS = env_int('DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS', 4096, 256, UPSTREAM_MAX_NEW_TOKENS)
PDF_FAST_MODE = parse_env_flag(os.environ.get('DEEPSEEK_OCR_PDF_FAST_MODE'), True)
PDF_RENDER_DPI = env_int('DEEPSEEK_OCR_PDF_RENDER_DPI', 144, 72, 600)
PDF_MIN_RENDER_SIDE = env_int('DEEPSEEK_OCR_PDF_MIN_SIDE', 1024, 512, 4096)
PDF_MAX_RENDER_SIDE = max(PDF_MIN_RENDER_SIDE, env_int('DEEPSEEK_OCR_PDF_MAX_SIDE', 2000, 512, 8192))
# Fast mode feeds the model one 1024 px view, so larger renders only cost time.
PDF_FAST_MAX_RENDER_SIDE = min(PDF_MAX_RENDER_SIDE, max(PDF_MIN_RENDER_SIDE, 1400))
PDF_MAX_PAGES = env_int('DEEPSEEK_OCR_PDF_MAX_PAGES', 500, 1, 10000)
MAX_IMAGE_PIXELS = env_int('DEEPSEEK_OCR_MAX_IMAGE_PIXELS', 100_000_000, 1_000_000, 1_000_000_000)
MAX_MODEL_IMAGE_SIDE = env_int('DEEPSEEK_OCR_MAX_IMAGE_SIDE', 4096, 1024, 16384)
MAX_QUEUE_ITEMS = env_int('DEEPSEEK_OCR_MAX_QUEUE_ITEMS', 1000, 1, 100000)
MAX_QUEUE_BYTES = env_int('DEEPSEEK_OCR_MAX_QUEUE_MB', 8192, 16, 1048576) * 1024 * 1024
SEARCHABLE_PDF_DPI = env_int('DEEPSEEK_OCR_SEARCHABLE_PDF_DPI', 300, 120, 600)
SEARCHABLE_PDF_MAX_PAGES = env_int('DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PAGES', 500, 1, 10000)
SEARCHABLE_PDF_MAX_PIXELS = env_int('DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PIXELS', 40_000_000, 1_000_000, 400_000_000)
LINUX_CUDA_OOM_RETRY_ENABLED = parse_env_flag(os.environ.get('DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY'), True)
LINUX_CUDA_OOM_RETRY_MAX_NEW_TOKENS = env_int('DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY_MAX_NEW_TOKENS', 2048, 256,
                                              UPSTREAM_MAX_NEW_TOKENS)
DOWNLOAD_STALL_SECONDS = env_int('DEEPSEEK_OCR_DOWNLOAD_STALL_SECONDS', model_store.DEFAULT_STALL_SECONDS, 30, 3600)
# Pillow refuses to decode images past twice this size (decompression bombs).
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# ---------------------------------------------------------------------------
# Progress and the job gate
# ---------------------------------------------------------------------------
# One OCR job runs at a time: a single /ocr request or a /queue/process run.
# The other kind is refused with 409 while one is active, so jobs never share
# the progress state, the output folder or the model.
progress_data = {
    'status': 'idle',  # idle, loading, loaded, processing, error
    'stage': '',       # loading: resolving, downloading, loading_weights; jobs: ocr, queue
    'message': '',
    'progress_percent': 0,  # 0-100
    'chars_generated': 0,  # For OCR character counting
    'raw_token_stream': '',  # Accumulated raw tokens during OCR
    'current_page_image': '',  # Path to current PDF page image being processed
    'job_id': None,
    'job_kind': None,
    'timestamp': time.time()
}
OPTIONAL_PROGRESS_FIELDS = ('error_code', 'error', 'download_bytes', 'download_total_bytes',
                            'download_files_done', 'download_files_total')
progress_lock = Lock()
job_lock = Lock()
active_job = None  # {'id': str, 'kind': 'ocr' | 'queue'} while a job runs
inference_lock = Lock()
progress_log_state = {
    'status': None,
    'stage': None,
    'progress_percent': -1,
    'chars_bucket': -1,
    'logged_at': 0.0
}


def update_progress(status, stage='', message='', progress_percent=0, chars_generated=0, raw_token_stream='',
                    current_page_image='', **fields):
    """Replace the global progress state. Optional fields (error_code, download_*) last until the next update."""
    global progress_log_state
    with job_lock:
        job = dict(active_job) if active_job else None
    with progress_lock:
        progress_data['status'] = status
        progress_data['stage'] = stage
        progress_data['message'] = message
        progress_data['progress_percent'] = progress_percent
        progress_data['chars_generated'] = chars_generated
        progress_data['raw_token_stream'] = raw_token_stream
        if current_page_image:
            progress_data['current_page_image'] = current_page_image
        elif stage not in ('ocr', 'queue') or status != 'processing':
            progress_data['current_page_image'] = ''
        progress_data['job_id'] = job['id'] if job else None
        progress_data['job_kind'] = job['kind'] if job else None
        for name in OPTIONAL_PROGRESS_FIELDS:
            progress_data.pop(name, None)
        for name, value in fields.items():
            if name in OPTIONAL_PROGRESS_FIELDS:
                progress_data[name] = value
        progress_data['timestamp'] = time.time()
        # Throttle verbose progress logs to reduce overhead while streaming.
        now = progress_data['timestamp']
        chars_bucket = int(chars_generated / 250) if chars_generated > 0 else 0
        should_log = (
            status != progress_log_state['status'] or
            stage != progress_log_state['stage'] or
            abs(int(progress_percent) - int(progress_log_state['progress_percent'])) >= 3 or
            chars_bucket != progress_log_state['chars_bucket'] or
            (now - progress_log_state['logged_at']) >= 2.0
        )
        if should_log:
            progress_log_state = {
                'status': status,
                'stage': stage,
                'progress_percent': int(progress_percent),
                'chars_bucket': chars_bucket,
                'logged_at': now
            }
            if chars_generated > 0:
                logger.info(
                    f"Progress: {status} - {stage} - {message} ({progress_percent}%) - {chars_generated} chars"
                )
            else:
                logger.info(f"Progress: {status} - {stage} - {message} ({progress_percent}%)")


def try_begin_job(kind):
    """Claim the job slot; returns the job, or None when another job is active."""
    global active_job
    with job_lock:
        if active_job is not None:
            return None
        active_job = {'id': uuid.uuid4().hex[:12], 'kind': kind}
        return dict(active_job)


def end_job(job):
    global active_job
    with job_lock:
        if active_job is not None and job is not None and active_job['id'] == job['id']:
            active_job = None


def busy_response(job_kind_wanted):
    with job_lock:
        running = active_job['kind'] if active_job else None
    if running == 'queue':
        message = 'The queue is processing. Wait for it to finish or cancel it first.'
    else:
        message = 'Another OCR request is running. Wait for it to finish first.'
    return error_response(409, 'busy', message, running_job=running, requested_job=job_kind_wanted)


def measure_tree_bytes(directory, deadline, entry_budget):
    """Bytes of regular files under directory without following links (cache snapshots link to blobs).

    Stops at the deadline or after entry_budget entries; returns (bytes, entries_seen, complete).
    """
    total = 0
    seen = 0
    stack = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    seen += 1
                    if seen > entry_budget or time.monotonic() > deadline:
                        return total, seen, False
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            continue
        except OSError:
            continue
    return total, seen, True


def get_cache_dir_size(directory, time_budget_seconds=2.0, entry_budget=200_000):
    """Size of a folder for diagnostics, bounded in time and entries."""
    return measure_tree_bytes(directory, time.monotonic() + time_budget_seconds, entry_budget)[0]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
# Supported hardware (D7): Apple Silicon on macOS 14+ through MLX, or an NVIDIA
# GPU with CUDA through torch. CPU-only machines, Intel Macs and older macOS
# are refused up front, before any download.
MIN_CUDA_COMPUTE_CAPABILITY = (6, 0)
MIN_MACOS_VERSION = (14, 0)
load_state_lock = Lock()
loading_thread = None
load_cancel_event = None
last_load_error = None  # {'error_code', 'error'} of the last failed load


class ModelLoadError(Exception):
    """A model load failure; error_code is part of the /load_model contract."""

    def __init__(self, error_code, message):
        super().__init__(message)
        self.error_code = error_code


LOAD_ERROR_HTTP_STATUS = {
    'unsupported_hardware': 422,
    'offline_model_missing': 503,
    'download_failed': 502,
    'load_failed': 500,
    'cancelled': 409,
}


@dataclass
class HardwareProfile:
    runtime: str                 # 'mlx' or 'torch'
    device: str                  # 'mps' (MLX) or 'cuda'
    dtype: object                # torch dtype, or a label for MLX
    compute_capability: Optional[tuple] = None
    description: str = ''


def _version_tuple(text):
    parts = []
    for piece in str(text or '').split('.')[:3]:
        digits = re.match(r'\d+', piece)
        parts.append(int(digits.group(0)) if digits else 0)
    return tuple(parts) if parts else (0,)


def _supported_hardware_text():
    return ('DeepSeek OCR needs an Apple Silicon Mac with macOS 14 or newer, or a Windows/Linux PC with an NVIDIA '
            f'GPU (compute capability {MIN_CUDA_COMPUTE_CAPABILITY[0]}.{MIN_CUDA_COMPUTE_CAPABILITY[1]} or newer, '
            'about 8 GB of video memory) and a current driver.')


def check_supported_hardware():
    """The hardware profile to load the model with, or ModelLoadError('unsupported_hardware')."""
    system = platform.system()
    machine = platform.machine().lower()
    if RUNTIME_BACKEND == 'mlx':
        if system != 'Darwin' or machine not in ('arm64', 'aarch64'):
            raise ModelLoadError('unsupported_hardware', 'The MLX runtime needs an Apple Silicon Mac. '
                                 + _supported_hardware_text())
        mac_version = platform.mac_ver()[0]
        if mac_version and _version_tuple(mac_version) < MIN_MACOS_VERSION:
            raise ModelLoadError('unsupported_hardware', f'macOS {mac_version} is not supported. '
                                 + _supported_hardware_text())
        return HardwareProfile('mlx', 'mps', 'mlx', None, 'Apple Silicon GPU (MLX)')

    if system == 'Darwin':
        if machine not in ('arm64', 'aarch64'):
            reason = 'Intel Macs are not supported.'
        elif is_mlx_available():
            reason = 'PyTorch is not supported on a Mac; the model runs with MLX (unset DEEPSEEK_OCR_BACKEND).'
        else:
            reason = (f'The MLX runtime is not available ({MLX_IMPORT_ERROR or "mlx-vlm is not installed"}); '
                      'run setup again.')
        raise ModelLoadError('unsupported_hardware', f'{reason} {_supported_hardware_text()}')
    if RUNTIME_BACKEND != 'torch':
        raise ModelLoadError('load_failed', 'No inference runtime is installed (torch: '
                             f'{TORCH_IMPORT_ERROR or "missing"}). Run setup again.')
    if AutoModel is None or AutoTokenizer is None:
        raise ModelLoadError('load_failed', f'Transformers is unavailable: {TRANSFORMERS_IMPORT_ERROR}. '
                                            'Run setup again.')
    forced = str(os.environ.get('DEVICE', '')).strip().lower()
    if forced in ('cpu', 'mps'):
        raise ModelLoadError('unsupported_hardware', f'DEVICE={forced} is not supported; the model runs only on '
                                                     'CUDA. ' + _supported_hardware_text())
    if not torch.cuda.is_available():
        raise ModelLoadError('unsupported_hardware', 'No usable NVIDIA GPU was found (CPU-only computers are not '
                                                     'supported). ' + _supported_hardware_text())
    capability = tuple(torch.cuda.get_device_capability(0))
    name = torch.cuda.get_device_name(0)
    if capability < MIN_CUDA_COMPUTE_CAPABILITY:
        raise ModelLoadError('unsupported_hardware', f'{name} (compute capability {capability[0]}.{capability[1]}) '
                                                     'is too old. ' + _supported_hardware_text())
    try:  # A tiny kernel catches driver/toolkit mismatches before gigabytes are loaded.
        probe = torch.ones(16, device='cuda', dtype=torch.float16)
        float((probe * 2).sum().item())
        del probe
    except Exception as exc:
        raise ModelLoadError('unsupported_hardware', f'The NVIDIA GPU failed a basic CUDA test ({exc}). Update the '
                                                     'NVIDIA driver. ' + _supported_hardware_text()) from exc
    selected_dtype = torch.bfloat16 if capability >= (8, 0) else torch.float16
    return HardwareProfile('torch', 'cuda', selected_dtype, capability,
                           f'{name} (compute capability {capability[0]}.{capability[1]})')


def is_loading_in_progress():
    return loading_thread is not None and loading_thread.is_alive()


def is_model_ready():
    return (model is not None) and (tokenizer is not None) and (not is_loading_in_progress())


def flash_attention_available(hardware):
    """flash_attention_2 only when flash_attn is installed and the GPU supports it (Ampere or newer)."""
    if importlib.util.find_spec('flash_attn') is None:
        return False
    return bool(hardware.compute_capability and hardware.compute_capability >= (8, 0))


def record_load_failure(error_code, message):
    global last_load_error
    last_load_error = {'error_code': error_code, 'error': message}
    update_progress('error', 'failed', message, 0, error_code=error_code, error=message)


def load_model():
    """Start loading the model unless it is loaded or loading. Returns 'loaded' or 'loading'.

    Unsupported hardware and invalid model overrides raise ModelLoadError right
    away, before anything is downloaded.
    """
    global loading_thread, load_cancel_event, last_load_error
    with load_state_lock:
        if loading_thread is not None and loading_thread.is_alive():
            return 'loading'
        if model is not None and tokenizer is not None:
            with job_lock:
                job_running = active_job is not None
            if not job_running:
                update_progress('loaded', 'complete', 'Model already loaded', 100)
            return 'loaded'
        try:
            hardware = check_supported_hardware()
            if MODEL_SPEC is None:
                raise ModelLoadError('load_failed', MODEL_SPEC_ERROR or 'The model override is invalid.')
        except ModelLoadError as exc:
            logger.error("Model load refused: %s", exc)
            record_load_failure(exc.error_code, str(exc))
            raise
        last_load_error = None
        load_cancel_event = Event()
        update_progress('loading', 'resolving', 'Checking the model files...', 1)
        loading_thread = Thread(target=_load_model_worker, args=(hardware, MODEL_SPEC, load_cancel_event),
                                name='model-loader', daemon=True)
        loading_thread.start()
        return 'loading'


def cancel_model_load():
    """Ask a running load to stop (downloads stop at once). Returns False when nothing is loading."""
    with load_state_lock:
        if not is_loading_in_progress() or load_cancel_event is None:
            return False
        load_cancel_event.set()
        return True


def _download_progress_reporter(spec):
    def report(progress):
        total = progress.total_bytes
        percent = 5 + int(50 * progress.bytes_done / total) if total else 5
        done_mb = progress.bytes_done / (1024 * 1024)
        if total:
            message = f'Downloading model files: {done_mb:,.0f} of {total / (1024 * 1024):,.0f} MB'
        else:
            message = f'Downloading model files: {done_mb:,.0f} MB'
        update_progress('loading', 'downloading', message, min(55, percent),
                        download_bytes=int(progress.bytes_done), download_total_bytes=total,
                        download_files_done=progress.files_done, download_files_total=progress.files_total)
    return report


def _on_resolve_stage(spec):
    def on_stage(stage):
        if stage == 'downloading':
            total = spec.total_bytes
            update_progress('loading', 'downloading', 'Downloading model files...', 5, download_bytes=0,
                            download_total_bytes=total, download_files_done=0,
                            download_files_total=len(spec.files) if spec.files else None)
        else:
            update_progress('loading', 'resolving', 'Checking the model files...', 2)
    return on_stage


def _load_model_worker(hardware, spec, cancel_event):
    """Resolve (and if needed download) the model, load it and publish it atomically."""
    global model, tokenizer, device, dtype
    loaded_model = None
    loaded_tokenizer = None
    failure = None
    try:
        logger.info("Loading %s for %s", spec.describe(), hardware.description)
        local_path = model_store.ensure_model(
            MODEL_CACHE_DIR, spec, on_stage=_on_resolve_stage(spec),
            on_download_progress=_download_progress_reporter(spec), cancel_event=cancel_event,
            stall_seconds=DOWNLOAD_STALL_SECONDS)
        if cancel_event.is_set():
            raise ModelLoadError('cancelled', 'Model loading was cancelled.')
        update_progress('loading', 'loading_weights', 'Loading the model into memory...', 60)
        if hardware.runtime == 'mlx':
            loaded_model, loaded_tokenizer = _load_mlx_model(local_path)
        else:
            loaded_model, loaded_tokenizer = _load_torch_model(local_path, hardware)
        if cancel_event.is_set():
            raise ModelLoadError('cancelled', 'Model loading was cancelled.')
        with load_state_lock:
            model, tokenizer = loaded_model, loaded_tokenizer
            device, dtype = hardware.device, hardware.dtype
        logger.info("Model loaded successfully on %s", hardware.description)
        update_progress('loaded', 'complete', 'Model ready!', 100)
    except (ModelLoadError, model_store.ModelStoreError) as exc:
        logger.error("Model load failed (%s): %s", exc.error_code, exc)
        failure = (exc.error_code, str(exc))
    except Exception as exc:
        logger.exception("Model load failed")
        failure = ('load_failed', f'Model loading failed: {exc}')
    if failure:
        # After the except block, so the traceback no longer pins a half-placed model in memory.
        loaded_model = loaded_tokenizer = None
        gc.collect()
        if torch is not None and hardware.runtime == 'torch' and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        record_load_failure(*failure)


def _load_mlx_model(local_path):
    update_progress('loading', 'loading_weights', 'Loading the MLX model...', 70)
    return mlx_load(local_path)


def _load_torch_model(local_path, hardware):
    """Load tokenizer and model from local files in the final dtype, guard remote code, then place on the GPU."""
    update_progress('loading', 'loading_weights', 'Loading tokenizer...', 62)
    tokenizer_obj = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
    load_kwargs = {
        'trust_remote_code': True,
        'local_files_only': True,
        'use_safetensors': True,
        'torch_dtype': hardware.dtype,  # Never materialize an fp32 copy (6.3 GiB in bf16 vs 12.6 GiB).
    }
    update_progress('loading', 'loading_weights', 'Loading model weights...', 65)
    model_obj = None
    if flash_attention_available(hardware):
        try:
            model_obj = AutoModel.from_pretrained(local_path, _attn_implementation='flash_attention_2', **load_kwargs)
            logger.info("Using flash attention 2")
        except (ImportError, ValueError) as exc:
            logger.warning("flash_attention_2 is unusable (%s); using the default attention", exc)
    if model_obj is None:
        model_obj = AutoModel.from_pretrained(local_path, **load_kwargs)
    # Never let remote code eval() model output; fails closed if the module cannot be found.
    # Applied before anything runs the model (there is no torch.compile wrapper any more).
    disable_remote_code_eval(model_obj)
    model_obj = model_obj.eval()
    update_progress('loading', 'loading_weights', 'Moving the model to the GPU...', 85)
    model_obj = model_obj.cuda()
    logger.info("Model loaded on CUDA with dtype=%s (%s)", hardware.dtype, hardware.description)
    if hardware.compute_capability < (8, 0):
        # Upstream hardcodes torch.autocast("cuda", dtype=torch.bfloat16), which pre-Ampere GPUs lack.
        _apply_cuda_vision_dtype_fix(model_obj)
    if parse_env_flag(os.environ.get('DEEPSEEK_OCR_ENABLE_WARMUP'), True):
        update_progress('loading', 'loading_weights', 'Running a warmup inference...', 95)
        _warmup(model_obj, tokenizer_obj, hardware)
    return model_obj, tokenizer_obj


def _warmup(model_obj, tokenizer_obj, hardware):
    """One tiny inference with encodable sizes, so a broken GPU setup fails the load instead of every OCR."""
    work_dir = SCRATCH.make_request_dir('warmup')
    try:
        image_path = os.path.join(work_dir, 'warmup.png')
        Image.new('RGB', (256, 256), 'white').save(image_path)
        _infer_torch(model_obj, tokenizer_obj, image_path, PROMPTS['free'], ocr_inputs.OcrSizes(1024, 1024, False),
                     token_cap=16, on_text=None, work_dir=work_dir, infer_device=hardware.device,
                     infer_dtype=hardware.dtype)
        logger.info("Warmup inference complete")
    finally:
        scratch_dirs.remove_dir_quietly(work_dir)


def wait_for_model(should_stop=None, poll_seconds=0.25):
    """Start loading if needed and wait until the model is ready.

    Returns False if should_stop() turned true first; raises ModelLoadError when the load fails.
    """
    load_model()
    while not is_model_ready():
        if should_stop is not None and should_stop():
            return False
        if not is_loading_in_progress() and not is_model_ready():
            failure = last_load_error or {'error_code': 'load_failed', 'error': 'Model loading failed.'}
            raise ModelLoadError(failure['error_code'], failure['error'])
        time.sleep(poll_seconds)
    return True


def clear_cuda_cache():
    """Clear CUDA cache to free memory between processing"""
    if torch is not None and device == 'cuda' and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception as exc:
            logger.debug(f"Unable to clear CUDA cache cleanly: {exc}")


def is_cuda_oom_error(exc):
    if torch is not None and isinstance(exc, getattr(torch.cuda, 'OutOfMemoryError', ())):
        return True
    text = str(exc or '').lower()
    return 'cuda out of memory' in text or ('out of memory' in text and 'cuda' in text)


def is_cuda_dtype_mismatch_error(exc):
    text = str(exc or '').lower()
    return 'masked_scatter_' in text and 'same dtypes' in text


def get_cuda_memory_snapshot():
    if torch is None or device != 'cuda' or not torch.cuda.is_available():
        return None
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            'free_bytes': int(free_bytes),
            'total_bytes': int(total_bytes),
            'allocated_bytes': int(torch.cuda.memory_allocated()),
            'reserved_bytes': int(torch.cuda.memory_reserved())
        }
    except Exception:
        return None


def format_cuda_memory_snapshot(snapshot):
    if not snapshot:
        return 'unavailable'
    mib = 1024 * 1024
    return (
        f"free={snapshot['free_bytes'] / mib:.1f} MiB, "
        f"total={snapshot['total_bytes'] / mib:.1f} MiB, "
        f"allocated={snapshot['allocated_bytes'] / mib:.1f} MiB, "
        f"reserved={snapshot['reserved_bytes'] / mib:.1f} MiB"
    )


# ---------------------------------------------------------------------------
# Pre-Ampere CUDA vision-encoder dtype fix
# ---------------------------------------------------------------------------
# The upstream DeepSeek-OCR-2 model hardcodes
#   torch.autocast("cuda", dtype=torch.bfloat16)
# inside its infer() method.  On pre-Ampere GPUs (Compute < 8.0) that lack
# native bfloat16 support, autocast silently falls back to float32 for many
# vision-encoder ops while the language model embeddings stay in float16.
# This causes a dtype mismatch at the masked_scatter_ call inside the model's
# forward(), which requires self and source to share a dtype.
#
# The fix: during the model's inner forward pass, temporarily replace
# torch.Tensor.masked_scatter_ with a wrapper that casts the source tensor
# to match the target dtype.  The wrapper is only active for the duration of
# the forward call and is protected by inference_lock, so it is thread-safe.
# This patch is applied on any OS when CUDA compute capability < 8.0.
# On Ampere+ GPUs (Compute >= 8.0) bfloat16 is natively supported and the
# upstream autocast works correctly, so no patch is needed.
# ---------------------------------------------------------------------------
_DTYPE_FIX_MARKER = '_deepseek_ocr_dtype_fix'


def _apply_cuda_vision_dtype_fix(model_obj):
    """Monkey-patch model forward to fix vision-encoder dtype mismatch on pre-Ampere CUDA.

    Applied once per model object (a reloaded model gets its own patch).
    Returns True if the patch is in place, False otherwise.
    """
    inner = getattr(model_obj, 'model', None)
    if inner is None:
        logger.warning("Cannot apply CUDA vision dtype fix: model.model not found")
        return False
    if getattr(inner, _DTYPE_FIX_MARKER, False):
        return True

    original_forward = inner.forward  # bound method

    @functools.wraps(original_forward)
    def _patched_forward(*args, **kwargs):
        _orig_masked_scatter = torch.Tensor.masked_scatter_

        def _dtype_safe_masked_scatter(self_tensor, mask, source):
            if source.dtype != self_tensor.dtype:
                source = source.to(self_tensor.dtype)
            return _orig_masked_scatter(self_tensor, mask, source)

        torch.Tensor.masked_scatter_ = _dtype_safe_masked_scatter
        try:
            return original_forward(*args, **kwargs)
        finally:
            torch.Tensor.masked_scatter_ = _orig_masked_scatter

    inner.forward = _patched_forward
    setattr(inner, _DTYPE_FIX_MARKER, True)
    logger.info(
        "Applied pre-Ampere CUDA vision dtype fix "
        "(auto-cast masked_scatter_ source dtype during forward pass)"
    )
    return True


# ---------------------------------------------------------------------------
# Remote-code eval() guard
# ---------------------------------------------------------------------------
# DeepSeek-OCR's remote code calls eval() on decoded model output when
# infer(save_results=True) post-processes grounding boxes
# (extract_coordinates_and_label) and 'line_type' geometry, so text in a
# document could execute code. A module-level `eval` global shadows the
# builtin for every function defined in that module, which turns both call
# sites into literal-only parsing.
# ---------------------------------------------------------------------------


class _UnparsedLiteral(dict):
    """Empty stand-in for model output that is not a plain Python literal.

    It iterates as empty and answers any key with itself, so the upstream
    post-processing (`value['Line']['line']`, `for box in value`) draws
    nothing instead of raising and failing the whole OCR request.
    """

    def __missing__(self, key):
        return self


def _literal_only_eval(source, *_args, **_kwargs):
    text = str(source).strip()
    try:
        return ast.literal_eval(text)
    except Exception:  # Any parse failure must leave the OCR result intact.
        logger.warning("Ignored non-literal model output during post-processing (%d chars)", len(text))
        return _UnparsedLiteral()


def disable_remote_code_eval(model_obj):
    """Make eval() in the model's remote modeling module parse literals only.

    Must run before torch.compile wraps the model; `_orig_mod` is unwrapped
    anyway. Raises if the module cannot be found, so the model is never used
    unguarded.
    """
    target = getattr(model_obj, '_orig_mod', model_obj)
    module_name = type(target).__module__
    module = sys.modules.get(module_name)
    if module is None:
        raise RuntimeError(f'Cannot guard model code: module {module_name!r} is not loaded')
    module.eval = _literal_only_eval
    logger.info("Restricted eval() in %s to Python literals", module_name)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
# Both runtimes return the model's raw text; ocr_postprocess turns it into the
# result and the backend writes the result files itself. Upstream infer() runs
# with eval_mode=True and save_results=False only: its save_results branch
# eval()s model output and drops 'OCR this image' text.


@dataclass
class InferenceResult:
    text: str
    truncated: bool
    generated_tokens: Optional[int]
    token_cap: int
    sizes: ocr_inputs.OcrSizes
    warnings: List[str] = field(default_factory=list)


def to_mlx_prompt(raw_prompt):
    prompt = (raw_prompt or '').strip()
    if not prompt:
        return "Convert this image to markdown."

    # Keep <|grounding|> so DeepSeek-OCR-2 emits <|ref|>/<|det|> tokens for overlay boxes.
    prompt = prompt.replace('<image>', '').strip()
    if not prompt:
        return "Convert this image to markdown."
    return prompt


def _make_text_streamer(tokenizer_obj, on_text):
    """A transformers streamer that reports the decoded text so far (special tokens kept)."""
    if on_text is None:
        return None
    from transformers import TextStreamer

    class ProgressStreamer(TextStreamer):
        def __init__(self):
            super().__init__(tokenizer_obj, skip_prompt=True, skip_special_tokens=False)
            self.text = ''

        def on_finalized_text(self, text, stream_end=False):
            if text:
                self.text += text
                try:
                    on_text(self.text)
                except Exception as exc:  # Progress reporting must never fail inference.
                    logger.debug("Ignoring progress callback error: %s", exc)

    return ProgressStreamer()


def _is_eos(token_id, eos_token_id):
    if token_id is None or eos_token_id is None:
        return False
    if isinstance(eos_token_id, (list, tuple, set)):
        return token_id in {int(value) for value in eos_token_id}
    return token_id == int(eos_token_id)


def _infer_extra_kwargs(model_obj, infer_device, infer_dtype):
    """device/dtype for ports whose infer() accepts them; device as a string, as torch.autocast requires."""
    try:
        parameters = inspect.signature(model_obj.infer).parameters
    except (TypeError, ValueError):
        return {}
    extra = {}
    if 'device' in parameters:
        extra['device'] = str(getattr(infer_device, 'type', infer_device))
    if 'dtype' in parameters:
        extra['dtype'] = infer_dtype
    return extra


def _infer_torch(model_obj, tokenizer_obj, image_path, prompt, sizes, token_cap, on_text, work_dir,
                 infer_device=None, infer_dtype=None):
    """One upstream infer() call: capped generation, streamed text, truncation detection."""
    state = {'generated': None, 'last_token': None, 'eos': None}
    streamer = _make_text_streamer(tokenizer_obj, on_text)
    original_generate = model_obj.generate
    had_instance_generate = 'generate' in vars(model_obj)

    @functools.wraps(original_generate)
    def capped_generate(*args, **kwargs):
        requested = kwargs.get('max_new_tokens')
        kwargs['max_new_tokens'] = token_cap if requested is None else min(int(requested), token_cap)
        if streamer is not None:
            kwargs['streamer'] = streamer
        output = original_generate(*args, **kwargs)
        input_ids = args[0] if args else kwargs.get('input_ids')
        generated = output[0, input_ids.shape[-1]:]
        state['generated'] = int(generated.shape[0])
        state['last_token'] = int(generated[-1]) if generated.shape[0] else None
        state['eos'] = kwargs.get('eos_token_id', getattr(tokenizer_obj, 'eos_token_id', None))
        return output

    infer_kwargs = {
        'prompt': prompt,
        'image_file': image_path,
        'output_path': work_dir,
        'base_size': sizes.base_size,
        'image_size': sizes.image_size,
        'crop_mode': sizes.crop_mode,
        'test_compress': False,
        'eval_mode': True,       # Return the decoded text.
        'save_results': False,   # Never: upstream's save_results branch eval()s model output (F02).
    }
    infer_kwargs.update(_infer_extra_kwargs(model_obj, infer_device or device, infer_dtype or dtype))
    with inference_lock:
        model_obj.generate = capped_generate
        try:
            text = model_obj.infer(tokenizer_obj, **infer_kwargs)
        finally:
            if had_instance_generate:
                model_obj.generate = original_generate
            else:
                del model_obj.generate
    text = text if isinstance(text, str) else ''
    generated = state['generated']
    truncated = bool(generated is not None and generated >= token_cap and not _is_eos(state['last_token'], state['eos']))
    return InferenceResult(text, truncated, generated, token_cap, sizes)


def _mlx_eos_ids(processor):
    tokenizer_obj = getattr(processor, 'tokenizer', processor)
    criteria = getattr(tokenizer_obj, 'stopping_criteria', None)
    ids = set(getattr(criteria, 'eos_token_ids', None) or [])
    eos = getattr(tokenizer_obj, 'eos_token_id', None)
    if eos is not None:
        ids.update(eos if isinstance(eos, (list, tuple, set)) else [eos])
    return {int(value) for value in ids}


def _infer_mlx(model_obj, processor, image_path, prompt, sizes, token_cap, on_text):
    user_prompt = to_mlx_prompt(prompt)
    try:
        formatted_prompt = mlx_apply_chat_template(processor, config=model_obj.config, prompt=user_prompt,
                                                   num_images=1)
    except TypeError:
        formatted_prompt = mlx_apply_chat_template(processor, prompt=user_prompt, num_images=1)
    chunks = []
    last = None
    with inference_lock:
        # mlx-vlm passes base_size/image_size/cropping on to the DeepSeek-OCR-2 processor.
        for last in mlx_stream_generate(model_obj, processor, formatted_prompt, image=image_path,
                                        max_tokens=token_cap, temperature=0.0, base_size=sizes.base_size,
                                        image_size=sizes.image_size, cropping=sizes.crop_mode):
            if last.text:
                chunks.append(last.text)
                if on_text is not None:
                    try:
                        on_text(''.join(chunks))
                    except Exception as exc:  # Progress reporting must never fail inference.
                        logger.debug("Ignoring progress callback error: %s", exc)
    generated = getattr(last, 'generation_tokens', None)
    last_token = getattr(last, 'token', None)
    last_token = int(last_token.item() if hasattr(last_token, 'item') else last_token) if last_token is not None else None
    truncated = bool(generated is not None and generated >= token_cap
                     and (last_token is None or last_token not in _mlx_eos_ids(processor)))
    logger.info("MLX inference: %s prompt tokens (base %d, image %d, crop %s), %s new tokens of %d, "
                "%.1f tokens/s%s", getattr(last, 'prompt_tokens', '?'), sizes.base_size, sizes.image_size,
                sizes.crop_mode, generated if generated is not None else '?', token_cap,
                float(getattr(last, 'generation_tps', 0.0) or 0.0), ', truncated' if truncated else '')
    return InferenceResult(''.join(chunks), truncated, generated, token_cap, sizes)


def run_inference(image_path, prompt_type, sizes, token_cap, on_text=None, work_dir=None):
    """Run the loaded model on one image and return its raw text. Serialized by inference_lock."""
    model_obj, tokenizer_obj = model, tokenizer
    if model_obj is None or tokenizer_obj is None:
        raise ModelLoadError('load_failed', 'The model is not loaded.')
    prompt = PROMPTS[prompt_type]
    if RUNTIME_BACKEND == 'mlx':
        return _infer_mlx(model_obj, tokenizer_obj, image_path, prompt, sizes, token_cap, on_text)
    try:
        return _infer_torch(model_obj, tokenizer_obj, image_path, prompt, sizes, token_cap, on_text, work_dir)
    except RuntimeError as exc:
        if is_cuda_dtype_mismatch_error(exc):
            raise RuntimeError('The GPU could not run the vision encoder in its data type (pre-Ampere dtype '
                               f'mismatch): {exc}') from exc
        if not (platform.system() == 'Linux' and device == 'cuda' and is_cuda_oom_error(exc)):
            raise
        logger.warning("CUDA out of memory: %s; snapshot: %s", exc, format_cuda_memory_snapshot(
            get_cuda_memory_snapshot()))
        clear_cuda_cache()
        if not LINUX_CUDA_OOM_RETRY_ENABLED:
            raise RuntimeError('The GPU ran out of memory. Turn off Crop mode or close other GPU programs.') from exc
    # One retry with the smallest encodable input (one 1024 view) and a lower token cap.
    retry_sizes = ocr_inputs.OcrSizes(ocr_inputs.OCR2_GLOBAL_VIEW, ocr_inputs.OCR2_GLOBAL_VIEW, False)
    retry_cap = min(token_cap, LINUX_CUDA_OOM_RETRY_MAX_NEW_TOKENS)
    try:
        result = _infer_torch(model_obj, tokenizer_obj, image_path, prompt, retry_sizes, retry_cap, on_text, work_dir)
    except RuntimeError as retry_exc:
        if is_cuda_oom_error(retry_exc):
            clear_cuda_cache()
            raise RuntimeError('The GPU ran out of memory even with Crop mode off. Close other GPU programs and '
                               f'try again ({format_cuda_memory_snapshot(get_cuda_memory_snapshot())}).') from retry_exc
        raise
    result.warnings.append(f'The GPU ran out of memory, so this page was processed with Crop mode off and a '
                           f'{retry_cap}-token limit.')
    return result


# ---------------------------------------------------------------------------
# OCR jobs (shared by /ocr and the queue)
# ---------------------------------------------------------------------------


@dataclass
class OcrOptions:
    prompt_type: str
    base_size: int
    image_size: int
    crop_mode: bool
    pdf_page_range: Optional[str]

    def requested_settings(self):
        return {'base_size': self.base_size, 'image_size': self.image_size, 'crop_mode': self.crop_mode}


def parse_ocr_options(form):
    """Validated OCR options from a request form (InputError with HTTP 400 otherwise)."""
    prompt_type = (form.get('prompt_type') or 'document').strip().lower()
    if prompt_type not in PROMPTS:
        raise ocr_inputs.InputError(f'Unknown prompt_type {prompt_type!r}; use one of: {", ".join(PROMPTS)}.',
                                    'invalid_parameter')
    page_range = ocr_inputs.optional_text(form.get('pdf_page_range'))
    if page_range:
        try:
            pdf_tools.validate_page_range_syntax(page_range)
        except ValueError as exc:
            raise ocr_inputs.InputError(str(exc), 'invalid_parameter') from exc
    return OcrOptions(
        prompt_type=prompt_type,
        base_size=ocr_inputs.parse_size(form.get('base_size'), 1024, 'base_size'),
        image_size=ocr_inputs.parse_size(form.get('image_size'), 768, 'image_size'),
        crop_mode=ocr_inputs.parse_bool(form.get('crop_mode'), True),
        pdf_page_range=page_range,
    )


def applied_sizes_for(options, is_pdf):
    """Encodable sizes for this runtime and input, and notes describing every change."""
    if is_pdf and PDF_FAST_MODE:
        sizes = ocr_inputs.OcrSizes(ocr_inputs.OCR2_GLOBAL_VIEW, ocr_inputs.OCR2_GLOBAL_VIEW, False)
        notes = []
        if options.crop_mode or options.base_size != sizes.base_size:
            notes.append('PDF fast mode: each page is read as one 1024 px view with Crop mode off '
                         '(DEEPSEEK_OCR_PDF_FAST_MODE=0 uses your settings).')
        return sizes, notes
    sizes, changes = ocr_inputs.normalize_ocr2_sizes(options.base_size, options.image_size, options.crop_mode)
    if RUNTIME_BACKEND == 'mlx' and sizes.base_size != ocr_inputs.OCR2_GLOBAL_VIEW:
        # The MLX port encodes the global view at 1024 px only.
        sizes = ocr_inputs.OcrSizes(ocr_inputs.OCR2_GLOBAL_VIEW, sizes.image_size, sizes.crop_mode)
        changes = [note for note in changes if not note.startswith('base_size')]
        if options.base_size != sizes.base_size:
            changes.append(f'base_size {options.base_size} -> {sizes.base_size}')
    notes = [f'Adjusted to sizes the model can encode: {", ".join(changes)}.'] if changes else []
    return sizes, notes


def truncation_warning(token_cap, page_label=None):
    where = f'Page {page_label}' if page_label is not None else 'The output'
    return (f'{where} reached the {token_cap}-token limit, so its text may be incomplete '
            '(raise DEEPSEEK_OCR_MAX_NEW_TOKENS or DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS).')


def estimate_stream_progress(chars_generated):
    """Estimate stream progress with a smooth curve that avoids long stalls."""
    if chars_generated <= 0:
        return 8
    return min(92, 8 + int(84 * (1 - math.exp(-chars_generated / 900.0))))


def ocr_image_file(input_path, options, *, output_dir, work_dir, on_text=None):
    """OCR one uploaded image; writes the result files into output_dir and returns the result fields."""
    normalized = ocr_inputs.normalize_image(input_path, os.path.join(work_dir, 'model-input.png'),
                                            max_pixels=MAX_IMAGE_PIXELS, max_side=MAX_MODEL_IMAGE_SIDE)
    sizes, notes = applied_sizes_for(options, is_pdf=False)
    inference = run_inference(normalized.path, options.prompt_type, sizes, IMAGE_MAX_NEW_TOKENS, on_text, work_dir)
    ocr_postprocess.clear_result_files(output_dir)
    with Image.open(normalized.path) as model_image:
        processed = ocr_postprocess.postprocess_output(options.prompt_type, inference.text, image=model_image,
                                                       output_dir=output_dir, truncated=inference.truncated)
    files = ocr_postprocess.write_result_files(output_dir, options.prompt_type, processed.text, processed.raw_tokens)
    warnings = normalized.warnings + notes + inference.warnings
    if inference.truncated:
        warnings.append(truncation_warning(inference.token_cap))
    return {
        'result': processed.text,
        'raw_tokens': processed.raw_tokens,
        'is_pdf': False,
        'truncated': inference.truncated,
        'warnings': warnings,
        'figures': processed.figures,
        'result_files': files,
        'generated_tokens': inference.generated_tokens,
        'applied_settings': {
            'base_size': inference.sizes.base_size,
            'image_size': inference.sizes.image_size,
            'crop_mode': inference.sizes.crop_mode,
            'max_new_tokens': inference.token_cap,
        },
    }


def select_pdf_pages(input_path, page_range):
    page_count = pdf_tools.get_page_count(input_path)
    try:
        pages = pdf_tools.parse_page_range(page_range, page_count)
    except ValueError as exc:
        raise ocr_inputs.InputError(str(exc), 'invalid_parameter') from exc
    if len(pages) > PDF_MAX_PAGES:
        raise ocr_inputs.InputError(f'{len(pages)} pages selected; the limit is {PDF_MAX_PAGES} per file '
                                    '(DEEPSEEK_OCR_PDF_MAX_PAGES). Choose a page range.', 'too_large', 413)
    return page_count, pages


def ocr_pdf_file(input_path, options, *, output_dir, work_dir, on_page=None, on_text=None, should_stop=None):
    """OCR the selected pages of a PDF, one page at a time.

    on_page(index, page_number, total, image_path) runs before each page;
    should_stop() is checked between pages. Returns the result fields, with
    'stopped': True (and no files written) when stopped before the last page.
    """
    source_page_count, pages = select_pdf_pages(input_path, options.pdf_page_range)
    sizes, notes = applied_sizes_for(options, is_pdf=True)
    settings = pdf_tools.RenderSettings(PDF_RENDER_DPI, PDF_MIN_RENDER_SIDE,
                                        PDF_FAST_MAX_RENDER_SIDE if PDF_FAST_MODE else PDF_MAX_RENDER_SIDE)
    pages_dir = os.path.join(work_dir, 'pages')
    page_texts, page_raw_tokens, page_truncated, figures, warnings = [], [], [], [], list(notes)
    generated_tokens = []
    stopped = False
    previous_image = None
    for index, number in enumerate(pages):
        if should_stop is not None and should_stop():
            stopped = True
            break
        rendered = pdf_tools.render_pages(input_path, pages_dir, [number], settings, PDF_MAX_PAGES)[0]
        if previous_image:
            remove_file_quietly(previous_image)
        previous_image = rendered.path
        if on_page is not None:
            on_page(index, number, len(pages), rendered.path)
        inference = run_inference(rendered.path, options.prompt_type, sizes, PDF_MAX_NEW_TOKENS, on_text, work_dir)
        if index == 0:
            ocr_postprocess.clear_result_files(output_dir)
        with Image.open(rendered.path) as page_image:
            processed = ocr_postprocess.postprocess_output(options.prompt_type, inference.text, image=page_image,
                                                           output_dir=output_dir, figure_prefix=f'p{number}_',
                                                           truncated=inference.truncated)
        page_texts.append(processed.text)
        page_raw_tokens.append(processed.raw_tokens)
        page_truncated.append(inference.truncated)
        figures.extend(processed.figures)
        generated_tokens.append(inference.generated_tokens)
        warnings.extend(inference.warnings)
        if inference.truncated:
            warnings.append(truncation_warning(inference.token_cap, number))
    processed_pages = pages[:len(page_texts)]
    combined = ocr_postprocess.combine_page_texts(page_texts, options.prompt_type, processed_pages)
    combined_raw = ocr_postprocess.combine_page_raw_tokens(page_raw_tokens, processed_pages)
    files = []
    if not stopped:
        files = ocr_postprocess.write_result_files(output_dir, options.prompt_type, combined, combined_raw)
    return {
        'result': combined,
        # null for PDFs, as before 2.1.0: the renderer treats raw_tokens as the token stream of the one page it
        # shows (boxes, 'ocr' text). Per-page tokens are in page_raw_tokens; raw_tokens.txt holds all pages.
        'raw_tokens': None,
        'is_pdf': True,
        'stopped': stopped,
        'page_count': len(processed_pages),
        'source_page_count': source_page_count,
        'page_labels': processed_pages,
        'page_texts': page_texts,
        'page_raw_tokens': page_raw_tokens,
        'page_truncated': page_truncated,
        'truncated': any(page_truncated),
        'warnings': warnings,
        'figures': figures,
        'result_files': files,
        'generated_tokens': generated_tokens,
        'applied_settings': {
            'base_size': sizes.base_size,
            'image_size': sizes.image_size,
            'crop_mode': sizes.crop_mode,
            'max_new_tokens': PDF_MAX_NEW_TOKENS,
            'render_dpi': settings.dpi,
            'render_max_side': settings.max_long_side,
            'pdf_fast_mode': PDF_FAST_MODE,
        },
    }


def remove_file_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def save_upload(file_storage, target_dir):
    """Save an uploaded file under a fixed name (the user's file name never becomes a path)."""
    os.makedirs(target_dir, exist_ok=True)
    extension = ocr_inputs.file_extension(file_storage.filename)
    safe_extension = extension if extension in ocr_inputs.SUPPORTED_EXTENSIONS else ''
    path = os.path.join(target_dir, 'input' + safe_extension)
    file_storage.save(path)
    return path


# ---------------------------------------------------------------------------
# Queue helpers
# ---------------------------------------------------------------------------


# Every run gets its own new folder in outputs/: queue_<timestamp> for a queue run,
# single_<timestamp> for one /ocr request. Retention (lib/retention.js, the MCP
# server) lists exactly these two kinds; nothing ever writes into an older run.
QUEUE_RUN_PREFIX = 'queue_'
SINGLE_RUN_PREFIX = 'single_'


def create_run_folder(prefix):
    """A new folder outputs/<prefix><timestamp>, never an existing one (millisecond names plus a counter)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    for attempt in range(1000):
        name = f'{prefix}{stamp}' if attempt == 0 else f'{prefix}{stamp}_{attempt}'
        path = os.path.join(OUTPUT_DIR, name)
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a new {prefix.rstrip('_')} output folder.")


def create_queue_output_folder():
    """A new folder for one queue run."""
    return create_run_folder(QUEUE_RUN_PREFIX)


def publish_single_run(staging_dir):
    """Move a finished /ocr result out of scratch into a new outputs/single_<timestamp> folder; returns it.

    The result is written in scratch first, so a failed request leaves no folder
    behind and no earlier result is ever replaced.
    """
    run_dir = create_run_folder(SINGLE_RUN_PREFIX)
    for name in sorted(os.listdir(staging_dir)):
        shutil.move(os.path.join(staging_dir, name), os.path.join(run_dir, name))
    return run_dir


def format_queue_progress_detail(current_page=None, total_pages=None, paused=False):
    if current_page and total_pages:
        base = f'Page {current_page}/{total_pages}'
    else:
        base = 'Page 1/1'
    return f'{base} (Paused)' if paused else base


def queue_should_stop():
    with queue_lock:
        return queue_cancel_requested


def queue_wait_if_paused(item=None):
    """Pause processing while queue is paused; return False if cancel requested."""
    while True:
        with queue_lock:
            paused = queue_paused
            cancel_requested = queue_cancel_requested

            if item is not None and item.get('status') == 'processing':
                detail = item.get('progress_detail') or 'Page 1/1'
                if paused and '(Paused)' not in detail:
                    item['progress_detail'] = f'{detail} (Paused)'
                if (not paused) and '(Paused)' in detail:
                    item['progress_detail'] = detail.replace(' (Paused)', '')

        if cancel_requested:
            return False
        if not paused:
            return True
        with progress_lock:
            snapshot = dict(progress_data)
        update_progress(
            'processing',
            'queue',
            'Queue paused - waiting to resume...',
            snapshot.get('progress_percent', 0),
            snapshot.get('chars_generated', 0),
            snapshot.get('raw_token_stream', ''),
            current_page_image=snapshot.get('current_page_image', '')
        )
        time.sleep(0.25)


def remove_queue_input(item):
    """Delete an item's uploaded copy (its own folder in the scratch space)."""
    upload_dir = item.get('upload_dir')
    if upload_dir:
        scratch_dirs.remove_dir_quietly(upload_dir)


def queue_item_has_input(item):
    path = item.get('input_path')
    return bool(path) and os.path.isfile(path)


def reset_queue_item(item, status='pending'):
    item['status'] = status
    item['progress'] = 0
    item['progress_detail'] = None
    item['current_image_path'] = None
    item['error'] = None
    item['result'] = None
    item['result_files'] = []
    item['output_dir'] = None
    item['truncated'] = False
    item['page_truncated'] = [] if item.get('input_type') == 'pdf' else None
    item['page_labels'] = [] if item.get('input_type') == 'pdf' else None
    item['warnings'] = []


def public_queue_item(item, include_results=True):
    """An item as /queue/status reports it; include_results adds its result folder and file names."""
    entry = {
        'id': item['id'],
        'filename': item['filename'],
        'input_type': item.get('input_type'),
        'status': item['status'],
        'progress': item['progress'],
        'progress_detail': item.get('progress_detail'),
        'error': item['error'],
        'truncated': bool(item.get('truncated')),
        'warnings': list(item.get('warnings') or []),
    }
    if include_results:
        entry['output_dir'] = item.get('output_dir')
        entry['result_files'] = list(item.get('result_files') or [])
    if item.get('input_type') == 'pdf':
        entry['page_truncated'] = list(item.get('page_truncated') or [])
        # page_truncated[i] belongs to PDF page page_labels[i] (a page range skips pages).
        entry['page_labels'] = list(item.get('page_labels') or [])
    return entry


def get_recent_backend_logs(limit=250):
    if limit <= 0:
        return []
    return list(BACKEND_LOG_BUFFER)[-limit:]


def get_queue_summary(include_results=True):
    """The /queue/status body. Diagnostics leave out the result folders: they are named after the documents."""
    with queue_lock:
        current_item = next((item for item in processing_queue if item['status'] == 'processing'), None)
        summary = {
            'total': len(processing_queue),
            'pending': sum(1 for item in processing_queue if item['status'] == 'pending'),
            'processing': sum(1 for item in processing_queue if item['status'] == 'processing'),
            'completed': sum(1 for item in processing_queue if item['status'] == 'completed'),
            'failed': sum(1 for item in processing_queue if item['status'] == 'failed'),
            'paused': queue_paused,
            'cancel_requested': queue_cancel_requested,
            'is_processing': queue_processing_active,
            'can_retry_failed': any(item['status'] == 'failed' for item in processing_queue),
            'items': [public_queue_item(item, include_results) for item in processing_queue],
            'current_file': {
                'id': current_item['id'],
                'filename': current_item['filename'],
                'prompt_type': current_item['options'].prompt_type,
                'image_path': current_item.get('current_image_path'),
                'progress': current_item['progress'],
                'progress_detail': current_item.get('progress_detail')
            } if current_item else None
        }
    return summary


def collect_runtime_diagnostics():
    with progress_lock:
        progress_snapshot = progress_data.copy()

    preferred_device = get_preferred_device()
    gpu_target_hint = os.environ.get('DEEPSEEK_OCR_GPU_TARGET')
    # Bounded walks (time and entries) that never follow links: snapshots link to blobs.
    deadline = time.monotonic() + 3.0
    model_cache_bytes, _, models_complete = measure_tree_bytes(MODEL_CACHE_DIR, deadline, 200_000)
    output_cache_bytes, _, outputs_complete = measure_tree_bytes(OUTPUT_DIR, deadline, 200_000)
    disk_usage = shutil.disk_usage(CACHE_DIR if os.path.exists(CACHE_DIR) else os.path.expanduser('~'))
    cuda_memory = get_cuda_memory_snapshot()

    return {
        'timestamp': datetime.now().astimezone().isoformat(),
        'runtime': {
            'python_version': sys.version,
            'platform': platform.platform(),
            'pid': os.getpid(),
            'backend': RUNTIME_BACKEND,
            'torch_compile_enabled': False,
            'torch_available': is_torch_available(),
            'mlx_available': is_mlx_available(),
            'torch_import_error': TORCH_IMPORT_ERROR,
            'mlx_import_error': MLX_IMPORT_ERROR,
            'tls_trust': TLS_TRUST
        },
        'model': {
            'model_name': MODEL_NAME,
            'model_revision': MODEL_REVISION,
            'model_pinned': bool(MODEL_SPEC and MODEL_SPEC.pinned),
            'loaded': is_model_ready(),
            'initialized': model is not None and tokenizer is not None,
            'loading_in_progress': is_loading_in_progress(),
            'last_load_error': last_load_error,
            'preferred_device': preferred_device,
            'device': device,
            'dtype': str(dtype),
            'runtime_backend': RUNTIME_BACKEND,
            'gpu_target_hint': gpu_target_hint,
            'gpu_target_device_hint': map_gpu_target_to_device(gpu_target_hint) if gpu_target_hint else None,
            'cuda_memory': cuda_memory
        },
        'cache': {
            'cache_dir': CACHE_DIR,
            'model_cache_dir': MODEL_CACHE_DIR,
            'output_dir': OUTPUT_DIR,
            'model_cache_bytes': model_cache_bytes,
            'output_cache_bytes': output_cache_bytes,
            'total_cache_bytes': model_cache_bytes + output_cache_bytes,
            'sizes_complete': models_complete and outputs_complete,
            'disk_total_bytes': disk_usage.total,
            'disk_used_bytes': disk_usage.used,
            'disk_free_bytes': disk_usage.free
        },
        'queue': get_queue_summary(include_results=False),
        'progress': progress_snapshot,
        'logs_tail': get_recent_backend_logs()
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def drain_request_body():
    """Read and discard an unread upload so an early error reaches the client instead of a reset connection."""
    try:
        while request.stream.read(1024 * 1024):
            pass
    except Exception:
        pass


def model_error_response(exc):
    return error_response(LOAD_ERROR_HTTP_STATUS.get(exc.error_code, 500), exc.error_code, str(exc))


def failure_message(exc):
    if isinstance(exc, OSError):
        friendly = ocr_inputs.describe_path_error(exc)
        if friendly:
            return friendly
    return str(exc) or type(exc).__name__


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    gpu_target_hint = os.environ.get('DEEPSEEK_OCR_GPU_TARGET')
    preferred_device = get_preferred_device()
    model_ready = is_model_ready()
    cuda_memory = get_cuda_memory_snapshot()
    with job_lock:
        job_kind = active_job['kind'] if active_job else None
    return jsonify({
        'status': 'ok',
        'instance': INSTANCE_ID,
        'app_version': APP_VERSION,
        'runtime_backend': RUNTIME_BACKEND,
        'torch_compile_enabled': False,
        'torch_available': is_torch_available(),
        'mlx_available': is_mlx_available(),
        'model_name': MODEL_NAME,
        'model_revision': MODEL_REVISION,
        'model_loaded': model_ready,
        'model_initialized': model is not None and tokenizer is not None,
        'loading_in_progress': is_loading_in_progress(),
        'active_job': job_kind,
        'gpu_available': device in ('cuda', 'mps'),
        'preferred_gpu_available': preferred_device in ('cuda', 'mps'),
        'gpu_target_hint': gpu_target_hint,
        'gpu_target_device_hint': map_gpu_target_to_device(gpu_target_hint) if gpu_target_hint else None,
        'preferred_device': preferred_device,
        'device_state': device,
        'cuda_memory': cuda_memory
    })


@app.route('/progress', methods=['GET'])
def get_progress():
    """Current model-loading or OCR progress"""
    with progress_lock:
        current_data = progress_data.copy()
    return jsonify(current_data)


@app.route('/load_model', methods=['POST'])
def load_model_endpoint():
    """Start loading the model (asynchronous); poll /progress for the outcome."""
    try:
        state = load_model()
    except ModelLoadError as exc:
        return model_error_response(exc)
    return jsonify({
        'success': True,
        'status': state,
        'message': 'Model already loaded' if state == 'loaded' else 'Model loading started',
        'model_name': MODEL_NAME,
        'model_revision': MODEL_REVISION,
    })


@app.route('/load_model/cancel', methods=['POST'])
def cancel_model_load_endpoint():
    """Best-effort cancel: a download stops at once; loading weights stops when that step ends."""
    if not cancel_model_load():
        return error_response(409, 'not_loading', 'No model download or load is in progress.')
    return jsonify({'success': True, 'status': 'cancelling', 'message': 'Cancelling the model load...'})


@app.route('/ocr', methods=['POST'])
def perform_ocr():
    """Perform OCR on an uploaded image or PDF"""
    job = try_begin_job('ocr')
    if job is None:
        drain_request_body()
        return busy_response('ocr')
    work_dir = None
    keep_progress = False
    try:
        input_file = request.files.get('image')
        if input_file is None or not input_file.filename:
            return error_response(400, 'no_file', 'No file provided')
        options = parse_ocr_options(request.form)
        work_dir = SCRATCH.make_request_dir('ocr')
        input_path = save_upload(input_file, os.path.join(work_dir, 'upload'))
        input_kind = ocr_inputs.detect_input_kind(input_path, input_file.filename, MAX_IMAGE_PIXELS)
        if input_kind == 'pdf':
            select_pdf_pages(input_path, options.pdf_page_range)  # Reject bad PDFs before loading the model.
        logger.info("Processing OCR request (%s, prompt type %s)", input_kind, options.prompt_type)

        if not is_model_ready():
            logger.info("Model not ready, loading/waiting now...")
            update_progress('processing', 'ocr', 'Loading the model...', 0)
            try:
                wait_for_model()
            except ModelLoadError:
                keep_progress = True  # Leave the load error visible in /progress.
                raise

        update_progress('processing', 'ocr', 'Starting OCR...', 1)
        staging_dir = os.path.join(work_dir, 'result')
        os.makedirs(staging_dir)
        if input_kind == 'pdf':
            page_state = {'index': 0, 'total': 1, 'number': 1, 'image': ''}

            def on_page(index, number, total, image_path):
                page_state.update(index=index, total=total, number=number, image=image_path)
                update_progress('processing', 'ocr', f'Processing PDF page {number} ({index + 1}/{total})...',
                                int(index / total * 95), 0, '', current_page_image=image_path)

            def on_text(text):
                fraction = estimate_stream_progress(len(text)) / 100.0
                percent = int((page_state['index'] + fraction) / page_state['total'] * 95)
                update_progress('processing', 'ocr', f"Processing PDF page {page_state['number']} "
                                f"({page_state['index'] + 1}/{page_state['total']})...", percent, len(text), text,
                                current_page_image=page_state['image'])

            result = ocr_pdf_file(input_path, options, output_dir=staging_dir, work_dir=work_dir, on_page=on_page,
                                  on_text=on_text)
        else:
            def on_text(text):
                update_progress('processing', 'ocr', 'Generating OCR...', estimate_stream_progress(len(text)),
                                len(text), text)

            result = ocr_image_file(input_path, options, output_dir=staging_dir, work_dir=work_dir, on_text=on_text)
        result.pop('stopped', None)
        run_dir = publish_single_run(staging_dir)
        result['output_dir'] = run_dir
        result['run_folder'] = os.path.basename(run_dir)
        if not result['result'].strip():
            result['warnings'].append('The model returned no text for this file.')
        logger.info("OCR inference completed successfully")
        return jsonify({
            'status': 'success',
            'success': True,
            'job_id': job['id'],
            'prompt_type': options.prompt_type,
            'boxes_image_path': None,
            'requested_settings': options.requested_settings(),
            **result,
        })
    except ocr_inputs.InputError as exc:
        logger.warning("Invalid OCR request: %s", exc)
        return error_response(exc.status, exc.error_code, str(exc))
    except ModelLoadError as exc:
        return model_error_response(exc)
    except HTTPException:
        raise  # Upload limits (413) are answered by their error handler.
    except Exception as exc:
        logger.exception("Error during OCR")
        return error_response(500, 'ocr_failed', failure_message(exc))
    finally:
        if work_dir:
            scratch_dirs.remove_dir_quietly(work_dir)
        end_job(job)
        if not keep_progress:
            update_progress('idle', '', '', 0, 0)


@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the model"""
    gpu_target_hint = os.environ.get('DEEPSEEK_OCR_GPU_TARGET')
    cuda_memory = get_cuda_memory_snapshot()
    return jsonify({
        'runtime_backend': RUNTIME_BACKEND,
        'torch_compile_enabled': False,
        'torch_available': is_torch_available(),
        'mlx_available': is_mlx_available(),
        'model_name': MODEL_NAME,
        'model_revision': MODEL_REVISION,
        'model_pinned': bool(MODEL_SPEC and MODEL_SPEC.pinned),
        'model_download_bytes': MODEL_SPEC.total_bytes if MODEL_SPEC else None,
        'cache_dir': MODEL_CACHE_DIR,
        'model_loaded': is_model_ready(),
        'model_initialized': model is not None and tokenizer is not None,
        'gpu_available': device in ('cuda', 'mps'),
        'gpu_target_hint': gpu_target_hint,
        'gpu_target_device_hint': map_gpu_target_to_device(gpu_target_hint) if gpu_target_hint else None,
        'preferred_device': get_preferred_device(),
        'device_state': device,
        'gpu_name': torch.cuda.get_device_name(0) if (torch is not None and device == 'cuda' and torch.cuda.is_available()) else None,
        'cuda_memory': cuda_memory
    })


class QueueFullError(ocr_inputs.InputError):
    """The queue's item or byte limit would be passed."""

    def __init__(self, message):
        super().__init__(message, 'too_large', 413)


def queue_capacity_error(extra_bytes):
    """QueueFullError if one more item of extra_bytes would pass a queue limit, else None.

    The caller holds queue_lock, and appends the item in the same critical
    section when this returns None, so concurrent adds cannot pass a limit together.
    """
    if len(processing_queue) >= MAX_QUEUE_ITEMS:
        return QueueFullError(f'The queue is full ({MAX_QUEUE_ITEMS} items); clear finished items first.')
    waiting_bytes = sum(item.get('size_bytes', 0) for item in processing_queue if item['status'] != 'completed')
    if waiting_bytes + extra_bytes > MAX_QUEUE_BYTES:
        return QueueFullError(f'The queue is full ({MAX_QUEUE_BYTES // (1024 * 1024)} MB of files waiting).')
    return None


def queue_add_skip_code(exc):
    """error_code for a file /queue/add could not take; unexpected errors are logged with their traceback."""
    if isinstance(exc, ocr_inputs.InputError):
        return exc.error_code
    if isinstance(exc, OSError):
        return 'invalid_input'
    logger.error("Could not add a file to the queue", exc_info=exc)
    return 'internal_error'


@app.route('/queue/add', methods=['POST'])
def add_to_queue():
    """Add files to the processing queue.

    Each file is checked and added on its own: a file that fails, for whatever
    reason, is listed in 'skipped' (and its copy removed) while the others are
    added, so the answer always matches what is in the queue.
    """
    global queue_next_id
    try:
        files = [entry for entry in request.files.getlist('files') if entry and entry.filename]
        if not files:
            return error_response(400, 'no_file', 'No files provided')
        options = parse_ocr_options(request.form)
        uploads_root = SCRATCH.subdir('uploads')
        added, skipped = [], []
        queue_full = False
        for upload in files:
            with queue_lock:
                item_id = queue_next_id
                queue_next_id += 1
                capacity_error = queue_capacity_error(0)  # Refuse early, before storing the copy.
            upload_dir = os.path.join(uploads_root, f'item-{item_id}')
            try:
                if capacity_error is not None:
                    raise capacity_error
                input_path = save_upload(upload, upload_dir)
                size_bytes = os.path.getsize(input_path)
                input_kind = ocr_inputs.detect_input_kind(input_path, upload.filename, MAX_IMAGE_PIXELS)
                source_pages = None
                if input_kind == 'pdf':
                    source_pages, _pages = select_pdf_pages(input_path, options.pdf_page_range)
                sizes, notes = applied_sizes_for(options, input_kind == 'pdf')
                item = {
                    'id': item_id,
                    'filename': upload.filename,
                    'input_path': input_path,
                    'upload_dir': upload_dir,
                    'size_bytes': size_bytes,
                    'input_type': input_kind,
                    'source_page_count': source_pages,
                    'options': options,
                    'prompt_type': options.prompt_type,
                    'base_size': options.base_size,
                    'image_size': options.image_size,
                    'crop_mode': options.crop_mode,
                    'pdf_page_range': options.pdf_page_range if input_kind == 'pdf' else None,
                    'output_dir': None,
                }
                reset_queue_item(item)
                item['warnings'] = list(notes)
                with queue_lock:
                    capacity_error = queue_capacity_error(size_bytes)
                    if capacity_error is None:
                        processing_queue.append(item)
                if capacity_error is not None:
                    raise capacity_error
            except Exception as exc:  # One file's failure never aborts the files around it.
                scratch_dirs.remove_dir_quietly(upload_dir)
                queue_full = queue_full or isinstance(exc, QueueFullError)
                skipped.append({
                    'filename': upload.filename,
                    'reason': failure_message(exc),
                    'error_code': queue_add_skip_code(exc),
                })
                continue
            added.append({
                'id': item_id,
                'filename': upload.filename,
                'input_type': input_kind,
                'applied_settings': {'base_size': sizes.base_size, 'image_size': sizes.image_size,
                                     'crop_mode': sizes.crop_mode},
            })

        with queue_lock:
            queue_length = len(processing_queue)
        if not added:
            first = skipped[0]
            status = {'too_large': 413, 'internal_error': 500}.get(first['error_code'], 400)
            return error_response(status, first['error_code'],
                                  f'No file was added: {first["reason"]}', skipped=skipped, added=0,
                                  queue_length=queue_length, queue_full=queue_full)
        return jsonify({
            'status': 'success',
            'success': True,
            'added': len(added),
            'files': added,
            'skipped': skipped,
            'queue_length': queue_length,
            'queue_full': queue_full,
            'requested_settings': options.requested_settings(),
        })
    except ocr_inputs.InputError as exc:
        return error_response(exc.status, exc.error_code, str(exc))
    except HTTPException:
        raise  # Upload limits (413) are answered by their error handler.
    except Exception as exc:
        logger.exception("Error adding to queue")
        return error_response(500, 'internal_error', failure_message(exc))


@app.route('/queue/status', methods=['GET'])
def get_queue_status():
    """Get current queue status with current file info for preview"""
    return jsonify(get_queue_summary())


def write_item_metadata(item_dir, item, result, status, error=None):
    options = item['options']
    result = result or {}
    applied = result.get('applied_settings') or {}
    metadata = {
        'filename': item['filename'],
        'input_type': item.get('input_type', 'image'),
        'status': status,
        'error': error,
        'prompt_type': options.prompt_type,
        'pdf_page_range': item.get('pdf_page_range'),
        'page_count': result.get('page_count', 1 if item.get('input_type') == 'image' else None),
        'source_page_count': result.get('source_page_count', item.get('source_page_count')),
        'page_labels': result.get('page_labels', [1] if item.get('input_type') == 'image' else []),
        'base_size': options.base_size,
        'image_size': options.image_size,
        'crop_mode': options.crop_mode,
        'applied_base_size': applied.get('base_size'),
        'applied_image_size': applied.get('image_size'),
        'applied_crop_mode': applied.get('crop_mode'),
        'applied_settings': applied,
        'truncated': bool(result.get('truncated')),
        'warnings': result.get('warnings', []),
        'result_files': result.get('result_files', []),
        'figures': result.get('figures', []),
        'runtime_backend': RUNTIME_BACKEND,
        'model': f'{MODEL_NAME}@{MODEL_REVISION}' if MODEL_REVISION else MODEL_NAME,
        'processed_at': datetime.now().astimezone().isoformat(),
    }
    if item.get('input_type') == 'pdf':
        metadata['page_truncated'] = result.get('page_truncated', [])
    with open(os.path.join(item_dir, 'metadata.json'), 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


def process_queue_item(item, queue_folder, done_count, total_estimate):
    """Run one queue item to completion, failure or cancellation; returns its summary entry."""
    options = item['options']
    item_dir = os.path.join(queue_folder, f"file_{item['id']:03d}_{ocr_inputs.safe_output_stem(item['filename'])}")
    work_dir = None
    label = f"[{done_count + 1}/{total_estimate}]"
    state = {'fraction_base': 0.0, 'fraction_span': 1.0, 'detail': format_queue_progress_detail(1, 1)}

    def report(item_fraction, message, chars=0, text='', image=''):
        overall = int(100 * (done_count + min(1.0, item_fraction)) / max(total_estimate, 1))
        with queue_lock:
            item['progress'] = int(100 * min(1.0, item_fraction))
            item['progress_detail'] = format_queue_progress_detail(*state['pages'], paused=queue_paused) \
                if state.get('pages') else state['detail']
        update_progress('processing', 'queue', message, overall, chars, text, current_page_image=image)

    def on_text(text):
        fraction = state['fraction_base'] + state['fraction_span'] * estimate_stream_progress(len(text)) / 100.0
        report(fraction, f"{label} {item['filename']} {state['detail']}", len(text), text, state.get('image', ''))

    try:
        if not queue_item_has_input(item):
            raise ocr_inputs.InputError('The uploaded copy of this file is no longer available. Remove it and add '
                                        'the file again.', 'input_missing')
        os.makedirs(item_dir, exist_ok=True)
        with queue_lock:
            item['output_dir'] = item_dir
        work_dir = SCRATCH.make_request_dir(f"queue-item-{item['id']}")
        if item['input_type'] == 'pdf':
            def on_page(index, number, total, image_path):
                state.update(fraction_base=index / total, fraction_span=1.0 / total, image=image_path,
                             pages=(index + 1, total), detail=f'(page {number}, {index + 1}/{total})')
                with queue_lock:
                    # With its page number in the same step: /queue/status never shows
                    # this page's image beside the previous page's "Page i/n".
                    item['current_image_path'] = image_path
                    item['progress_detail'] = format_queue_progress_detail(index + 1, total, paused=queue_paused)
                report(index / total, f"{label} {item['filename']} {state['detail']}", image=image_path)

            result = ocr_pdf_file(item['input_path'], options, output_dir=item_dir, work_dir=work_dir,
                                  on_page=on_page, on_text=on_text, should_stop=lambda: not queue_wait_if_paused(item))
            if result['stopped']:
                # The item runs again from its first page, so the figures of the pages it read are not
                # kept: the folder holds only metadata.json with status canceled.
                scratch_dirs.remove_dir_quietly(os.path.join(item_dir, 'images'))
                write_item_metadata(item_dir, item, dict(result, figures=[]), 'canceled')
                with queue_lock:
                    reset_queue_item(item)  # Back to pending; its input is kept for the next run.
                return {'id': item['id'], 'filename': item['filename'], 'status': 'canceled',
                        'output_dir': item_dir, 'pages_completed': result['page_count']}
        else:
            with queue_lock:
                item['current_image_path'] = item['input_path']
            # progress_detail 'Page 1/1' like a PDF page; '(page 1/1)' is for the progress message only.
            state['pages'] = (1, 1)
            state['detail'] = '(page 1/1)'
            report(0.0, f"{label} {item['filename']} (page 1/1)")
            result = ocr_image_file(item['input_path'], options, output_dir=item_dir, work_dir=work_dir,
                                    on_text=on_text)
        write_item_metadata(item_dir, item, result, 'completed')
        with queue_lock:
            item['status'] = 'completed'
            item['progress'] = 100
            item['progress_detail'] = None
            item['current_image_path'] = None
            item['result'] = result['result']
            item['result_files'] = list(result['result_files'])
            item['truncated'] = result['truncated']
            item['page_truncated'] = result.get('page_truncated') if item['input_type'] == 'pdf' else None
            item['page_labels'] = list(result.get('page_labels') or []) if item['input_type'] == 'pdf' else None
            item['warnings'] = list(item.get('warnings') or []) + [
                warning for warning in result['warnings'] if warning not in (item.get('warnings') or [])]
        remove_queue_input(item)  # Completed: the uploaded copy is no longer needed.
        logger.info("Queue item %s completed", item['id'])
        entry = {'id': item['id'], 'filename': item['filename'], 'status': 'completed', 'output_dir': item_dir,
                 'result_files': result['result_files'], 'truncated': result['truncated'],
                 'warnings': item['warnings']}
        if item['input_type'] == 'pdf':
            entry['page_truncated'] = result['page_truncated']
        return entry
    except Exception as exc:
        message = failure_message(exc)
        logger.error("Queue item %s failed: %s", item['id'], message)
        with queue_lock:
            item['status'] = 'failed'
            item['error'] = message
            item['progress_detail'] = None
            item['current_image_path'] = None
        if os.path.isdir(item_dir):
            try:
                write_item_metadata(item_dir, item, None, 'failed', message)
            except OSError:
                pass
        return {'id': item['id'], 'filename': item['filename'], 'status': 'failed', 'error': message,
                'output_dir': item_dir if os.path.isdir(item_dir) else None}
    finally:
        if work_dir:
            scratch_dirs.remove_dir_quietly(work_dir)
        clear_cuda_cache()


def empty_queue_run(canceled=False):
    return jsonify({
        'status': 'success',
        'success': True,
        'queue_folder': None,
        'completed': 0,
        'failed': 0,
        'total': 0,
        'canceled': canceled,
        'truncated': 0,
        'results': []
    })


@app.route('/queue/process', methods=['POST'])
def process_queue():
    """Process pending items one by one until none are left (items added during the run included)."""
    global current_queue_id, queue_processing_active, queue_paused, queue_cancel_requested

    with queue_lock:
        if queue_processing_active:
            return error_response(409, 'busy', 'Queue is already processing')
    job = try_begin_job('queue')
    if job is None:
        return busy_response('queue')
    with queue_lock:
        queue_processing_active = True
        queue_paused = False
        queue_cancel_requested = False
    keep_progress = False
    try:
        with queue_lock:
            has_pending = any(item['status'] == 'pending' for item in processing_queue)
        if not has_pending:
            return empty_queue_run()

        if not is_model_ready():
            logger.info("Model not ready, loading now before processing queue...")
            update_progress('processing', 'queue', 'Loading the model...', 0)
            try:
                if not wait_for_model(should_stop=queue_should_stop):
                    return empty_queue_run(canceled=True)
            except ModelLoadError:
                keep_progress = True
                raise
            # Items can be removed while the model loads.
            with queue_lock:
                has_pending = any(item['status'] == 'pending' for item in processing_queue)
            if not has_pending:
                return empty_queue_run()

        # Only a run with work gets a folder, so empty runs never count against retention.
        queue_folder = create_queue_output_folder()
        logger.info("Processing queue - output folder: %s", queue_folder)
        results_summary = []
        canceled = False
        while True:
            if not queue_wait_if_paused():
                canceled = True
                break
            with queue_lock:
                item = next((entry for entry in processing_queue if entry['status'] == 'pending'), None)
                if item is None:
                    break
                remaining = sum(1 for entry in processing_queue if entry['status'] == 'pending') - 1
                reset_queue_item(item, 'processing')
                item['warnings'] = [note for note in applied_sizes_for(item['options'],
                                                                       item['input_type'] == 'pdf')[1]]
                item['progress_detail'] = format_queue_progress_detail(1, 1)
                current_queue_id = item['id']
            entry = process_queue_item(item, queue_folder, len(results_summary),
                                       len(results_summary) + 1 + remaining)
            if entry['status'] == 'canceled':
                canceled = True
                break
            results_summary.append(entry)

        completed_count = sum(1 for result in results_summary if result['status'] == 'completed')
        failed_count = sum(1 for result in results_summary if result['status'] == 'failed')
        with open(os.path.join(queue_folder, 'queue_summary.json'), 'w', encoding='utf-8') as handle:
            json.dump({
                'processed_at': datetime.now().astimezone().isoformat(),
                'total_files': len(results_summary),
                'completed': completed_count,
                'failed': failed_count,
                'canceled': canceled,
                'output_folder': queue_folder,
                'results': results_summary
            }, handle, indent=2, ensure_ascii=False)
        logger.info("Queue run finished: %d completed, %d failed, canceled=%s", completed_count, failed_count,
                    canceled)
        return jsonify({
            'status': 'success',
            'success': True,
            'queue_folder': queue_folder,
            'completed': completed_count,
            'failed': failed_count,
            'total': len(results_summary),
            'canceled': canceled,
            'truncated': sum(1 for result in results_summary if result.get('truncated')),
            'results': results_summary
        })
    except ModelLoadError as exc:
        return model_error_response(exc)
    except Exception as exc:
        logger.exception("Error processing queue")
        return error_response(500, 'queue_failed', failure_message(exc))
    finally:
        with queue_lock:
            queue_processing_active = False
            queue_paused = False
            queue_cancel_requested = False
        current_queue_id = None
        end_job(job)
        if not keep_progress:
            update_progress('idle', '', '', 0, 0)


@app.route('/queue/clear', methods=['POST'])
def clear_queue():
    """Clear all items from the queue and delete their uploaded copies"""
    global queue_paused, queue_cancel_requested

    with queue_lock:
        if queue_processing_active:
            return error_response(409, 'busy', 'Cannot clear queue while processing')
        for item in processing_queue:
            remove_queue_input(item)
        processing_queue.clear()
        queue_paused = False
        queue_cancel_requested = False

    return jsonify({'status': 'success', 'success': True, 'message': 'Queue cleared'})


@app.route('/queue/pause', methods=['POST'])
def pause_queue():
    """Pause active queue processing (takes effect between pages)."""
    global queue_paused
    with queue_lock:
        if not queue_processing_active:
            return error_response(409, 'not_processing', 'Queue is not processing')
        queue_paused = True
    return jsonify({'status': 'success', 'success': True, 'message': 'Queue paused'})


@app.route('/queue/resume', methods=['POST'])
def resume_queue():
    """Resume paused queue processing."""
    global queue_paused
    with queue_lock:
        if not queue_processing_active:
            return error_response(409, 'not_processing', 'Queue is not processing')
        queue_paused = False
    return jsonify({'status': 'success', 'success': True, 'message': 'Queue resumed'})


@app.route('/queue/cancel', methods=['POST'])
def cancel_queue():
    """Request cancellation; the current page finishes first."""
    global queue_cancel_requested, queue_paused
    with queue_lock:
        if not queue_processing_active:
            return error_response(409, 'not_processing', 'Queue is not processing')
        queue_cancel_requested = True
        queue_paused = False
    return jsonify({'status': 'success', 'success': True, 'message': 'Queue cancellation requested'})


@app.route('/queue/retry_failed', methods=['POST'])
def retry_failed_queue_items():
    """Move failed items whose uploaded copy still exists back to pending."""
    retried = 0
    missing_items = []
    with queue_lock:
        if queue_processing_active:
            return error_response(409, 'busy', 'Cannot retry while queue is processing')
        for item in processing_queue:
            if item['status'] != 'failed':
                continue
            if not queue_item_has_input(item):
                item['error'] = ('The uploaded copy of this file is no longer available. Remove it and add the '
                                 'file again.')
                missing_items.append({'id': item['id'], 'filename': item['filename']})
                continue
            reset_queue_item(item)
            retried += 1
    return jsonify({'status': 'success', 'success': True, 'retried': retried, 'missing': len(missing_items),
                    'missing_items': missing_items})


# Items that did not finish and may run again. A cancelled run puts the item it stopped back to pending
# itself, so 'canceled' only matters for an item that is ever reported that way.
RETRYABLE_QUEUE_STATUSES = ('failed', 'canceled')


@app.route('/queue/retry/<int:item_id>', methods=['POST'])
def retry_queue_item(item_id):
    """Move one failed or canceled item back to pending, like Retry Failed does for all of them.

    Refused during a queue run (as Retry Failed is): the run's summary lists each item once.
    """
    with queue_lock:
        item = next((entry for entry in processing_queue if entry['id'] == item_id), None)
        if item is None:
            return error_response(404, 'not_found', 'Item not found')
        if item['status'] == 'processing' or queue_processing_active:
            return error_response(409, 'busy', 'Cannot retry an item while the queue is processing.')
        if item['status'] not in RETRYABLE_QUEUE_STATUSES:
            return error_response(409, 'not_retryable',
                                  f"Only failed or canceled items can be retried; this one is {item['status']}.",
                                  item_status=item['status'])
        if not queue_item_has_input(item):
            message = 'The uploaded copy of this file is no longer available. Remove it and add the file again.'
            item['error'] = message
            return error_response(409, 'input_missing', message)
        reset_queue_item(item)
        entry = public_queue_item(item)
    return jsonify({'status': 'success', 'success': True, 'item': entry})


@app.route('/queue/remove/<int:item_id>', methods=['DELETE'])
def remove_from_queue(item_id):
    """Remove a specific item from the queue and delete its uploaded copy"""
    with queue_lock:
        for index, item in enumerate(processing_queue):
            if item['id'] == item_id:
                if item['status'] == 'processing':
                    return error_response(409, 'busy', 'Cannot remove item currently processing')
                remove_queue_input(item)
                processing_queue.pop(index)
                return jsonify({'status': 'success', 'success': True, 'message': f'Item {item_id} removed'})

        return error_response(404, 'not_found', 'Item not found')


@app.route('/diagnostics', methods=['GET'])
def diagnostics():
    """Return backend diagnostics payload for support bundles."""
    return jsonify(collect_runtime_diagnostics())


@app.route('/current_page_image', methods=['GET'])
def serve_current_page_image():
    """Serve the current PDF page image being processed"""
    with progress_lock:
        image_path = progress_data.get('current_page_image', '')
    if not image_path or not os.path.isfile(image_path):
        return error_response(404, 'not_found', 'No page image is being processed.')
    directory = os.path.dirname(os.path.abspath(image_path))
    filename = os.path.basename(image_path)
    return send_from_directory(directory, filename)


@app.route('/searchable_pdf/capabilities', methods=['GET'])
def searchable_pdf_capabilities():
    """Whether Tesseract is installed, its version and languages."""
    return jsonify(searchable_pdf.capabilities())


@app.route('/searchable_pdf', methods=['POST'])
def create_searchable_pdf_endpoint():
    """A copy of the uploaded PDF with an invisible Tesseract text layer on pages that have no text."""
    work_dir = None
    try:
        input_file = request.files.get('pdf')
        if input_file is None or not input_file.filename:
            return error_response(400, 'pdf_invalid', 'No PDF file provided')
        if ocr_inputs.file_extension(input_file.filename) not in ('.pdf', ''):
            return error_response(400, 'pdf_invalid', 'Searchable export requires a PDF input')
        language = ocr_inputs.optional_text(request.form.get('language'))
        page_labels = None
        page_labels_json = (request.form.get('page_labels_json') or '').strip()
        if page_labels_json:
            try:
                page_labels = json.loads(page_labels_json)
            except ValueError:
                return error_response(400, 'invalid_parameter', 'page_labels_json is not valid JSON')
            if not isinstance(page_labels, list):
                return error_response(400, 'invalid_parameter', 'page_labels_json must be a list of page numbers')
        work_dir = SCRATCH.make_request_dir('searchable')
        source_path = save_upload(input_file, work_dir)
        output_path = os.path.join(work_dir, 'searchable-output.pdf')
        export = searchable_pdf.create_searchable_pdf(
            source_path, output_path, work_dir=work_dir, language=language, page_labels=page_labels,
            dpi=SEARCHABLE_PDF_DPI, psm=ocr_inputs.optional_text(os.environ.get('DEEPSEEK_OCR_TESSERACT_PSM')),
            max_pages=SEARCHABLE_PDF_MAX_PAGES, max_pixels=SEARCHABLE_PDF_MAX_PIXELS)
        with open(output_path, 'rb') as handle:
            payload = handle.read()
        stem = os.path.splitext(os.path.basename(input_file.filename.replace('\\', '/')))[0] or 'ocr-output'
        response = send_file(io.BytesIO(payload), mimetype='application/pdf', as_attachment=True,
                             download_name=f'{stem}-searchable.pdf')
        response.headers['X-Text-Layer-Pages'] = str(len(export.pages_with_new_text))
        response.headers['X-Skipped-Text-Pages'] = str(len(export.pages_skipped_existing_text))
        response.headers['X-Tesseract-Language'] = export.language
        return response
    except searchable_pdf.SearchablePdfError as exc:
        logger.warning("Searchable PDF export failed (%s): %s", exc.error_code, exc)
        return error_response(exc.status, exc.error_code, str(exc))
    except ocr_inputs.InputError as exc:
        return error_response(exc.status, exc.error_code, str(exc))
    except HTTPException:
        raise  # Upload limits (413) are answered by their error handler.
    except Exception as exc:
        logger.exception("Failed to create searchable PDF")
        return error_response(500, 'internal_error', failure_message(exc))
    finally:
        if work_dir:
            scratch_dirs.remove_dir_quietly(work_dir)


@app.route('/outputs/<path:filename>', methods=['GET'])
def serve_output_file(filename):
    """Serve files from the outputs directory"""
    return send_from_directory(OUTPUT_DIR, filename)


# ---------------------------------------------------------------------------
# Server startup and discovery file
# ---------------------------------------------------------------------------


def bind_listen_socket(host, port):
    """Bind and listen on host:port (0 = OS-assigned). Raises OSError on failure.

    werkzeug's make_server exits the process itself when binding fails, so the
    socket is bound here and handed over, which lets bind errors use the exit
    code the desktop app retries on.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == 'nt':
            # On Windows, SO_REUSEADDR would let another process bind the same port.
            exclusive = getattr(socket, 'SO_EXCLUSIVEADDRUSE', None)
            if exclusive is not None:
                listener.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(128)
    except BaseException:
        listener.close()
        raise
    return listener


def build_discovery_record(port):
    return {
        'schema': 1,
        'url': f'http://{API_HOST}:{port}',
        'port': port,
        'token': API_TOKEN,
        'instance': INSTANCE_ID,
        'pid': os.getpid(),
        'app_version': APP_VERSION,
        'data_dir': DATA_DIR,
        'started_at': datetime.now().astimezone().isoformat(),
    }


def write_discovery_file(path, record):
    """Atomically replace path with record. mkstemp makes the file 0600 on POSIX."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix='.backend-', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(record, handle, indent=2)
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def remove_discovery_file(path, instance_id):
    """Delete the discovery file unless a newer backend instance has replaced it."""
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get('instance') != instance_id:
        return False
    try:
        os.remove(path)
    except OSError:
        return False
    return True


def _exit_on_sigterm(_signum, _frame):
    raise SystemExit(0)  # Unwinds serve_forever so the discovery file gets removed.


def run_server():
    """Bind the loopback API, publish the discovery file and serve until stopped."""
    try:
        listener = bind_listen_socket(API_HOST, API_PORT)
    except OSError as exc:
        print(f'DEEPSEEK_OCR_BIND_ERROR: {API_HOST}:{API_PORT}: {exc}', file=sys.stderr, flush=True)
        sys.exit(BIND_ERROR_EXIT_CODE)

    try:
        server = make_server(API_HOST, listener.getsockname()[1], app, threaded=True, fd=listener.fileno())
    finally:
        listener.close()  # The server keeps its own duplicate of the socket.
    set_listen_port(server.port)
    signal.signal(signal.SIGTERM, _exit_on_sigterm)

    try:
        try:
            write_discovery_file(DISCOVERY_FILE, build_discovery_record(server.port))
        except OSError as exc:
            logger.warning(f"Could not write discovery file {DISCOVERY_FILE}: {exc}")
        logger.info(f"Backend listening on http://{API_HOST}:{server.port} (instance {INSTANCE_ID})")
        server.serve_forever()
    finally:
        remove_discovery_file(DISCOVERY_FILE, INSTANCE_ID)
        server.server_close()


if __name__ == '__main__':
    if os.name == 'posix':
        # Everything the backend writes (upload copies, rendered pages, results, the model) is
        # owner-only, also when the data folder is a shared or pre-existing one. The model
        # download process inherits this.
        os.umask(0o077)
    logger.info("Starting DeepSeek OCR Server...")
    logger.info(f"TLS certificates: {TLS_TRUST}")
    logger.info("Model will be automatically downloaded on first use")

    # Suppress werkzeug's per-request logging
    logging.getLogger('werkzeug').disabled = True

    run_server()
