#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "mcp>=1.25,<2",
#     "httpx>=0.27,<1",
# ]
# [tool.uv]
# # The same cutoff as the app's locks (requirements/runtime.json), so uv installs
# # the versions this release was tested with.
# exclude-newer = "2026-12-08T00:00:00Z"
# ///
"""MCP server for the DeepSeek OCR desktop app.

Gives MCP clients (Claude Code, Codex, ...) control of the running app over
stdio: OCR of single files, the batch queue, model loading, status, results
retention and diagnostics. It talks to the app's local backend
(backend/ocr_server.py), so the app must be running.

Usage:
    python backend/mcp_server.py                 # with mcp and httpx installed
    uv run --script backend/mcp_server.py        # uv installs them (see the header above)

Backend discovery: the app's backend writes a discovery file (backend.json in
the app's user-data folder) with its URL, per-launch API token and data folder.
DEEPSEEK_OCR_DISCOVERY_FILE points at another discovery file. Setting both
DEEPSEEK_OCR_URL and DEEPSEEK_OCR_API_TOKEN bypasses the file (loopback URLs
only); the results tools then need DEEPSEEK_OCR_DATA_DIR too.

Safety: no tool deletes OCR results unless the call names the exact run
folders, sets confirm=true and passes the confirmation_id of the list the user
was shown (from retention_cleanup_preview, or from retention_cleanup_run's
confirmation_required answer); the id expires after 15 minutes and stops
matching when a folder changes. Only run folders (queue_* and single_*) directly
inside <data dir>/outputs can be deleted, symlinks are never followed, and no tool can
turn on the app's startup cleanup. Diagnostics are redacted like the app's own
export (no document text or names, no home path, no token).
"""

import asyncio
import contextlib
import hashlib
import hmac
import json
import math
import mimetypes
import os
import platform
import re
import secrets
import shutil
import stat
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import anyio
import httpx
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_DIR_NAME = "deepseek-ocr-client"
API_TOKEN_HEADER = "X-DeepSeek-Token"
DISCOVERY_SCHEMA = 1
DISCOVERY_FILE_NAME = "backend.json"
RETENTION_POLICY_FILE = "retention-policy.json"
OUTPUTS_DIR_NAME = "outputs"
DIAGNOSTICS_DIR_NAME = "diagnostics"
# Every run has its own folder: queue_<timestamp> for a queue run, single_<timestamp>
# for one OCR (backend/ocr_server.py create_run_folder). Deletion accepts nothing else.
RUN_FOLDER_PREFIXES = ("queue_", "single_")
RUN_FOLDER_NAME_PATTERN = re.compile(r"(?:queue|single)_[A-Za-z0-9][A-Za-z0-9._-]*")
ENV_OVERRIDE_SOURCE = "DEEPSEEK_OCR_URL/DEEPSEEK_OCR_API_TOKEN"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SUPPORTED_PLATFORMS = "Apple Silicon Mac on macOS 14 or later, or Windows/Linux x64 with a supported NVIDIA GPU"

# The backend's SUPPORTED_INPUT_EXTENSIONS and the app's file filters. TIFF is
# not among them: the backend's queue rejects it.
SUPPORTED_EXTENSIONS = frozenset({".bmp", ".gif", ".jpeg", ".jpg", ".pdf", ".png", ".webp"})
PROMPT_TYPES = ("document", "ocr", "free", "figure", "describe")
PromptType = Literal["document", "ocr", "free", "figure", "describe"]

# Uploads go in chunks so a large batch never holds hundreds of files open.
UPLOAD_CHUNK_SIZE = 50
DEFAULT_MAX_FILES = 1000
MAX_FILES_LIMIT = 10000

# DeepSeek-OCR-2 encodes 1024 px global views and 768 px crops.
DEFAULT_BASE_SIZE = 1024
DEFAULT_IMAGE_SIZE = 768

# Retention policy, identical to lib/retention.js (schema 2): 0 means unlimited.
# Startup cleanup counts only when the user confirmed it in the app for exactly
# the current limits, so any other change of the limits switches it off.
MAX_RETENTION_DAYS = 3650
MAX_QUEUE_RUNS = 1000
RETENTION_POLICY_SCHEMA_VERSION = 2
DAY_SECONDS = 24 * 60 * 60
DEFAULT_RETENTION_POLICY = {
    "schemaVersion": RETENTION_POLICY_SCHEMA_VERSION,
    "outputRetentionDays": 0,
    "maxQueueRuns": 0,
    "cleanupOnStartup": False,
    "startupCleanupConfirmedAt": None,
    "startupCleanupConfirmedFor": None,
}
_JS_MAX_SAFE_INTEGER = 2**53 - 1

DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=60.0, pool=5.0)
UPLOAD_TIMEOUT = httpx.Timeout(connect=5.0, read=120.0, write=600.0, pool=5.0)
# /queue/process answers only when the whole run is over.
QUEUE_PROCESS_TIMEOUT = httpx.Timeout(connect=5.0, read=None, write=60.0, pool=5.0)
POLL_SECONDS = 2.0
QUEUE_START_GRACE_SECONDS = 1.0
RUN_VISIBLE_SECONDS = 5.0
# How long a cleanup list shown to the user stays valid for retention_cleanup_run.
CONFIRMATION_TTL_SECONDS = 15 * 60
_CONFIRMATION_KEY = secrets.token_bytes(32)
MODEL_LOAD_SETTLE_SECONDS = 0.5
DEFAULT_MAX_CHARS = 20000

# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    "deepseek-ocr",
    instructions=(
        "Controls the DeepSeek OCR desktop app, which must be running. "
        "OCR one file with ocr_process_file. For batches use queue_add_files, "
        "queue_start_processing, then queue_wait_for_completion, calling it again while it "
        "returns status 'timeout'. Results are saved in the app's outputs folder "
        "(outputs_list_runs). Never delete results on your own: call retention_cleanup_preview, "
        "show the user the exact list, and only after they confirm call retention_cleanup_run "
        "with those run_folders, confirm=true and the list's confirmation_id."
    ),
)


def _annotations(
    title: str,
    *,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> ToolAnnotations:
    if read_only:
        return ToolAnnotations(title=title, readOnlyHint=True, openWorldHint=False)
    return ToolAnnotations(
        title=title,
        readOnlyHint=False,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=open_world,
    )


# ---------------------------------------------------------------------------
# Backend discovery and HTTP
# ---------------------------------------------------------------------------


class BackendUnavailableError(ToolError):
    """The desktop app's backend cannot be located or reached."""


class BackendRequestError(ToolError):
    """The backend answered a request with an error."""

    def __init__(self, message: str, status_code: int | None = None, payload: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class BackendTimeoutError(BackendRequestError):
    """The backend did not answer in time."""


@dataclass(frozen=True)
class BackendTarget:
    url: str
    token: str = field(repr=False)
    source: str
    discovery_file: Path
    instance: str | None = None
    data_dir: Path | None = None

    @property
    def outputs_dir(self) -> Path | None:
        return self.data_dir / OUTPUTS_DIR_NAME if self.data_dir else None


def default_discovery_file() -> Path:
    """backend.json in the desktop app's default user-data folder."""
    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    elif system == "Windows":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_DIR_NAME / DISCOVERY_FILE_NAME


def discovery_file_path(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    configured = (environ.get("DEEPSEEK_OCR_DISCOVERY_FILE") or "").strip()
    return Path(os.path.expanduser(configured)) if configured else default_discovery_file()


def user_data_dir(environ=None) -> Path:
    """The app's user-data folder: where backend.json and retention-policy.json live."""
    return discovery_file_path(environ).parent


def _absolute_dir(value) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(os.path.expanduser(value.strip()))
    return path if path.is_absolute() else None


def _is_loopback_http_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "http" and (parts.hostname or "") in LOOPBACK_HOSTS


def resolve_backend_target(environ=None) -> BackendTarget:
    """Locate the running backend: the env override or the discovery file."""
    environ = os.environ if environ is None else environ
    discovery_file = discovery_file_path(environ)

    env_url = (environ.get("DEEPSEEK_OCR_URL") or "").strip()
    env_token = (environ.get("DEEPSEEK_OCR_API_TOKEN") or "").strip()
    if env_url and env_token:
        # The backend only ever listens on loopback; anything else would send the
        # token and the user's documents to another machine.
        if not _is_loopback_http_url(env_url):
            raise BackendUnavailableError(
                f"DEEPSEEK_OCR_URL={env_url!r} is not a local http://127.0.0.1 (or localhost/::1) address; "
                "refusing to send the API token and documents there."
            )
        return BackendTarget(
            url=env_url.rstrip("/"),
            token=env_token,
            source=ENV_OVERRIDE_SOURCE,
            discovery_file=discovery_file,
            data_dir=_absolute_dir(environ.get("DEEPSEEK_OCR_DATA_DIR")),
        )

    try:
        record = json.loads(discovery_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BackendUnavailableError(
            f"The DeepSeek OCR app is not running (no backend discovery file at {discovery_file}). "
            "Start the app and try again, or set both DEEPSEEK_OCR_URL and DEEPSEEK_OCR_API_TOKEN."
        ) from None
    except (OSError, ValueError) as exc:
        raise BackendUnavailableError(f"Cannot read the backend discovery file {discovery_file}: {exc}") from None

    if not isinstance(record, dict):
        record = {}
    url, token = record.get("url"), record.get("token")
    if record.get("schema") != DISCOVERY_SCHEMA or not (
        isinstance(url, str) and url and isinstance(token, str) and token
    ):
        raise BackendUnavailableError(
            f"The backend discovery file {discovery_file} is not in a supported format "
            f"(expected schema {DISCOVERY_SCHEMA})."
        )
    if not _is_loopback_http_url(url):
        raise BackendUnavailableError(
            f"The backend discovery file {discovery_file} names {url!r}, which is not a local "
            "http://127.0.0.1 address; refusing to send files there."
        )
    instance = record.get("instance")
    return BackendTarget(
        url=url.rstrip("/"),
        token=token,
        source=str(discovery_file),
        discovery_file=discovery_file,
        instance=instance if isinstance(instance, str) else None,
        data_dir=_absolute_dir(record.get("data_dir")),
    )


def decode_backend_response(response: httpx.Response, target: BackendTarget, method: str, path: str) -> dict:
    """Return the JSON body of a successful backend answer, else raise a clear ToolError."""
    status_code = response.status_code
    if status_code == 401:
        raise BackendUnavailableError(
            f"The DeepSeek OCR backend at {target.url} rejected the API token from {target.source}. "
            "The discovery file is stale or the token is wrong; restart the app and try again."
        )
    content_type = response.headers.get("content-type", "")
    payload = None
    if "json" in content_type.lower():
        try:
            payload = response.json()
        except ValueError:
            payload = None
    if not isinstance(payload, dict):
        raise BackendUnavailableError(
            f"The service at {target.url} (from {target.source}) did not answer like the DeepSeek OCR "
            f"backend (HTTP {status_code}, {content_type or 'no content type'}). The discovery file is "
            "probably stale and another program now uses that port; start or restart the app and try again."
        )
    if status_code >= 400 or payload.get("status") == "error" or payload.get("success") is False:
        message = payload.get("message") or payload.get("error") or "no details"
        code = payload.get("error_code")
        detail = f"HTTP {status_code}, {code}" if code else f"HTTP {status_code}"
        raise BackendRequestError(
            f"The backend refused {method} {path} ({detail}): {message}",
            status_code=status_code,
            payload=payload,
        )
    return payload


def _http_client(target: BackendTarget, timeout: httpx.Timeout) -> httpx.AsyncClient:
    # trust_env=False: proxy settings must never route loopback traffic or see the token.
    return httpx.AsyncClient(
        base_url=target.url,
        headers={API_TOKEN_HEADER: target.token},
        timeout=timeout,
        trust_env=False,
        follow_redirects=False,
    )


async def _request(
    method: str,
    path: str,
    *,
    target: BackendTarget | None = None,
    timeout: httpx.Timeout = DEFAULT_TIMEOUT,
    **kwargs,
) -> dict:
    target = target or resolve_backend_target()
    async with _http_client(target, timeout) as client:
        try:
            response = await client.request(method, path, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise BackendUnavailableError(
                f"The DeepSeek OCR backend at {target.url} (from {target.source}) is not reachable: {exc}. "
                "The app has probably exited and left a stale discovery file; start the app and try again."
            ) from exc
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(
                f"The backend did not answer {method} {path} in time ({exc.__class__.__name__})."
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendRequestError(f"{method} {path} to the backend at {target.url} failed: {exc}") from exc
    return decode_backend_response(response, target, method, path)


async def _optional_progress(target: BackendTarget) -> dict:
    """GET /progress, or {} when it fails (progress is informational only)."""
    try:
        return await _request("GET", "/progress", target=target)
    except ToolError:
        return {}


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "application/octet-stream"


async def _post_files(
    route: str,
    field_name: str,
    paths: list[Path],
    form: dict,
    target: BackendTarget,
    timeout: httpx.Timeout = UPLOAD_TIMEOUT,
) -> tuple[dict | None, list[Path], list[dict]]:
    """POST paths as multipart files. Returns (payload, sent paths, unreadable paths)."""
    unreadable = []
    with contextlib.ExitStack() as stack:
        files, sent = [], []
        for path in paths:
            try:
                handle = stack.enter_context(open(path, "rb"))
            except OSError as exc:
                unreadable.append({"path": str(path), "reason": f"cannot be read: {exc.strerror or exc}"})
                continue
            files.append((field_name, (path.name, handle, _guess_mime(path))))
            sent.append(path)
        if not files:
            return None, [], unreadable
        remember_document_names(sent)
        payload = await _request("POST", route, target=target, timeout=timeout, data=form, files=files)
    return payload, sent, unreadable


# ---------------------------------------------------------------------------
# Progress notifications
# ---------------------------------------------------------------------------


def _has_progress_token(ctx: Context | None) -> bool:
    if ctx is None:
        return False
    try:
        meta = ctx.request_context.meta
    except (AttributeError, LookupError, ValueError):
        return False
    return bool(meta is not None and getattr(meta, "progressToken", None) is not None)


def format_progress_message(progress: dict) -> str:
    """One line for a progress notification; never includes document text."""
    status = str(progress.get("status") or "unknown")
    message = str(progress.get("message") or "").strip()
    percent = progress.get("progress_percent")
    text = f"{status}: {message}" if message else status
    if isinstance(percent, (int, float)) and not isinstance(percent, bool) and status in ("loading", "processing"):
        text = f"{text} ({int(percent)}%)"
    return text[:300]


class ProgressReporter:
    """Sends MCP progress notifications when the client asked for them.

    The MCP spec requires the progress value to increase with every
    notification, so it counts updates; the backend's percentage (which
    restarts per stage) goes into the message.
    """

    def __init__(self, ctx: Context | None):
        self._ctx = ctx
        self._count = 0
        self.enabled = _has_progress_token(ctx)

    async def send(self, message: str) -> None:
        if not self.enabled:
            return
        self._count += 1
        try:
            await self._ctx.report_progress(self._count, None, message)
        except Exception:  # noqa: BLE001 - progress is best effort
            self.enabled = False

    async def send_backend_progress(self, progress: dict) -> None:
        if progress:
            await self.send(format_progress_message(progress))


async def _report_until_cancelled(target: BackendTarget, reporter: ProgressReporter) -> None:
    try:
        while reporter.enabled:
            await reporter.send_backend_progress(await _optional_progress(target))
            await anyio.sleep(POLL_SECONDS)
    except Exception:  # noqa: BLE001 - progress is best effort and must not fail the request
        return


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _iso_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def summarize_progress(progress: dict) -> dict:
    """The /progress fields worth returning (no raw token stream, no page image path)."""
    return {key: progress.get(key) for key in ("status", "stage", "message", "progress_percent") if key in progress}


QUEUE_SUMMARY_KEYS = (
    "total", "pending", "processing", "completed", "failed", "paused", "cancel_requested", "is_processing"
)


def summarize_queue(status: dict, failed_limit: int = 50) -> dict:
    summary = {key: status.get(key) for key in QUEUE_SUMMARY_KEYS if key in status}
    failed = [
        {"id": item.get("id"), "filename": item.get("filename"), "error": item.get("error")}
        for item in status.get("items") or []
        if isinstance(item, dict) and item.get("status") == "failed"
    ]
    if failed:
        summary["failed_items"] = failed[:failed_limit]
        if len(failed) > failed_limit:
            summary["failed_items_omitted"] = len(failed) - failed_limit
    current = status.get("current_file")
    if isinstance(current, dict):
        summary["current_file"] = current.get("filename")
    if status.get("queue_folder"):
        summary["queue_folder"] = status.get("queue_folder")
    return summary


def find_result_file(output_dir: Path) -> Path | None:
    """The OCR text file the backend wrote into a queue item's output folder."""
    for name in ("result.mmd", "result.txt"):
        candidate = output_dir / name
        if candidate.is_file():
            return candidate
    try:
        names = sorted(entry.name for entry in os.scandir(output_dir) if entry.is_file())
    except OSError:
        return None
    for name in names:
        if name.lower().endswith((".mmd", ".md", ".txt")):
            return output_dir / name
    return None


def _read_json_file(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------


@dataclass
class InputCollection:
    files: list[Path] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    folders: list[dict] = field(default_factory=list)


def unsupported_reason(path: Path) -> str:
    suffix = path.suffix.lower()
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    if suffix in (".tif", ".tiff"):
        return f"TIFF is not supported by the OCR backend; convert it to PNG or PDF first (supported: {supported})"
    return f"unsupported file type '{suffix or '(none)'}' (supported: {supported})"


def _scan_folder(folder: Path, recursive: bool) -> list[Path]:
    """Supported files in folder, sorted, like the app's Add Folder (no hidden files, no links)."""
    found = []
    pending = [folder]
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name.casefold())
        except OSError:
            continue
        subfolders = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                # Junctions too: on Windows they are not symlinks, and one that points
                # back up the tree would be walked again at every level.
                if entry.is_symlink() or _is_link_or_junction(entry.stat(follow_symlinks=False)):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if recursive:
                        subfolders.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                    found.append(Path(entry.path))
            except OSError:
                continue
        pending.extend(reversed(subfolders))
    return found


def resolve_user_path(raw: str) -> Path:
    """Expand '~' and make a user-supplied path absolute."""
    return Path(os.path.expanduser(raw.strip())).resolve()


def collect_input_files(raw_paths: list[str], recursive: bool = False) -> InputCollection:
    """Turn file and folder paths into the list of supported files to upload."""
    collection = InputCollection()
    seen = set()

    def add(path: Path) -> None:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            collection.files.append(path)

    for raw in raw_paths:
        text = raw.strip() if isinstance(raw, str) else ""
        if not text:
            collection.skipped.append({"path": raw, "reason": "empty path"})
            continue
        try:
            path = resolve_user_path(text)
            info = path.stat()
        except FileNotFoundError:
            collection.skipped.append({"path": text, "reason": "not found"})
            continue
        except (OSError, RuntimeError) as exc:
            collection.skipped.append({"path": text, "reason": f"cannot be read: {exc}"})
            continue
        if stat.S_ISDIR(info.st_mode):
            found = _scan_folder(path, recursive)
            collection.folders.append({"path": str(path), "files_found": len(found)})
            for item in found:
                add(item)
        elif not stat.S_ISREG(info.st_mode):
            collection.skipped.append({"path": str(path), "reason": "not a regular file"})
        elif path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            collection.skipped.append({"path": str(path), "reason": unsupported_reason(path)})
        else:
            add(path)
    return collection


def resolve_input_file(raw: str) -> Path:
    """The single file for ocr_process_file, or a ToolError saying what is wrong."""
    collection = collect_input_files([raw])
    if collection.folders:
        raise ToolError(f"{raw} is a folder; use queue_add_files to OCR a folder.")
    if collection.skipped:
        item = collection.skipped[0]
        raise ToolError(f"Cannot OCR {item['path']}: {item['reason']}.")
    return collection.files[0]


def _ocr_form(prompt_type: str, base_size: int, image_size: int, crop_mode: bool, pdf_page_range: str) -> dict:
    form = {
        "prompt_type": prompt_type,
        "base_size": str(base_size),
        "image_size": str(image_size),
        "crop_mode": "true" if crop_mode else "false",
    }
    if pdf_page_range.strip():
        form["pdf_page_range"] = pdf_page_range.strip()
    return form


def _upload_name_key(name) -> str:
    # Multipart encoders may percent-encode quotes and backslashes in file names.
    return str(name).replace("%22", '"').replace("\\\\", "\\")


def match_added_files(sent: list[Path], returned: list) -> tuple[list[dict], list[Path]]:
    """Pair the backend's added items with the uploaded paths, in order.

    The backend adds files in upload order and skips the ones it rejects. When
    everything was added the lists pair up one to one; otherwise a sent file
    whose name does not match the next returned item was rejected.
    """
    returned = [item for item in returned if isinstance(item, dict)]
    if len(returned) == len(sent):
        pairs = list(zip(sent, returned))
        return [{"id": item.get("id"), "filename": path.name, "path": str(path)} for path, item in pairs], []
    added, rejected = [], []
    index = 0
    for path in sent:
        if index < len(returned) and _upload_name_key(returned[index].get("filename")) == _upload_name_key(path.name):
            added.append({"id": returned[index].get("id"), "filename": path.name, "path": str(path)})
            index += 1
        else:
            rejected.append(path)
    return added, rejected


async def _upload_to_queue(
    files: list[Path],
    form: dict,
    target: BackendTarget,
    reporter: ProgressReporter,
) -> dict:
    """Add files to the backend queue in chunks; reports added, skipped and a stopping error."""
    added, skipped = [], []
    queue_length = None
    error = None
    for start in range(0, len(files), UPLOAD_CHUNK_SIZE):
        chunk = files[start:start + UPLOAD_CHUNK_SIZE]
        try:
            payload, sent, unreadable = await _post_files("/queue/add", "files", chunk, form, target)
        except BackendRequestError as exc:
            # A 4xx other than auth, missing route or busy rejects this chunk's files only.
            if exc.status_code in range(400, 500) and exc.status_code not in (401, 404, 409):
                skipped.extend({"path": str(path), "reason": f"rejected by the backend: {exc}"} for path in chunk)
                continue
            if not added:
                raise
            error = str(exc)
        except BackendUnavailableError as exc:
            if not added:
                raise
            error = str(exc)
        if error:
            skipped.extend(
                {"path": str(path), "reason": "not uploaded because the upload stopped early"}
                for path in files[start:]
            )
            break
        skipped.extend(unreadable)
        if payload is None:
            continue
        chunk_added, rejected = match_added_files(sent, payload.get("files") or [])
        added.extend(chunk_added)
        skipped.extend(
            {"path": str(path), "reason": "rejected by the backend (unsupported or unreadable file)"}
            for path in rejected
        )
        queue_length = payload.get("queue_length", queue_length)
        await reporter.send(f"Added {len(added)} of {len(files)} files to the queue")
    return {"added": added, "skipped": skipped, "queue_length": queue_length, "error": error}


# ---------------------------------------------------------------------------
# Queue runs started by this server
# ---------------------------------------------------------------------------


@dataclass
class QueueRun:
    """One POST /queue/process started by this server, and how it ended."""

    run_id: str
    started_at: str
    state: str = "running"  # running | completed | failed
    http_status: int | None = None
    response: dict | None = None
    error: str | None = None
    finished_at: str | None = None
    # Queue items already completed or failed when the run started.
    done_before: frozenset = frozenset()
    # Set once the queue shows a later run started elsewhere (the app, another client).
    superseded: bool = False
    task: asyncio.Task | None = field(default=None, repr=False)


_last_queue_run: QueueRun | None = None
_queue_run_tasks: set = set()
FINISHED_ITEM_STATES = ("completed", "failed")


def _finished_item_ids(queue_state: dict) -> frozenset:
    return frozenset(
        item.get("id")
        for item in queue_state.get("items") or []
        if isinstance(item, dict) and item.get("status") in FINISHED_ITEM_STATES
    )


def note_queue_state(queue_state: dict, run: QueueRun | None = None) -> None:
    """Mark this server's last run as superseded when the queue shows a later run.

    The backend does not identify runs, so the evidence is: the queue processing
    while this server's run is over, or (for a finished run) an item finished
    that the run neither found finished nor processed, or that it processed with
    another outcome (retried and run again).
    """
    run = _last_queue_run if run is None else run
    if run is None or run.superseded or run.state == "running" or not isinstance(queue_state, dict):
        return
    if queue_state.get("is_processing"):
        run.superseded = True
        return
    if run.state != "completed":
        return  # Without the run's results its own partial work cannot be told apart.
    outcomes = {
        entry.get("id"): entry.get("status")
        for entry in (run.response or {}).get("results") or []
        if isinstance(entry, dict)
    }
    for item in queue_state.get("items") or []:
        if not isinstance(item, dict) or item.get("status") not in FINISHED_ITEM_STATES:
            continue
        item_id = item.get("id")
        if item_id in outcomes:
            if outcomes[item_id] != item.get("status"):
                run.superseded = True
                return
        elif item_id not in run.done_before:
            run.superseded = True
            return


async def _queue_status(target: BackendTarget) -> dict:
    """GET /queue/status, noting whether a later run replaced this server's last run."""
    queue_state = await _request("GET", "/queue/status", target=target)
    note_queue_state(queue_state)
    return queue_state


# One OCR job at a time from this server: the backend runs /ocr requests and
# queue runs side by side if asked to, and they share process-wide state.
_job_lock = asyncio.Lock()
JOB_BUSY_MESSAGE = (
    "This server is already starting or running an OCR job (another ocr_process_file or "
    "queue_start_processing call). Wait for it to finish (queue_wait_for_completion for queue runs), "
    "then try again."
)


@contextlib.asynccontextmanager
async def _exclusive_job():
    """Hold the job lock from the busy check until the job is submitted; refuse when it is held."""
    if _job_lock.locked():
        raise ToolError(JOB_BUSY_MESSAGE)
    async with _job_lock:  # Not contended: nothing awaits between the check and the acquire.
        yield


async def _drive_queue_run(run: QueueRun, target: BackendTarget) -> None:
    try:
        payload = await _request("POST", "/queue/process", target=target, timeout=QUEUE_PROCESS_TIMEOUT)
    except BackendRequestError as exc:
        run.state, run.http_status, run.response, run.error = "failed", exc.status_code, exc.payload, str(exc)
    except Exception as exc:  # noqa: BLE001 - kept for queue_wait_for_completion
        run.state, run.error = "failed", str(exc) or exc.__class__.__name__
    else:
        run.state, run.http_status, run.response = "completed", 200, payload
    finally:
        run.finished_at = _now_iso()


def _start_queue_run(target: BackendTarget, queue_state: dict) -> QueueRun:
    """Start POST /queue/process in the background; queue_state is the queue just before."""
    global _last_queue_run
    run = QueueRun(
        run_id=uuid.uuid4().hex[:12],
        started_at=_now_iso(),
        done_before=_finished_item_ids(queue_state),
    )
    run.task = asyncio.get_running_loop().create_task(_drive_queue_run(run, target))
    _queue_run_tasks.add(run.task)
    run.task.add_done_callback(_queue_run_tasks.discard)
    _last_queue_run = run
    return run


async def _wait_until_run_visible(run: QueueRun, target: BackendTarget, limit: float = RUN_VISIBLE_SECONDS) -> None:
    """Wait until the backend reports the queue processing (or the run ended).

    Keeps the job lock until then, so a job-starting call that follows sees the app busy.
    """
    deadline = time.monotonic() + limit
    while run.state == "running" and time.monotonic() < deadline:
        try:
            queue_state = await _request("GET", "/queue/status", target=target)
        except ToolError:
            return
        if queue_state.get("is_processing"):
            return
        await asyncio.wait({run.task}, timeout=0.1)


async def _wait_for_run(run: QueueRun, target: BackendTarget, deadline: float, reporter: ProgressReporter) -> None:
    """Wait until run ends or the deadline passes, sending progress meanwhile."""
    while run.state == "running":
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if reporter.enabled:
            await reporter.send_backend_progress(await _optional_progress(target))
        await asyncio.wait({run.task}, timeout=min(POLL_SECONDS, remaining))


def describe_queue_result(entry: dict) -> dict:
    described = {key: entry.get(key) for key in ("id", "filename", "status") if key in entry}
    if entry.get("error"):
        described["error"] = entry.get("error")
    output_dir = entry.get("output_dir")
    if isinstance(output_dir, str) and output_dir:
        described["output_dir"] = output_dir
        result_file = find_result_file(Path(output_dir))
        described["result_file"] = str(result_file) if result_file else None
    return described


def describe_queue_run(run: QueueRun | None) -> dict | None:
    if run is None:
        return None
    described = {
        "run_id": run.run_id,
        "state": run.state,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "superseded_by_later_run": run.superseded,
    }
    if run.error:
        described["error"] = run.error
        described["http_status"] = run.http_status
    response = run.response or {}
    if run.state == "completed":
        for key in ("queue_folder", "total", "completed", "failed", "canceled"):
            described[key] = response.get(key)
        described["results"] = [
            describe_queue_result(entry) for entry in response.get("results") or [] if isinstance(entry, dict)
        ]
    return described


def split_pdf_text(text: str, page_labels, prompt_type: str) -> list[str] | None:
    """The page texts that backend/ocr_postprocess.py combine_page_texts joined into one text.

    The queue saves a PDF's pages as one text: "## Page N" + blank line + text
    (document mode) or "--- Page N ---" + newline + text, joined by blank lines.
    Returns None unless each page's marker is there exactly once and in order
    (a page whose own text contains such a line would make the split a guess).
    """
    if not isinstance(text, str) or not isinstance(page_labels, list) or not page_labels:
        return None
    document = prompt_type == "document"
    headers = [f"## Page {label}" if document else f"--- Page {label} ---" for label in page_labels]
    body_start = "\n\n" if document else "\n"

    def marker_lines(header: str) -> list[int]:
        """Where header stands as a whole line at the start or after a blank line."""
        found = []
        at = 0 if text.startswith(header) else text.find("\n\n" + header)
        while at >= 0:
            start = at if at == 0 and text.startswith(header) else at + 2
            if text[start + len(header) : start + len(header) + 1] in ("", "\n"):
                found.append(start)
            at = text.find("\n\n" + header, at + 1)
        return found

    positions: list[int] = []
    for header in headers:
        found = marker_lines(header)
        if len(found) != 1 or (positions and found[0] <= positions[-1]) or (not positions and found[0] != 0):
            return None
        positions.append(found[0])
    pages = []
    for index, at in enumerate(positions):
        end = positions[index + 1] - 2 if index + 1 < len(positions) else len(text)
        body = text[at + len(headers[index]) : end]
        if body.startswith(body_start):
            body = body[len(body_start) :]
        elif body.strip():
            return None
        pages.append(body)
    return pages


def _page_texts(text: str, meta: dict, max_chars: int) -> tuple[list[dict] | None, bool]:
    """[{page, text}] within max_chars in total, and whether anything was cut; (None, False) if not splittable."""
    pages = split_pdf_text(text, meta.get("page_labels"), meta.get("prompt_type") or "document")
    if pages is None:
        return None, False
    budget = max_chars
    listed = []
    for label, body in zip(meta["page_labels"], pages):
        if budget <= 0:
            return listed, True
        listed.append({"page": label, "text": body[:budget]})
        budget -= len(body)
    return listed, budget < 0


def read_queue_result(output_dir: str | None, max_chars: int, include_page_texts: bool = False) -> dict:
    """Text and settings of one queue item, read from its output folder.

    With include_page_texts the text is returned per page (page_texts) instead
    of as one text, when the saved text has the backend's page markers.
    """
    if not output_dir:
        return {"text": None, "message": "The backend did not report an output folder for this file."}
    folder = Path(output_dir)
    details: dict[str, Any] = {"output_dir": str(folder)}
    meta = _read_json_file(folder / "metadata.json") or {}
    for key in ("page_count", "page_labels", "pdf_page_range"):
        if key in meta:
            details[key] = meta[key]
    applied = {
        name: meta[f"applied_{name}"]
        for name in ("base_size", "image_size", "crop_mode")
        if f"applied_{name}" in meta
    }
    if applied:
        details["applied_settings"] = applied
    result_file = find_result_file(folder)
    details["result_file"] = str(result_file) if result_file else None
    if result_file is None:
        details["text"] = None
        details["message"] = "The backend reported success but wrote no result file into the output folder."
        return details
    try:
        text = result_file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        details["text"] = None
        details["message"] = f"Cannot read {result_file}: {exc}"
        return details
    details["text_chars"] = len(text)
    if include_page_texts:
        page_texts, truncated = _page_texts(text, meta, max_chars)
        if page_texts is not None:
            details["inline_text_truncated"] = truncated
            details["page_texts"] = page_texts
            return details
        details["page_texts_unavailable"] = (
            "The saved text does not have the page markers of this PDF's pages; it is returned as one text."
        )
    details["inline_text_truncated"] = len(text) > max_chars
    details["text"] = text[:max_chars]
    return details


# ---------------------------------------------------------------------------
# Model readiness
# ---------------------------------------------------------------------------


async def _wait_for_model(target: BackendTarget, deadline: float, reporter: ProgressReporter) -> dict | None:
    """Make sure the model is loaded. Returns /health once loaded, None at the deadline."""
    health = await _request("GET", "/health", target=target)
    if health.get("model_loaded"):
        return health
    await _request("POST", "/load_model", target=target)
    await anyio.sleep(MODEL_LOAD_SETTLE_SECONDS)
    while True:
        health = await _request("GET", "/health", target=target)
        if health.get("model_loaded"):
            return health
        progress = await _optional_progress(target)
        await reporter.send_backend_progress(progress)
        if progress.get("status") == "error" and not health.get("loading_in_progress"):
            raise ToolError(f"Loading the OCR model failed: {progress.get('message') or 'no details'}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        await anyio.sleep(min(POLL_SECONDS, remaining))


# ---------------------------------------------------------------------------
# Results folders and retention
# ---------------------------------------------------------------------------


def _is_link_or_junction(info: os.stat_result) -> bool:
    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & reparse_point)


# JavaScript's parseInt(String(value), 10) on JSON values, so a policy file
# means the same here as in the app (lib/retention.js clampInteger).
_JS_LEADING_INT = re.compile(
    r"[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]*([+-]?[0-9]+)"
)


def _js_string(value) -> str:
    """String(value) for a JSON value, as far as parseInt reads it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int) and abs(value) < 1e21:
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return "NaN"
        if number == 0 or 1e-6 <= abs(number) < 1e21:
            return str(int(number))  # decimal notation; parseInt stops at the '.'
        return repr(number)  # exponent notation with JavaScript's shortest digits, e.g. '1.5e+21'
    if isinstance(value, list):
        return ",".join("" if item is None else _js_string(item) for item in value)
    return "[object Object]"


def _clamp_int(value, fallback: int, low: int, high: int) -> int:
    """lib/retention.js clampInteger: Math.trunc for a number, else Number.parseInt(value, 10);
    the fallback unless finite, then clamped."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return fallback
        return max(low, min(high, math.trunc(value)))
    match = _JS_LEADING_INT.match(_js_string(value))
    if not match:
        return fallback
    number = int(match.group(1))
    try:
        float(number)
    except OverflowError:  # parseInt gives Infinity, which is not finite
        return fallback
    return max(low, min(high, number))


def normalize_retention_criteria(source, fallback=None) -> dict:
    """lib/retention.js normalizeRetentionCriteria: the two limits a cleanup selects by."""
    source = source if isinstance(source, dict) else {}
    base = fallback if isinstance(fallback, dict) else DEFAULT_RETENTION_POLICY
    return {
        "outputRetentionDays": _clamp_int(
            source.get("outputRetentionDays"),
            _clamp_int(base.get("outputRetentionDays"), 0, 0, MAX_RETENTION_DAYS),
            0,
            MAX_RETENTION_DAYS,
        ),
        "maxQueueRuns": _clamp_int(
            source.get("maxQueueRuns"), _clamp_int(base.get("maxQueueRuns"), 0, 0, MAX_QUEUE_RUNS), 0, MAX_QUEUE_RUNS
        ),
    }


def _is_valid_timestamp(value) -> bool:
    """An ISO 8601 time (what the app's toISOString() writes); lib/retention.js uses Date.parse.

    For hand-edited values the two can disagree; either way the MCP server then
    keeps startup cleanup off or refuses the change, never deletes more.
    """
    if not isinstance(value, str) or len(value) > 64:
        return False
    try:
        datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return False
    return True


def _same_js_number(value, expected: int) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == expected


def is_startup_cleanup_confirmed(stored) -> bool:
    """lib/retention.js isStartupCleanupConfirmed: schema 2, confirmed for exactly the current limits."""
    if not isinstance(stored, dict) or stored.get("cleanupOnStartup") is not True:
        return False
    if _clamp_int(stored.get("schemaVersion"), 0, 0, _JS_MAX_SAFE_INTEGER) < RETENTION_POLICY_SCHEMA_VERSION:
        return False
    confirmed = stored.get("startupCleanupConfirmedFor")
    if not _is_valid_timestamp(stored.get("startupCleanupConfirmedAt")) or not isinstance(confirmed, dict):
        return False
    current = normalize_retention_criteria(stored)
    return all(_same_js_number(confirmed.get(key), current[key]) for key in ("outputRetentionDays", "maxQueueRuns"))


def _confirmed_outputs_dir(confirmed) -> dict:
    """lib/retention.js confirmedOutputsDir: the results folder a confirmation names, as a dict."""
    if isinstance(confirmed, dict) and isinstance(confirmed.get("outputsDir"), str) and confirmed["outputsDir"]:
        return {"outputsDir": confirmed["outputsDir"]}
    return {}


def retention_policy_state(stored) -> tuple[dict, bool]:
    """lib/retention.js readRetentionPolicy: (effective policy, startup cleanup needs confirmation)."""
    criteria = normalize_retention_criteria(stored)
    confirmed = is_startup_cleanup_confirmed(stored)
    policy = {
        "schemaVersion": RETENTION_POLICY_SCHEMA_VERSION,
        **criteria,
        "cleanupOnStartup": confirmed,
        "startupCleanupConfirmedAt": stored["startupCleanupConfirmedAt"] if confirmed else None,
        "startupCleanupConfirmedFor": (
            {**criteria, **_confirmed_outputs_dir(stored.get("startupCleanupConfirmedFor"))} if confirmed else None
        ),
    }
    needs_confirmation = isinstance(stored, dict) and stored.get("cleanupOnStartup") is True and not confirmed
    return policy, needs_confirmation


def normalize_retention_policy(raw) -> dict:
    """The app's normalizeRetentionPolicy (lib/retention.js) in Python."""
    return retention_policy_state(raw)[0]


def prepare_retention_policy_update(stored, request) -> tuple[dict | None, str | None]:
    """lib/retention.js prepareRetentionPolicyUpdate without confirmStartupCleanup (only the app asks for it).

    Returns (policy to store, None), or (None, error) when the request keeps
    startup cleanup on with limits it was not confirmed for.
    """
    source = request if isinstance(request, dict) else {}
    previous = retention_policy_state(stored)[0]
    criteria = normalize_retention_criteria(source, previous)
    policy = {
        "schemaVersion": RETENTION_POLICY_SCHEMA_VERSION,
        **criteria,
        "cleanupOnStartup": False,
        "startupCleanupConfirmedAt": None,
        "startupCleanupConfirmedFor": None,
    }
    if source.get("cleanupOnStartup") is not True:
        return policy, None
    if (
        previous["cleanupOnStartup"]
        and previous["outputRetentionDays"] == criteria["outputRetentionDays"]
        and previous["maxQueueRuns"] == criteria["maxQueueRuns"]
    ):
        policy.update(
            cleanupOnStartup=True,
            startupCleanupConfirmedAt=previous["startupCleanupConfirmedAt"],
            # The app checks this folder at startup; the MCP server only keeps it.
            startupCleanupConfirmedFor={**criteria, **_confirmed_outputs_dir(previous["startupCleanupConfirmedFor"])},
        )
        return policy, None
    return None, "Startup cleanup must be confirmed for these limits before it can be turned on."


def retention_policy_path(environ=None) -> Path:
    return user_data_dir(environ) / RETENTION_POLICY_FILE


def read_retention_policy(path: Path) -> tuple[dict, dict]:
    """(raw file contents, normalized policy); the app's defaults when there is no file."""
    raw = _read_json_file(path)
    if raw is None:
        return {}, dict(DEFAULT_RETENTION_POLICY)
    return raw, normalize_retention_policy(raw)


def write_retention_policy(path: Path, raw: dict, policy: dict) -> None:
    """Atomically save policy, keeping keys this server does not know about."""
    if not path.parent.is_dir():
        raise ToolError(f"The app's settings folder {path.parent} does not exist; start the app once first.")
    merged = dict(raw)
    merged.update(policy)
    fd, temp_path = tempfile.mkstemp(prefix=".retention-policy-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, indent=2)
        os.replace(temp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(temp_path)
        raise


@dataclass
class RunFolder:
    name: str
    path: Path
    mtime: float
    mtime_ns: int = 0


def list_run_folders(outputs_dir: Path) -> list[RunFolder]:
    """Run folders (queue_*, single_*) directly inside outputs_dir, newest first; links are skipped."""
    runs = []
    try:
        with os.scandir(outputs_dir) as iterator:
            entries = list(iterator)
    except OSError:
        return []
    for entry in entries:
        # lib/retention.js isRunId: a run prefix plus at least one character.
        if not any(entry.name.startswith(prefix) and len(entry.name) > len(prefix) for prefix in RUN_FOLDER_PREFIXES):
            continue
        try:
            info = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        if _is_link_or_junction(info) or not stat.S_ISDIR(info.st_mode):
            continue
        runs.append(RunFolder(entry.name, Path(entry.path), info.st_mtime, info.st_mtime_ns))
    # Newest first, equal times by name, like lib/retention.js listRuns.
    runs.sort(key=lambda run: run.name)
    runs.sort(key=lambda run: run.mtime, reverse=True)
    return runs


def select_expired_runs(runs: list[RunFolder], policy: dict, now: float) -> list[RunFolder]:
    """The runs lib/retention.js previewRetentionCleanup selects; runs must be newest first."""
    expired = []
    days, max_runs = policy["outputRetentionDays"], policy["maxQueueRuns"]
    for index, run in enumerate(runs):
        too_old = days > 0 and run.mtime < now - days * DAY_SECONDS
        beyond_limit = max_runs > 0 and index >= max_runs
        if too_old or beyond_limit:
            expired.append(run)
    return expired


def directory_size(path: Path) -> tuple[int, int]:
    """(bytes, files) of the regular files below path; links are not followed."""
    total = files = 0
    pending = [path]
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as iterator:
                entries = list(iterator)
        except OSError:
            continue
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if _is_link_or_junction(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(Path(entry.path))
            elif stat.S_ISREG(info.st_mode):
                total += info.st_size
                files += 1
    return total, files


def describe_run_folder(run: RunFolder, with_summary: bool = False) -> dict:
    size, files = directory_size(run.path)
    described = {
        "name": run.name,
        "kind": "single" if run.name.startswith("single_") else "queue",
        "path": str(run.path),
        "modified": _iso_from_timestamp(run.mtime),
        "size_bytes": size,
        "size_human": human_bytes(size),
        "files": files,
    }
    if with_summary:
        summary = _read_json_file(run.path / "queue_summary.json")
        if summary:
            described["summary"] = {
                key: summary.get(key) for key in ("processed_at", "total_files", "completed", "failed", "canceled")
            }
    return described


def run_folder_problem(outputs_dir: Path, name: str) -> str | None:
    """Why outputs_dir/name must not be deleted, or None when it is a real run folder."""
    try:
        info = os.lstat(outputs_dir / name)
    except FileNotFoundError:
        return "not found"
    except OSError as exc:
        return f"cannot be inspected: {exc}"
    if _is_link_or_junction(info):
        return "is a link; links are never followed or deleted"
    if not stat.S_ISDIR(info.st_mode):
        return "is not a folder"
    return None


def _same_path(first: Path, second: Path) -> bool:
    return os.path.normcase(os.path.abspath(str(first))) == os.path.normcase(os.path.abspath(str(second)))


def validate_run_folder_names(raw_names: list[str], outputs_dir: Path) -> tuple[list[str], list[dict]]:
    """Accept run folder names (or paths directly inside outputs_dir); reject everything else."""
    names, rejected = [], []
    for raw in raw_names:
        text = raw.strip() if isinstance(raw, str) else ""
        name = text
        if "/" in text or "\\" in text:
            candidate = Path(os.path.expanduser(text))
            if not _same_path(candidate.parent, outputs_dir):
                rejected.append({"name": raw, "reason": f"is not directly inside {outputs_dir}"})
                continue
            name = candidate.name
        if not RUN_FOLDER_NAME_PATTERN.fullmatch(name):
            rejected.append({"name": raw, "reason": "only run folders (queue_*, single_*) can be deleted"})
            continue
        if name not in names:
            names.append(name)
    return names, rejected


def run_fingerprint(described: dict, mtime_ns: int) -> tuple:
    """What the user was shown about a run folder: its name, modification time, size and file count."""
    return (described["name"], int(mtime_ns), int(described["size_bytes"]), int(described["files"]))


def make_confirmation_id(fingerprints, issued_at: float | None = None) -> str:
    """A short-lived id for exactly these folders in exactly this state.

    retention_cleanup_run deletes only with the id of the list the user saw,
    so the names are tied to a listing and to folders that have not changed since.
    """
    issued = int(time.time() if issued_at is None else issued_at)
    payload = json.dumps([issued, sorted(list(item) for item in fingerprints)], separators=(",", ":"))
    digest = hmac.new(_CONFIRMATION_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{issued}-{digest}"


def confirmation_problem(confirmation_id, fingerprints, now: float | None = None) -> str | None:
    """None when confirmation_id confirms exactly these folders as they are now; otherwise why not."""
    now = time.time() if now is None else now
    try:
        issued_text, _ = str(confirmation_id).split("-", 1)
        issued = int(issued_text)
    except ValueError:
        return "it is not a confirmation_id from this server"
    if now - issued > CONFIRMATION_TTL_SECONDS:
        return f"it is older than {CONFIRMATION_TTL_SECONDS // 60} minutes"
    if issued - now > 60:
        return "it is not a confirmation_id from this server"
    expected = make_confirmation_id(fingerprints, issued).encode("ascii")
    if not hmac.compare_digest(expected, str(confirmation_id).encode("utf-8", "replace")):
        return (
            "it was issued for another list of folders, or a folder changed since the list was shown "
            "(or the MCP server was restarted)"
        )
    return None


@dataclass
class DeletionPlan:
    planned: list[dict]  # what would be deleted: name, path, modified, sizes
    rejected: list[dict]  # names that can never be deleted, with reasons
    fingerprints: dict  # name -> run_fingerprint of the planned folders

    @property
    def confirmation_id(self) -> str | None:
        return make_confirmation_id(self.fingerprints.values()) if self.planned else None


def plan_run_deletion(outputs_dir: Path, raw_names: list[str]) -> DeletionPlan:
    """The folders that would be deleted (with sizes) and the rejected names with reasons."""
    names, rejected = validate_run_folder_names(raw_names, outputs_dir)
    planned, fingerprints = [], {}
    for name in names:
        problem = run_folder_problem(outputs_dir, name)
        if problem:
            rejected.append({"name": name, "reason": problem})
            continue
        run = RunFolder(name, outputs_dir / name, 0.0)
        try:
            info = os.lstat(run.path)
        except OSError:
            rejected.append({"name": name, "reason": "not found"})
            continue
        run.mtime, run.mtime_ns = info.st_mtime, info.st_mtime_ns
        described = describe_run_folder(run)
        planned.append(described)
        fingerprints[name] = run_fingerprint(described, run.mtime_ns)
    return DeletionPlan(planned, rejected, fingerprints)


def delete_run_folders(outputs_dir: Path, names: list[str], expected: dict | None = None) -> dict:
    """Delete exactly the named run folders that are still real folders in outputs_dir.

    With expected (name -> run_fingerprint), a folder is deleted only while it
    still matches what the user confirmed.
    """
    deleted, skipped, errors = [], [], []
    for name in names:
        problem = run_folder_problem(outputs_dir, name)
        if problem:
            skipped.append({"name": name, "reason": problem})
            continue
        path = outputs_dir / name
        size, files = directory_size(path)
        if expected is not None:
            try:
                mtime_ns = os.lstat(path).st_mtime_ns
            except OSError:
                skipped.append({"name": name, "reason": "not found"})
                continue
            current = run_fingerprint({"name": name, "size_bytes": size, "files": files}, mtime_ns)
            if expected.get(name) != current:
                skipped.append({"name": name, "reason": "changed since the user confirmed it; not deleted"})
                continue
        try:
            # rmtree refuses a link at the top and never follows links inside.
            shutil.rmtree(path)
        except OSError as exc:
            errors.append({"name": name, "error": str(exc)})
            continue
        deleted.append({"name": name, "size_bytes": size, "files": files})
    freed = sum(item["size_bytes"] for item in deleted)
    return {
        "deleted": deleted,
        "skipped": skipped,
        "errors": errors,
        "bytes_freed": freed,
        "bytes_freed_human": human_bytes(freed),
    }


def _require_outputs_dir(target: BackendTarget) -> Path:
    if target.outputs_dir is None:
        if target.source == ENV_OVERRIDE_SOURCE:
            raise ToolError(
                "The app's data folder is unknown: with DEEPSEEK_OCR_URL/DEEPSEEK_OCR_API_TOKEN set, "
                "also set DEEPSEEK_OCR_DATA_DIR to the app's data folder."
            )
        raise ToolError(
            f"The discovery file {target.discovery_file} does not name the app's data folder; update the app."
        )
    return target.outputs_dir


def _effective_policy(older_than_days: int | None, keep_latest: int | None) -> tuple[dict, str]:
    _, policy = read_retention_policy(retention_policy_path())
    source = "the app's retention policy"
    if older_than_days is not None or keep_latest is not None:
        policy = dict(policy)
        source = "the values passed to this tool"
        if older_than_days is not None:
            policy["outputRetentionDays"] = older_than_days
        if keep_latest is not None:
            policy["maxQueueRuns"] = keep_latest
    return policy, source


CONFIRM_LIST_MESSAGE = (
    "Nothing was deleted. Show the user this exact list (names, dates, sizes). Only after they confirm it, "
    "call retention_cleanup_run with run_folders set to these names, confirm=true and this confirmation_id "
    f"(valid for {CONFIRMATION_TTL_SECONDS // 60} minutes, and only while the folders are unchanged)."
)


def build_cleanup_preview(outputs_dir: Path, policy: dict, source: str, now: float) -> dict:
    runs = list_run_folders(outputs_dir)
    candidates, fingerprints = [], []
    for run in select_expired_runs(runs, policy, now):
        described = describe_run_folder(run)
        candidates.append(described)
        fingerprints.append(run_fingerprint(described, run.mtime_ns))
    candidate_bytes = sum(item["size_bytes"] for item in candidates)
    preview = {
        "outputs_dir": str(outputs_dir),
        "criteria": {
            "older_than_days": policy["outputRetentionDays"],
            "keep_latest": policy["maxQueueRuns"],
            "source": source,
            "note": "0 means unlimited",
        },
        "total_runs": len(runs),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "candidate_bytes": candidate_bytes,
        "candidate_size_human": human_bytes(candidate_bytes),
        "deleted": [],
    }
    if policy["outputRetentionDays"] == 0 and policy["maxQueueRuns"] == 0:
        preview["message"] = (
            "Nothing is proposed: retention is unlimited. Pass older_than_days or keep_latest to "
            "preview a cleanup. Nothing was deleted."
        )
    elif candidates:
        preview["confirmation_id"] = make_confirmation_id(fingerprints)
        preview["message"] = CONFIRM_LIST_MESSAGE + (
            " This confirmation_id covers all candidates. If the user approves only some, call "
            "retention_cleanup_run with just those run_folders (without confirm) to get their own list and id."
        )
    else:
        preview["message"] = "No run folder matches these criteria. Nothing was deleted."
    return preview


# ---------------------------------------------------------------------------
# Diagnostics export
# ---------------------------------------------------------------------------


def downloads_dir() -> Path:
    return Path.home() / "Downloads"


def default_export_name() -> str:
    return f"deepseek-ocr-diagnostics-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"


def _check_export_name(name: str) -> None:
    if name.startswith(".") or not name.lower().endswith(".json"):
        raise ToolError(f"The file name {name!r} must end in .json and must not start with '.'.")


def resolve_export_destination(
    raw: str,
    overwrite: bool,
    allowed_roots: list[Path],
    creatable_roots: tuple[Path, ...] = (),
) -> Path:
    """Where diagnostics_export may write raw, or a ToolError.

    Only .json files inside an allowed folder (the user's Downloads folder or
    the app's diagnostics folder) qualify; '~' is expanded, relative paths are
    refused, no folder is created except a missing creatable root (the app's
    diagnostics folder), and an existing file is replaced only with
    overwrite=true and never through a link.
    """
    allowed_text = ", ".join(str(root) for root in allowed_roots)
    text = raw.strip()
    expanded = os.path.expanduser(text)
    if expanded.startswith("~"):
        raise ToolError(f"Cannot expand {text!r}; use an absolute path inside one of: {allowed_text}.")
    candidate = Path(expanded)
    if not candidate.is_absolute():
        raise ToolError(f"output_path must be absolute or start with '~/'; allowed folders: {allowed_text}.")

    for root in creatable_roots:
        names_root = _same_path(candidate, root)
        if names_root or _same_path(candidate.parent, root):
            if not names_root:
                _check_export_name(candidate.name)
            if root.parent.is_dir() and not os.path.lexists(root):
                root.mkdir()

    if candidate.is_dir():
        candidate = candidate / default_export_name()
    name = candidate.name
    _check_export_name(name)
    try:
        parent = candidate.parent.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ToolError(f"The folder {candidate.parent} does not exist; allowed folders: {allowed_text}.") from None
    roots = []
    for root in allowed_roots:
        with contextlib.suppress(OSError, RuntimeError):
            roots.append(root.resolve(strict=True))
    if not any(parent == root or root in parent.parents for root in roots):
        raise ToolError(f"Diagnostics can only be saved inside: {allowed_text}. {candidate} is outside them.")

    destination = parent / name
    try:
        info = os.lstat(destination)
    except FileNotFoundError:
        return destination
    if not overwrite:
        raise ToolError(f"{destination} already exists; pass overwrite=true to replace it, or choose another name.")
    if not stat.S_ISREG(info.st_mode):
        raise ToolError(f"{destination} is not a regular file (links are never followed); choose another name.")
    return destination


def write_export(destination: Path, data: bytes, overwrite: bool) -> None:
    if overwrite and os.path.lexists(destination):
        fd, temp_path = tempfile.mkstemp(prefix=".diagnostics-", suffix=".tmp", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(temp_path, destination)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(temp_path)
            raise
        return
    try:
        with open(destination, "xb") as handle:
            handle.write(data)
    except FileExistsError:
        raise ToolError(f"{destination} already exists; pass overwrite=true to replace it.") from None


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Diagnostics privacy: the rules of the app's lib/diagnostics-privacy.js
# ---------------------------------------------------------------------------

DOCUMENT_EXTENSIONS = ("pdf", "png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff")
# Backend fields that hold document text or point at rendered pages.
DOCUMENT_CONTENT_KEYS = frozenset({"raw_token_stream", "raw_tokens", "result", "page_texts", "current_page_image"})
# Backend fields whose values are input or page file names/paths.
FILE_NAME_KEYS = frozenset({"filename", "image_path", "temp_path", "current_image_path"})
OMITTED_MARKER = "[omitted: document content]"
# Stems shorter than this, or without a letter, are too common to replace safely.
MIN_STEM_LENGTH = 3
# A file-like token: starts with a letter, digit or underscore, no separators or
# quotes, and ends in a document extension (any case).
GENERIC_FILE_NAME = r"\w[^\s\"'<>|*?:/\\\[\]{},;=]*\.(?:" + "|".join(
    "".join(f"[{letter}{letter.upper()}]" for letter in extension) for extension in DOCUMENT_EXTENSIONS
) + ")"
# The backend names each queue item's output folder file_NNN_<document name>.
OUTPUT_FOLDER_NAME = re.compile(r"(?<![^\W_])(file_\d{3,}_)([^/\\\"'<>|\r\n]+)")
# Not preceded / followed by a letter or digit (\w without the underscore).
NOT_ALNUM_BEFORE = r"(?<![^\W_])"
NOT_ALNUM_AFTER = r"(?![^\W_])"
# Document names this server uploaded, so they are redacted even after they left the queue.
MAX_SESSION_DOCUMENT_NAMES = 10000
_session_document_names: dict[str, None] = {}


def remember_document_names(paths) -> None:
    for path in paths:
        name = Path(path).name
        if name:
            _session_document_names.pop(name, None)
            _session_document_names[name] = None
    while len(_session_document_names) > MAX_SESSION_DOCUMENT_NAMES:
        _session_document_names.pop(next(iter(_session_document_names)))


def _base_name(file_path) -> str:
    trimmed = re.sub(r"[\\/]+$", "", str(file_path or ""))
    return trimmed[max(trimmed.rfind("/"), trimmed.rfind("\\")) + 1:]


def _extension_of(name: str) -> str:
    dot = name.rfind(".")
    return name[dot:] if dot > 0 else ""


def _js_platform() -> str:
    return {"Darwin": "darwin", "Windows": "win32"}.get(platform.system(), "linux")


class Redactor:
    """lib/diagnostics-privacy.js createRedactor in Python, for one bundle.

    home_dir becomes '~' (ignoring case on macOS and Windows); file_names (names
    or paths of documents) and their distinctive stems become stable per-bundle
    ids such as <file:1a2b3c4d>.pdf; secret_values are removed outright. Any
    other token that looks like an image or PDF name is hashed too. Beyond the
    JavaScript original, the document name in the backend's file_NNN_<name>
    output folders is hashed as well (hash_output_folders), because log lines
    name those folders after documents that may have left the queue.
    """

    def __init__(
        self,
        *,
        home_dir: str = "",
        system: str | None = None,
        file_names=(),
        secret_values=(),
        key=None,
        hash_output_folders: bool = True,
    ):
        self._key = key if key is not None else os.urandom(16)
        self._hash_output_folders = hash_output_folders
        system = system or _js_platform()
        self._replacements: dict[str, str] = {}
        for entry in file_names:
            name = _base_name(entry)
            if not name or name in self._replacements:
                continue
            extension = _extension_of(name)
            file_id = self._id_for(name)
            self._replacements[name] = f"<file:{file_id}>{extension}"
            stem = name[: -len(extension)] if extension else ""
            if len(stem) >= MIN_STEM_LENGTH and any(ch.isalpha() for ch in stem) and stem not in self._replacements:
                self._replacements[stem] = f"<file:{file_id}>"
        literals = [re.escape(name) for name in sorted(self._replacements, key=len, reverse=True)]
        # One pass over the text, so a replacement is never matched again.
        self._names = re.compile(f"{NOT_ALNUM_BEFORE}(?:{'|'.join([*literals, GENERIC_FILE_NAME])}){NOT_ALNUM_AFTER}")
        flags = re.IGNORECASE if system in ("darwin", "win32") else 0
        self._homes = [
            re.compile(re.escape(variant) + r"(?=\Z|[\\/\s\"'<>,;:)\]}])", flags)
            for variant in self._home_variants(home_dir, system)
        ]
        self._secrets = [value for value in secret_values if isinstance(value, str) and len(value) >= 8]

    @staticmethod
    def _home_variants(home_dir: str, system: str) -> list[str]:
        if not home_dir:
            return []
        variants = {home_dir}
        if system == "win32":
            variants.add(home_dir.replace("\\", "/"))
            # As it appears inside JSON text in a log line.
            variants.add(home_dir.replace("\\", "\\\\"))
        return sorted(variants, key=len, reverse=True)

    def _id_for(self, name: str) -> str:
        return hmac.new(self._key, name.encode("utf-8"), hashlib.sha256).hexdigest()[:8]

    def _replace_name(self, match: re.Match) -> str:
        text = match.group(0)
        known = self._replacements.get(text)
        if known:
            return known
        return f"<file:{self._id_for(text)}>{_extension_of(text).lower()}"

    def _replace_output_folder(self, match: re.Match) -> str:
        # Known names were replaced by the first pass ('<' never starts a match here).
        return f"{match.group(1)}<file:{self._id_for(match.group(2))}>"

    def text(self, value) -> str:
        result = str(value)
        for secret in self._secrets:
            result = result.replace(secret, "<redacted>")
        result = self._names.sub(self._replace_name, result)
        if self._hash_output_folders:
            result = OUTPUT_FOLDER_NAME.sub(self._replace_output_folder, result)
        for pattern in self._homes:
            result = pattern.sub("~", result)
        return result

    def value(self, data):
        if isinstance(data, str):
            return self.text(data)
        if isinstance(data, (list, tuple)):
            return [self.value(item) for item in data]
        if isinstance(data, dict):
            return {key: self.value(item) for key, item in data.items()}
        return data


def sanitize_backend_diagnostics(diagnostics):
    """The backend /diagnostics payload without document content and without its log tail."""
    if not isinstance(diagnostics, dict):
        return diagnostics

    def strip(data):
        if isinstance(data, list):
            return [strip(item) for item in data]
        if not isinstance(data, dict):
            return data
        output = {}
        for key, item in data.items():
            if key in DOCUMENT_CONTENT_KEYS:
                empty = item is None or item == "" or (isinstance(item, list) and not item)
                output[key] = item if empty else OMITTED_MARKER
            else:
                output[key] = strip(item)
        return output

    return strip({key: item for key, item in diagnostics.items() if key != "logs_tail"})


def collect_file_names(data, names: dict | None = None) -> dict:
    """File names and paths named anywhere in a backend payload (queue items, current file), in order."""
    names = {} if names is None else names
    if isinstance(data, list):
        for item in data:
            collect_file_names(item, names)
    elif isinstance(data, dict):
        for key, item in data.items():
            if key in FILE_NAME_KEYS and isinstance(item, str) and item:
                names[item] = None
            else:
                collect_file_names(item, names)
    return names


def build_diagnostics_bundle(
    backend_diagnostics: dict,
    target: BackendTarget,
    policy: dict,
    include_logs: bool,
    *,
    key: bytes | None = None,
) -> dict:
    """The diagnostics bundle, redacted like the app's own export (main.js exportDiagnosticsBundle)."""
    logs = backend_diagnostics.get("logs_tail") if isinstance(backend_diagnostics, dict) else None
    redactor = Redactor(
        home_dir=str(Path.home()),
        file_names=[*_session_document_names, *collect_file_names(backend_diagnostics)],
        secret_values=[target.token],
        key=key,
    )
    bundle: dict[str, Any] = {
        "privacy": (
            "Document text and page images are removed, document names are replaced by <file:id> "
            "(ids differ per export), the home folder is shown as '~', and the API token is never included."
        ),
        "backend": sanitize_backend_diagnostics(backend_diagnostics),
        "logs_included": bool(include_logs),
        "mcp_server": {
            "backend_url": target.url,
            "connection_source": target.source,
            "data_dir": str(target.data_dir) if target.data_dir else None,
            "outputs_dir": str(target.outputs_dir) if target.outputs_dir else None,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "mcp_version": _package_version("mcp"),
            "httpx_version": _package_version("httpx"),
        },
        "retention_policy": policy,
        "timestamp": _now_iso(),
    }
    if include_logs:
        bundle["backend_logs"] = [line for line in logs if isinstance(line, str)] if isinstance(logs, list) else []
    return redactor.value(bundle)


async def _diagnostics_bundle(target: BackendTarget, include_logs: bool) -> dict:
    backend_diagnostics = await _request("GET", "/diagnostics", target=target)

    def build() -> dict:
        _, policy = read_retention_policy(retention_policy_path())
        return build_diagnostics_bundle(backend_diagnostics, target, policy, include_logs)

    return await anyio.to_thread.run_sync(build)


def _app_diagnostics_dir(target: BackendTarget) -> Path | None:
    return target.data_dir / DIAGNOSTICS_DIR_NAME if target.data_dir is not None else None


# ---------------------------------------------------------------------------
# TOOLS
# ---------------------------------------------------------------------------

FilePathArg = Annotated[str, Field(description="Path of the image or PDF (absolute, or starting with ~/).")]
PromptTypeArg = Annotated[
    PromptType,
    Field(description="document (markdown with layout), ocr (plain text), free (no layout), figure, describe."),
]
# The sizes and crop mode reach the model only on the NVIDIA (torch/CUDA)
# runtime; the Apple Silicon (MLX) runtime uses its own fixed preprocessing.
BaseSizeArg = Annotated[
    int,
    Field(
        ge=512,
        le=1280,
        description="Global view size in px (NVIDIA runtime only; Apple Silicon ignores it). "
        "DeepSeek-OCR-2 uses 1024; others are adapted.",
    ),
]
ImageSizeArg = Annotated[
    int,
    Field(
        ge=512,
        le=1280,
        description="Crop tile size in px (NVIDIA runtime only; Apple Silicon ignores it). "
        "DeepSeek-OCR-2 uses 768; others are adapted.",
    ),
]
CropModeArg = Annotated[
    bool,
    Field(description="Tile the page into crops: more detail, slower (NVIDIA runtime only; Apple Silicon ignores it)."),
]
PageRangeArg = Annotated[str, Field(max_length=200, description="PDF pages, e.g. '1-3,5'. Empty: all pages.")]


@mcp.tool(annotations=_annotations("OCR one file"))
async def ocr_process_file(
    file_path: FilePathArg,
    prompt_type: PromptTypeArg = "document",
    base_size: BaseSizeArg = DEFAULT_BASE_SIZE,
    image_size: ImageSizeArg = DEFAULT_IMAGE_SIZE,
    crop_mode: CropModeArg = True,
    pdf_page_range: PageRangeArg = "",
    timeout_seconds: Annotated[
        int, Field(ge=10, le=7200, description="How long to wait, model loading included.")
    ] = 600,
    max_chars: Annotated[
        int, Field(ge=100, le=1_000_000, description="Most characters of a saved (PDF) result returned inline.")
    ] = DEFAULT_MAX_CHARS,
    include_raw_tokens: Annotated[
        bool, Field(description="Images only: also return the model's raw grounding tokens.")
    ] = False,
    include_page_texts: Annotated[
        bool,
        Field(
            description="PDFs only: return the text per page (page_texts: [{page, text}]) instead of one "
            "combined text. max_chars applies to all pages together."
        ),
    ] = False,
    ctx: Context | None = None,
) -> dict:
    """OCR a single image or PDF with the running app and return its text.

    Loads the model first when needed (the first load downloads several GB).
    Images are OCR'd directly and the result is saved in a new single_* folder
    (output_dir). PDFs go through the app's queue, so the result is saved in a
    queue_* folder; if a PDF takes longer than timeout_seconds the
    call returns status 'running' and queue_wait_for_completion finishes the wait.
    Fails when the app is busy with another job. For several files use the queue tools.
    """
    path = await anyio.to_thread.run_sync(resolve_input_file, file_path)
    deadline = time.monotonic() + timeout_seconds
    reporter = ProgressReporter(ctx)
    target = resolve_backend_target()

    # From the busy check until the job is submitted, no other job may start here.
    async with _exclusive_job():
        queue_state = await _queue_status(target)
        progress = await _optional_progress(target)
        if queue_state.get("is_processing") or progress.get("status") == "processing":
            raise ToolError(
                "The app is busy with another OCR job. Wait for it (queue_wait_for_completion) or add this file "
                "with queue_add_files."
            )
        is_pdf = path.suffix.lower() == ".pdf"
        pending = int(queue_state.get("pending") or 0)
        if is_pdf and pending:
            raise ToolError(
                f"{pending} file(s) are already waiting in the app's queue. PDFs are processed through the queue, "
                "which would process those too; use queue_add_files and queue_start_processing instead."
            )

        health = await _wait_for_model(target, deadline, reporter)
        if health is None:
            return {
                "status": "model_loading",
                "file": str(path),
                "message": "The OCR model is still loading (the first load downloads several GB). Call "
                "model_load with wait_seconds, then retry.",
                "progress": summarize_progress(await _optional_progress(target)),
            }

        form = _ocr_form(prompt_type, base_size, image_size, crop_mode, pdf_page_range)
        common = {
            "file": str(path),
            "prompt_type": prompt_type,
            "runtime_backend": health.get("runtime_backend"),
            "requested_settings": {"base_size": base_size, "image_size": image_size, "crop_mode": crop_mode},
        }
        if not is_pdf:
            return await _ocr_image(path, form, common, target, deadline, reporter, include_raw_tokens)
        item_id, run = await _start_pdf_run(path, form, target, reporter, queue_state)
    return await _finish_pdf_run(
        path, item_id, run, common, target, deadline, reporter, max_chars, include_page_texts
    )


async def _ocr_image(path, form, common, target, deadline, reporter, include_raw_tokens) -> dict:
    remaining = max(1.0, deadline - time.monotonic())
    timeout = httpx.Timeout(connect=5.0, read=remaining, write=300.0, pool=5.0)
    # A plain task, not a task group: a task group would wrap the request's
    # errors in an ExceptionGroup and hide their message from the client.
    progress_task = asyncio.get_running_loop().create_task(_report_until_cancelled(target, reporter))
    try:
        payload, _, unreadable = await _post_files("/ocr", "image", [path], form, target, timeout)
    except BackendTimeoutError:
        raise ToolError(
            f"OCR of {path.name} did not finish within the time limit. The result of a single image "
            "cannot be fetched later; retry with a larger timeout_seconds."
        ) from None
    finally:
        progress_task.cancel()
    if payload is None:
        raise ToolError(f"Cannot OCR {path}: {unreadable[0]['reason']}.")
    text = payload.get("result") or ""
    result = {"status": "completed", "input_type": "image", **common}
    result["prompt_type"] = payload.get("prompt_type") or common["prompt_type"]
    for key in ("applied_settings", "warnings", "truncated"):
        if key in payload:
            result[key] = payload[key]
    if isinstance(payload.get("output_dir"), str) and payload["output_dir"]:
        result["output_dir"] = payload["output_dir"]
        result_file = find_result_file(Path(payload["output_dir"]))
        if result_file is not None:
            result["result_file"] = str(result_file)
    result["text_chars"] = len(text)
    result["text"] = text
    if include_raw_tokens:
        result["raw_tokens"] = payload.get("raw_tokens")
    return result


async def _start_pdf_run(path, form, target, reporter, queue_state) -> tuple[Any, QueueRun]:
    """Queue the PDF and start a run for it; returns (queue item id, run)."""
    upload = await _upload_to_queue([path], form, target, reporter)
    if not upload["added"]:
        reason = upload["skipped"][0]["reason"] if upload["skipped"] else "no details"
        raise ToolError(f"The app did not accept {path.name}: {reason}")
    item_id = upload["added"][0]["id"]
    run = _start_queue_run(target, queue_state)
    await _wait_until_run_visible(run, target)
    return item_id, run


async def _finish_pdf_run(
    path, item_id, run, common, target, deadline, reporter, max_chars, include_page_texts=False
) -> dict:
    await _wait_for_run(run, target, deadline, reporter)
    result = {"input_type": "pdf", **common, "queue_item_id": item_id, "run_id": run.run_id}
    if run.state == "running":
        result.update(
            status="running",
            message="Still processing; the result will be saved in the app's outputs folder. Call "
            "queue_wait_for_completion (again while it returns status 'timeout'); it lists the result file.",
        )
        return result
    if run.state == "failed":
        raise ToolError(
            f"Queue processing failed: {run.error} The file may still be waiting in the queue as item {item_id} "
            "(see queue_status)."
        )
    response = run.response or {}
    entry = next(
        (item for item in response.get("results") or [] if isinstance(item, dict) and item.get("id") == item_id),
        None,
    )
    result["queue_folder"] = response.get("queue_folder")
    if entry is None:
        if response.get("canceled"):
            result.update(status="canceled", message="The queue run was canceled before this file finished.")
            return result
        raise ToolError("The queue run ended without a result for this file.")
    if entry.get("status") == "failed":
        raise ToolError(f"OCR of {path.name} failed: {entry.get('error') or 'no details'}")
    details = await anyio.to_thread.run_sync(
        read_queue_result, entry.get("output_dir"), max_chars, include_page_texts
    )
    result.update(status="completed", **details)
    return result


@mcp.tool(annotations=_annotations("Add files to the queue"))
async def queue_add_files(
    file_paths: Annotated[
        list[str],
        Field(min_length=1, description="Image/PDF files and/or folders (absolute, or starting with ~/)."),
    ],
    prompt_type: PromptTypeArg = "document",
    base_size: BaseSizeArg = DEFAULT_BASE_SIZE,
    image_size: ImageSizeArg = DEFAULT_IMAGE_SIZE,
    crop_mode: CropModeArg = True,
    pdf_page_range: PageRangeArg = "",
    recursive: Annotated[bool, Field(description="Also add files from subfolders of the given folders.")] = False,
    max_files: Annotated[
        int, Field(ge=1, le=MAX_FILES_LIMIT, description="Refuse to add more files than this in one call.")
    ] = DEFAULT_MAX_FILES,
    ctx: Context | None = None,
) -> dict:
    """Add images and PDFs (or whole folders) to the app's OCR queue.

    Supported: .png .jpg .jpeg .gif .bmp .webp .pdf (not TIFF). Folders add their
    supported files (hidden files and links are ignored). Every file that is not
    added is listed in 'skipped' with the reason. Start the run with queue_start_processing.
    """
    collection = await anyio.to_thread.run_sync(collect_input_files, file_paths, recursive)
    if not collection.files:
        details = "; ".join(f"{item['path']}: {item['reason']}" for item in collection.skipped[:20])
        raise ToolError(f"No supported image or PDF files to add. {details}".strip())
    if len(collection.files) > max_files:
        raise ToolError(
            f"Found {len(collection.files)} files, more than max_files={max_files}. "
            "Choose fewer files or raise max_files."
        )
    target = resolve_backend_target()
    queue_state = await _queue_status(target)
    form = _ocr_form(prompt_type, base_size, image_size, crop_mode, pdf_page_range)
    upload = await _upload_to_queue(collection.files, form, target, ProgressReporter(ctx))
    skipped = collection.skipped + upload["skipped"]
    if not upload["added"]:
        details = "; ".join(f"{item['path']}: {item['reason']}" for item in skipped[:20])
        raise ToolError(f"No file was added to the queue. {details}".strip())
    result = {
        "status": "partial" if upload["error"] else "success",
        "added": len(upload["added"]),
        "files": upload["added"],
        "skipped": skipped,
        "queue_length": upload["queue_length"],
    }
    if collection.folders:
        result["folders"] = collection.folders
    if upload["error"]:
        result["error"] = upload["error"]
    if queue_state.get("is_processing"):
        result["note"] = "The queue is processing another run; these files wait for the next queue_start_processing."
    return result


@mcp.tool(annotations=_annotations("Start the queue"))
async def queue_start_processing() -> dict:
    """Start OCR of every pending queue item and return at once.

    Follow up with queue_wait_for_completion, which reports the outcome, the
    output folder and the result files. Fails when the queue is already
    processing or nothing is pending.
    """
    target = resolve_backend_target()
    async with _exclusive_job():
        queue_state = await _queue_status(target)
        if queue_state.get("is_processing"):
            raise ToolError("The queue is already processing; use queue_wait_for_completion to follow it.")
        pending = int(queue_state.get("pending") or 0)
        if not pending:
            raise ToolError("No pending items in the queue; add files with queue_add_files first.")
        run = _start_queue_run(target, queue_state)
        # A refusal (for example another start that won the race) comes back at once.
        await asyncio.wait({run.task}, timeout=QUEUE_START_GRACE_SECONDS)
        await _wait_until_run_visible(run, target)
    if run.state == "failed":
        raise ToolError(f"The queue could not be started: {run.error}")
    if run.state == "completed":
        return {"status": "completed", "run": await anyio.to_thread.run_sync(describe_queue_run, run)}
    return {
        "status": "started",
        "run_id": run.run_id,
        "pending": pending,
        "message": "Queue processing started (the model loads first if needed). Call queue_wait_for_completion.",
    }


@mcp.tool(annotations=_annotations("Wait for the queue", read_only=True))
async def queue_wait_for_completion(
    timeout_seconds: Annotated[
        int,
        Field(ge=1, le=7200, description="Longest wait. Keep it below your client's tool timeout (Codex: 60 s)."),
    ] = 600,
    poll_interval: Annotated[int, Field(ge=1, le=60, description="Seconds between status checks.")] = 2,
    ctx: Context | None = None,
) -> dict:
    """Wait until the queue stops processing, then report the outcome.

    Returns status 'timeout' (with progress) when the limit passes first; the
    queue keeps running, so call this again. When the last run was started by
    this server, the result names its output folder and each file's result
    file; when a later run was started elsewhere (for example in the app), it
    says so and the results are found with outputs_list_runs.
    """
    reporter = ProgressReporter(ctx)
    target = resolve_backend_target()
    deadline = time.monotonic() + timeout_seconds
    while True:
        queue_state = await _queue_status(target)
        progress = await _optional_progress(target)
        await reporter.send_backend_progress(progress)
        run = _last_queue_run
        run_active = run is not None and run.state == "running"
        if not queue_state.get("is_processing") and not run_active:
            return await _completion_result(queue_state, progress, run)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {
                "status": "timeout",
                "still_processing": True,
                "message": f"The queue is still processing after {timeout_seconds} s; "
                "call queue_wait_for_completion again.",
                "progress": summarize_progress(progress),
                "queue_summary": summarize_queue(queue_state),
            }
        await anyio.sleep(min(poll_interval, remaining))


async def _completion_result(queue_state: dict, progress: dict, run: QueueRun | None) -> dict:
    note_queue_state(queue_state, run)
    described = await anyio.to_thread.run_sync(describe_queue_run, run)
    # The outcome of this server's run is the outcome of the wait only while no
    # later run (from the app or another client) has replaced it.
    own_run = run is not None and not run.superseded
    status = "completed"
    if own_run and run.state == "failed":
        status = "failed"
    elif own_run and (run.response or {}).get("canceled"):
        status = "canceled"
    result = {
        "status": status,
        "queue_summary": summarize_queue(queue_state),
        "final_progress": summarize_progress(progress),
        "last_mcp_run": described,
        "last_run_started_here": own_run,
    }
    queue_folder = ((described or {}).get("queue_folder") if own_run else None) or queue_state.get("queue_folder")
    if queue_folder:
        result["queue_folder"] = queue_folder
    if run is None:
        result["message"] = (
            "This server has not started a queue run; the summary describes the app's queue. "
            "Saved results: outputs_list_runs."
        )
    elif not own_run:
        result["message"] = (
            "The queue finished a run that was started outside this server (for example in the app), after "
            "the run started here. Its results are in the newest folder listed by outputs_list_runs; "
            "last_mcp_run describes the earlier run started here, not this one."
        )
    elif run.state == "failed":
        result["message"] = f"The last queue run started here failed: {run.error}"
    return result


@mcp.tool(annotations=_annotations("Queue status", read_only=True))
async def queue_status() -> dict:
    """The app's queue with every item, plus the last run this server started."""
    status = await _queue_status(resolve_backend_target())
    status["last_mcp_run"] = await anyio.to_thread.run_sync(describe_queue_run, _last_queue_run)
    return status


@mcp.tool(annotations=_annotations("Pause the queue", idempotent=True))
async def queue_pause() -> dict:
    """Pause the running queue after the current page."""
    return await _request("POST", "/queue/pause")


@mcp.tool(annotations=_annotations("Resume the queue", idempotent=True))
async def queue_resume() -> dict:
    """Resume a paused queue."""
    return await _request("POST", "/queue/resume")


@mcp.tool(annotations=_annotations("Cancel the queue run", idempotent=True))
async def queue_cancel() -> dict:
    """Stop the running queue; unfinished items go back to pending (no results are deleted)."""
    return await _request("POST", "/queue/cancel")


@mcp.tool(annotations=_annotations("Retry failed items", idempotent=True))
async def queue_retry_failed() -> dict:
    """Mark every failed queue item as pending again; start them with queue_start_processing."""
    return await _request("POST", "/queue/retry_failed")


@mcp.tool(annotations=_annotations("Clear the queue", destructive=True, idempotent=True))
async def queue_clear() -> dict:
    """Remove every item from the queue list (saved results in the outputs folder are kept)."""
    return await _request("POST", "/queue/clear")


@mcp.tool(annotations=_annotations("Remove a queue item", destructive=True, idempotent=True))
async def queue_remove_item(
    item_id: Annotated[int, Field(ge=0, description="Queue item id, from queue_add_files or queue_status.")],
) -> dict:
    """Remove one item from the queue list (saved results are kept)."""
    return await _request("DELETE", f"/queue/remove/{item_id}")


@mcp.tool(annotations=_annotations("Load the OCR model", idempotent=True, open_world=True))
async def model_load(
    wait_seconds: Annotated[
        int, Field(ge=0, le=7200, description="0: start loading and return; otherwise wait up to this long.")
    ] = 0,
    ctx: Context | None = None,
) -> dict:
    """Load the OCR model in the app (the first load downloads several GB from Hugging Face).

    Returns status 'loaded' or 'loading'; call again with wait_seconds to keep waiting.
    """
    target = resolve_backend_target()
    health = await _request("GET", "/health", target=target)
    if health.get("model_loaded"):
        return {"status": "loaded", "runtime_backend": health.get("runtime_backend"), "message": "The model is loaded."}
    if wait_seconds <= 0:
        await _request("POST", "/load_model", target=target)
        return {
            "status": "loading",
            "message": "Model loading started. Call model_load with wait_seconds, or backend_status, to follow it.",
        }
    health = await _wait_for_model(target, time.monotonic() + wait_seconds, ProgressReporter(ctx))
    if health is None:
        return {
            "status": "loading",
            "message": f"Still loading after {wait_seconds} s; call model_load again to keep waiting.",
            "progress": summarize_progress(await _optional_progress(target)),
        }
    return {"status": "loaded", "runtime_backend": health.get("runtime_backend"), "message": "The model is loaded."}


@mcp.tool(annotations=_annotations("App and backend status", read_only=True))
async def backend_status() -> dict:
    """Whether the app is running, model and device state, progress and queue counts.

    Never fails because the app is down: it then reports backend_reachable false and why.
    """
    try:
        target = resolve_backend_target()
        health = await _request("GET", "/health", target=target)
    except ToolError as exc:
        return {"backend_reachable": False, "error": str(exc), "discovery_file": str(discovery_file_path())}
    status = {
        "backend_reachable": True,
        "url": target.url,
        "connection_source": target.source,
        "app_version": health.get("app_version"),
        "instance": health.get("instance"),
    }
    if target.instance is not None:
        status["instance_matches_discovery_file"] = health.get("instance") == target.instance
    for key in (
        "model_loaded",
        "loading_in_progress",
        "runtime_backend",
        "device_state",
        "preferred_device",
        "gpu_available",
    ):
        status[key] = health.get(key)
    status["progress"] = summarize_progress(await _optional_progress(target))
    try:
        status["queue"] = summarize_queue(await _queue_status(target))
    except ToolError as exc:
        status["queue"] = {"error": str(exc)}
    status["data_dir"] = str(target.data_dir) if target.data_dir else None
    status["outputs_dir"] = str(target.outputs_dir) if target.outputs_dir else None
    status["last_mcp_run"] = await anyio.to_thread.run_sync(describe_queue_run, _last_queue_run)
    return status


@mcp.tool(annotations=_annotations("List saved results", read_only=True))
async def outputs_list_runs(
    limit: Annotated[int, Field(ge=1, le=1000, description="Most run folders to list, newest first.")] = 50,
) -> dict:
    """List the run folders in the app's outputs folder, newest first, with sizes.

    Each queue run has a queue_* folder and each single OCR a single_* folder.

    Deletes nothing. To delete some of them, call retention_cleanup_run with
    their names (without confirm) to get the list to show the user and its
    confirmation_id.
    """
    outputs_dir = _require_outputs_dir(resolve_backend_target())

    def build() -> dict:
        runs = list_run_folders(outputs_dir)
        return {
            "outputs_dir": str(outputs_dir),
            "total_runs": len(runs),
            "runs": [describe_run_folder(run, with_summary=True) for run in runs[:limit]],
        }

    return await anyio.to_thread.run_sync(build)


RetentionDaysArg = Annotated[
    int | None, Field(ge=0, le=MAX_RETENTION_DAYS, description="Runs older than this many days; 0 = no age limit.")
]
KeepLatestArg = Annotated[
    int | None, Field(ge=0, le=MAX_QUEUE_RUNS, description="Keep this many newest runs; 0 = no count limit.")
]


@mcp.tool(annotations=_annotations("Preview a results cleanup", read_only=True))
async def retention_cleanup_preview(
    older_than_days: RetentionDaysArg = None,
    keep_latest: KeepLatestArg = None,
) -> dict:
    """List the run folders (queue_*, single_*) a cleanup would delete. Deletes nothing.

    Uses the app's retention policy unless older_than_days or keep_latest are
    given (they are not saved). Show the user the exact list before calling
    retention_cleanup_run.
    """
    outputs_dir = _require_outputs_dir(resolve_backend_target())
    policy, source = _effective_policy(older_than_days, keep_latest)
    return await anyio.to_thread.run_sync(build_cleanup_preview, outputs_dir, policy, source, time.time())


@mcp.tool(annotations=_annotations("Delete confirmed result folders", destructive=True, idempotent=True))
async def retention_cleanup_run(
    run_folders: Annotated[
        list[str] | None,
        Field(description="Exact run folder names (queue_*, single_*) the user approved (from the list they were shown)."),
    ] = None,
    confirm: Annotated[bool, Field(description="true only after the user confirmed this exact list.")] = False,
    confirmation_id: Annotated[
        str,
        Field(
            max_length=200,
            description="The confirmation_id of the list the user confirmed (from retention_cleanup_preview or "
            "from this tool's confirmation_required answer).",
        ),
    ] = "",
) -> dict:
    """Delete OCR result folders: only the named ones, only after the user confirmed that exact list.

    Without run_folders it deletes nothing and returns the preview. With
    run_folders but without confirm=true and a matching confirmation_id it
    deletes nothing and returns the list to show the user, with its
    confirmation_id. The id is valid for 15 minutes and only while the folders
    are unchanged. Only run folders (queue_*, single_*) directly inside the app's
    outputs folder are deleted; links are never followed. Refused while the queue runs.
    """
    target = resolve_backend_target()
    outputs_dir = _require_outputs_dir(target)
    if not run_folders:
        policy, source = _effective_policy(None, None)
        preview = await anyio.to_thread.run_sync(build_cleanup_preview, outputs_dir, policy, source, time.time())
        preview["status"] = "preview"
        return preview

    plan = await anyio.to_thread.run_sync(plan_run_deletion, outputs_dir, run_folders)
    if not plan.planned:
        return {
            "status": "nothing_deleted",
            "deleted": [],
            "rejected": plan.rejected,
            "message": "None of the named folders can be deleted. Nothing was deleted.",
        }
    answer = {
        "deleted": [],
        "would_delete": plan.planned,
        "rejected": plan.rejected,
        "confirmation_id": plan.confirmation_id,
    }
    if not confirm or not confirmation_id.strip():
        return {"status": "confirmation_required", **answer, "message": CONFIRM_LIST_MESSAGE}
    problem = confirmation_problem(confirmation_id.strip(), plan.fingerprints.values())
    if problem:
        return {
            "status": "confirmation_mismatch",
            **answer,
            "message": f"Nothing was deleted: the confirmation_id does not match these folders ({problem}). "
            "Show the user this current list and ask again; if they confirm, use this new confirmation_id.",
        }

    try:
        queue_state = await _queue_status(target)
    except BackendUnavailableError:
        queue_state = {}  # The app is not running, so nothing is writing results.
    if queue_state.get("is_processing"):
        raise ToolError("The queue is processing and writing results; wait until it finishes, then try again.")

    report = await anyio.to_thread.run_sync(
        delete_run_folders, outputs_dir, [item["name"] for item in plan.planned], plan.fingerprints
    )
    report["rejected"] = plan.rejected
    report["status"] = "deleted" if not report["errors"] and not report["skipped"] else "partial"
    return report


@mcp.tool(annotations=_annotations("Update the retention policy", idempotent=True))
async def retention_policy_update(
    output_retention_days: RetentionDaysArg = None,
    max_queue_runs: KeepLatestArg = None,
    cleanup_on_startup: Annotated[
        bool | None, Field(description="Only false is accepted: startup cleanup can be turned on only in the app.")
    ] = None,
) -> dict:
    """Change the app's retention limits used to propose cleanups (0 = unlimited).

    Nothing is deleted by this tool. Startup cleanup can be turned off here but
    turned on only in the app, where the user sees what it would delete. While
    startup cleanup is on, other limits are refused unless the same call turns
    it off (the app confirms startup cleanup for exact limits).
    """
    if cleanup_on_startup is True:
        raise ToolError(
            "Startup cleanup can only be turned on in the app (Settings), which shows what it would delete and "
            "asks for confirmation."
        )
    path = retention_policy_path()
    raw, current = read_retention_policy(path)
    request: dict[str, Any] = {"cleanupOnStartup": current["cleanupOnStartup"] and cleanup_on_startup is not False}
    if output_retention_days is not None:
        request["outputRetentionDays"] = output_retention_days
    if max_queue_runs is not None:
        request["maxQueueRuns"] = max_queue_runs
    updated, error = prepare_retention_policy_update(raw, request)
    if updated is None:
        raise ToolError(
            "Startup cleanup is on in the app and was confirmed for the current limits; other limits would need "
            "the user's confirmation in the app, which shows what each start deletes. Change the limits in the "
            f"app, or pass cleanup_on_startup=false as well. ({error})"
        )
    await anyio.to_thread.run_sync(write_retention_policy, path, raw, updated)
    return {
        "status": "success",
        "policy": updated,
        "policy_file": str(path),
        "message": "Saved. Nothing was deleted; the limits only define what retention_cleanup_preview proposes "
        "(and what startup cleanup removes if the user turned it on in the app for these limits). An open "
        "Settings panel shows the new values after it is reopened.",
    }


@mcp.tool(annotations=_annotations("Export diagnostics", destructive=True))
async def diagnostics_export(
    output_path: Annotated[
        str,
        Field(
            description="Empty: return the diagnostics inline. Otherwise a .json file or folder inside "
            "~/Downloads or the app's diagnostics folder."
        ),
    ] = "",
    overwrite: Annotated[bool, Field(description="Replace an existing .json file at output_path.")] = False,
    include_logs: Annotated[bool, Field(description="Include the backend's recent log lines (redacted).")] = True,
) -> dict:
    """Collect diagnostics for troubleshooting: backend runtime, model, cache, queue, recent logs.

    Redacted like the app's own diagnostics export: no document text or page
    images, document names replaced by <file:id>, the home folder shown as '~',
    no API token. Returned inline by default. When saved, only .json files
    inside the user's Downloads folder or <data dir>/diagnostics are allowed,
    and an existing file is replaced only with overwrite=true.
    """
    target = resolve_backend_target()
    bundle = await _diagnostics_bundle(target, include_logs)
    if not output_path.strip():
        return bundle
    app_diagnostics_dir = _app_diagnostics_dir(target)
    creatable = (app_diagnostics_dir,) if app_diagnostics_dir else ()
    destination = await anyio.to_thread.run_sync(
        resolve_export_destination, output_path, overwrite, [downloads_dir(), *creatable], creatable
    )
    data = json.dumps(bundle, indent=2, ensure_ascii=False).encode("utf-8")
    await anyio.to_thread.run_sync(write_export, destination, data, overwrite)
    return {"status": "saved", "saved_to": str(destination), "bytes": len(data)}


# ---------------------------------------------------------------------------
# RESOURCES — read-only data
# ---------------------------------------------------------------------------


@mcp.resource("deepseek-ocr://health")
async def get_health() -> str:
    """Backend health: model state, runtime and device."""
    return json.dumps(await _request("GET", "/health"), indent=2)


@mcp.resource("deepseek-ocr://progress")
async def get_progress() -> str:
    """Current operation progress (model loading, OCR, queue)."""
    return json.dumps(summarize_progress(await _request("GET", "/progress")), indent=2)


@mcp.resource("deepseek-ocr://model-info")
async def get_model_info() -> str:
    """Model name, cache folder, runtime and device."""
    return json.dumps(await _request("GET", "/model_info"), indent=2)


@mcp.resource("deepseek-ocr://queue/status")
async def get_queue_status() -> str:
    """The queue with every item and its state."""
    return json.dumps(await _queue_status(resolve_backend_target()), indent=2)


@mcp.resource("deepseek-ocr://diagnostics")
async def get_diagnostics() -> str:
    """Diagnostics snapshot, redacted like diagnostics_export (no document text or names)."""
    return json.dumps(await _diagnostics_bundle(resolve_backend_target(), include_logs=True), indent=2)


@mcp.resource("deepseek-ocr://retention-policy")
async def get_retention_policy() -> str:
    """The app's retention policy (0 = unlimited) and where it is stored."""
    path = retention_policy_path()
    raw, policy = read_retention_policy(path)
    report = {
        "policy": policy,
        # A 2.0.x policy asked for startup cleanup without the 2.1 confirmation: the app asks again, deletes nothing.
        "startup_cleanup_needs_confirmation": retention_policy_state(raw)[1],
        "policy_file": str(path),
        "exists": path.is_file(),
    }
    return json.dumps(report, indent=2)


@mcp.resource("deepseek-ocr://preflight")
async def get_preflight() -> str:
    """Setup report: platform, discovery file, data folder, free disk space, backend and model state."""
    discovery_file = discovery_file_path()
    report: dict[str, Any] = {
        "platform": platform.system(),
        "architecture": platform.machine(),
        "supported_platforms": SUPPORTED_PLATFORMS,
        "discovery_file": str(discovery_file),
        "discovery_file_exists": discovery_file.is_file(),
    }
    try:
        target = resolve_backend_target()
    except ToolError as exc:
        report["backend_reachable"] = False
        report["error"] = str(exc)
        return json.dumps(report, indent=2)
    report["data_dir"] = str(target.data_dir) if target.data_dir else None
    if target.data_dir is not None:
        try:
            usage = shutil.disk_usage(target.data_dir)
            report["disk_free_bytes"] = usage.free
            report["disk_free_human"] = human_bytes(usage.free)
        except OSError:
            report["disk_free_bytes"] = None
    try:
        health = await _request("GET", "/health", target=target)
    except ToolError as exc:
        report["backend_reachable"] = False
        report["error"] = str(exc)
        return json.dumps(report, indent=2)
    report["backend_reachable"] = True
    for key in ("model_loaded", "runtime_backend", "preferred_device", "device_state"):
        report[key] = health.get(key)
    return json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# PROMPTS — workflow templates
# ---------------------------------------------------------------------------

# DeepSeek-OCR-2 encodes 1024 px global views and 768 px crops, so there are
# two useful settings; "quality" is kept as a name for "balanced". They differ
# only on the NVIDIA (torch/CUDA) runtime: the Apple Silicon (MLX) runtime
# ignores base_size, image_size and crop_mode.
QUALITY_PRESETS = {
    "fast": {"base_size": 1024, "image_size": 768, "crop_mode": False},
    "balanced": {"base_size": 1024, "image_size": 768, "crop_mode": True},
    "quality": {"base_size": 1024, "image_size": 768, "crop_mode": True},
}


PRESET_RUNTIME_NOTE = (
    "The settings matter only on the NVIDIA (torch/CUDA) runtime; on Apple Silicon (runtime_backend 'mlx') "
    "fast and balanced run the same way."
)


def _preset_text(quality: str) -> str:
    preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
    return (
        f"base_size={preset['base_size']}, image_size={preset['image_size']}, "
        f"crop_mode={str(preset['crop_mode']).lower()}"
    )


@mcp.prompt()
def ocr_single_file(file_path: str, quality: str = "balanced") -> str:
    """OCR one image or PDF with DeepSeek OCR.

    Args:
        file_path: Path of the file to process.
        quality: "fast" (one 1024 px view, no crops) or "balanced" (crops; "quality" is the same).
            Only the NVIDIA runtime distinguishes them; Apple Silicon runs both the same way.
    """
    return f"""OCR this file with DeepSeek OCR:
File: {file_path}
Settings ({quality}): {_preset_text(quality)}
{PRESET_RUNTIME_NOTE}

Steps:
1. Call backend_status. If backend_reachable is false, ask the user to start the DeepSeek OCR app.
2. If the file is a PDF, ask the user which pages they need (for example "1-3,5") before running OCR.
3. Call ocr_process_file with file_path="{file_path}", the settings above and pdf_page_range if given.
   If it returns status "model_loading", call model_load with wait_seconds=300 and retry.
   If it returns status "running", call queue_wait_for_completion until it is no longer "timeout".
4. Return the text. For a PDF also give result_file (the full text) when inline_text_truncated is true.
   A PDF's text marks each page ("## Page N" for document, "--- Page N ---" otherwise);
   include_page_texts=true returns page_texts per page instead.
5. Mention runtime_backend and the settings used (applied_settings when present).
"""


@mcp.prompt()
def ocr_batch_folder(folder_path: str, quality: str = "balanced") -> str:
    """OCR every image and PDF in a folder with the app's queue.

    Args:
        folder_path: Folder to process.
        quality: "fast" or "balanced" ("quality" is the same as "balanced"); only the NVIDIA
            runtime distinguishes them.
    """
    return f"""OCR every image and PDF in this folder:
Folder: {folder_path}
Settings ({quality}): {_preset_text(quality)}
{PRESET_RUNTIME_NOTE}

Steps:
1. Call backend_status. If backend_reachable is false, ask the user to start the DeepSeek OCR app.
2. If the model is not loaded, call model_load with wait_seconds=300 (repeat while it returns "loading").
3. Call queue_add_files with file_paths=["{folder_path}"] and the settings above. Report anything in "skipped".
4. Call queue_start_processing.
5. Call queue_wait_for_completion; while it returns status "timeout", call it again.
6. Report: files completed and failed (with errors), the queue_folder and the result files.
   If last_run_started_here is false, a later run was started in the app; say so and use
   outputs_list_runs instead of last_mcp_run.
"""


@mcp.prompt()
def system_check() -> str:
    """Check that the DeepSeek OCR app is set up and ready."""
    return """Check the DeepSeek OCR application:

Steps:
1. Call backend_status (app running, model, device, queue, data folder).
2. Read deepseek-ocr://preflight (platform support, free disk space).
3. Read deepseek-ocr://model-info (model name and cache folder).
4. Read deepseek-ocr://retention-policy (cleanup settings; 0 means unlimited).
5. Call outputs_list_runs with limit=5 (latest saved results).

Report: app running or not, model loaded and runtime/device, platform support, free disk space,
queue state, retention settings, and any problem with a suggested fix. Change nothing.
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="stdio")
