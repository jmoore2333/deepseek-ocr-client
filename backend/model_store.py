"""Offline-first model resolution and download for the pinned DeepSeek-OCR-2 revisions.

Loading a model never contacts the network when its files are already on disk:
the backend resolves the pinned revision in the local Hugging Face cache,
checks it file by file against model_manifest.json (every file present, the
reviewed size, and the reviewed git blob hash for code and config files, so
the remote code that runs with trust_remote_code is exactly the reviewed
code), and loads from that local folder only.

Only when files are missing or fail that check does it download them, one
file at a time, in a child process the backend can kill (cancel, stall
timeout, backend exit), with bounded HTTP timeouts and byte progress read from
the cache's .incomplete files. A cached copy that fails the check is replaced,
not reused, and every downloaded file is checked again (weights against their
sha256) before it is used.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

TORCH_MODEL_ID = 'deepseek-ai/DeepSeek-OCR-2'
TORCH_MODEL_REVISION = 'aaa02f3811945a91062062994c5c4a3f4c0af2b0'
MLX_MODEL_ID = 'mlx-community/DeepSeek-OCR-2-8bit'
MLX_MODEL_REVISION = '17e005594620469a9aca994d21834f9886cc0b69'
PINNED_MODELS = {
    'torch': (TORCH_MODEL_ID, TORCH_MODEL_REVISION),
    'mlx': (MLX_MODEL_ID, MLX_MODEL_REVISION),
}
MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_manifest.json')
COMMIT_HASH = re.compile(r'^[0-9a-f]{40}$')
REPO_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$')
DEFAULT_STALL_SECONDS = 300
# Bytes the download process writes at a time: progress (and the stall check) moves at least this often.
DOWNLOAD_CHUNK_BYTES = 256 * 1024
HASH_CHUNK = 1024 * 1024


class ModelStoreError(Exception):
    """A resolution or download failure; error_code is part of the /load_model contract."""

    def __init__(self, error_code, message):
        super().__init__(message)
        self.error_code = error_code


@dataclass
class ManifestFile:
    path: str
    size: int
    git_oid: str
    sha256: Optional[str] = None

    @property
    def is_lfs(self):
        return self.sha256 is not None

    @property
    def blob_name(self):
        """Name of the file's blob in the Hugging Face cache (sha256 for LFS files, git oid otherwise)."""
        return self.sha256 or self.git_oid


@dataclass
class ModelSpec:
    repo_id: str
    revision: Optional[str]          # A 40-hex commit for hub models; None for a local folder.
    files: Optional[List[ManifestFile]]  # Reviewed file list; None when not pinned by this app.
    local_dir: Optional[str] = None  # Set for a model given as a local folder.
    pinned: bool = True
    warnings: List[str] = field(default_factory=list)

    @property
    def total_bytes(self):
        if not self.files:
            return None
        return sum(entry.size for entry in self.files)

    def describe(self):
        if self.local_dir:
            return self.local_dir
        return f'{self.repo_id}@{self.revision}'


def load_manifest(path=MANIFEST_PATH):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def manifest_files(repo_id, revision, manifest=None):
    manifest = manifest if manifest is not None else load_manifest()
    entry = manifest.get('models', {}).get(f'{repo_id}@{revision}')
    if not entry:
        return None
    return [ManifestFile(item['path'], int(item['size']), item['git_oid'], item.get('sha256'))
            for item in entry['files']]


def resolve_model_spec(runtime, environ=os.environ, manifest=None):
    """The model to load for a runtime: the pinned revision, or a deliberate override.

    DEEPSEEK_OCR_MODEL_NAME (a Hugging Face repo id or a local folder) overrides
    the pinned model. A repo id needs DEEPSEEK_OCR_MODEL_REVISION set to a full
    40-character commit hash, so an override is pinned too. The legacy
    MODEL_NAME variable is still honoured, with a warning.
    """
    pinned_repo, pinned_revision = PINNED_MODELS['mlx' if runtime == 'mlx' else 'torch']
    warnings = []
    override = (environ.get('DEEPSEEK_OCR_MODEL_NAME') or '').strip()
    if not override and (environ.get('MODEL_NAME') or '').strip():
        override = environ['MODEL_NAME'].strip()
        warnings.append('MODEL_NAME is deprecated; use DEEPSEEK_OCR_MODEL_NAME and DEEPSEEK_OCR_MODEL_REVISION.')
    revision = (environ.get('DEEPSEEK_OCR_MODEL_REVISION') or '').strip().lower()

    if not override or (override == pinned_repo and revision in ('', pinned_revision)):
        return ModelSpec(pinned_repo, pinned_revision, manifest_files(pinned_repo, pinned_revision, manifest),
                         warnings=warnings)

    if os.path.isdir(override):
        warnings.append(f'Using the model in the local folder {override}; it is not the reviewed model.')
        return ModelSpec(override, None, None, local_dir=os.path.abspath(override), pinned=False, warnings=warnings)

    if not REPO_ID.match(override):
        raise ModelStoreError('load_failed', f'DEEPSEEK_OCR_MODEL_NAME {override!r} is not a Hugging Face repo id '
                                             '(owner/name) or an existing folder.')
    if not COMMIT_HASH.match(revision):
        raise ModelStoreError('load_failed', 'A custom model needs DEEPSEEK_OCR_MODEL_REVISION set to the full '
                                             '40-character commit hash to load.')
    files = manifest_files(override, revision, manifest)
    if files is None:
        warnings.append(f'Using {override}@{revision}, which is not the reviewed model; its remote code is not '
                        'verified by this app.')
    return ModelSpec(override, revision, files, pinned=files is not None, warnings=warnings)


# ---------------------------------------------------------------------------
# Local cache inspection
# ---------------------------------------------------------------------------


def repo_folder(cache_dir, repo_id):
    return os.path.join(cache_dir, 'models--' + repo_id.replace('/', '--'))


def snapshot_dir(cache_dir, spec):
    if spec.local_dir:
        return spec.local_dir
    return os.path.join(repo_folder(cache_dir, spec.repo_id), 'snapshots', spec.revision)


def git_blob_sha1(path):
    digest = hashlib.sha1()
    digest.update(b'blob %d\0' % os.path.getsize(path))
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path, cancel_event=None):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK * 8), b''):
            if cancel_event is not None and cancel_event.is_set():
                raise ModelStoreError('cancelled', 'Model download was cancelled.')
            digest.update(chunk)
    return digest.hexdigest()


def check_file(folder, entry):
    """None when the cached file matches the manifest entry, else the reason it does not."""
    path = os.path.join(folder, *entry.path.split('/'))
    if not os.path.exists(path):  # Also false for a dangling link.
        return 'missing'
    if not os.path.isfile(path):
        return 'not a file'
    size = os.path.getsize(path)
    if size != entry.size:
        return f'size {size} instead of {entry.size}'
    if os.path.islink(path):
        # Hugging Face cache links point at blobs named after the file's hash.
        if os.path.basename(os.readlink(path)) != entry.blob_name:
            return 'links to a different blob'
    if not entry.is_lfs and git_blob_sha1(path) != entry.git_oid:
        return 'content differs from the reviewed revision'
    return None


def find_problems(folder, files):
    """{path: reason} for every manifest file that is not usable in folder."""
    problems = {}
    for entry in files:
        reason = check_file(folder, entry)
        if reason:
            problems[entry.path] = reason
    return problems


def unpinned_folder_problems(folder):
    """Completeness check for a model without a manifest: config and every weight shard present."""
    problems = {}
    if not os.path.isfile(os.path.join(folder, 'config.json')):
        problems['config.json'] = 'missing'
    index_path = os.path.join(folder, 'model.safetensors.index.json')
    shards = set()
    if os.path.isfile(index_path):
        try:
            with open(index_path, 'r', encoding='utf-8') as handle:
                shards = set(json.load(handle).get('weight_map', {}).values())
        except (OSError, ValueError) as exc:
            problems['model.safetensors.index.json'] = f'unreadable: {exc}'
    elif os.path.isfile(os.path.join(folder, 'model.safetensors')):
        shards = {'model.safetensors'}
    else:
        problems['model.safetensors'] = 'missing'
    for shard in sorted(shards):
        if not os.path.isfile(os.path.join(folder, shard)):
            problems[shard] = 'missing'
    for root, _dirs, names in os.walk(folder):
        for name in names:
            if name.endswith('.incomplete'):
                problems[os.path.relpath(os.path.join(root, name), folder)] = 'unfinished download'
    return problems


def resolve_local(cache_dir, spec):
    """The local folder of a complete model, or (None, problems). Never touches the network."""
    folder = snapshot_dir(cache_dir, spec)
    if not os.path.isdir(folder):
        if spec.files:
            return None, {entry.path: 'missing' for entry in spec.files}
        return None, {'(model folder)': 'missing'}
    problems = find_problems(folder, spec.files) if spec.files else unpinned_folder_problems(folder)
    return (None, problems) if problems else (folder, {})


# ---------------------------------------------------------------------------
# Download (child process)
# ---------------------------------------------------------------------------


@dataclass
class DownloadProgress:
    bytes_done: int
    total_bytes: Optional[int]
    files_done: int
    files_total: Optional[int]


def measure_progress(cache_dir, spec, files):
    """Bytes and files present for the given manifest entries, including partial downloads."""
    blobs = os.path.join(repo_folder(cache_dir, spec.repo_id), 'blobs')
    folder = snapshot_dir(cache_dir, spec)
    done_bytes = 0
    done_files = 0
    for entry in files:
        final = os.path.join(folder, *entry.path.split('/'))
        if os.path.exists(final) and os.path.getsize(final) == entry.size:
            done_bytes += entry.size
            done_files += 1
            continue
        for candidate in (os.path.join(blobs, entry.blob_name + '.incomplete'), os.path.join(blobs, entry.blob_name)):
            try:
                done_bytes += min(os.path.getsize(candidate), entry.size)
                break
            except OSError:
                continue
    return DownloadProgress(done_bytes, sum(entry.size for entry in files), done_files, len(files))


def _child_environment(cache_dir, environ):
    env = dict(environ)
    env.update({
        'HF_HUB_CACHE': cache_dir,
        'HF_HUB_DISABLE_TELEMETRY': '1',
        'HF_HUB_DISABLE_PROGRESS_BARS': '1',
        'HF_HUB_DISABLE_IMPLICIT_TOKEN': env.get('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
    })
    env.setdefault('HF_HUB_ETAG_TIMEOUT', '20')
    env.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
    # Xet-backed files (the weights) over plain HTTPS unless the user chose otherwise
    # (HF_HUB_DISABLE_XET=0 turns hf-xet back on). hf-xet starts a file over after a
    # cancel or a lost connection, where HTTPS continues from the partial download,
    # and its own TLS client ignores the OS certificate store that this worker uses.
    env.setdefault('HF_HUB_DISABLE_XET', '1')
    env.pop('HF_HUB_OFFLINE', None)
    env.pop('TRANSFORMERS_OFFLINE', None)
    return env


def download_allowed(environ=os.environ):
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'DEEPSEEK_OCR_OFFLINE'):
        if str(environ.get(name, '')).strip().lower() in ('1', 'true', 'yes', 'on'):
            return False
    return True


def _terminate(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def download_files(cache_dir, spec, files, *, progress_callback: Callable[[DownloadProgress], None] = None,
                   cancel_event: threading.Event = None, stall_seconds=DEFAULT_STALL_SECONDS,
                   poll_seconds=0.5, environ=os.environ, python_executable=None):
    """Download the given manifest files of spec into cache_dir in a killable child process."""
    request = {
        'cache_dir': cache_dir,
        'repo_id': spec.repo_id,
        'revision': spec.revision,
        'files': [entry.__dict__ for entry in files],
    }
    command = [python_executable or sys.executable, '-u', os.path.abspath(__file__), '--download-worker']
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=_child_environment(cache_dir, environ), creationflags=creationflags,
    )
    events = []
    reader = threading.Thread(target=_read_events, args=(process.stdout, events), daemon=True)
    reader.start()
    try:
        process.stdin.write((json.dumps(request) + '\n').encode('utf-8'))
        process.stdin.flush()  # stdin stays open: the child exits when it closes (this process died).
        last_bytes = -1
        last_change = time.monotonic()
        while process.poll() is None:
            if cancel_event is not None and cancel_event.wait(poll_seconds):
                _terminate(process)
                raise ModelStoreError('cancelled', 'Model download was cancelled.')
            if cancel_event is None:
                time.sleep(poll_seconds)
            progress = measure_progress(cache_dir, spec, files)
            if progress_callback:
                progress_callback(progress)
            if progress.bytes_done != last_bytes:
                last_bytes = progress.bytes_done
                last_change = time.monotonic()
            elif time.monotonic() - last_change > stall_seconds:
                _terminate(process)
                raise ModelStoreError('download_failed', f'The model download stalled (no data for {stall_seconds} '
                                                         'seconds). Check your connection and try again.')
    finally:
        try:
            process.stdin.close()
        except OSError:
            pass
        _terminate(process)
        reader.join(timeout=5)
        process.stdout.close()
    if progress_callback:
        progress_callback(measure_progress(cache_dir, spec, files))
    failure = next((event for event in events if event.get('event') == 'error'), None)
    if failure:
        raise ModelStoreError(failure.get('error_code', 'download_failed'), failure.get('message', 'Download failed.'))
    if process.returncode != 0:
        raise ModelStoreError('download_failed', f'The model downloader exited with code {process.returncode}.')


def _read_events(stream, events):
    for line in iter(stream.readline, b''):
        try:
            events.append(json.loads(line.decode('utf-8', 'replace')))
        except ValueError:
            continue


def ensure_model(cache_dir, spec, *, on_stage=None, on_download_progress=None, cancel_event=None,
                 environ=os.environ, stall_seconds=None):
    """Local folder of a complete, verified model; downloads missing files only when needed."""
    if on_stage:
        on_stage('resolving')
    folder, problems = resolve_local(cache_dir, spec)
    if folder:
        return folder
    if spec.local_dir:
        detail = ', '.join(f'{name}: {reason}' for name, reason in sorted(problems.items()))
        raise ModelStoreError('load_failed', f'The model folder {spec.local_dir} is incomplete ({detail}).')
    if not spec.files:
        raise ModelStoreError('load_failed', f'{spec.describe()} has no reviewed file list, so it cannot be '
                                             'downloaded by the app. Download it into the cache first.')
    if not download_allowed(environ):
        raise ModelStoreError('offline_model_missing',
                              f'The model is not downloaded yet ({len(problems)} file(s) missing) and offline mode is '
                              'on. Turn off offline mode (HF_HUB_OFFLINE) once to download it.')
    if cancel_event is not None and cancel_event.is_set():
        raise ModelStoreError('cancelled', 'Model download was cancelled.')
    missing = [entry for entry in spec.files if entry.path in problems]
    if on_stage:
        on_stage('downloading')
    if stall_seconds is None:
        try:
            stall_seconds = max(30, int(environ.get('DEEPSEEK_OCR_DOWNLOAD_STALL_SECONDS', DEFAULT_STALL_SECONDS)))
        except ValueError:
            stall_seconds = DEFAULT_STALL_SECONDS
    download_files(cache_dir, spec, missing, progress_callback=on_download_progress, cancel_event=cancel_event,
                   stall_seconds=stall_seconds, environ=environ)
    folder, problems = resolve_local(cache_dir, spec)
    if not folder:
        detail = ', '.join(f'{name}: {reason}' for name, reason in sorted(problems.items()))
        raise ModelStoreError('download_failed', f'The downloaded model failed verification ({detail}).')
    return folder


# ---------------------------------------------------------------------------
# Child process entry point
# ---------------------------------------------------------------------------


def _classify_download_error(exc):
    """(error_code, message) for an exception raised while downloading."""
    import errno
    name = type(exc).__name__
    text = str(exc)
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) == errno.ENOSPC:
        return 'download_failed', 'Not enough disk space to download the model.'
    chain = []
    current = exc
    while current is not None and len(chain) < 10:
        chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    if 'SSLError' in chain:
        return 'download_failed', ('Could not verify the secure connection to huggingface.co (SSL error). A proxy or '
                                   'security software may be intercepting HTTPS. ' + text[:300])
    if 'ProxyError' in chain:
        return 'download_failed', 'The configured proxy refused or failed the connection to huggingface.co. ' + text[:300]
    if any(item in chain for item in ('ConnectionError', 'ConnectTimeout', 'NewConnectionError', 'MaxRetryError',
                                      'LocalEntryNotFoundError', 'gaierror')):
        return 'offline_model_missing', ('The model is not downloaded yet and huggingface.co could not be reached. '
                                         'Connect to the internet and try again.')
    if any(item in chain for item in ('ReadTimeout', 'Timeout', 'ReadTimeoutError')):
        return 'download_failed', 'The connection to huggingface.co timed out. Try again.'
    if name in ('RepositoryNotFoundError', 'RevisionNotFoundError', 'EntryNotFoundError', 'GatedRepoError'):
        return 'download_failed', f'The model files are not available on huggingface.co ({name}).'
    return 'download_failed', f'Model download failed: {name}: {text[:300]}'


def _emit(payload):
    sys.stdout.write(json.dumps(payload) + '\n')
    sys.stdout.flush()


def _watch_parent_stdin():
    """Exit as soon as the parent closes our stdin (it was killed or gave up)."""
    try:
        while sys.stdin.buffer.read(65536):
            pass
    finally:
        os._exit(3)


def verify_downloaded_file(folder, entry):
    """None when the snapshot entry matches the manifest (sha256 included for weights), else the reason."""
    reason = check_file(folder, entry)
    if reason is None and entry.is_lfs:
        if file_sha256(os.path.join(folder, *entry.path.split('/'))) != entry.sha256:
            reason = 'checksum differs from the reviewed revision'
    return reason


def discard_cached_file(repo_dir, folder, entry, include_blob=False):
    """Remove a snapshot entry (a link or a copied file, never a folder) and optionally the blob it links to.

    Only paths inside this repo's cache folder are removed. Returns True when the entry is gone.
    """
    path = os.path.join(folder, *entry.path.split('/'))
    targets = []
    if os.path.islink(path) or os.path.isfile(path):
        targets.append(path)
        blob = os.path.realpath(path)
        blobs_dir = os.path.realpath(os.path.join(repo_dir, 'blobs'))
        if include_blob and os.path.islink(path) and os.path.dirname(blob) == blobs_dir and os.path.isfile(blob):
            targets.append(blob)
    for target in targets:
        try:
            os.remove(target)
        except OSError:
            pass
    return not os.path.lexists(path)


def _use_system_certificates():
    """Verify TLS against the OS certificate store, as the backend does.

    The download runs in this process, not the backend's, so it needs its own
    truststore.inject_into_ssl(), before huggingface_hub creates an SSL
    context: then a network that inspects HTTPS with a root CA installed in
    the OS works without REQUESTS_CA_BUNDLE. A runtime from before 2.1 has no
    truststore and keeps certifi's bundle. hf-xet's own TLS client is not
    covered (HF_HUB_DISABLE_XET=1 routes Xet files through this one).
    """
    try:
        import truststore
    except ImportError:
        return 'certifi'
    try:
        truststore.inject_into_ssl()
    except Exception as exc:  # pragma: no cover - keep certifi rather than not download
        return f'certifi (truststore failed: {exc})'
    return 'system'


def _download_worker():
    request = json.loads(sys.stdin.buffer.readline().decode('utf-8'))
    threading.Thread(target=_watch_parent_stdin, daemon=True).start()
    _emit({'event': 'tls', 'trust': _use_system_certificates()})
    try:
        from huggingface_hub import constants as hub_constants, hf_hub_download
        # Progress and the stall check read the size of the .incomplete file, which grows one chunk at a
        # time. With huggingface_hub's 10 MiB chunks a slow but steady link (under ~35 KB/s for the 300 s
        # limit) looked stalled, and since the unwritten chunk is lost, every retry started over.
        hub_constants.DOWNLOAD_CHUNK_SIZE = DOWNLOAD_CHUNK_BYTES
        cache_dir = request['cache_dir']
        repo_dir = repo_folder(cache_dir, request['repo_id'])
        folder = os.path.join(repo_dir, 'snapshots', request['revision'])
        files = [ManifestFile(**item) for item in request['files']]
        for entry in files:
            hf_hub_download(request['repo_id'], entry.path, revision=request['revision'], cache_dir=cache_dir)
            problem = verify_downloaded_file(folder, entry)
            if problem:
                # For a commit revision hf_hub_download returns a cached file without checking it, and links a
                # cached blob without checking it. So a damaged or changed copy is replaced: drop the snapshot
                # entry (the forced download only recreates a missing one) and download the blob again.
                discard_cached_file(repo_dir, folder, entry)
                hf_hub_download(request['repo_id'], entry.path, revision=request['revision'], cache_dir=cache_dir,
                                force_download=True)
                problem = verify_downloaded_file(folder, entry)
            if problem:
                removed = discard_cached_file(repo_dir, folder, entry, include_blob=True)
                outcome = 'it was removed. Try again.' if removed else f'remove {entry.path} from the model cache.'
                _emit({'event': 'error', 'error_code': 'download_failed',
                       'message': f'{entry.path} does not match the reviewed revision after downloading it '
                                  f'({problem}); {outcome}'})
                return 4
            _emit({'event': 'file_done', 'path': entry.path})
    except Exception as exc:  # The parent turns this into a /load_model error.
        error_code, message = _classify_download_error(exc)
        _emit({'event': 'error', 'error_code': error_code, 'message': message})
        return 2
    return 0


if __name__ == '__main__' and sys.argv[1:] == ['--download-worker']:
    try:
        _exit_code = _download_worker()
    except BaseException as _exc:  # Even a malformed request must end with an event, not a traceback.
        _emit({'event': 'error', 'error_code': 'download_failed', 'message': f'Model downloader failed: {_exc!r}'})
        _exit_code = 2
    sys.stdout.flush()
    # os._exit: the stdin watcher thread is blocked in a read, and a normal
    # interpreter shutdown aborts on that thread's stdin lock.
    os._exit(_exit_code)
