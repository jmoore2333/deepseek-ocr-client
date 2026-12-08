#!/usr/bin/env python3
"""DeepSeek OCR development launcher.

Builds ./venv from the same hash locks the packaged app installs on first
launch (requirements/runtime.json, requirements/locks/), using the pinned uv
in runtime/ and a pinned Python that uv installs under ./cache, then starts
the app with `npm start`.

    python start.py                 set up (if needed) and start the app
    python start.py --setup-only    set up ./venv and node_modules, do not start
    python start.py --target ID     use this runtime target (e.g. cuda-cu128)
    python start.py --rebuild       rebuild ./venv from scratch

Only the standard library is used, so any Python 3.9+ can run this script;
the venv itself always gets the pinned Python version. Supported machines are
the ones the app supports: Apple Silicon Macs on macOS 14+ (MLX) and Windows or
Linux x64 PCs with an NVIDIA GPU (CUDA). To work on the UI elsewhere, run
`npm start` with DEEPSEEK_MOCK_BACKEND=1.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS_DIR = ROOT / 'requirements'
VENV_DIR = ROOT / 'venv'
CACHE_DIR = ROOT / 'cache'
UV_CACHE_DIR = CACHE_DIR / 'uv'
DEV_RUNTIME_DIR = CACHE_DIR / 'dev-runtime'
PYTHON_INSTALL_DIR = DEV_RUNTIME_DIR / 'python'
# A replacement ./venv is built and verified here, then moved into place; the
# old one waits here until the move worked. cache/ is ignored by git, so an
# interrupted run never leaves multi-GB folders that `git add .` would pick up.
STAGING_VENV_DIR = DEV_RUNTIME_DIR / 'venv.new'
BACKUP_VENV_DIR = DEV_RUNTIME_DIR / 'venv.old'
# Read by main.js in development mode to warn about an outdated ./venv.
STAMP_FILE = '.deepseek-ocr-runtime.json'
MIN_NODE_MAJOR = 22
NVIDIA_SMI_TIMEOUT = 10
# Drivers from this branch on report compute_cap (see lib/gpu-target.js).
COMPUTE_CAP_QUERY_MIN_DRIVER = '510'
VC_REDIST_URL = 'https://aka.ms/vs/17/release/vc_redist.x64.exe'

# Same rules as lib/uv-env.js: the venv must be exactly the lock, whatever the
# user's own uv configuration says.
UV_ENV_ALLOWLIST = {
    'UV_HTTP_TIMEOUT', 'UV_HTTP_CONNECT_TIMEOUT', 'UV_HTTP_RETRIES',
    'UV_CONCURRENT_DOWNLOADS', 'UV_PYTHON_INSTALL_MIRROR',
}
STRIPPED_ENV_VARS = {
    'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV',
    'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'TRANSFORMERS_CACHE',
}


class LauncherError(Exception):
    """A problem the user has to fix; printed without a traceback."""


def say(message=''):
    print(message, flush=True)


def run(command, *, env=None, timeout=None, capture=False, cwd=ROOT):
    """Run an argument list (never through a shell)."""
    try:
        return subprocess.run(
            [str(part) for part in command],
            env=env,
            cwd=str(cwd),
            timeout=timeout,
            check=False,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
            universal_newlines=True if capture else None,
        )
    except FileNotFoundError:
        raise LauncherError(f'{command[0]} was not found.')


def version_tuple(text):
    parts = []
    for part in str(text).split('+', 1)[0].split('.'):
        digits = ''.join(ch for ch in part if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def compare_versions(left, right):
    a, b = version_tuple(left), version_tuple(right)
    width = max(len(a), len(b))
    a += (0,) * (width - len(a))
    b += (0,) * (width - len(b))
    return (a > b) - (a < b)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest():
    path = REQUIREMENTS_DIR / 'runtime.json'
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise LauncherError(f'Cannot read {path}: {error}')


# --- Hardware -----------------------------------------------------------------

def host_platform():
    if sys.platform == 'darwin':
        return 'darwin'
    if sys.platform == 'win32':
        return 'win32'
    if sys.platform.startswith('linux'):
        return 'linux'
    return sys.platform


def host_arch():
    machine = platform.machine().lower()
    if machine in ('arm64', 'aarch64'):
        return 'arm64'
    if machine in ('x86_64', 'amd64', 'x64'):
        return 'x64'
    return machine


def targets_for(manifest, plat, arch):
    return [t for t in manifest['targets'] if t['platform'] == plat and t['arch'] == arch]


def supported_systems_text():
    return ('DeepSeek OCR supports Apple Silicon Macs on macOS 14 or later, and Windows or Linux x64 '
            'PCs with an NVIDIA GPU (see README.md for the GPU and driver requirements).')


def check_mac():
    try:
        translated = subprocess.run(['sysctl', '-in', 'sysctl.proc_translated'], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        translated = ''
    if translated == '1':
        raise LauncherError('This Python runs under Rosetta. Run start.py with an Apple Silicon (arm64) Python, '
                            'for example /usr/bin/python3.')
    if host_arch() != 'arm64':
        raise LauncherError(f'This Mac has an Intel processor. {supported_systems_text()}')
    darwin_major = version_tuple(platform.release())[0]
    if darwin_major < 23:
        raise LauncherError(f'This Mac runs macOS {platform.mac_ver()[0] or "13 or older"}. '
                            'The MLX runtime needs macOS 14 (Sonoma) or later.')


def nvidia_smi_candidates():
    names = ['nvidia-smi']
    if sys.platform == 'win32':
        system_root = os.environ.get('SystemRoot', r'C:\Windows')
        names.append(os.path.join(system_root, 'System32', 'nvidia-smi.exe'))
        program_files = os.environ.get('ProgramW6432') or os.environ.get('ProgramFiles') or r'C:\Program Files'
        names.append(os.path.join(program_files, 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe'))
    else:
        names += ['/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi']
    return names


def query_gpus():
    """[(name, driver, compute_cap or None)], [] if there is no nvidia-smi, None if it failed."""
    queries = (['--query-gpu=name,driver_version,compute_cap', '--format=csv,noheader,nounits'],
               ['--query-gpu=name,driver_version', '--format=csv,noheader,nounits'])
    found_tool = False
    for candidate in nvidia_smi_candidates():
        if os.path.isabs(candidate) and not os.path.exists(candidate):
            continue
        for query in queries:
            try:
                result = subprocess.run([candidate] + query, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        universal_newlines=True, timeout=NVIDIA_SMI_TIMEOUT)
            except FileNotFoundError:
                break
            except (OSError, subprocess.SubprocessError):
                return None
            found_tool = True
            if result.returncode != 0:
                continue  # Old drivers reject compute_cap: try the fallback query.
            gpus = []
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(',')]
                if len(fields) >= 2 and fields[0]:
                    cap = fields[2] if len(fields) > 2 and fields[2] not in ('', '[N/A]', 'N/A') else None
                    gpus.append((fields[0], fields[1], cap))
            if gpus:
                return gpus
        if found_tool:
            return None
    return []


def select_cuda_target(manifest, plat, arch):
    targets = sorted((t for t in targets_for(manifest, plat, arch) if t['runtime_backend'] == 'torch'),
                     key=lambda t: version_tuple(t['min_compute_capability']))
    gpus = query_gpus()
    if gpus is None:
        raise LauncherError('nvidia-smi did not answer. Check the NVIDIA driver (nvidia-smi should list the GPU), '
                            'or choose the runtime with --target.')
    if not gpus or not targets:
        raise LauncherError(f'No NVIDIA GPU was found. {supported_systems_text()}')
    known = [gpu for gpu in gpus if gpu[2]]
    name, driver, cap = max(known, key=lambda gpu: version_tuple(gpu[2])) if known else gpus[0]
    if cap is None:
        target = targets[0]
        if compare_versions(driver, COMPUTE_CAP_QUERY_MIN_DRIVER) >= 0:
            # A current driver should report it: do not switch an installed
            # cu128 (Blackwell) venv to cu124 because of a detection glitch.
            installed = (read_stamp() or {}).get('gpu_target')
            previous = next((t for t in targets if t['id'] == installed), None)
            if previous:
                target = previous
                say(f'! The compute capability of {name} could not be read (driver {driver}); '
                    f'keeping the installed {target["id"]} runtime.')
            else:
                say(f'! The compute capability of {name} could not be read (driver {driver}); using {target["id"]}. '
                    'For an RTX 50 series (Blackwell) GPU, run start.py with --target cuda-cu128.')
        else:
            say(f'! The compute capability of {name} could not be read (driver {driver}).')
    else:
        if compare_versions(cap, targets[0]['min_compute_capability']) < 0:
            raise LauncherError(f'{name} (compute capability {cap}) is too old: DeepSeek OCR needs '
                                f'compute capability {targets[0]["min_compute_capability"]} or higher.')
        matching = [t for t in targets if compare_versions(cap, t['min_compute_capability']) >= 0
                    and compare_versions(cap, t['max_compute_capability']) < 0]
        if not matching:
            raise LauncherError(f'{name} (compute capability {cap}) is newer than this version supports.')
        target = matching[0]
    if compare_versions(driver, target['min_driver_version']) < 0:
        raise LauncherError(f'NVIDIA driver {driver} is too old for {name}: the {target["display_name"]} runtime '
                            f'needs driver {target["min_driver_version"]} or newer.')
    say(f'+ NVIDIA GPU: {name} (compute capability {cap or "unknown"}, driver {driver})')
    return target


def choose_target(manifest, requested):
    plat, arch = host_platform(), host_arch()
    candidates = targets_for(manifest, plat, arch)
    if requested:
        for target in candidates:
            if target['id'] == requested:
                return target
        ids = ', '.join(t['id'] for t in candidates) or 'none'
        raise LauncherError(f'Unknown target {requested!r} for {plat}/{arch} (available: {ids}).')
    if plat == 'darwin':
        check_mac()
    elif plat not in ('win32', 'linux') or arch != 'x64':
        raise LauncherError(f'{plat}/{arch} is not supported. {supported_systems_text()}')
    if plat == 'darwin':
        return candidates[0]
    return select_cuda_target(manifest, plat, arch)


# --- Node ---------------------------------------------------------------------

def ensure_node():
    node = shutil.which('node')
    npm = shutil.which('npm')
    if not node or not npm:
        raise LauncherError(f'Node.js {MIN_NODE_MAJOR} or newer is required: https://nodejs.org/')
    version = run([node, '--version'], capture=True).stdout.strip()
    if version_tuple(version.lstrip('v'))[0] < MIN_NODE_MAJOR:
        say(f'! Node.js {version} is older than {MIN_NODE_MAJOR}; please upgrade (https://nodejs.org/).')
    else:
        say(f'+ Node.js {version}')

    lock = ROOT / 'package-lock.json'
    installed = ROOT / 'node_modules' / '.package-lock.json'
    if not installed.exists() or (lock.exists() and lock.stat().st_mtime > installed.stat().st_mtime):
        say('Installing Node.js dependencies (npm ci)...')
        if run([npm, 'ci']).returncode != 0:
            raise LauncherError('npm ci failed.')
    electron_marker = ROOT / 'node_modules' / 'electron' / 'path.txt'
    if not electron_marker.exists():
        # npm can be configured not to run install scripts.
        say('Downloading Electron...')
        run([node, str(ROOT / 'node_modules' / 'electron' / 'install.js')])
        if not electron_marker.exists():
            raise LauncherError('Electron did not install completely (node_modules/electron/path.txt is missing). '
                                'Delete node_modules/electron and run `npm ci` again.')
    return npm


# --- uv and Python ------------------------------------------------------------

def uv_path():
    return ROOT / 'runtime' / ('uv.exe' if sys.platform == 'win32' else 'uv')


def uv_version_ok(uv, expected):
    if not uv.exists():
        return False
    result = run([uv, '--version', '--no-config'], capture=True, timeout=60)
    return result.returncode == 0 and result.stdout.split()[1:2] == [expected]


def ensure_uv(manifest):
    uv = uv_path()
    if not uv_version_ok(uv, manifest['uv_version']):
        say(f'Downloading uv {manifest["uv_version"]} (verified by SHA-256)...')
        if sys.platform == 'win32':
            command = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                       ROOT / 'scripts' / 'download-uv.ps1']
        else:
            command = ['bash', ROOT / 'scripts' / 'download-uv.sh']
        if run(command).returncode != 0 or not uv_version_ok(uv, manifest['uv_version']):
            raise LauncherError(f'Could not stage uv {manifest["uv_version"]} in {uv}.')
    say(f'+ uv {manifest["uv_version"]}')
    return uv


def uv_env():
    env = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper.startswith('UV_') and upper not in UV_ENV_ALLOWLIST:
            continue
        if upper in STRIPPED_ENV_VARS:
            continue
        env[key] = value
    env.update({
        'UV_NO_CONFIG': '1',
        'UV_CACHE_DIR': str(UV_CACHE_DIR),
        'UV_PYTHON_INSTALL_DIR': str(PYTHON_INSTALL_DIR),
        # Never put python3.11 into ~/.local/bin or the Windows registry.
        'UV_PYTHON_INSTALL_BIN': '0',
        'UV_PYTHON_INSTALL_REGISTRY': '0',
        'UV_PYTHON_DOWNLOADS': 'manual',
        'UV_SYSTEM_CERTS': '1',
        'PYTHONUTF8': '1',
    })
    env.setdefault('UV_HTTP_TIMEOUT', '180')
    return env


def find_python(version):
    if PYTHON_INSTALL_DIR.is_dir():
        for root in sorted(PYTHON_INSTALL_DIR.glob(f'cpython-{version}-*')):
            for binary in ([root / 'python.exe'] if sys.platform == 'win32'
                           else [root / 'bin' / 'python3', root / 'bin' / 'python']):
                if binary.exists():
                    return binary
    return None


def ensure_python(uv, env, version):
    python = find_python(version)
    if python is None:
        say(f'Installing Python {version} into {PYTHON_INSTALL_DIR.relative_to(ROOT)}...')
        result = run([uv, 'python', 'install', version, '--install-dir', PYTHON_INSTALL_DIR,
                      '--no-bin', '--no-registry', '--no-config'], env=env)
        python = find_python(version)
        if result.returncode != 0 or python is None:
            raise LauncherError(f'uv could not install Python {version}.')
    return python


# --- ./venv -------------------------------------------------------------------

def venv_python(venv_dir):
    if sys.platform == 'win32':
        return venv_dir / 'Scripts' / 'python.exe'
    return venv_dir / 'bin' / 'python3'


def probe_python(python):
    """The interpreter's version, or None if it does not start."""
    if not python.exists():
        return None
    try:
        result = run([python, '-I', '-c', 'import sys; print("%d.%d.%d" % sys.version_info[:3])'],
                     capture=True, timeout=60)
    except (LauncherError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def read_stamp():
    try:
        return json.loads((VENV_DIR / STAMP_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def sync(uv, env, lock, python, target):
    command = [uv, 'pip', 'sync', lock, '--python', python, '--require-hashes', '--no-build',
               '--link-mode', 'clone' if sys.platform == 'darwin' else 'hardlink', '--no-config']
    if target.get('torch_backend'):
        command += ['--torch-backend', target['torch_backend']]
    if run(command, env=env).returncode != 0:
        raise LauncherError(f'Installing {lock.relative_to(ROOT)} failed (see the uv output above).')


def check_imports(python, target):
    if target['runtime_backend'] == 'mlx':
        code = 'import flask, transformers, mcp, mlx.core, mlx_vlm; print("mlx_vlm", mlx_vlm.__version__)'
    else:
        code = ('import flask, transformers, mcp, torch; '
                'print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())')
    # transformers touches its cache on import; keep that out of ~/.cache.
    env = dict(os.environ, HF_HOME=str(CACHE_DIR / 'huggingface'), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    result = run([python, '-I', '-c', code], capture=True, timeout=600, env=env)
    if result.returncode != 0:
        raise LauncherError(f'The new environment does not import its packages:\n{result.stdout.strip()}')
    say(f'+ {result.stdout.strip().splitlines()[-1]}')


def remove_tree(path):
    if path.exists():
        shutil.rmtree(path)


def setup_venv(manifest, target, rebuild):
    version = manifest['python_version']
    lock = REQUIREMENTS_DIR / target['lock']
    lock_hash = sha256_file(lock)
    stamp = read_stamp()
    current = probe_python(venv_python(VENV_DIR))
    wanted = {'gpu_target': target['id'], 'lock_hash': lock_hash, 'python_version': version,
              'uv_version': manifest['uv_version']}
    if not rebuild and current == version and stamp and all(stamp.get(k) == v for k, v in wanted.items()):
        say(f'+ ./venv is up to date ({target["display_name"]}, {target["lock"]})')
        return venv_python(VENV_DIR)

    if sys.platform == 'win32' and target['runtime_backend'] == 'torch':
        system_root = os.environ.get('SystemRoot', r'C:\Windows')
        if not os.path.exists(os.path.join(system_root, 'System32', 'msvcp140.dll')):
            raise LauncherError(f'PyTorch needs the Microsoft Visual C++ Redistributable (x64): {VC_REDIST_URL}')

    uv = ensure_uv(manifest)
    env = uv_env()
    python = ensure_python(uv, env, version)
    started = time.time()
    if current == version and not rebuild:
        # Same interpreter: bring the packages in line with the lock in place.
        # (A venv made by `uv venv` has no pip; uv does not need one.)
        say(f'Updating ./venv from {target["lock"]}...')
        sync(uv, env, lock, venv_python(VENV_DIR), target)
        check_imports(venv_python(VENV_DIR), target)
    else:
        staging = STAGING_VENV_DIR
        backup = BACKUP_VENV_DIR
        DEV_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        remove_tree(staging)
        if VENV_DIR.exists():
            reason = 'a rebuild was requested' if rebuild else f'it has Python {current or "that does not start"}'
            say(f'Replacing ./venv ({reason}) with a Python {version} environment...')
        else:
            say(f'Creating ./venv with Python {version}...')
        if run([uv, 'venv', staging, '--python', python, '--relocatable', '--no-project', '--no-config'],
               env=env).returncode != 0:
            raise LauncherError('uv could not create the virtual environment.')
        try:
            sync(uv, env, lock, venv_python(staging), target)
            check_imports(venv_python(staging), target)
        except BaseException:
            remove_tree(staging)
            raise
        # The old ./venv stays until the new one works.
        remove_tree(backup)
        if VENV_DIR.exists():
            VENV_DIR.rename(backup)
        try:
            staging.rename(VENV_DIR)
        except OSError as error:
            if backup.exists() and not VENV_DIR.exists():
                backup.rename(VENV_DIR)
            raise LauncherError(f'Could not move the new environment into ./venv ({error}). '
                                'Close programs that use ./venv and try again.')
        remove_tree(backup)
    stamp = dict(wanted, schema=1, lock=target['lock'], updated_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (VENV_DIR / STAMP_FILE).write_text(json.dumps(stamp, indent=2) + '\n', encoding='utf-8')
    say(f'+ ./venv ready in {time.time() - started:.0f}s ({target["display_name"]})')
    return venv_python(VENV_DIR)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Set up and start DeepSeek OCR from a checkout.')
    parser.add_argument('--setup-only', action='store_true', help='set up ./venv and node_modules, do not start')
    parser.add_argument('--target', help='runtime target id from requirements/runtime.json (e.g. cuda-cu128)')
    parser.add_argument('--rebuild', action='store_true', help='rebuild ./venv from scratch')
    args = parser.parse_args(argv)

    say('=' * 38)
    say('DeepSeek OCR Client (development)')
    say('=' * 38)
    try:
        manifest = load_manifest()
        target = choose_target(manifest, args.target)
        say(f'+ Runtime target: {target["display_name"]} ({target["id"]})')
        npm = ensure_node()
        setup_venv(manifest, target, args.rebuild)
    except LauncherError as error:
        say(f'X {error}')
        return 1
    except KeyboardInterrupt:
        say('\nX Setup interrupted.')
        return 130
    if args.setup_only:
        return 0

    say('\nStarting DeepSeek OCR...')
    try:
        return subprocess.run([npm, 'start'], cwd=str(ROOT), check=False).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    sys.exit(main())
