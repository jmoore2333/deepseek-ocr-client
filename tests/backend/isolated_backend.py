"""Import backend.ocr_server with every path and secret pointed at a throwaway directory.

Backend test modules import this module first. It sets the backend's environment
before ocr_server is imported (its configuration is read at import time), so tests
never touch the real app profile: models, outputs and the discovery file all live
under a temporary directory that is deleted at exit.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if 'backend.ocr_server' in sys.modules:
    raise RuntimeError('backend.ocr_server was imported before the test environment was isolated')

SCRATCH_DIR = Path(tempfile.mkdtemp(prefix='deepseek-ocr-backend-tests-'))
atexit.register(shutil.rmtree, SCRATCH_DIR, True)

API_TOKEN = 'test-token-' + os.urandom(16).hex()
API_PORT = 48123  # Never bound: requests go through Flask's test client.
INSTANCE_ID = 'backend-test-instance'
APP_VERSION = '0.0.0-test'
DATA_DIR = SCRATCH_DIR / 'data'
MODEL_DIR = DATA_DIR / 'models'
DISCOVERY_FILE = SCRATCH_DIR / 'user-data' / 'backend.json'

os.environ.update({
    'DEEPSEEK_OCR_HOST': '127.0.0.1',
    'DEEPSEEK_OCR_PORT': str(API_PORT),
    'DEEPSEEK_OCR_API_TOKEN': API_TOKEN,
    'DEEPSEEK_OCR_INSTANCE_ID': INSTANCE_ID,
    'DEEPSEEK_OCR_APP_VERSION': APP_VERSION,
    'DEEPSEEK_OCR_DATA_DIR': str(DATA_DIR),
    'DEEPSEEK_OCR_CACHE_DIR': str(DATA_DIR),
    'DEEPSEEK_OCR_MODEL_CACHE_DIR': str(MODEL_DIR),
    'DEEPSEEK_OCR_DISCOVERY_FILE': str(DISCOVERY_FILE),
    'HF_HOME': str(MODEL_DIR),
    'HF_HUB_CACHE': str(MODEL_DIR),
    'HF_HUB_OFFLINE': '1',
})
# A TRANSFORMERS_CACHE inherited from the developer's shell would point transformers at another cache.
os.environ.pop('TRANSFORMERS_CACHE', None)

sys.path.insert(0, str(PROJECT_ROOT))

from backend import ocr_server  # noqa: E402  (must follow the environment setup)

AUTH_HEADERS = {
    'Host': f'127.0.0.1:{API_PORT}',
    'X-DeepSeek-Token': API_TOKEN,
}
