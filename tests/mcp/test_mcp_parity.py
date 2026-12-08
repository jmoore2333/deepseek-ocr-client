"""Parity of the MCP server's Python ports with the app's JavaScript originals.

backend/mcp_server.py re-implements lib/retention.js (policy normalization and
which run folders a policy removes) and lib/diagnostics-privacy.js (the
diagnostics redaction), because the MCP server cannot call into the Electron
app. These tests run the JavaScript with node on the same inputs and compare,
so a change on either side that is not mirrored fails here.

Needs node and mcp>=1.25,<2 + httpx; skipped without them unless
DEEPSEEK_OCR_REQUIRE_MCP_TESTS=1 (set it in CI), which turns a skip into a failure.
Run: python -m unittest discover -s tests/mcp
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = PROJECT_ROOT / "backend" / "mcp_server.py"
RETENTION_JS = PROJECT_ROOT / "lib" / "retention.js"
PRIVACY_JS = PROJECT_ROOT / "lib" / "diagnostics-privacy.js"
MODULE_NAME = "deepseek_ocr_mcp_server_under_parity_test"
REQUIRE_MCP_TESTS = os.environ.get("DEEPSEEK_OCR_REQUIRE_MCP_TESTS") == "1"
NODE = shutil.which("node")
DAY = 24 * 60 * 60

try:
    import httpx  # noqa: F401
    import mcp  # noqa: F401
except ImportError:  # pragma: no cover - depends on the interpreter
    if REQUIRE_MCP_TESTS:
        raise
    server = None
else:
    spec = importlib.util.spec_from_file_location(MODULE_NAME, SERVER_PATH)
    server = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = server
    spec.loader.exec_module(server)

RETENTION_SCRIPT = r"""
const fs = require('fs');
const retention = require(process.argv[1]);
let input = '';
process.stdin.on('data', (chunk) => { input += chunk; });
process.stdin.on('end', () => {
  const cases = JSON.parse(input);
  const normalized = cases.normalize.map((policy) => retention.readRetentionPolicy(policy));
  const selected = cases.apply.map(({ dir, policy, nowMs }) =>
    retention.previewRetentionCleanup(dir, policy, { nowMs }).runs.map((run) => run.id));
  const updates = (cases.update || []).map(({ stored, request }) =>
    retention.prepareRetentionPolicyUpdate(stored, request, { now: new Date('2026-12-08T12:00:00.000Z') }));
  // Nothing may be deleted by a preview.
  for (const { dir, before } of cases.apply) {
    if (JSON.stringify(fs.readdirSync(dir).sort()) !== JSON.stringify(before)) {
      throw new Error(`previewRetentionCleanup changed ${dir}`);
    }
  }
  process.stdout.write(JSON.stringify({ normalized, selected, updates }));
});
"""

PRIVACY_SCRIPT = r"""
const privacy = require(process.argv[1]);
let input = '';
process.stdin.on('data', (chunk) => { input += chunk; });
process.stdin.on('end', () => {
  const cases = JSON.parse(input);
  const texts = cases.redact.map(({ options, texts }) => {
    const redactor = privacy.createRedactor({ ...options, key: Buffer.from(options.key, 'hex') });
    return texts.map((text) => redactor.text(text));
  });
  const sanitized = cases.payloads.map((payload) => privacy.sanitizeBackendDiagnostics(payload));
  const names = cases.payloads.map((payload) => [...privacy.collectFileNames(payload)]);
  process.stdout.write(JSON.stringify({ texts, sanitized, names }));
});
"""

# JSON values for the policy fields: ordinary, out of range, and what parseInt(String(x)) makes of odd ones.
ODD_VALUES = [
    0, 1, 30, -5, 3650, 3651, 99999, 7.9, -7.9, 0.5, -0.5, 5e-7, 1.5e-7, 0.00005, 1.5e21, 1e21, 1e300,
    10 ** 25, 123456789012345678, "12abc", " 30 ", "\u00a030", "\ufeff7", "\u300012", "+3", "-3", "abc", "",
    "\u0663", "0x1A", "1e3", "9" * 400, "1" * 309, True, False, None, [5], [5, 6], [None, 5], [5, None], [[7]], [],
    {}, {"a": 1},
]


def run_node(script, argument, payload):
    result = subprocess.run(
        [NODE, "-e", script, str(argument)],
        input=json.dumps(payload, allow_nan=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"node failed ({result.returncode}): {result.stderr}")
    return json.loads(result.stdout)


@unittest.skipIf(server is None, "mcp and httpx are not installed")
class NodeTestCase(unittest.TestCase):
    def setUp(self):
        if NODE is None:
            if REQUIRE_MCP_TESTS:
                self.fail("node is required for the parity tests (DEEPSEEK_OCR_REQUIRE_MCP_TESTS=1)")
            self.skipTest("node is not installed")
        self.root = Path(tempfile.mkdtemp(prefix="deepseek-ocr-mcp-parity-")).resolve()
        self.addCleanup(shutil.rmtree, self.root, True)


class RetentionParityTests(NodeTestCase):
    def build_outputs(self, folder: Path, now: float) -> None:
        """queue_* and single_* runs of distinct ages plus things retention must never touch."""
        folder.mkdir(parents=True)
        for index, age_days in enumerate((0, 1, 3, 7, 8, 29, 30.5, 31, 90, 400)):
            run = folder / f"queue_2026010{index}_000000"
            (run / "file_001").mkdir(parents=True)
            (run / "file_001" / "result.mmd").write_text("x" * (index + 1), encoding="utf-8")
            stamp = now - age_days * DAY - index  # distinct mtimes, so the order is unambiguous
            os.utime(run, (stamp, stamp))
        # Single runs count like queue runs.
        for index, age_days in enumerate((0.5, 6, 45)):
            run = folder / f"single_2026010{index}_000000_000"
            run.mkdir()
            (run / "result.txt").write_text("y" * (index + 1), encoding="utf-8")
            stamp = now - age_days * DAY - 20 - index
            os.utime(run, (stamp, stamp))
        old_single = now - 500 * DAY
        (folder / "single_").mkdir()  # not a run: the prefix alone
        os.utime(folder / "single_", (old_single, old_single))
        # Same time: the run limit keeps the first by name, in both.
        for name in ("queue_tie_b", "queue_tie_a"):
            (folder / name).mkdir()
            tie = now - 2 * DAY
            os.utime(folder / name, (tie, tie))
        old = now - 500 * DAY
        (folder / "queue_").mkdir()  # not a run: the prefix alone
        os.utime(folder / "queue_", (old, old))
        (folder / "other_old_dir").mkdir()
        os.utime(folder / "other_old_dir", (old, old))
        (folder / "queue_note.txt").write_text("a file", encoding="utf-8")
        os.utime(folder / "queue_note.txt", (old, old))
        target = self.root / "outside" / folder.name
        target.mkdir(parents=True)
        try:
            os.symlink(target, folder / "queue_link", target_is_directory=True)
        except (OSError, NotImplementedError):
            pass

    CONFIRMED_AT = "2026-12-01T10:00:00.000Z"

    def stored_policies(self) -> list:
        """Odd values, 2.0.x files and schema-2 files with and without a matching confirmation."""
        policies = [None, [], "x", {}]
        for value in ODD_VALUES:
            policies.append({"outputRetentionDays": value, "maxQueueRuns": value, "downloadCacheRetentionDays": value,
                             "cleanupOnStartup": value})
        limits = {"outputRetentionDays": 30, "maxQueueRuns": 5}
        confirmed = {"schemaVersion": 2, **limits, "cleanupOnStartup": True,
                     "startupCleanupConfirmedAt": self.CONFIRMED_AT, "startupCleanupConfirmedFor": dict(limits)}
        policies += [
            {**limits, "cleanupOnStartup": True},  # 2.0.x: asked for startup cleanup, never confirmed
            {**limits, "cleanupOnStartup": True, "downloadCacheRetentionDays": 7, "futureKey": 1},
            confirmed,
            {**confirmed, "schemaVersion": "2"},
            {**confirmed, "schemaVersion": 3},
            {**confirmed, "schemaVersion": 1},
            {**confirmed, "schemaVersion": None},
            {**confirmed, "cleanupOnStartup": "true"},
            {**confirmed, "cleanupOnStartup": 1},
            {**confirmed, "maxQueueRuns": 6},
            {**confirmed, "maxQueueRuns": "5"},
            {**confirmed, "maxQueueRuns": 5.7},
            {**confirmed, "startupCleanupConfirmedFor": {"outputRetentionDays": 30, "maxQueueRuns": "5"}},
            {**confirmed, "startupCleanupConfirmedFor": {"outputRetentionDays": 30, "maxQueueRuns": True}},
            {**confirmed, "startupCleanupConfirmedFor": {"outputRetentionDays": 30.0, "maxQueueRuns": 5.0}},
            {**confirmed, "startupCleanupConfirmedFor": {"outputRetentionDays": 30}},
            {**confirmed, "startupCleanupConfirmedFor": {**limits, "outputsDir": "/data/ocr/outputs"}},
            {**confirmed, "startupCleanupConfirmedFor": {**limits, "outputsDir": ""}},
            {**confirmed, "startupCleanupConfirmedFor": {**limits, "outputsDir": 5}},
            {**confirmed, "startupCleanupConfirmedFor": [30, 5]},
            {**confirmed, "startupCleanupConfirmedFor": None},
            {**confirmed, "startupCleanupConfirmedAt": None},
            {**confirmed, "startupCleanupConfirmedAt": 1764583200000},
            {**confirmed, "startupCleanupConfirmedAt": "not a date"},
            {**confirmed, "startupCleanupConfirmedAt": ""},
            {**confirmed, "startupCleanupConfirmedAt": "2026-12-01"},
            {**confirmed, "startupCleanupConfirmedAt": "2026-12-01T10:00:00+02:00"},
            {**confirmed, "startupCleanupConfirmedAt": "2026-12-01T10:00:00.000Z" + " " * 60},
            {**confirmed, "outputRetentionDays": 0, "maxQueueRuns": 0,
             "startupCleanupConfirmedFor": {"outputRetentionDays": 0, "maxQueueRuns": 0}},
        ]
        return policies

    def test_normalize_matches_lib_retention(self):
        policies = self.stored_policies()
        js = run_node(RETENTION_SCRIPT, RETENTION_JS, {"normalize": policies, "apply": []})["normalized"]
        for policy, expected in zip(policies, js):
            stored = json.loads(json.dumps(policy))
            actual, needs_confirmation = server.retention_policy_state(stored)
            with self.subTest(policy=policy):
                self.assertEqual(actual, expected["policy"])
                self.assertEqual(server.normalize_retention_policy(stored), expected["policy"])
                self.assertEqual(needs_confirmation, expected["startupCleanupNeedsConfirmation"])
        self.assertTrue(any(item["policy"]["cleanupOnStartup"] for item in js), "some case must be confirmed")

    def test_policy_update_matches_lib_retention(self):
        """The MCP server never sends confirmStartupCleanup: only the app asks the user."""
        requests = [{}, {"cleanupOnStartup": True}, {"cleanupOnStartup": False}]
        for limits in ({"outputRetentionDays": 30}, {"maxQueueRuns": 5}, {"maxQueueRuns": 2}, {"maxQueueRuns": 0},
                       {"outputRetentionDays": 30, "maxQueueRuns": 5}, {"outputRetentionDays": "9x"}):
            requests += [dict(limits), {**limits, "cleanupOnStartup": True}, {**limits, "cleanupOnStartup": False}]
        cases = [{"stored": stored, "request": request} for stored in self.stored_policies() for request in requests]
        js = run_node(RETENTION_SCRIPT, RETENTION_JS, {"normalize": [], "apply": [], "update": cases})["updates"]
        for case, expected in zip(cases, js):
            policy, error = server.prepare_retention_policy_update(
                json.loads(json.dumps(case["stored"])), json.loads(json.dumps(case["request"]))
            )
            with self.subTest(**case):
                if expected["ok"]:
                    self.assertIsNone(error)
                    self.assertEqual(policy, expected["policy"])
                else:
                    self.assertIsNone(policy)
                    self.assertEqual(error, expected["error"])
        self.assertTrue(any(not item["ok"] for item in js) and any(
            item["ok"] and item["policy"]["cleanupOnStartup"] for item in js
        ), "the cases must cover a refusal and a kept confirmation")

    def test_selected_runs_match_preview_retention_cleanup(self):
        now = time.time()
        policies = [
            {"outputRetentionDays": 0, "maxQueueRuns": 0},
            {"outputRetentionDays": 7, "maxQueueRuns": 0},
            {"outputRetentionDays": 30, "maxQueueRuns": 0},
            {"outputRetentionDays": 0, "maxQueueRuns": 1},
            {"outputRetentionDays": 0, "maxQueueRuns": 4},
            {"outputRetentionDays": 30, "maxQueueRuns": 3},
            {"outputRetentionDays": 1, "maxQueueRuns": 20},
            {"outputRetentionDays": "8 days", "maxQueueRuns": "5"},
            {"outputRetentionDays": 3650, "maxQueueRuns": 1000},
        ]
        cases = []
        expected_python = []
        for index, policy in enumerate(policies):
            js_dir, py_dir = self.root / f"js{index}", self.root / f"py{index}"
            self.build_outputs(js_dir, now)
            self.build_outputs(py_dir, now)
            cases.append({"dir": str(js_dir), "policy": policy, "nowMs": now * 1000,
                          "before": sorted(os.listdir(js_dir))})
            runs = server.list_run_folders(py_dir)
            selected = server.select_expired_runs(runs, server.normalize_retention_policy(policy), now)
            expected_python.append(sorted(run.name for run in selected))
        selected_js = run_node(RETENTION_SCRIPT, RETENTION_JS, {"normalize": [], "apply": cases})["selected"]
        for policy, js_selected, python_selected in zip(policies, selected_js, expected_python):
            with self.subTest(policy=policy):
                self.assertEqual(python_selected, sorted(js_selected))
        self.assertTrue(any(selected_js), "some policy must select something, or the test proves nothing")


class PrivacyParityTests(NodeTestCase):
    KEY = "07" * 16

    def test_redaction_matches_lib_diagnostics_privacy(self):
        texts = [
            "Processing [1/1] Q3 Board Deck.pdf (page 2/3) -> outputs/queue_1/file_001_Q3 Board Deck/result.md",
            "opened IMG_0042.JPG and tax-return_2025.pdf",
            '"filename": "contract.TIFF"',
            "torch 2.6.0 with mps, module.pdfx, cache.json, the png format",
            "a.png and a stands alone; ab 2024; file.png",
            "data at /Users/alice/Library/x and \"/users/ALICE\" but not /Users/alice2/x",
            "/Users/alice",
            "header " + "f" * 64 + "! short",
            "Queued scan-2024-03.pdf; [2/5] Rechnung März.png (page 1, 1/3)",
            "C:\\Users\\Alice\\AppData\\Local and c:/users/alice/Desktop and {\"p\": \"C:\\\\Users\\\\Alice\\\\x\"}",
        ]
        options = [
            {"homeDir": "/Users/alice", "platform": "darwin", "fileNames": ["/Users/alice/Documents/Q3 Board Deck.pdf",
             "a.png", "ab.png", "2024.pdf", "file.png", "file"], "secrets": ["f" * 64, "short"]},
            {"homeDir": "/home/alice", "platform": "linux", "fileNames": ["memo.pdf"], "secrets": []},
            {"homeDir": "C:\\Users\\Alice", "platform": "win32", "fileNames": ["Rechnung März.png"], "secrets": []},
        ]
        payloads = [
            {
                "queue": {"items": [{"id": 1, "filename": "memo.pdf", "result": "Dear Mr. Smith", "page_texts": ["a"]}],
                          "current_file": {"filename": "x.pdf", "image_path": "/tmp/p/page_1.png"}},
                "progress": {"raw_token_stream": "text", "current_page_image": "", "raw_tokens": None, "n": 3},
                "logs_tail": ["secret line"],
            },
            {"model": {"loaded": True}},
        ]
        request = {"redact": [{"options": {**option, "key": self.KEY}, "texts": texts} for option in options],
                   "payloads": payloads}
        js = run_node(PRIVACY_SCRIPT, PRIVACY_JS, request)
        for option, js_texts in zip(options, js["texts"]):
            redactor = server.Redactor(
                home_dir=option["homeDir"],
                system=option["platform"],
                file_names=option["fileNames"],
                secret_values=option["secrets"],
                key=bytes.fromhex(self.KEY),
                hash_output_folders=False,  # the one rule the JavaScript original does not have
            )
            for text, expected in zip(texts, js_texts):
                with self.subTest(platform=option["platform"], text=text):
                    self.assertEqual(redactor.text(text), expected)
        for payload, expected_sanitized, expected_names in zip(payloads, js["sanitized"], js["names"]):
            with self.subTest(payload=payload):
                self.assertEqual(server.sanitize_backend_diagnostics(payload), expected_sanitized)
                self.assertEqual(list(server.collect_file_names(payload)), expected_names)


if __name__ == "__main__":
    unittest.main()
