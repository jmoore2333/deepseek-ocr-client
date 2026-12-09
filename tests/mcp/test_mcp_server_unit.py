"""Unit tests for backend/mcp_server.py helpers: discovery, inputs, retention, deletion, diagnostics.

Needs mcp>=1.25,<2 and httpx (requirements.txt); skipped without them unless
DEEPSEEK_OCR_REQUIRE_MCP_TESTS=1 (set it in CI), which turns a missing package
into an error.
Run: python -m unittest discover -s tests/mcp
"""
import ast
import asyncio
import importlib.util
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = PROJECT_ROOT / "backend" / "mcp_server.py"
MODULE_NAME = "deepseek_ocr_mcp_server_under_test"

REQUIRE_MCP_TESTS = os.environ.get("DEEPSEEK_OCR_REQUIRE_MCP_TESTS") == "1"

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

DAY = 24 * 60 * 60


def symlinks_supported():
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.symlink(folder, Path(folder) / "link", target_is_directory=True)
        except (OSError, NotImplementedError):
            return False
    return True


SYMLINKS = symlinks_supported()


@unittest.skipIf(server is None, "mcp and httpx are not installed")
class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="deepseek-ocr-mcp-unit-")).resolve()
        self.addCleanup(shutil.rmtree, self.root, True)

    def write_discovery(self, record):
        path = self.root / "user-data" / "backend.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        return path


class BackendTargetTests(TempDirTestCase):
    def record(self, **changes):
        record = {
            "schema": 1,
            "url": "http://127.0.0.1:43210",
            "port": 43210,
            "token": "secret-token",
            "instance": "instance-1",
            "data_dir": str(self.root / "data"),
        }
        record.update(changes)
        return record

    def test_reads_url_token_and_data_dir_from_the_discovery_file(self):
        path = self.write_discovery(self.record())
        target = server.resolve_backend_target({"DEEPSEEK_OCR_DISCOVERY_FILE": str(path)})
        self.assertEqual(target.url, "http://127.0.0.1:43210")
        self.assertEqual(target.token, "secret-token")
        self.assertEqual(target.instance, "instance-1")
        self.assertEqual(target.data_dir, self.root / "data")
        self.assertEqual(target.outputs_dir, self.root / "data" / "outputs")
        self.assertNotIn("secret-token", repr(target))

    def test_missing_discovery_file_means_the_app_is_not_running(self):
        missing = self.root / "nope" / "backend.json"
        with self.assertRaisesRegex(server.BackendUnavailableError, "not running"):
            server.resolve_backend_target({"DEEPSEEK_OCR_DISCOVERY_FILE": str(missing)})

    def test_rejects_unknown_schema_and_remote_urls(self):
        cases = {
            "supported format": self.record(schema=2),
            "supported format ": self.record(token=""),
            "not a local": self.record(url="http://192.168.1.5:5000"),
            "not a local ": self.record(url="https://127.0.0.1:5000"),
        }
        for fragment, record in cases.items():
            with self.subTest(fragment=fragment, record=record):
                path = self.write_discovery(record)
                with self.assertRaisesRegex(server.BackendUnavailableError, fragment.strip()):
                    server.resolve_backend_target({"DEEPSEEK_OCR_DISCOVERY_FILE": str(path)})

    def test_relative_data_dir_is_ignored(self):
        path = self.write_discovery(self.record(data_dir="relative/data"))
        target = server.resolve_backend_target({"DEEPSEEK_OCR_DISCOVERY_FILE": str(path)})
        self.assertIsNone(target.data_dir)

    def test_env_override_needs_url_and_token(self):
        path = self.write_discovery(self.record())
        env = {
            "DEEPSEEK_OCR_DISCOVERY_FILE": str(path),
            "DEEPSEEK_OCR_URL": "http://127.0.0.1:5999/",
            "DEEPSEEK_OCR_API_TOKEN": "env-token",
            "DEEPSEEK_OCR_DATA_DIR": str(self.root / "env-data"),
        }
        target = server.resolve_backend_target(env)
        self.assertEqual((target.url, target.token), ("http://127.0.0.1:5999", "env-token"))
        self.assertEqual(target.data_dir, self.root / "env-data")
        self.assertEqual(target.source, server.ENV_OVERRIDE_SOURCE)

        # A legacy config that sets only DEEPSEEK_OCR_URL keeps working through the discovery file.
        del env["DEEPSEEK_OCR_API_TOKEN"]
        self.assertEqual(server.resolve_backend_target(env).url, "http://127.0.0.1:43210")

    def test_env_override_must_be_a_loopback_url(self):
        env = {
            "DEEPSEEK_OCR_DISCOVERY_FILE": str(self.root / "missing.json"),
            "DEEPSEEK_OCR_API_TOKEN": "env-token",
        }
        for url in ("http://203.0.113.9:8080", "https://127.0.0.1:5000", "http://127.0.0.1.evil.test:80", "ftp://localhost/"):
            with self.subTest(url=url), self.assertRaisesRegex(server.BackendUnavailableError, "not a local"):
                server.resolve_backend_target({**env, "DEEPSEEK_OCR_URL": url})
        for url in ("http://127.0.0.1:5999", "http://localhost:5999/", "http://[::1]:5999"):
            with self.subTest(url=url):
                self.assertEqual(server.resolve_backend_target({**env, "DEEPSEEK_OCR_URL": url}).url, url.rstrip("/"))

    def test_default_discovery_file_per_platform(self):
        home = self.root / "home"
        cases = {
            "Darwin": ({}, home / "Library" / "Application Support" / "deepseek-ocr-client" / "backend.json"),
            "Windows": ({"APPDATA": str(self.root / "Roaming")}, self.root / "Roaming" / "deepseek-ocr-client" / "backend.json"),
            "Linux": ({"XDG_CONFIG_HOME": str(self.root / "cfg")}, self.root / "cfg" / "deepseek-ocr-client" / "backend.json"),
        }
        for system, (env, expected) in cases.items():
            with self.subTest(system=system), mock.patch.object(server.platform, "system", return_value=system), \
                    mock.patch.object(server.Path, "home", return_value=home), \
                    mock.patch.dict(os.environ, env, clear=False):
                for key in {"APPDATA", "XDG_CONFIG_HOME"} - set(env):
                    os.environ.pop(key, None)
                self.assertEqual(server.default_discovery_file(), expected)
        with mock.patch.object(server.platform, "system", return_value="Linux"), \
                mock.patch.object(server.Path, "home", return_value=home), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XDG_CONFIG_HOME", None)
            self.assertEqual(server.default_discovery_file(), home / ".config" / "deepseek-ocr-client" / "backend.json")


class BackendResponseTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.target = server.BackendTarget("http://127.0.0.1:1", "t", "test", self.root / "backend.json")

    def decode(self, status, body, content_type="application/json"):
        content = body if isinstance(body, bytes) else json.dumps(body).encode()
        response = httpx.Response(status, headers={"content-type": content_type}, content=content)
        return server.decode_backend_response(response, self.target, "GET", "/x")

    def test_success_returns_the_payload(self):
        self.assertEqual(self.decode(200, {"status": "success", "a": 1}), {"status": "success", "a": 1})

    def test_stale_token_and_foreign_services_are_explained(self):
        with self.assertRaisesRegex(server.BackendUnavailableError, "rejected the API token"):
            self.decode(401, {"success": False, "error": "Unauthorized"})
        with self.assertRaisesRegex(server.BackendUnavailableError, "did not answer like the DeepSeek OCR backend"):
            self.decode(403, b"<html>Forbidden</html>", "text/html")
        with self.assertRaisesRegex(server.BackendUnavailableError, "did not answer like"):
            self.decode(200, b"not json", "application/json")

    def test_backend_errors_carry_message_and_code(self):
        with self.assertRaises(server.BackendRequestError) as caught:
            self.decode(409, {"status": "error", "message": "busy", "error_code": "QUEUE_BUSY"})
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIn("QUEUE_BUSY", str(caught.exception))
        self.assertIn("busy", str(caught.exception))
        with self.assertRaisesRegex(server.BackendRequestError, "Forbidden host"):
            self.decode(403, {"success": False, "error": "Forbidden host"})

    def test_refused_connection_is_reported_as_app_not_running(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        target = server.BackendTarget(f"http://127.0.0.1:{port}", "t", "test", self.root / "backend.json")
        with self.assertRaisesRegex(server.BackendUnavailableError, "not reachable"):
            asyncio.run(server._request("GET", "/health", target=target))


class InputTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.folder = self.root / "in"
        (self.folder / "sub").mkdir(parents=True)
        for name in ("b.png", "A.pdf", ".hidden.png", "notes.txt", "scan.TIFF"):
            (self.folder / name).write_bytes(b"x")
        (self.folder / "sub" / "c.jpg").write_bytes(b"x")

    def test_folder_scan_is_sorted_and_skips_hidden_and_unsupported_files(self):
        collection = server.collect_input_files([str(self.folder)])
        self.assertEqual([p.name for p in collection.files], ["A.pdf", "b.png"])
        self.assertEqual(collection.folders, [{"path": str(self.folder), "files_found": 2}])
        recursive = server.collect_input_files([str(self.folder)], recursive=True)
        self.assertEqual([p.name for p in recursive.files], ["A.pdf", "b.png", "c.jpg"])

    def test_explicit_files_report_tiff_missing_and_empty_paths(self):
        collection = server.collect_input_files(
            [str(self.folder / "scan.TIFF"), str(self.folder / "gone.png"), "  ", str(self.folder / "notes.txt")]
        )
        self.assertEqual(collection.files, [])
        reasons = [item["reason"] for item in collection.skipped]
        self.assertIn("TIFF is not supported", reasons[0])
        self.assertEqual(reasons[1:3], ["not found", "empty path"])
        self.assertIn("unsupported file type '.txt'", reasons[3])

    def test_tilde_expands_and_duplicates_collapse(self):
        with mock.patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root)}):
            collection = server.collect_input_files(["~/in/b.png", str(self.folder / "b.png"), str(self.folder)])
        self.assertEqual([p.name for p in collection.files], ["b.png", "A.pdf"])
        self.assertTrue(all(p.is_absolute() for p in collection.files))

    @unittest.skipUnless(SYMLINKS, "symlinks are not available")
    def test_folder_scan_skips_links(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "secret.png").write_bytes(b"x")
        os.symlink(outside / "secret.png", self.folder / "linked.png")
        os.symlink(outside, self.folder / "linked-dir", target_is_directory=True)
        collection = server.collect_input_files([str(self.folder)], recursive=True)
        self.assertNotIn("linked.png", [p.name for p in collection.files])
        self.assertNotIn("secret.png", [p.name for p in collection.files])

    def test_folder_scan_skips_junctions(self):
        # A Windows junction is neither a symlink nor excluded by is_dir(follow_symlinks=False);
        # here 'sub' is reported as one through the same check the scan uses.
        junction_inode = (self.folder / "sub").stat().st_ino
        real_check = server._is_link_or_junction
        with mock.patch.object(server, "_is_link_or_junction",
                               side_effect=lambda info: info.st_ino == junction_inode or real_check(info)):
            collection = server.collect_input_files([str(self.folder)], recursive=True)
        self.assertEqual([p.name for p in collection.files], ["A.pdf", "b.png"])

    @unittest.skipUnless(os.name == "nt", "junctions exist only on Windows")
    def test_folder_scan_does_not_follow_a_real_junction(self):
        import _winapi
        _winapi.CreateJunction(str(self.folder), str(self.folder / "sub" / "loop"))
        collection = server.collect_input_files([str(self.folder)], recursive=True)
        self.assertEqual([p.name for p in collection.files], ["A.pdf", "b.png", "c.jpg"])

    def test_single_file_errors(self):
        with self.assertRaisesRegex(server.ToolError, "is a folder"):
            server.resolve_input_file(str(self.folder))
        with self.assertRaisesRegex(server.ToolError, "TIFF"):
            server.resolve_input_file(str(self.folder / "scan.TIFF"))
        self.assertEqual(server.resolve_input_file(str(self.folder / "b.png")), self.folder / "b.png")

    def test_added_files_pair_with_uploads(self):
        sent = [Path("/x/a.png"), Path('/x/q"uote.png'), Path("/x/c.png")]
        added, rejected = server.match_added_files(sent, [{"id": 1, "filename": "a.png"}, {"id": 2}, {"id": 3}])
        self.assertEqual([item["id"] for item in added], [1, 2, 3])
        self.assertEqual(rejected, [])
        added, rejected = server.match_added_files(
            sent, [{"id": 7, "filename": "a.png"}, {"id": 8, "filename": "c.png"}]
        )
        self.assertEqual([(item["id"], item["filename"]) for item in added], [(7, "a.png"), (8, "c.png")])
        self.assertEqual(rejected, [sent[1]])
        # A percent-encoded quote in the returned name still matches.
        added, rejected = server.match_added_files(sent[:2], [{"id": 9, "filename": "q%22uote.png"}])
        self.assertEqual([(item["id"], item["filename"]) for item in added], [(9, 'q"uote.png')])
        self.assertEqual(rejected, [sent[0]])


class RetentionPolicyTests(TempDirTestCase):
    def test_normalize_matches_lib_retention(self):
        self.assertEqual(server.normalize_retention_policy(None), server.DEFAULT_RETENTION_POLICY)
        self.assertEqual(server.normalize_retention_policy([1, 2]), server.DEFAULT_RETENTION_POLICY)
        policy = server.normalize_retention_policy(
            {"outputRetentionDays": "12abc", "maxQueueRuns": 5000, "downloadCacheRetentionDays": -4, "cleanupOnStartup": "yes"}
        )
        self.assertEqual(
            policy,
            {"schemaVersion": 2, "outputRetentionDays": 12, "maxQueueRuns": 1000, "cleanupOnStartup": False,
             "startupCleanupConfirmedAt": None, "startupCleanupConfirmedFor": None},
        )
        cases = [(True, 0), ("abc", 0), (None, 0), (7.9, 7), (" 30 ", 30), ("+3", 3), ("٣", 0), (99999, 3650), (float("nan"), 0)]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(server.normalize_retention_policy({"outputRetentionDays": value})["outputRetentionDays"], expected)
        # A 2.0.x file asked for startup cleanup; 2.1 runs it only once the user confirmed it for these limits.
        self.assertEqual(server.retention_policy_state({"cleanupOnStartup": True}), (server.DEFAULT_RETENTION_POLICY, True))
        confirmed = {"schemaVersion": 2, "outputRetentionDays": 30, "maxQueueRuns": 0, "cleanupOnStartup": True,
                     "startupCleanupConfirmedAt": "2026-12-01T10:00:00.000Z",
                     "startupCleanupConfirmedFor": {"outputRetentionDays": 30, "maxQueueRuns": 0}}
        self.assertEqual(server.retention_policy_state(confirmed), (confirmed, False))
        moved = {**confirmed, "outputRetentionDays": 7}
        self.assertEqual(server.retention_policy_state(moved)[0]["cleanupOnStartup"], False)

    def test_expired_runs_follow_days_and_count_limits(self):
        now = 1_000 * DAY
        runs = [server.RunFolder(f"queue_{age}", Path(f"/o/queue_{age}"), now - age * DAY) for age in (0, 5, 10, 40)]

        def expired(days, count):
            policy = {"outputRetentionDays": days, "maxQueueRuns": count}
            return [run.name for run in server.select_expired_runs(runs, policy, now)]

        self.assertEqual(expired(0, 0), [])
        self.assertEqual(expired(30, 0), ["queue_40"])
        self.assertEqual(expired(0, 2), ["queue_10", "queue_40"])
        self.assertEqual(expired(7, 3), ["queue_10", "queue_40"])
        self.assertEqual(expired(5, 0), ["queue_10", "queue_40"], "exactly the age limit is kept, like lib/retention.js")

    def test_policy_update_keeps_startup_cleanup_only_for_the_confirmed_limits(self):
        confirmed = {"schemaVersion": 2, "outputRetentionDays": 30, "maxQueueRuns": 5, "cleanupOnStartup": True,
                     "startupCleanupConfirmedAt": "2026-12-01T10:00:00.000Z",
                     "startupCleanupConfirmedFor": {"outputRetentionDays": 30, "maxQueueRuns": 5}}
        kept, error = server.prepare_retention_policy_update(confirmed, {"maxQueueRuns": 5, "cleanupOnStartup": True})
        self.assertIsNone(error)
        self.assertEqual(kept, confirmed)
        for limits in ({"maxQueueRuns": 2}, {"maxQueueRuns": 0}, {"outputRetentionDays": 60}):
            with self.subTest(limits=limits):
                self.assertEqual(
                    server.prepare_retention_policy_update(confirmed, {**limits, "cleanupOnStartup": True})[0], None
                )
                off, error = server.prepare_retention_policy_update(confirmed, limits)
                self.assertIsNone(error)
                self.assertEqual(
                    (off["cleanupOnStartup"], off["startupCleanupConfirmedAt"], off["startupCleanupConfirmedFor"]),
                    (False, None, None),
                )
        legacy, error = server.prepare_retention_policy_update({"cleanupOnStartup": True}, {"cleanupOnStartup": True})
        self.assertEqual((legacy, error is not None), (None, True), "an unconfirmed request is never turned on")

    def test_write_keeps_unknown_keys_and_leaves_no_temp_file(self):
        path = self.root / "retention-policy.json"
        raw = {"outputRetentionDays": 30, "futureKey": {"a": 1}}
        policy = server.normalize_retention_policy({"outputRetentionDays": 10})
        server.write_retention_policy(path, raw, policy)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["futureKey"], {"a": 1})
        self.assertEqual(saved["outputRetentionDays"], 10)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["retention-policy.json"])
        with self.assertRaisesRegex(server.ToolError, "does not exist"):
            server.write_retention_policy(self.root / "missing" / "retention-policy.json", {}, policy)


class RunFolderTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.outputs = self.root / "data" / "outputs"
        now = time.time()
        for name, age in (("queue_20250101_000000", 40), ("queue_20260101_000000", 1), ("single_20260102_000000_000", 3),
                          ("other_dir", 40)):
            run = self.outputs / name / "file_001"
            run.mkdir(parents=True)
            (run / "result.mmd").write_text("text", encoding="utf-8")
            os.utime(self.outputs / name, (now - age * DAY, now - age * DAY))
        (self.outputs / "queue_file.txt").write_text("x", encoding="utf-8")
        self.external = self.root / "external"
        self.external.mkdir()
        (self.external / "keep.txt").write_text("keep", encoding="utf-8")
        if SYMLINKS:
            os.symlink(self.external, self.outputs / "queue_link", target_is_directory=True)

    def test_listing_has_only_real_run_folders_newest_first(self):
        runs = server.list_run_folders(self.outputs)
        self.assertEqual([run.name for run in runs],
                         ["queue_20260101_000000", "single_20260102_000000_000", "queue_20250101_000000"])
        self.assertEqual([server.describe_run_folder(run)["kind"] for run in runs], ["queue", "single", "queue"])
        self.assertEqual(server.list_run_folders(self.root / "missing"), [])

    def test_name_validation(self):
        names, rejected = server.validate_run_folder_names(
            [
                "queue_20250101_000000",
                str(self.outputs / "queue_20250101_000000"),
                "single_20260102_000000_000",
                "queue_",
                "single_",
                "singles_x",
                "queue_../x",
                "../queue_x",
                str(self.root / "queue_elsewhere"),
                "queue_a b",
                "other_dir",
                "",
                None,
            ],
            self.outputs,
        )
        self.assertEqual(names, ["queue_20250101_000000", "single_20260102_000000_000"])
        self.assertEqual(len(rejected), 10)

    def test_plan_and_delete_only_named_real_folders(self):
        requested = ["queue_20250101_000000", "queue_link", "queue_file.txt", "queue_missing", "other_dir"]
        plan = server.plan_run_deletion(self.outputs, requested)
        planned, rejected = plan.planned, plan.rejected
        self.assertEqual([item["name"] for item in planned], ["queue_20250101_000000"])
        self.assertGreater(planned[0]["size_bytes"], 0)
        self.assertEqual(list(plan.fingerprints), ["queue_20250101_000000"])
        reasons = {item["name"]: item["reason"] for item in rejected}
        self.assertEqual(reasons["queue_missing"], "not found")
        self.assertIn("not a folder", reasons["queue_file.txt"])
        if SYMLINKS:
            self.assertIn("link", reasons["queue_link"])

        report = server.delete_run_folders(self.outputs, ["queue_20250101_000000", "queue_link", "queue_file.txt"])
        self.assertEqual([item["name"] for item in report["deleted"]], ["queue_20250101_000000"])
        self.assertFalse((self.outputs / "queue_20250101_000000").exists())
        self.assertTrue((self.outputs / "queue_20260101_000000").is_dir())
        self.assertTrue((self.outputs / "other_dir").is_dir())
        self.assertTrue((self.outputs / "queue_file.txt").is_file())
        self.assertTrue((self.external / "keep.txt").is_file())
        if SYMLINKS:
            self.assertTrue((self.outputs / "queue_link").is_symlink())

    def test_preview_never_deletes(self):
        policy = {"outputRetentionDays": 30, "maxQueueRuns": 0}
        preview = server.build_cleanup_preview(self.outputs, policy, "test", time.time())
        self.assertEqual([item["name"] for item in preview["candidates"]], ["queue_20250101_000000"])
        self.assertTrue((self.outputs / "queue_20250101_000000").is_dir())
        # The preview's id confirms exactly its candidates.
        plan = server.plan_run_deletion(self.outputs, ["queue_20250101_000000"])
        self.assertIsNone(server.confirmation_problem(preview["confirmation_id"], plan.fingerprints.values()))
        unlimited = server.build_cleanup_preview(self.outputs, {"outputRetentionDays": 0, "maxQueueRuns": 0}, "t", time.time())
        self.assertEqual(unlimited["candidates"], [])
        self.assertNotIn("confirmation_id", unlimited)

    def test_confirmation_id_covers_exactly_the_shown_folders_in_their_shown_state(self):
        both = server.plan_run_deletion(self.outputs, ["queue_20250101_000000", "queue_20260101_000000"])
        one = server.plan_run_deletion(self.outputs, ["queue_20260101_000000"])
        confirmation = both.confirmation_id
        self.assertIsNone(server.confirmation_problem(confirmation, both.fingerprints.values()))
        # The same folders named as paths and in another order: still the same list.
        again = server.plan_run_deletion(
            self.outputs, [str(self.outputs / "queue_20260101_000000"), "queue_20250101_000000"]
        )
        self.assertIsNone(server.confirmation_problem(confirmation, again.fingerprints.values()))
        # A subset, a forged, malformed, expired or future id: refused.
        self.assertIn("another list", server.confirmation_problem(confirmation, one.fingerprints.values()))
        forged = confirmation.split("-")[0] + "-" + "0" * 32
        self.assertIn("another list", server.confirmation_problem(forged, both.fingerprints.values()))
        for malformed in ("", "abc", "x-y", None, confirmation + "\u00e9", confirmation.split("-")[0] + "-\u00e9" * 32):
            with self.subTest(malformed=malformed):
                self.assertIsNotNone(server.confirmation_problem(malformed, both.fingerprints.values()))
        later = time.time() + server.CONFIRMATION_TTL_SECONDS + 5
        self.assertIn("older than", server.confirmation_problem(confirmation, both.fingerprints.values(), now=later))
        future = server.make_confirmation_id(both.fingerprints.values(), issued_at=time.time() + 3600)
        self.assertIsNotNone(server.confirmation_problem(future, both.fingerprints.values()))
        # A new file in a confirmed folder invalidates the id.
        (self.outputs / "queue_20250101_000000" / "file_001" / "late.txt").write_text("x", encoding="utf-8")
        changed = server.plan_run_deletion(self.outputs, ["queue_20250101_000000", "queue_20260101_000000"])
        self.assertIn("changed", server.confirmation_problem(confirmation, changed.fingerprints.values()))

    def test_delete_skips_folders_that_changed_since_the_confirmation(self):
        plan = server.plan_run_deletion(self.outputs, ["queue_20250101_000000", "queue_20260101_000000"])
        (self.outputs / "queue_20260101_000000" / "file_001" / "result.mmd").write_text("longer text", encoding="utf-8")
        report = server.delete_run_folders(self.outputs, list(plan.fingerprints), plan.fingerprints)
        self.assertEqual([item["name"] for item in report["deleted"]], ["queue_20250101_000000"])
        self.assertEqual(report["skipped"][0]["name"], "queue_20260101_000000")
        self.assertIn("changed", report["skipped"][0]["reason"])
        self.assertTrue((self.outputs / "queue_20260101_000000").is_dir())


class ExportDestinationTests(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.home = self.root / "home"
        self.downloads = self.home / "Downloads"
        self.downloads.mkdir(parents=True)
        (self.home / ".zshrc").write_text("rc", encoding="utf-8")
        self.app_dir = self.root / "data" / "diagnostics"
        self.app_dir.parent.mkdir()
        self.env = mock.patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def resolve(self, raw, overwrite=False):
        return server.resolve_export_destination(raw, overwrite, [self.downloads, self.app_dir], (self.app_dir,))

    def test_refuses_dangerous_destinations(self):
        cases = {
            "~/.zshrc": "must end in .json",
            "~/x.json": "only be saved inside",
            "diag.json": "absolute",
            "./~/diag.json": "absolute",
            "~": "only be saved inside",
            "~/Downloads/../.zshrc.json": "must not start with",
            "~/Downloads/missing/d.json": "does not exist",
            "~/Downloads/d.txt": "must end in .json",
        }
        if os.name == "posix":
            cases["~no-such-user-for-tests/d.json"] = "Cannot expand"
        for raw, fragment in cases.items():
            with self.subTest(raw=raw), self.assertRaisesRegex(server.ToolError, fragment):
                self.resolve(raw, overwrite=True)
        self.assertEqual((self.home / ".zshrc").read_text(encoding="utf-8"), "rc")
        self.assertFalse(Path("~").exists())

    def test_accepts_files_and_folders_inside_the_allowed_roots(self):
        self.assertEqual(self.resolve("~/Downloads/d.json"), self.downloads.resolve() / "d.json")
        generated = self.resolve("~/Downloads")
        self.assertEqual(generated.parent, self.downloads.resolve())
        self.assertRegex(generated.name, r"^deepseek-ocr-diagnostics-\d{8}-\d{6}\.json$")

    def test_existing_files_need_overwrite_and_links_are_refused(self):
        (self.downloads / "d.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(server.ToolError, "already exists"):
            self.resolve("~/Downloads/d.json")
        self.assertEqual(self.resolve("~/Downloads/d.json", overwrite=True), self.downloads.resolve() / "d.json")
        if SYMLINKS:
            os.symlink(self.home / ".zshrc", self.downloads / "evil.json")
            with self.assertRaisesRegex(server.ToolError, "not a regular file"):
                self.resolve("~/Downloads/evil.json", overwrite=True)

    def test_only_the_app_diagnostics_folder_is_created(self):
        with self.assertRaisesRegex(server.ToolError, "must end in .json"):
            self.resolve(str(self.app_dir / ".hidden"))
        self.assertFalse(self.app_dir.exists(), "a refused name creates nothing")
        self.assertEqual(self.resolve(str(self.app_dir / "d.json")), self.app_dir.resolve() / "d.json")
        self.assertTrue(self.app_dir.is_dir())
        with self.assertRaisesRegex(server.ToolError, "does not exist"):
            self.resolve(str(self.downloads / "new-folder" / "d.json"))
        self.assertFalse((self.downloads / "new-folder").exists())

    def test_write_export_never_follows_links(self):
        destination = self.downloads / "d.json"
        server.write_export(destination, b"{}", overwrite=False)
        with self.assertRaisesRegex(server.ToolError, "already exists"):
            server.write_export(destination, b"{}", overwrite=False)
        server.write_export(destination, b'{"a": 1}', overwrite=True)
        self.assertEqual(destination.read_bytes(), b'{"a": 1}')
        self.assertEqual(sorted(p.name for p in self.downloads.iterdir()), ["d.json"])

    def test_progress_messages_are_short_status_lines(self):
        message = server.format_progress_message({"status": "processing", "message": "Page 2/3", "progress_percent": 50.5})
        self.assertEqual(message, "processing: Page 2/3 (50%)")


def backend_combine_pdf_results():
    """combine_page_texts from backend/ocr_postprocess.py (what the queue saves for a PDF), without importing the backend."""
    source = (PROJECT_ROOT / "backend" / "ocr_postprocess.py").read_text(encoding="utf-8")
    body = [
        item for item in ast.parse(source).body
        if (isinstance(item, ast.FunctionDef) and item.name == "combine_page_texts")
        or (isinstance(item, ast.Assign) and any(getattr(t, "id", None) == "DOCUMENT_PROMPT_TYPE" for t in item.targets))
    ]
    if len(body) != 2:
        raise AssertionError("backend/ocr_postprocess.py no longer defines combine_page_texts and DOCUMENT_PROMPT_TYPE")
    namespace: dict = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "ocr_postprocess.py", "exec"), namespace)  # noqa: S102
    return namespace["combine_page_texts"]


class PageTextTests(TempDirTestCase):
    """include_page_texts splits the text the queue saved with the backend's own combine_page_texts."""

    PAGES = ["First page.\n\n## Not a page marker\n\nMore.", "", "Third\n--- Page 4 ---inline", "  Last  "]

    def test_split_undoes_the_backend_combination(self):
        combine = backend_combine_pdf_results()
        for prompt_type in ("document", "free", "ocr"):
            for labels in ([1, 2, 3, 4], [2, 9, 10, 11], [1, 10, 11, 100]):
                with self.subTest(prompt_type=prompt_type, labels=labels):
                    text = combine(self.PAGES, prompt_type, page_labels=labels)
                    split = server.split_pdf_text(text, labels, prompt_type)
                    cleaned = [page.strip() for page in self.PAGES]
                    if prompt_type == "document":
                        cleaned = [page or "(No text extracted)" for page in cleaned]
                    self.assertEqual(split, cleaned)

    def test_ambiguous_or_foreign_text_is_not_split(self):
        combine = backend_combine_pdf_results()
        fooled = combine(["one\n\n## Page 2\n\nfake", "two"], "document", page_labels=[1, 2])
        self.assertIsNone(server.split_pdf_text(fooled, [1, 2], "document"))
        plain = combine(["a", "b"], "document", page_labels=[1, 2])
        self.assertIsNone(server.split_pdf_text(plain, [1, 3], "document"))
        self.assertIsNone(server.split_pdf_text(plain, [2, 1], "document"))
        self.assertIsNone(server.split_pdf_text(plain, [1, 2], "free"))
        self.assertIsNone(server.split_pdf_text("no markers", [1], "document"))
        self.assertIsNone(server.split_pdf_text(plain, None, "document"))
        self.assertEqual(server.split_pdf_text("## Page 1\n\nx", [1], "document"), ["x"])
        self.assertIsNone(server.split_pdf_text("## Page 10\n\nx", [1], "document"))

    def write_result(self, pages, labels, prompt_type="document"):
        folder = self.root / "queue_1" / "file_001_doc"
        folder.mkdir(parents=True)
        text = backend_combine_pdf_results()(pages, prompt_type, page_labels=labels)
        (folder / ("result.mmd" if prompt_type == "document" else "result.txt")).write_text(text, encoding="utf-8")
        meta = {"page_count": len(pages), "page_labels": labels, "prompt_type": prompt_type}
        (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        return str(folder), text

    def test_read_queue_result_returns_the_text_once(self):
        folder, text = self.write_result(["alpha", "beta"], [3, 4])
        combined = server.read_queue_result(folder, 1000)
        self.assertEqual(combined["text"], text)
        self.assertNotIn("page_texts", combined)
        per_page = server.read_queue_result(folder, 1000, include_page_texts=True)
        self.assertNotIn("text", per_page)
        self.assertEqual(per_page["page_texts"], [{"page": 3, "text": "alpha"}, {"page": 4, "text": "beta"}])
        self.assertFalse(per_page["inline_text_truncated"])
        self.assertEqual(per_page["text_chars"], len(text))
        cut = server.read_queue_result(folder, 7, include_page_texts=True)
        self.assertEqual(cut["page_texts"], [{"page": 3, "text": "alpha"}, {"page": 4, "text": "be"}])
        self.assertTrue(cut["inline_text_truncated"])
        cut = server.read_queue_result(folder, 5, include_page_texts=True)
        self.assertEqual(cut["page_texts"], [{"page": 3, "text": "alpha"}])
        self.assertTrue(cut["inline_text_truncated"])

    def test_unsplittable_text_falls_back_to_one_text(self):
        folder, text = self.write_result(["one\n\n## Page 2\n\nfake", "two"], [1, 2])
        result = server.read_queue_result(folder, 1000, include_page_texts=True)
        self.assertEqual(result["text"], text)
        self.assertIn("page markers", result["page_texts_unavailable"])


KEY = bytes([7]) * 16
FILE_ID = r"<file:[0-9a-f]{8}>"


class DiagnosticsPrivacyTests(TempDirTestCase):
    """The rules of lib/diagnostics-privacy.js (its unit tests, ported) plus the bundle built from them."""

    def redactor(self, **options):
        return server.Redactor(key=options.pop("key", KEY), **options)

    def test_known_names_and_their_stems_share_one_stable_id(self):
        redactor = self.redactor(file_names=["/Users/alice/Documents/Q3 Board Deck.pdf"])
        line = redactor.text(
            "Processing [1/1] Q3 Board Deck.pdf (page 2/3) -> outputs/queue_1/file_001_Q3 Board Deck/result.md"
        )
        self.assertNotIn("Board Deck", line)
        ids = re.findall(FILE_ID, line)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], ids[1])
        self.assertRegex(line, rf"^Processing \[1/1\] {FILE_ID}\.pdf \(page 2/3\)")
        self.assertRegex(line, rf"file_001_{FILE_ID}/result\.md$")
        self.assertIn(ids[0], redactor.text("Q3 Board Deck.pdf"))

    def test_ids_differ_per_bundle_key(self):
        first = self.redactor(file_names=["scan.pdf"], key=bytes([1]) * 16).text("scan.pdf")
        second = self.redactor(file_names=["scan.pdf"], key=bytes([2]) * 16).text("scan.pdf")
        self.assertNotEqual(first, second)

    def test_other_image_and_pdf_names_are_hashed_with_a_lower_case_extension(self):
        redactor = self.redactor()
        self.assertRegex(
            redactor.text("opened IMG_0042.JPG and tax-return_2025.pdf"), rf"^opened {FILE_ID}\.jpg and {FILE_ID}\.pdf$"
        )
        self.assertRegex(redactor.text('"filename": "contract.TIFF"'), rf'^"filename": "{FILE_ID}\.tiff"$')

    def test_code_versions_and_look_alikes_stay(self):
        redactor = self.redactor(file_names=["a.png"])
        for text in ("torch 2.6.0 with mps", "module.pdfx", "cache.json", "a stands alone", "the png format"):
            with self.subTest(text=text):
                self.assertEqual(redactor.text(text), text)
        self.assertRegex(redactor.text("a.png"), rf"^{FILE_ID}\.png$")
        self.assertEqual(self.redactor(file_names=["ab.png", "2024.pdf"]).text("ab 2024"), "ab 2024")
        self.assertRegex(self.redactor(file_names=["file.png", "file"]).text("file.png"), rf"^{FILE_ID}\.png$")

    def test_output_folders_named_after_unknown_documents_are_hashed(self):
        # Beyond lib/diagnostics-privacy.js: the backend logs file_NNN_<document name> folders.
        line = self.redactor().text("Completed: <file:1234abcd>.pdf -> /d/outputs/queue_1/file_007_Divorce Settlement")
        self.assertNotIn("Divorce", line)
        self.assertRegex(line, rf"queue_1/file_007_{FILE_ID}$")
        self.assertEqual(self.redactor().text("profile_001_x and file_ids"), "profile_001_x and file_ids")

    def test_home_folder(self):
        mac = self.redactor(home_dir="/Users/alice", system="darwin")
        self.assertEqual(mac.text("data at /Users/alice/Library/x"), "data at ~/Library/x")
        self.assertEqual(mac.text('"/users/ALICE"'), '"~"')
        self.assertEqual(mac.text("/Users/alice2/x"), "/Users/alice2/x")
        self.assertEqual(mac.text("/Users/alice"), "~")
        self.assertEqual(mac.text("/Users/alice\n"), "~\n")
        linux = self.redactor(home_dir="/home/alice", system="linux")
        self.assertEqual(linux.text("/home/alice/.cache"), "~/.cache")
        self.assertEqual(linux.text("/home/ALICE/.cache"), "/home/ALICE/.cache")
        windows = self.redactor(home_dir="C:\\Users\\Alice", system="win32")
        self.assertEqual(windows.text("C:\\Users\\Alice\\AppData\\Local"), "~\\AppData\\Local")
        self.assertEqual(windows.text("c:/users/alice/Desktop"), "~/Desktop")
        self.assertEqual(windows.text('{"path": "C:\\\\Users\\\\Alice\\\\Desktop"}'), '{"path": "~\\\\Desktop"}')

    def test_secrets_and_nested_values(self):
        token = "f" * 64
        redactor = self.redactor(secret_values=[token, "short", None], home_dir="/home/alice", system="linux",
                                 file_names=["memo.pdf"])
        self.assertEqual(redactor.text(f"header {token}!"), "header <redacted>!")
        self.assertEqual(redactor.text("short"), "short")
        result = redactor.value({"paths": ["/home/alice/memo.pdf", 42, None, True], "nested": {"file": "memo.pdf", "n": 3}})
        self.assertRegex(result["paths"][0], rf"^~/{FILE_ID}\.pdf$")
        self.assertEqual(result["paths"][1:], [42, None, True])
        self.assertRegex(result["nested"]["file"], rf"^{FILE_ID}\.pdf$")
        self.assertEqual(result["nested"]["n"], 3)

    def test_sanitize_drops_the_log_tail_and_document_content(self):
        sanitized = server.sanitize_backend_diagnostics({
            "model": {"loaded": True},
            "progress": {"status": "processing", "raw_token_stream": "Dear Mr. Smith",
                         "current_page_image": "/tmp/page_1.png", "chars_generated": 14},
            "queue": {"items": [{"filename": "memo.pdf", "result": "Dear Mr. Smith", "page_texts": ["a"]},
                                {"filename": "x.pdf", "result": ""}]},
            "logs_tail": ["secret line"],
        })
        marker = server.OMITTED_MARKER
        self.assertEqual(sanitized, {
            "model": {"loaded": True},
            "progress": {"status": "processing", "raw_token_stream": marker, "current_page_image": marker,
                         "chars_generated": 14},
            "queue": {"items": [{"filename": "memo.pdf", "result": marker, "page_texts": marker},
                                {"filename": "x.pdf", "result": ""}]},
        })
        self.assertEqual(
            list(server.collect_file_names({"queue": {"items": [{"filename": "a.pdf"}], "current_file": {
                "filename": "b.png", "image_path": "/tmp/p/page_1.png"}}, "progress": {"message": "c.pdf"}})),
            ["a.pdf", "b.png", "/tmp/p/page_1.png"],
        )

    def test_bundle_has_no_document_names_text_home_path_or_token(self):
        home = self.root / "home"
        data_dir = home / "Library" / "Application Support" / "deepseek-ocr-client" / "ocr-data"
        token = "a1" * 32
        target = server.BackendTarget("http://127.0.0.1:1", token, str(home / "backend.json"), home / "backend.json",
                                      data_dir=data_dir)
        server.remember_document_names([self.root / "in" / "old-patient-123-labs.png"])
        payload = {
            "runtime": {"platform": "macOS-15-arm64"},
            "cache": {"cache_dir": str(data_dir), "output_dir": str(data_dir / "outputs")},
            "queue": {
                "items": [{"id": 1, "filename": "divorce-settlement.pdf", "status": "processing"}],
                "current_file": {"id": 1, "filename": "divorce-settlement.pdf",
                                 "image_path": str(data_dir / "tmp" / "queue_pdf_pages_x" / "page_1.png")},
            },
            "progress": {"status": "processing", "message": "[1/1] divorce-settlement.pdf (page 1, 1/3)",
                         "raw_token_stream": "Petitioner John Doe", "current_page_image": "/tmp/page_1.png"},
            "logs_tail": [
                "Queued divorce-settlement.pdf",
                f"✓ Completed: old-patient-123-labs.png -> {data_dir}/outputs/queue_1/file_001_old-patient-123-labs",
                f"token {token}",
            ],
        }
        with mock.patch.object(server.Path, "home", return_value=home):
            bundle = server.build_diagnostics_bundle(payload, target, dict(server.DEFAULT_RETENTION_POLICY), True)
            without_logs = server.build_diagnostics_bundle(payload, target, {}, False)
        text = json.dumps(bundle, ensure_ascii=False)
        for secret in ("divorce-settlement", "patient-123-labs", "Petitioner", str(home), token):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, text)
        self.assertEqual(len(bundle["backend_logs"]), 3)
        self.assertIn("~/Library/Application Support", bundle["mcp_server"]["data_dir"])
        self.assertEqual(bundle["backend"]["progress"]["current_page_image"], server.OMITTED_MARKER)
        self.assertNotIn("logs_tail", bundle["backend"])
        self.assertNotIn("backend_logs", without_logs)
        self.assertFalse(without_logs["logs_included"])


class QueueRunTrackingTests(TempDirTestCase):
    def run_done(self, **changes):
        values = {
            "run_id": "r1",
            "started_at": "t",
            "state": "completed",
            "response": {"queue_folder": "/d/outputs/queue_1", "results": [
                {"id": 3, "filename": "c.png", "status": "completed", "output_dir": "/d/outputs/queue_1/file_003_c"},
                {"id": 4, "filename": "d.png", "status": "failed", "error": "bad"},
            ]},
            "done_before": frozenset({1, 2}),
        }
        values.update(changes)
        return server.QueueRun(**values)

    @staticmethod
    def queue(*items, processing=False):
        return {"is_processing": processing, "items": [{"id": i, "status": s} for i, s in items]}

    def test_the_queue_as_this_run_left_it_is_not_a_later_run(self):
        run = self.run_done()
        server.note_queue_state(self.queue((1, "completed"), (2, "failed"), (3, "completed"), (4, "failed"), (5, "pending")), run)
        self.assertFalse(run.superseded)

    def test_later_runs_are_noticed(self):
        cases = {
            "processing after the run": self.queue((3, "completed"), processing=True),
            "a new item finished": self.queue((3, "completed"), (5, "completed")),
            "a failed item retried and run again": self.queue((3, "completed"), (4, "completed")),
        }
        for label, queue_state in cases.items():
            with self.subTest(label):
                run = self.run_done()
                server.note_queue_state(queue_state, run)
                self.assertTrue(run.superseded)

    def test_running_and_failed_runs(self):
        running = self.run_done(state="running", response=None)
        server.note_queue_state(self.queue((9, "completed"), processing=True), running)
        self.assertFalse(running.superseded, "the queue processing is this run")
        failed = self.run_done(state="failed", response=None)
        server.note_queue_state(self.queue((9, "completed")), failed)
        self.assertFalse(failed.superseded, "a failed run's own partial work is not a later run")
        server.note_queue_state(self.queue(processing=True), failed)
        self.assertTrue(failed.superseded)

    def test_completion_reports_the_own_run_or_says_a_later_run_replaced_it(self):
        own = asyncio.run(server._completion_result(self.queue((3, "completed"), (4, "failed")), {}, self.run_done()))
        self.assertEqual(own["status"], "completed")
        self.assertTrue(own["last_run_started_here"])
        self.assertEqual(own["queue_folder"], "/d/outputs/queue_1")

        failed_run = self.run_done(state="failed", response=None, error="Model loading failed")
        failed = asyncio.run(server._completion_result(self.queue(), {}, failed_run))
        self.assertEqual(failed["status"], "failed")

        later = asyncio.run(server._completion_result(self.queue((3, "completed"), (5, "completed")), {}, self.run_done()))
        self.assertEqual(later["status"], "completed")
        self.assertFalse(later["last_run_started_here"])
        self.assertNotIn("queue_folder", later, "the earlier run's folder is not this run's result")
        self.assertIn("outputs_list_runs", later["message"])
        self.assertTrue(later["last_mcp_run"]["superseded_by_later_run"])

        replaced_failure = self.run_done(state="failed", response=None, error="busy", superseded=True)
        self.assertEqual(asyncio.run(server._completion_result(self.queue(), {}, replaced_failure))["status"], "completed")


@unittest.skipIf(server is None, "mcp and httpx are not installed")
class JobLockTests(unittest.TestCase):
    def test_a_second_job_is_refused_while_one_is_being_started(self):
        async def scenario():
            async with server._exclusive_job():
                with self.assertRaisesRegex(server.ToolError, "already starting or running"):
                    async with server._exclusive_job():
                        self.fail("a second job started")
            async with server._exclusive_job():  # released again
                pass

        asyncio.run(scenario())
        self.assertFalse(server._job_lock.locked())


@unittest.skipIf(server is None, "mcp and httpx are not installed")
class ToolRegistryTests(unittest.TestCase):
    def test_tools_and_annotations(self):
        tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}
        self.assertEqual(len(tools), 18)
        read_only = {name for name, tool in tools.items() if tool.annotations.readOnlyHint}
        destructive = {name for name, tool in tools.items() if tool.annotations.destructiveHint}
        self.assertEqual(
            read_only,
            {"queue_wait_for_completion", "queue_status", "backend_status", "outputs_list_runs", "retention_cleanup_preview"},
        )
        self.assertEqual(destructive, {"queue_clear", "queue_remove_item", "retention_cleanup_run", "diagnostics_export"})
        self.assertTrue(all(tool.annotations.title for tool in tools.values()))
        cleanup = tools["retention_cleanup_run"].inputSchema["properties"]
        self.assertFalse(cleanup["confirm"]["default"])
        policy = tools["retention_policy_update"].inputSchema["properties"]
        self.assertNotIn("download_cache_retention_days", policy)
        self.assertEqual(cleanup["confirmation_id"]["default"], "")
        self.assertTrue(tools["diagnostics_export"].inputSchema["properties"]["include_logs"]["default"])
        ocr = tools["ocr_process_file"].inputSchema["properties"]
        self.assertFalse(ocr["include_page_texts"]["default"])
        self.assertFalse(ocr["include_raw_tokens"]["default"])
        for name in ("base_size", "image_size", "crop_mode"):
            with self.subTest(argument=name):
                self.assertIn("Apple Silicon ignores it", ocr[name]["description"])

    def test_presets_use_deepseek_ocr2_sizes(self):
        for name, preset in server.QUALITY_PRESETS.items():
            with self.subTest(preset=name):
                self.assertEqual((preset["base_size"], preset["image_size"]), (1024, 768))
        self.assertFalse(server.QUALITY_PRESETS["fast"]["crop_mode"])
        self.assertTrue(server.QUALITY_PRESETS["balanced"]["crop_mode"])
        # crop_mode only matters on the NVIDIA runtime; the prompts must not promise more.
        for text in (server.ocr_single_file("/x.pdf", "fast"), server.ocr_batch_folder("/x", "fast")):
            self.assertIn("Apple Silicon", text)


if __name__ == "__main__":
    unittest.main()
