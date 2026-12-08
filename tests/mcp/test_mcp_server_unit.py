"""Unit tests for backend/mcp_server.py helpers: discovery, inputs, retention, deletion, diagnostics.

Needs mcp>=1.25,<2 and httpx (requirements.txt); skipped without them.
Run: python -m unittest discover -s tests/mcp
"""
import asyncio
import importlib.util
import json
import os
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

try:
    import httpx  # noqa: F401
    import mcp  # noqa: F401
except ImportError:  # pragma: no cover - depends on the interpreter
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
            {"outputRetentionDays": 12, "maxQueueRuns": 1000, "downloadCacheRetentionDays": 0, "cleanupOnStartup": False},
        )
        cases = [(True, 0), ("abc", 0), (None, 0), (7.9, 7), (" 30 ", 30), ("+3", 3), ("٣", 0), (99999, 3650), (float("nan"), 0)]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(server.normalize_retention_policy({"outputRetentionDays": value})["outputRetentionDays"], expected)
        self.assertTrue(server.normalize_retention_policy({"cleanupOnStartup": True})["cleanupOnStartup"])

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

    def test_policy_tightens(self):
        policy = lambda days, runs: {"outputRetentionDays": days, "maxQueueRuns": runs}  # noqa: E731
        self.assertTrue(server.policy_tightens(policy(0, 0), policy(30, 0)))
        self.assertTrue(server.policy_tightens(policy(30, 10), policy(30, 5)))
        self.assertFalse(server.policy_tightens(policy(30, 10), policy(0, 10)))
        self.assertFalse(server.policy_tightens(policy(30, 10), policy(60, 20)))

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
        for name, age in (("queue_20250101_000000", 40), ("queue_20260101_000000", 1), ("other_dir", 40)):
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

    def test_listing_has_only_real_queue_folders_newest_first(self):
        runs = server.list_queue_runs(self.outputs)
        self.assertEqual([run.name for run in runs], ["queue_20260101_000000", "queue_20250101_000000"])
        self.assertEqual(server.list_queue_runs(self.root / "missing"), [])

    def test_name_validation(self):
        names, rejected = server.validate_run_folder_names(
            [
                "queue_20250101_000000",
                str(self.outputs / "queue_20250101_000000"),
                "queue_",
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
        self.assertEqual(names, ["queue_20250101_000000"])
        self.assertEqual(len(rejected), 8)

    def test_plan_and_delete_only_named_real_folders(self):
        requested = ["queue_20250101_000000", "queue_link", "queue_file.txt", "queue_missing", "other_dir"]
        planned, rejected = server.plan_run_deletion(self.outputs, requested)
        self.assertEqual([item["name"] for item in planned], ["queue_20250101_000000"])
        self.assertGreater(planned[0]["size_bytes"], 0)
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
        unlimited = server.build_cleanup_preview(self.outputs, {"outputRetentionDays": 0, "maxQueueRuns": 0}, "t", time.time())
        self.assertEqual(unlimited["candidates"], [])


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

    def test_document_text_is_removed_from_diagnostics(self):
        cleaned = server.strip_document_text({"progress": {"status": "processing", "raw_token_stream": "secret text"}})
        self.assertNotIn("secret text", json.dumps(cleaned))
        self.assertIn("11 characters", cleaned["progress"]["raw_token_stream"])
        message = server.format_progress_message({"status": "processing", "message": "Page 2/3", "progress_percent": 50.5})
        self.assertEqual(message, "processing: Page 2/3 (50%)")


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

    def test_presets_use_deepseek_ocr2_sizes(self):
        for name, preset in server.QUALITY_PRESETS.items():
            with self.subTest(preset=name):
                self.assertEqual((preset["base_size"], preset["image_size"]), (1024, 768))
        self.assertFalse(server.QUALITY_PRESETS["fast"]["crop_mode"])
        self.assertTrue(server.QUALITY_PRESETS["balanced"]["crop_mode"])


if __name__ == "__main__":
    unittest.main()
