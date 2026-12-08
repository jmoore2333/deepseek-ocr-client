"""Checks on the MCP configs, the Claude Code plugin and the MCP docs (standard library only).

Run: python -m unittest discover -s tests/mcp
"""
import json
import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER = PROJECT_ROOT / "backend" / "mcp_server.py"
PLUGIN = PROJECT_ROOT / "mcp-plugin"
PLUGIN_SERVER = PLUGIN / "server" / "mcp_server.py"
DOCS = PROJECT_ROOT / "docs" / "mcp-server.md"
MCP_CONFIGS = (PROJECT_ROOT / ".mcp.json", PLUGIN / ".mcp.json")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PluginTests(unittest.TestCase):
    def test_plugin_server_is_an_exact_copy(self):
        self.assertEqual(
            SERVER.read_bytes(),
            PLUGIN_SERVER.read_bytes(),
            "mcp-plugin/server/mcp_server.py differs from backend/mcp_server.py; "
            "copy it: cp backend/mcp_server.py mcp-plugin/server/mcp_server.py",
        )

    def test_manifest_does_not_point_outside_the_plugin(self):
        manifest = load_json(PLUGIN / ".claude-plugin" / "plugin.json")
        self.assertEqual(manifest["name"], "deepseek-ocr")
        self.assertNotIn("..", json.dumps(manifest))
        self.assertNotIn("mcpServers", manifest, "the plugin uses the default .mcp.json at its root")

    def test_plugin_server_runs_from_the_plugin_folder(self):
        server = load_json(PLUGIN / ".mcp.json")["mcpServers"]["deepseek-ocr"]
        self.assertEqual(server["command"], "uv")
        self.assertEqual(server["args"], ["run", "--quiet", "--script", "${CLAUDE_PLUGIN_ROOT}/server/mcp_server.py"])
        self.assertNotIn("..", json.dumps(server))

    def test_marketplace_lists_this_plugin(self):
        marketplace = load_json(PLUGIN / ".claude-plugin" / "marketplace.json")
        self.assertEqual([plugin["name"] for plugin in marketplace["plugins"]], ["deepseek-ocr"])
        self.assertEqual(marketplace["plugins"][0]["source"], "./")

    def test_skills_match_the_server(self):
        skills = sorted((PLUGIN / "skills").glob("*/SKILL.md"))
        self.assertEqual([path.parent.name for path in skills], ["ocr-batch-folder", "ocr-single-file", "system-check"])
        for path in skills:
            text = path.read_text(encoding="utf-8")
            with self.subTest(skill=path.parent.name):
                self.assertTrue(text.startswith("---\nname: "), "SKILL.md needs front matter")
                self.assertNotRegex(text, r"\.tiff?`", "TIFF is not supported")
                self.assertNotRegex(text, r"base_size=(512|2048)", "DeepSeek-OCR-2 uses 1024/768")
                self.assertNotIn("127.0.0.1:5000", text)


class ConfigTests(unittest.TestCase):
    def test_no_fixed_port_or_url_in_mcp_configs(self):
        for path in MCP_CONFIGS:
            text = path.read_text(encoding="utf-8")
            with self.subTest(config=str(path.relative_to(PROJECT_ROOT))):
                self.assertNotIn("DEEPSEEK_OCR_URL", text)
                self.assertNotIn(":5000", text)
                self.assertNotIn("venv/bin", text, "./venv belongs to start.py")
                load_json(path)

    def test_repo_config_uses_the_script_launcher(self):
        server = load_json(PROJECT_ROOT / ".mcp.json")["mcpServers"]["deepseek-ocr"]
        self.assertEqual(server["args"], ["run", "--quiet", "--script", "backend/mcp_server.py"])

    def test_legacy_claude_config_is_gone(self):
        self.assertFalse((PROJECT_ROOT / ".claude" / "mcp_servers.json").exists())

    def test_inline_script_metadata_pins_mcp(self):
        header = re.search(r"^# /// script\n(.*?)^# ///$", SERVER.read_text(encoding="utf-8"), re.S | re.M)
        self.assertIsNotNone(header, "PEP 723 header missing; 'uv run --script' needs it")
        self.assertIn('"mcp>=1.25,<2"', header.group(1))
        self.assertIn('"httpx', header.group(1))


class DocsTests(unittest.TestCase):
    def setUp(self):
        self.text = DOCS.read_text(encoding="utf-8")

    def test_docs_state_the_supported_mcp_range(self):
        self.assertTrue("mcp>=1.25,<2" in self.text, "docs must state mcp>=1.25,<2")
        self.assertFalse("mcp[cli]>=1.0.0" in self.text, "docs still name the old mcp range")

    def test_docs_do_not_describe_the_old_setup(self):
        code_blocks = "\n".join(re.findall(r"^```[a-z]*\n(.*?)^```", self.text, re.S | re.M))
        self.assertIn("claude plugin marketplace add", code_blocks)
        for stale in ("DEEPSEEK_OCR_URL", ":5000", "claude plugin install --path", "uv venv venv"):
            self.assertFalse(stale in code_blocks, f"a setup example in the docs still uses {stale!r}")

    def test_docs_cover_every_tool(self):
        registered = re.findall(r"^@mcp\.tool\(.*\)\nasync def (\w+)\(", SERVER.read_text(encoding="utf-8"), re.M)
        self.assertEqual(len(registered), 18)
        for name in registered:
            with self.subTest(tool=name):
                self.assertTrue(f"`{name}`" in self.text, f"docs/mcp-server.md does not describe {name}")


if __name__ == "__main__":
    unittest.main()
