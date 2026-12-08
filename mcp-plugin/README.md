# DeepSeek OCR plugin for Claude Code

Lets Claude Code control the DeepSeek OCR desktop app: OCR images and PDFs,
run the batch queue, check status, and manage saved results. The app must be
running; the plugin finds it through the app's discovery file, so no port or
token needs to be configured.

Requirements:

- the DeepSeek OCR app, version 2.1.0 or later, running;
- [uv](https://docs.astral.sh/uv/) on your PATH. The plugin starts its MCP
  server with `uv run --script`, which installs the server's two dependencies
  (`mcp>=1.25,<2` and `httpx`) into uv's cache on first start.

Try it for one session:

```bash
claude --plugin-dir /path/to/mcp-plugin
```

Install it permanently from this folder (it contains a local marketplace):

```bash
claude plugin marketplace add /path/to/mcp-plugin
claude plugin install deepseek-ocr@deepseek-ocr-local
```

`server/mcp_server.py` is a copy of `backend/mcp_server.py` from the app's
repository, so the plugin works when Claude Code copies it into its plugin
cache. Keep the two identical: `tests/mcp` fails when they differ.

Full documentation, including setups without uv: `docs/mcp-server.md` in the
repository.
