# DeepSeek OCR plugin for Claude Code

Lets Claude Code control the DeepSeek OCR desktop app: OCR images and PDFs,
run the batch queue, check status, and manage saved results. The app must be
running; the plugin finds it through the app's discovery file, so no port or
token needs to be configured.

Requirements:

- the DeepSeek OCR app, version 2.1.0 or later, running;
- [uv](https://docs.astral.sh/uv/) on your PATH. The plugin starts its MCP
  server with `uv run --script`, which installs the server's two dependencies
  (`mcp>=1.25,<2` and `httpx>=0.27,<1`) into uv's cache on first start;
- this folder. It is not part of the installed app. The marketplace install
  below fetches it from the repository,
  <https://github.com/jmoore2333/deepseek-ocr-client>; for the other ways, get
  it with `git clone` or as a ZIP download (**Code > Download ZIP** on GitHub).

```bash
git clone https://github.com/jmoore2333/deepseek-ocr-client
```

Try it for one session:

```bash
claude --plugin-dir /path/to/deepseek-ocr-client/mcp-plugin
```

Install it permanently from the repository's marketplace on GitHub:

```bash
claude plugin marketplace add jmoore2333/deepseek-ocr-client
claude plugin install deepseek-ocr@deepseek-ocr-client
```

Or from your copy of the folder (it contains a local marketplace):

```bash
claude plugin marketplace add /path/to/deepseek-ocr-client/mcp-plugin
claude plugin install deepseek-ocr@deepseek-ocr-local
```

The plugin adds the `deepseek-ocr` MCP server and three skills: OCR of one
file (`ocr-single-file`), OCR of a folder through the queue
(`ocr-batch-folder`) and a status check (`system-check`).

`server/mcp_server.py` is a copy of `backend/mcp_server.py` from the app's
repository, so the plugin works when Claude Code copies it into its plugin
cache. Keep the two identical: `tests/mcp` fails when they differ.

Without uv, register the server that ships inside the installed app with the
app's own Python instead, as
[docs/mcp-server.md](https://github.com/jmoore2333/deepseek-ocr-client/blob/main/docs/mcp-server.md)
describes.

Results are never deleted unless the user confirmed the exact list:
`retention_cleanup_run` needs the run folder names, `confirm=true` and the
`confirmation_id` of the list that was shown.
