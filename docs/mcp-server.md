# DeepSeek OCR MCP server

The MCP (Model Context Protocol) server lets an AI client such as Claude Code or
Codex use the DeepSeek OCR desktop app: OCR images and PDFs, run the batch
queue, check status, list and clean up saved results, and export diagnostics.

It is one Python file, `backend/mcp_server.py`, which the client starts over
stdio. It does not run OCR itself: it talks to the backend of the running app.

```text
MCP client (Claude Code, Codex, ...)
        │ stdio
        ▼
backend/mcp_server.py ── reads the app's discovery file (URL, token, data folder)
        │ HTTP on 127.0.0.1, X-DeepSeek-Token header
        ▼
Backend of the running DeepSeek OCR app (backend/ocr_server.py)
```

## Requirements

- The DeepSeek OCR app, version 2.1.0 or later, **running**. The server works
  only while the app is open.
- One way to run the server, any of:
  - [uv](https://docs.astral.sh/uv/) (recommended). `uv run --script` reads
    the dependencies from the header of `mcp_server.py` and installs them into
    uv's cache on first start.
  - The app's own Python environment, which the app creates on first start and
    which already contains `mcp` and `httpx`.
  - Any Python 3.10 or later with `mcp>=1.25,<2` and `httpx>=0.27,<1`.

## How the server finds the app

There is no fixed port. Each time the app starts its backend, the backend picks
a free port and a new API token and writes them to a **discovery file**,
`backend.json` in the app's settings folder:

| OS | Discovery file |
|---|---|
| macOS | `~/Library/Application Support/deepseek-ocr-client/backend.json` |
| Windows | `%APPDATA%\deepseek-ocr-client\backend.json` |
| Linux | `${XDG_CONFIG_HOME:-~/.config}/deepseek-ocr-client/backend.json` |

The server reads the URL, token and data folder from that file for every call,
so it keeps working when the app restarts on another port. It only connects to
`http://127.0.0.1` (or `localhost`/`::1`) addresses.

Overrides, for development and tests:

| Variable | Effect |
|---|---|
| `DEEPSEEK_OCR_DISCOVERY_FILE` | Read this discovery file instead (for an app started with another `--user-data-dir`). |
| `DEEPSEEK_OCR_URL` and `DEEPSEEK_OCR_API_TOKEN` | Both set: skip the discovery file and use this backend. |
| `DEEPSEEK_OCR_DATA_DIR` | With the two above: the app's data folder, needed by the results tools. |

`DEEPSEEK_OCR_URL` alone is ignored, so an old configuration that still sets
`DEEPSEEK_OCR_URL=http://127.0.0.1:5000` keeps working through the discovery
file. Remove it anyway.

## Setup for app users

You do not need the source code. Pick one of the following.

### Claude Code plugin (needs uv)

The repository folder `mcp-plugin/` is a Claude Code plugin: the MCP server and
three skills (single file, batch folder, system check). It contains its own
copy of the server and starts it with `uv run --quiet --script`.

Try it for one session:

```bash
claude --plugin-dir /path/to/deepseek-ocr-client/mcp-plugin
```

Install it permanently (the folder contains a local marketplace):

```bash
claude plugin marketplace add /path/to/deepseek-ocr-client/mcp-plugin
claude plugin install deepseek-ocr@deepseek-ocr-local
```

The first start downloads `mcp` and `httpx` into uv's cache. On a slow
connection, prepare it first so the client does not time out:

```bash
uv sync --script /path/to/deepseek-ocr-client/mcp-plugin/server/mcp_server.py
```

### Claude Code or another client with the app's own Python (no uv)

The app ships the server inside its installation and its Python environment
already has the dependencies. Register those two paths:

| OS | Python (`<python>`) | Server script (`<script>`) |
|---|---|---|
| macOS | `~/Library/Application Support/deepseek-ocr-client/ocr-data/python_env/venv/bin/python` | `/Applications/DeepSeek-OCR-2 Client.app/Contents/Resources/backend/mcp_server.py` |
| Windows | `%LOCALAPPDATA%\deepseek-ocr-client\python_env\venv\Scripts\python.exe` | `%LOCALAPPDATA%\Programs\DeepSeek-OCR-2 Client\resources\backend\mcp_server.py` (or the folder you installed to) |
| Linux (.deb) | `${XDG_DATA_HOME:-~/.local/share}/deepseek-ocr-client/python_env/venv/bin/python` | `/opt/DeepSeek-OCR-2 Client/resources/backend/mcp_server.py` |
| Linux (AppImage) | as for .deb | not usable: the AppImage is mounted at a different path each run. Use the plugin, or copy `mcp_server.py` from the repository to a fixed place. |

If you set `DEEPSEEK_OCR_DATA_DIR` for the app, the Python environment is in
`<that folder>/python_env` instead. The Python environment appears after the
app's first-run setup has finished.

Claude Code (macOS example; `-s user` makes it available in every project):

```bash
claude mcp add -s user deepseek-ocr -- \
  "$HOME/Library/Application Support/deepseek-ocr-client/ocr-data/python_env/venv/bin/python" \
  "/Applications/DeepSeek-OCR-2 Client.app/Contents/Resources/backend/mcp_server.py"
```

With uv instead of the app's Python:

```bash
claude mcp add -s user deepseek-ocr -- uv run --quiet --script "<script>"
```

An app update replaces the bundled script, so the registration keeps working.

### Codex

```bash
codex mcp add deepseek-ocr -- uv run --quiet --script "<script>"
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.deepseek-ocr]
command = "uv"            # or the app's Python from the table above
args = ["run", "--quiet", "--script", "/absolute/path/to/mcp_server.py"]
startup_timeout_sec = 60  # the first uv start installs dependencies
tool_timeout_sec = 900    # Codex stops tool calls after 60 s by default
```

Restart Codex and check with `codex mcp list`. No `env` entries are needed.

### Other MCP clients

Any client that starts stdio servers works. The equivalent JSON:

```json
{
  "mcpServers": {
    "deepseek-ocr": {
      "command": "uv",
      "args": ["run", "--quiet", "--script", "/absolute/path/to/mcp_server.py"]
    }
  }
}
```

## Setup for developers

In a checkout, the project's `.mcp.json` starts the server with
`uv run --quiet --script backend/mcp_server.py`; Claude Code offers it when you
open the repository. Start the app (`npm start`, or the installed app) first.

Without uv, use an environment that has `mcp>=1.25,<2` and `httpx>=0.27,<1`.
If you set up the repository with `start.py`, its `./venv` already has them
(from `requirements.txt`):

```bash
claude mcp add deepseek-ocr -- "$(pwd)/venv/bin/python" "$(pwd)/backend/mcp_server.py"
# Windows: "%CD%\venv\Scripts\python.exe" "%CD%\backend\mcp_server.py"
```

Do not create or reinstall `./venv` for the MCP server; `start.py` manages it.

To work against an app started with its own profile, for example
`npm start -- --user-data-dir=/tmp/ocr-profile`, point the server at that
profile's discovery file with `DEEPSEEK_OCR_DISCOVERY_FILE=/tmp/ocr-profile/backend.json`.

`mcp-plugin/server/mcp_server.py` must stay identical to
`backend/mcp_server.py` (the plugin is copied into Claude Code's plugin cache,
so it cannot refer to files outside its folder). After changing the server:

```bash
cp backend/mcp_server.py mcp-plugin/server/mcp_server.py
```

Tests:

```bash
python -m unittest discover -s tests/mcp            # unit and config checks (needs mcp, httpx)
python scripts/test-mcp-smoke.py                    # end to end against the mock backend (needs node)
python scripts/test-mcp-smoke.py --uv --server-script mcp-plugin/server/mcp_server.py
claude plugin validate ./mcp-plugin
```

The smoke test runs the server against `tests/e2e/mock_backend.js` with a
temporary home folder, data folder and discovery file; it never touches the
real app or its data.

## Tools

R = read-only, D = destructive (can remove or overwrite data), I = idempotent
(repeating the call has no further effect). These are MCP tool annotations, so
clients can ask for confirmation before D tools.

| Tool | | What it does |
|---|---|---|
| `ocr_process_file` | | OCR one image or PDF and return its text. Loads the model first when needed. Images go straight to OCR; PDFs go through the queue so the result is also saved. Returns status `model_loading` or `running` instead of blocking past `timeout_seconds`. |
| `queue_add_files` | | Add files and/or folders to the queue. Folders add their supported files (`recursive` for subfolders). Every file not added is listed in `skipped` with the reason. |
| `queue_start_processing` | | Start the queue and return at once. |
| `queue_wait_for_completion` | R | Wait for the queue, with progress notifications. Returns status `timeout` when `timeout_seconds` passes; call it again. The final result names the output folder and each file's result file. |
| `queue_status` | R | The queue with every item, and the last run this server started. |
| `queue_pause` / `queue_resume` | I | Pause after the current page; resume. |
| `queue_cancel` | I | Stop the run; unfinished items go back to pending. Saved results are kept. |
| `queue_retry_failed` | I | Mark failed items pending again. |
| `queue_clear` | D, I | Empty the queue list. Saved results are kept. |
| `queue_remove_item` | D, I | Remove one item from the queue list. Saved results are kept. |
| `model_load` | I | Start loading the model (`wait_seconds=0`) or wait for it. Returns `loaded` or `loading`. The first load downloads several GB. |
| `backend_status` | R | Whether the app is running, model, runtime and device, progress, queue counts, data folder. Never fails when the app is down; reports why instead. |
| `outputs_list_runs` | R | The saved queue runs (`queue_*` folders) in the app's outputs folder, newest first, with sizes. |
| `retention_cleanup_preview` | R | Which run folders a cleanup would delete, by the app's policy or by `older_than_days` / `keep_latest`. Deletes nothing. |
| `retention_cleanup_run` | D, I | Delete exactly the run folders named in `run_folders`, only with `confirm=true`. See below. |
| `retention_policy_update` | I | Change the retention limits (0 = unlimited). Cannot turn on startup cleanup. |
| `diagnostics_export` | D | Diagnostics (runtime, model, cache, queue, logs; no document text, no token), inline or saved as a `.json` file in allowed folders only. |

### Inputs

- Supported files: `.png .jpg .jpeg .gif .bmp .webp .pdf`. TIFF is not
  supported by the OCR backend; convert it to PNG or PDF.
- Paths may start with `~/`. Use absolute paths otherwise: a relative path is
  resolved against the server's working folder, which depends on the client.
- Folder scans skip hidden files, unsupported files and links. `max_files`
  (default 1000) refuses unexpectedly large batches; uploads go in chunks of 50.
- Defaults match DeepSeek-OCR-2: `base_size=1024`, `image_size=768`,
  `crop_mode=true`. `crop_mode=false` is faster with less detail. Other sizes
  are accepted and adapted by the backend (`applied_settings` shows what ran).
- A PDF given to `ocr_process_file` needs an empty queue (it runs through the
  queue); with pending items, use the queue tools.

### Long-running work and client timeouts

No call has to outlive a client's tool timeout. `queue_wait_for_completion`,
`model_load` and `ocr_process_file` stop at their `timeout_seconds` /
`wait_seconds` and report what is still running; the work continues in the app
and the next call picks it up. Every tool is asynchronous, so the server keeps
answering other requests (status, pause, cancel, ping) during a wait.

When the client sends a progress token, these tools send MCP progress
notifications (stage and percentage, never document text).

Keep `timeout_seconds` below your client's limit, or raise the limit: Codex
`tool_timeout_sec` (default 60 s), Claude Code `MCP_TOOL_TIMEOUT` (milliseconds).

### Results and deletion

The app keeps every queue run in `<data folder>/outputs/queue_<timestamp>/`
(one `file_NNN_<name>/` folder per input with `result.mmd` or `result.txt` and
`metadata.json`). These folders are the only copy of batch results, so the MCP
server never deletes them on its own:

1. `retention_cleanup_preview` (or `outputs_list_runs`) lists candidates with
   dates and sizes. Nothing is deleted.
2. Show the user that exact list.
3. Only after the user agrees, call `retention_cleanup_run` with
   `run_folders` set to the approved names and `confirm=true`.

`retention_cleanup_run` without `run_folders` returns the preview; with
`run_folders` but without `confirm=true` it returns `confirmation_required` and
what would be deleted. Only real `queue_*` folders directly inside
`<data folder>/outputs` are deleted. Links are never followed or deleted, other
folders and files are never touched, and nothing is deleted while the queue is
processing.

`retention_policy_update` saves the limits the app's Settings show (0 means
unlimited) and keeps any other settings in the file. It deletes nothing. It can
turn startup cleanup off but never on; while startup cleanup is on (set in the
app), stricter limits are refused unless the same call turns it off, because
they would delete results at the next start without showing them.

### Diagnostics export

Without `output_path` the diagnostics are returned inline. With it, the server
saves a `.json` file only inside your Downloads folder or
`<data folder>/diagnostics`. A folder gets a generated file name. Relative
paths, names starting with `.`, other extensions, links, missing folders and
paths outside those folders are refused, and an existing file is replaced only
with `overwrite=true`.

## Resources

| URI | Content |
|---|---|
| `deepseek-ocr://health` | Backend health: model state, runtime and device |
| `deepseek-ocr://progress` | Current operation (status, stage, message, percentage) |
| `deepseek-ocr://model-info` | Model name, cache folder, runtime and device |
| `deepseek-ocr://queue/status` | The queue with every item |
| `deepseek-ocr://diagnostics` | Backend diagnostics without document text |
| `deepseek-ocr://retention-policy` | The retention policy, its file and whether it exists |
| `deepseek-ocr://preflight` | Platform support, discovery file, data folder, free disk space, backend and model state |

## Prompts

| Prompt | Use |
|---|---|
| `ocr_single_file` | OCR one file; asks for the PDF page range first. `quality`: `fast` (no crops) or `balanced` (crops; `quality` is the same). |
| `ocr_batch_folder` | Queue a folder, start it and wait until done. |
| `system_check` | Read-only setup and health report. |

## Changes in 2.1.0 and migration

Configuration:

- No fixed port. Remove `DEEPSEEK_OCR_URL=http://127.0.0.1:5000` from your MCP
  configuration; the server reads the discovery file. To bypass the file, set
  both `DEEPSEEK_OCR_URL` and `DEEPSEEK_OCR_API_TOKEN`.
- The plugin no longer refers to `../backend` (Claude Code rejects such paths
  and installed plugins cannot reach them); it ships its own copy of the server
  and needs uv. Reinstall it as described above.
- `.claude/mcp_servers.json` was removed; Claude Code reads `.mcp.json`.
- Supported MCP SDK: `mcp>=1.25,<2`.

Tools (all names are unchanged; four are new):

| Tool | Change |
|---|---|
| `queue_status`, `backend_status`, `outputs_list_runs`, `retention_cleanup_preview` | New. |
| `retention_cleanup_run` | Used to delete by the saved policy at once. Now deletes only the folders named in `run_folders` and only with `confirm=true`; without them it returns a preview. |
| `retention_policy_update` | `download_cache_retention_days` removed (the app no longer prunes download caches). `cleanup_on_startup=true` is refused, and stricter limits are refused while startup cleanup is on. Values are limited like in the app (days ≤ 3650, runs ≤ 1000). It now uses the app's real settings file; it used to write to a wrong folder. |
| `diagnostics_export` | Saves only `.json` files in Downloads or `<data folder>/diagnostics`, needs `overwrite=true` to replace a file, and never creates other folders. The bundle no longer contains document text. |
| `model_load` | New `wait_seconds`. Returns `{"status": "loaded"|"loading", ...}` instead of the backend's raw answer. |
| `ocr_process_file` | Defaults changed to `image_size=768` (DeepSeek-OCR-2). New `timeout_seconds`, `max_chars`, `include_raw_tokens`. Returns the text once in `text` (the old `result` field is gone; raw tokens only on request). PDFs run through the queue, so their results are saved. |
| `queue_add_files` | Accepts folders and `~`; new `recursive` and `max_files`; reports skipped files with reasons; default `image_size=768`. |
| `queue_start_processing` | Errors (already processing, nothing pending) are now tool errors instead of `{"status": "error"}` results. |
| `queue_wait_for_completion` | Default `poll_interval` 2 s; returns a short `queue_summary`, `queue_folder` and the result files of the run instead of the full queue; sends progress notifications. |
| All tools | Failures are MCP tool errors (`isError: true`) with a message saying what to do, instead of results with `status: "error"`. TIFF is no longer accepted. |

## Troubleshooting

**"The DeepSeek OCR app is not running (no backend discovery file ...)"**
Open the app and wait until it has started. If the app runs with a custom
`--user-data-dir`, set `DEEPSEEK_OCR_DISCOVERY_FILE` to `<that folder>/backend.json`.

**"... is not reachable" or "did not answer like the DeepSeek OCR backend"**
The discovery file is stale: the app exited without removing it, and the port
may now belong to another program. Start or restart the app.

**"rejected the API token"**
The app restarted with a new token, or two app instances share a profile.
Restart the app; the server rereads the file on every call.

**The MCP server does not start**
- With uv: run `uv sync --script <script>` once to see download errors.
- Without uv: check the Python has the packages:
  `<python> -c "import mcp, httpx; print(mcp.__file__)"`.
- Check the script compiles: `<python> -m py_compile <script>`.
- Use absolute paths in the client configuration.

**The model is not loaded**
Call `model_load` with `wait_seconds=300`; repeat while it returns `loading`.
The first load downloads several GB.

**A call times out in the client**
Pass a smaller `timeout_seconds` and call `queue_wait_for_completion` again,
or raise the client's tool timeout (see above).
