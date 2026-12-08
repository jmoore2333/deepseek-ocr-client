# DeepSeek-OCR-2 Client

A desktop app that runs [DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2)
on your own computer. It turns images and PDFs into Markdown or plain text,
draws the layout the model found over the page, processes whole folders in a
queue, and saves searchable PDFs. AI clients such as Claude Code and Codex can
drive it through an MCP server.

OCR runs locally: your documents are never uploaded. The app needs the
internet only to download its runtime and the model.

This project is not affiliated with DeepSeek. It started as a fork of
[ihatecsv/deepseek-ocr-client](https://github.com/ihatecsv/deepseek-ocr-client).

![A page read in Document mode: the detected blocks over the page, and the Markdown result with its figure](docs/screenshots/document-result.png)

- [Supported systems](#supported-systems)
- [Install](#install)
- [First run](#first-run)
- [Using the app](#using-the-app)
- [Where your results are](#where-your-results-are)
- [Searchable PDF](#searchable-pdf)
- [MCP server and Claude Code plugin](#mcp-server-and-claude-code-plugin)
- [Security and privacy](#security-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Development](#development)

## Supported systems

| System | Requirement | Runtime and model |
| ------ | ----------- | ----------------- |
| macOS | macOS 14 Sonoma or newer on Apple silicon (M1 or newer) | MLX, [`mlx-community/DeepSeek-OCR-2-8bit`](https://huggingface.co/mlx-community/DeepSeek-OCR-2-8bit) |
| Windows | Windows 10 or 11, x64, with an NVIDIA GPU (below) | PyTorch with CUDA, [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) |
| Linux | x64 with an NVIDIA GPU (below); `.deb` or AppImage | PyTorch with CUDA, [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) |

NVIDIA GPUs need compute capability 6.0 or newer (GeForce GTX 10 series and
newer) and about 8 GB of video memory:

| NVIDIA GPU | Compute capability | Driver on Windows | Driver on Linux |
| ---------- | ------------------ | ----------------- | --------------- |
| Pascal to Hopper: GeForce GTX 10 series up to RTX 40 series | 6.0 to 9.x | 527.41 or newer | 525.60.13 or newer |
| Blackwell: GeForce RTX 50 series and newer data-center GPUs | 10.0 to 12.x | 570.65 or newer | 570.26 or newer |

Nothing else is supported: not Intel Macs, not macOS 13 and older, not
older NVIDIA GPUs such as the GeForce GTX 900 series (compute capability 5.x),
and not computers without an NVIDIA GPU (there is no CPU mode). On an
unsupported computer, first-run setup stops before it downloads anything and
tells you what is missing.

[docs/install.md](docs/install.md) has the details for each system.

## Install

Download the installer for your system from the
[Releases page](https://github.com/jmoore2333/deepseek-ocr-client/releases):

| System | File |
| ------ | ---- |
| macOS | `DeepSeek-OCR-2-Client-<version>-mac-arm64.dmg` |
| Windows | `DeepSeek-OCR-2-Client-<version>-win-x64.exe` |
| Linux | the `.deb` (Debian and Ubuntu) or the `.AppImage` |

The builds are not signed with an Apple or Microsoft certificate, so macOS and
Windows warn you the first time:

- **macOS**: open the DMG and drag the app into Applications. The first time
  you open it, macOS says it cannot verify the app. Open **System Settings >
  Privacy & Security** and click **Open Anyway**.
- **Windows**: SmartScreen says "Windows protected your PC". Click **More
  info**, then **Run anyway**.
- **Linux**: `sudo apt install ./DeepSeek-OCR-2-Client-<version>-linux-amd64.deb`.

Each release lists the SHA-256 checksum of every installer in
`SHA256SUMS.txt`. [docs/install.md](docs/install.md) explains how to check
your download, the exact steps for each system, AppImage notes and how to
uninstall. [CHANGELOG.md](CHANGELOG.md) lists what changed in each version.

To run the app from source instead, see [Development](#development).

## First run

### Setup

On first start the app sets up its own Python runtime. You do not need to
install Python, CUDA or the model yourself.

1. Setup checks your hardware and driver and stops at once on an unsupported
   system (see above).
2. It checks that there is enough free disk space.
3. It installs Python 3.11 and the app's Python packages into the data folder.
   Every package is pinned to an exact version and checked against its
   SHA-256 hash.

A progress panel shows each step. Setup runs once. It runs again when an
update changes the pinned packages, or to repair a broken runtime.

### Load the model

Click **Load Model**. The first time, this downloads the model from Hugging
Face: about 4.1 GB on a Mac, about 6.8 GB with an NVIDIA GPU. The model is
pinned to a reviewed revision, and every file is checked after download.
After that, loading reads the model from disk.

### Download size and disk space

These are the estimates for setup and the model together:

| System | Download | Disk space needed |
| ------ | -------- | ----------------- |
| Apple silicon Mac | about 4.4 GB | about 6 GB |
| Windows, NVIDIA (CUDA 12.4) | about 9.5 GB | about 13 GB |
| Windows, Blackwell (CUDA 12.8) | about 10.2 GB | about 14.5 GB |
| Linux, NVIDIA (CUDA 12.4) | about 10 GB | about 14.5 GB |
| Linux, Blackwell (CUDA 12.8) | about 12.7 GB | about 17.5 GB |

**Run Preflight** in the header shows the numbers for your computer before
anything is downloaded: whether your system is supported, which runtime it
gets, the free disk space, the download size and the time it may take.

### Stopping setup or a download

- **Cancel Setup** in the setup panel stops setup. To start it again, choose
  **Restart OCR engine**. It reuses the packages already downloaded.
- **Cancel Load** stops a model download or load. **Load Model** later
  continues the download with the files that are still missing.
- Quitting the app stops either one too.

Nothing half-installed is used.

### Upgrading from 2.0.x

On the first start after the upgrade, the app moves the model and your
results from the 2.0.x locations into the data folder. Setup then runs once,
because the runtime is new. Results are never deleted by the upgrade. If 2.0.x
cleaned up results automatically at startup, that is paused (see
[Results retention](#results-retention)).

## Using the app

![The app with the model loaded, in Basic mode](docs/screenshots/ready.png)

### Basic and Advanced mode

New installs start in **Basic** mode. It shows only what you need: the input,
the **Type**, **Run OCR** and the queue. Basic mode always uses the
recommended settings, and reads every page of a PDF.

**Advanced** mode adds:

- **Base**, **Size** and **Crop**: the view sizes the model reads the page at;
- **PDF Pages**: a page range such as `1-3,5`;
- a **Custom settings** chip, with **Reset**, whenever a setting differs from
  the recommended one;
- **View Boxes Image** and **View Raw Tokens** for a result;
- the **Results Retention** panel.

Files in the queue keep the settings they were added with, so set them,
including PDF Pages, before you click **Add Files**. **Run Preflight** and
**Export Diagnostics** are in the header in both modes. The app remembers the
mode you chose.

![Advanced mode with a custom page range](docs/screenshots/advanced-mode.png)

The model reads views of 768 and 1024 pixels only, so the backend adjusts
other sizes to the nearest one it can use. The result then notes the settings
it used. PDF pages are read in fast mode by
default: one 1024-pixel view per page, with Crop off. Set
`DEEPSEEK_OCR_PDF_FAST_MODE=0` to read PDF pages with your settings instead.

### Types

| Type | What you get |
| ---- | ------------ |
| Document | Markdown with headings, tables and figures, and the layout boxes on the page |
| Other image | The text of any other image (a photo, a screenshot), with its boxes |
| W/o layouts | The text only, without layout or boxes |
| Figures | The content of a chart or figure |
| General | A description of the image in words |

### OCR one file

1. Click **Load Model** (once per app start).
2. Drop an image or PDF on the input area, or click **Select File**.
3. Choose the **Type** and click **Run OCR**.

The **Preview Stage** shows the page with the blocks the model found. The
**Output Inspector** shows the result. From there:

- **Copy to Clipboard** copies the text.
- **Download ZIP** saves the result as `output.md` with its figures.
- **Open Folder** opens the folder this run was saved in.
- **Save Searchable PDF** appears for PDF inputs (see [Searchable PDF](#searchable-pdf)).

Every run is also saved in its own new folder, `outputs/single_<date>_<time>`
(see [Where your results are](#where-your-results-are)). A new run never
replaces an earlier result.

A note under the result tells you when it may be incomplete or differs from
what you asked for. It lists the pages where the model reached its length
limit, any warnings from the backend, and the settings that were used when
they differ from yours.

When OCR or loading the model fails, the app says what went wrong and what to
try next. The backend's own message is under **Details**.

Supported inputs: PNG, JPEG, GIF, BMP, WebP and PDF. TIFF is not supported.
Limits: 512 MB per file, 100 megapixels per image, 500 pages per PDF.

### The queue

The queue processes many files in one run:

1. Click **Add Files** or **Add Folder**, or drop files on the queue. Add
   Folder adds the supported files directly in that folder. It skips
   subfolders, hidden files and links.
2. Click **Process Queue**.
3. While it runs, you can use these buttons:
   - **Pause** takes effect after the current page, and **Resume** continues.
   - **Cancel** stops the run. An image that is being read still finishes. A
     PDF that is stopped between two pages goes back to waiting.
   - **Retry Failed** runs the failed files again once the run has stopped.
   - **Clear Queue** empties the list when no run is active. Results already
     saved stay where they are.
4. **Open Output Folder** opens the folder of the latest queue run.

Each file in the list has its own buttons:

- **Copy** copies its text, and **Show in Finder** (**Show in Explorer** on
  Windows, **Show in Folder** on Linux) shows its result file.
- **Open** opens its results folder.
- **Retry** runs a failed file again, and **Remove** takes a waiting, failed
  or canceled file off the list. Both appear only while no run is going.

A file whose result may be incomplete shows **Completed, may be incomplete**.
Point at it to see why.

Each queue run gets its own new folder, `outputs/queue_<date>_<time>`. In it,
each file gets a subfolder with its result. The queue holds up to 1000 files.

![A finished queue run](docs/screenshots/queue-complete.png)

## Where your results are

The app keeps its Python runtime, the model and all OCR results in its data
folder:

| System | Data folder |
| ------ | ----------- |
| macOS | `~/Library/Application Support/deepseek-ocr-client/ocr-data` |
| Windows | `%LOCALAPPDATA%\deepseek-ocr-client` |
| Linux | `~/.local/share/deepseek-ocr-client` (or `$XDG_DATA_HOME/deepseek-ocr-client`) |

Set the environment variable `DEEPSEEK_OCR_DATA_DIR` to use another folder.
Inside the data folder:

| Folder | Contents |
| ------ | -------- |
| `outputs/single_<date>_<time>` | One folder per single OCR: `result.mmd` (Document) or `result.txt`, `raw_tokens.txt`, and the figures in `images/` |
| `outputs/queue_<date>_<time>` | One folder per queue run: a subfolder per file (`file_<id>_<name>`, with the same files and a `metadata.json`) and `queue_summary.json` |
| `models/` | The downloaded model |
| `python_env/` | The Python runtime that setup installed |

Small settings files, including the retention policy, stay in the app's
settings folder: `~/Library/Application Support/deepseek-ocr-client`,
`%APPDATA%\deepseek-ocr-client` or `~/.config/deepseek-ocr-client`.

On Windows, `open_latest_queue.bat` in the source tree opens the newest queue
results folder.

### Results retention

Results are kept until you delete them. By default retention is unlimited and
the app never deletes anything on its own.

To clean up, switch to Advanced mode and use **Results Retention**:

1. Set **Delete runs older than (days)**, **Keep at most (runs)**, or both.
   `0` means unlimited.
2. Click **Run Cleanup…**. The app lists exactly the run folders it would
   delete, with the date each last changed, its size and the reason.
3. Nothing is deleted until you click **Delete N runs**. Runs created after the
   list was made are kept.

Only the `queue_*` and `single_*` folders directly inside `outputs/` are ever
considered. Nothing else in the data folder is touched, and links are never
followed.

![Run Cleanup lists the runs before deleting anything](docs/screenshots/retention-cleanup.png)

**Clean up at startup** applies your limits each time the app starts. When
you turn it on, the app shows what it would delete with these limits and asks
you to confirm. It runs only with exactly the limits you confirmed. If you
change the limits, it stops until you confirm again.

If you had automatic cleanup on in 2.0.x, it is paused after the upgrade.
The app shows the notice "Cleanup at startup is paused" and deletes nothing
until you confirm the list under Results Retention.

Uninstalling never deletes your results without asking. See
[docs/install.md](docs/install.md#uninstalling).

## Searchable PDF

After OCR of a PDF, **Save Searchable PDF** saves a copy of the PDF with an
invisible text layer, so you can search and select its text. The original
pages are kept as they are. Pages that already contain text are copied
unchanged.

The text layer comes from [Tesseract](https://github.com/tesseract-ocr/tesseract),
because DeepSeek-OCR-2 does not report the position of each word. Install it
first:

- macOS: `brew install tesseract` (more languages: `brew install tesseract-lang`)
- Windows: the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki),
  in its default folder (or set `TESSERACT_CMD` to the full path of `tesseract.exe`)
- Debian and Ubuntu: `sudo apt install tesseract-ocr`

Tesseract reads English by default. Set `DEEPSEEK_OCR_TESSERACT_LANG` to use
other installed languages, for example `deu` or `eng+fra`.

## MCP server and Claude Code plugin

`backend/mcp_server.py` is an MCP server that lets an AI client use the app:
load the model, OCR files, run the queue, check status, list and clean up
results, and export diagnostics (18 tools). It does not run OCR itself. It
talks to the running app, which it finds through the app's discovery file, so
no port or token needs to be configured. The app must be open.

Ways to run it:

- **With the app's own Python** (no extra installs): the installed app ships
  the server, and its Python runtime already has the server's dependencies.
  This does not work with the Linux AppImage, which is mounted at a different
  path each time.
- **With [uv](https://docs.astral.sh/uv/)**: `uv run --script` installs the
  two dependencies (`mcp` and `httpx`) on first start. In a checkout of this
  repository, `.mcp.json` starts it this way.
- **As a Claude Code plugin**: the [`mcp-plugin/`](mcp-plugin/README.md)
  folder of this repository. It needs uv. Install it from this repository's
  marketplace:

  ```bash
  claude plugin marketplace add jmoore2333/deepseek-ocr-client
  claude plugin install deepseek-ocr@deepseek-ocr-client
  ```

  Or try it for one session from a copy of the repository:

  ```bash
  git clone https://github.com/jmoore2333/deepseek-ocr-client
  claude --plugin-dir deepseek-ocr-client/mcp-plugin
  ```

Results are never deleted through MCP without the user's confirmation: the
cleanup tool needs the exact list of run folders that was shown, a
confirmation, and the id of that list.

[docs/mcp-server.md](docs/mcp-server.md) has the setup for Claude Code, Codex
and other clients, and the list of tools.
[mcp-plugin/README.md](mcp-plugin/README.md) describes the plugin.

## Security and privacy

- **Your documents stay on your computer.** OCR runs locally. The app has no
  analytics, no crash reporting and no automatic updates. It never checks for
  updates. Hugging Face telemetry is turned off.
- **The OCR backend is local only.** It listens on `127.0.0.1`, on a new
  random port and with a new token each time the app starts. Requests without
  the token are refused. Requests from a web page (any `Origin` header) and
  requests with another host name are refused too. The port and token are in
  `backend.json` in the settings folder, which the MCP server reads.
- **The window is sandboxed.** The app's page runs in Chromium's sandbox with
  context isolation and without Node.js, under a strict Content Security
  Policy. It cannot navigate away from the app. Only `https` links open, in
  your browser. Links to GitHub and Hugging Face open directly, and other sites
  ask first.
- **No code is loaded from the internet at run time.** The page loads only
  files shipped with the app. With an NVIDIA GPU, the model needs its own
  Python code from Hugging Face. The app runs only the files of the pinned
  model revision, and only when their hashes match the ones in
  `backend/model_manifest.json`. The places where that code would evaluate
  model output as Python accept plain values only, so text in a document
  cannot run as code.

What is downloaded, and from where:

| When | What | From |
| ---- | ---- | ---- |
| Setup | Python 3.11 (checked by uv against its SHA-256) | GitHub (`python-build-standalone` releases); `UV_PYTHON_INSTALL_MIRROR` overrides it |
| Setup | The pinned Python packages, each checked against its hash | `pypi.org` and `files.pythonhosted.org`; with an NVIDIA GPU also `download.pytorch.org` |
| First Load Model | The model, at a pinned revision, each file checked | `huggingface.co` and its download servers; `HF_ENDPOINT` overrides it |

Nothing else is sent anywhere. Spell-check dictionaries are not downloaded.

To report a vulnerability, follow [SECURITY.md](SECURITY.md). Do not post
details in a public issue.

## Troubleshooting

### Setup or the model download fails

- Click **Run Preflight**. It shows whether your system is supported, the free
  disk space and how much is needed.
- The setup panel says what went wrong, what to do next and the error code.
  **Copy details** copies the full message.
- A model download that fails can be restarted with **Load Model**. It
  continues with the files that are still missing.

### Proxies and company networks

The app uses your system's proxy settings, including PAC scripts, for setup
and for the model download. Set `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` and
`NO_PROXY` to override them.

On a network that inspects HTTPS with its own root certificate:

- **Setup** trusts the certificates installed in your operating system, so
  installing the company's root certificate there is enough. `SSL_CERT_FILE`
  can point at a PEM bundle instead.
- **The model download** does not use the system's certificates yet. Save the
  company's root certificate as a PEM file and set both of these:
  - `REQUESTS_CA_BUNDLE=/path/to/company-root.pem`
  - `HF_HUB_DISABLE_XET=1` (the Xet download client has its own TLS settings
    and does not use that file).

`HF_ENDPOINT` points the model download at a Hugging Face mirror, and
`UV_PYTHON_INSTALL_MIRROR` points the Python download at a mirror. A custom
package index is not supported.

An app started from the Finder, the Dock or the Start menu does not see
variables set in a shell profile. Start it from a terminal that has them, for
example:

```bash
# macOS
HF_HUB_DISABLE_XET=1 REQUESTS_CA_BUNDLE="$HOME/company-root.pem" \
  "/Applications/DeepSeek-OCR-2 Client.app/Contents/MacOS/DeepSeek-OCR-2 Client"
# Linux (.deb)
HF_HUB_DISABLE_XET=1 REQUESTS_CA_BUNDLE="$HOME/company-root.pem" deepseek-ocr-client
```

[runtime/README.md](runtime/README.md#proxies-and-tls-inspecting-networks)
lists every supported variable.

### Export Diagnostics

**Export Diagnostics** in the header saves a ZIP file, in Downloads by
default. It contains `diagnostics.json`: the app version and the commit it
was built from, the runtime versions, setup state, the preflight report, the retention policy and the backend status.
The app asks whether to add the recent logs. Your home folder is shown as `~`,
document names are replaced by placeholders, and the ZIP contains no document
text and no token. Check it before you attach it to an issue.

### "Half and Float" errors on older NVIDIA GPUs

OCR on GPUs older than Ampere (GeForce GTX 10 and 16 series, RTX 20 series)
used to fail with an error about "Half" and "Float". The backend now runs the
model in float16 on these GPUs and patches the step that failed. The 2.0.0
Windows installer was built before that fix, so it still fails there (the
2.0.0 `.deb` has the fix). Install 2.1.0 or newer.

### Out of GPU memory on Linux

On Linux the backend sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
A page that runs out of GPU memory is retried once with lower settings, and
the note under the result shows a warning. `DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY=0` turns the
retry off.

### More

- macOS says the app "is damaged", Windows blocks the installer, or the
  AppImage does not start: see [docs/install.md](docs/install.md).
- Every backend setting and environment variable:
  [docs/backend-api.md](docs/backend-api.md).
- Questions and bug reports:
  [GitHub Issues](https://github.com/jmoore2333/deepseek-ocr-client/issues).

## Development

### Run from source

You need:

- [Node.js](https://nodejs.org/) 22.12 or newer;
- any Python 3.9 or newer, only to run `start.py`;
- a supported system (see [Supported systems](#supported-systems)).

```bash
git clone https://github.com/jmoore2333/deepseek-ocr-client
cd deepseek-ocr-client
./start-client.sh          # Windows: start-client.bat
```

`start-client.sh` runs `start.py`, which does the following:

1. It stages the pinned uv in `runtime/` (`scripts/download-uv.sh`, or `.ps1`
   on Windows; both check the SHA-256).
2. uv installs the pinned Python 3.11 under `./cache`.
3. It builds `./venv` from the same hash locks the installed app uses.
4. When needed, it runs `npm ci` and Electron's install script.
5. It starts the app with `npm start`.

Options are `--setup-only`, `--rebuild` and `--target <id>` (for example
`--target cuda-cu128`). [runtime/README.md](runtime/README.md) describes the
pinned uv, and [requirements/README.md](requirements/README.md) the locks.

A development run uses the same settings and data folder as the installed app.
To keep them apart, give it its own profile (the model is then downloaded
again into that data folder):

```bash
DEEPSEEK_OCR_DATA_DIR=/tmp/ocr-dev/data npm start -- --user-data-dir=/tmp/ocr-dev/profile
```

To work on the UI without Python, a GPU or the model, use the mock backend.
The app refuses to run it without a separate profile:

```bash
DEEPSEEK_MOCK_BACKEND=1 DEEPSEEK_OCR_DATA_DIR=/tmp/ocr-mock/data \
  npm start -- --user-data-dir=/tmp/ocr-mock/profile
```

### Project layout

| Path | Contents |
| ---- | -------- |
| `main.js`, `preload.js` | Electron main process and the bridge to the page |
| `index.html`, `renderer.js`, `ui/`, `styles.css` | The app's page |
| `lib/` | Main-process modules: runtime setup, data folder, retention, security |
| `backend/` | The Python backend (`ocr_server.py`), the model store and the MCP server |
| `requirements/` | Python pins and hash locks |
| `mcp-plugin/` | The Claude Code plugin |
| `tests/` | `unit/` (Node), `backend/` (Python), `mcp/` (Python), `e2e/` (Playwright) |
| `scripts/` | Build, release and test scripts |

### Tests

```bash
npm run test:unit         # Node unit tests (tests/unit)
npm run test:backend      # Python backend tests; uses $DEEPSEEK_OCR_TEST_PYTHON, else ./venv, else python3
npm run test:e2e          # the app with the mock backend, driven by Playwright
npm run vendor:check      # vendor/ matches the locked marked and DOMPurify
```

- The e2e tests run in the background. The window is never shown and never
  takes the keyboard. Set `DEEPSEEK_OCR_E2E_SHOW_WINDOW=1` to watch a run.
- Every e2e launch uses a new temporary profile and data folder, so the tests
  never touch your settings or results.

MCP server tests need Node.js and a Python with `mcp` and `httpx`, such as
`./venv`:

```bash
./venv/bin/python -m unittest discover -s tests/mcp
./venv/bin/python scripts/test-mcp-smoke.py      # end to end against the mock backend
```

Packaging tests:

```bash
./scripts/download-uv.sh                # once: stage the pinned uv (.ps1 on Windows)
npm run test:build:smoke                # package an unpacked app for this system and check it
npm run test:dist:host                  # build the real installers for this system and check them
node scripts/test-packaged-launch.js --exe <app executable> [--resources <resources folder>]
```

`test:build:smoke` checks the bundled uv, the runtime files and locks, the
version and commit, and on macOS the minimum system version and the
signature. `test-packaged-launch.js` starts a built or installed app with a
temporary profile and checks that its window loads.

### Screenshots

```bash
npm run screenshots
```

This captures the five pictures in `docs/screenshots/` at 1440x900. It uses
the mock backend and a temporary profile, and the window stays hidden. The
script draws its own sample page. In the pictures it shows the GPU badge of an
Apple silicon Mac and the default macOS data folder. It needs `npm ci`; on
Linux it also needs a display (for example `xvfb-run npm run screenshots`).
Look at every picture before you commit it.

### Build installers

```bash
bash ./scripts/build-release.sh                                   # macOS DMG, or Linux AppImage and .deb
powershell -ExecutionPolicy Bypass -File .\scripts\build-release.ps1   # Windows installer
```

Both download the pinned uv, refuse a working tree with uncommitted changes,
and write `dist/SHA256SUMS.txt`. `npm run dist:mac`, `dist:win` and
`dist:linux` do the build step alone. On Windows without the right to
create symbolic links, the script builds in a compatibility mode that does not
edit the executable's icon and version information; turn on Developer Mode or
run it as administrator for a full build.
[docs/releasing.md](docs/releasing.md) describes the release process.

## License

MIT. See [LICENSE.md](LICENSE.md).
