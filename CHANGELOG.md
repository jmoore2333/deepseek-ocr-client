# Changelog

All notable changes to DeepSeek-OCR-2 Client. Versions follow
[semantic versioning](https://semver.org/).

## 2.1.0 (2026-12-08)

2.1.0 fixes data loss and security problems in 2.0.x. Everyone on 2.0.0, 2.0.1
or 2.0.2 should upgrade. Read this section before you do.

### Before you upgrade

**Check that your computer is supported.** 2.1.0 runs on:

- a Mac with Apple silicon (M1 or newer) and macOS 14 Sonoma or newer;
- a Windows 10 or 11 or Linux computer (x64) with a supported NVIDIA GPU and
  driver. [docs/install.md](docs/install.md#supported-systems) lists the GPUs
  and the minimum drivers.

Intel Macs, macOS 13 and older, NVIDIA GPUs older than the GeForce GTX 10
series (compute capability below 6.0), computers without an NVIDIA GPU (CPU
only) and ARM-based Windows or Linux computers are no longer supported. On those
computers 2.1.0 tells you so and stops before it downloads anything.

**Your data folder moves.** 2.0.x kept the model and all OCR results in a
`cache` folder inside the app's settings folder. On macOS and Windows that is
the same folder the app's built-in browser engine empties at every start, so
2.0.x deleted the model and your results each time it started. 2.1.0 keeps them
in a data folder of their own:

| System | 2.0.x location | 2.1.0 location |
| ------ | -------------- | -------------- |
| macOS | `~/Library/Application Support/deepseek-ocr-client/cache` | `~/Library/Application Support/deepseek-ocr-client/ocr-data` |
| Windows | `%APPDATA%\deepseek-ocr-client\cache` | `%LOCALAPPDATA%\deepseek-ocr-client` |
| Linux | `~/.config/deepseek-ocr-client/cache` | `~/.local/share/deepseek-ocr-client` |

The first start of 2.1.0 moves the model and the results (from `cache`) and
the Python environment (from `python_env`, next to it) to the new folder before
the window opens:

- None of your files are deleted. Where a file already exists in the new
  folder, the old copy stays where it was.
- The move is usually a rename and takes a moment. If you point
  `DEEPSEEK_OCR_DATA_DIR` at another disk, the model and results are copied
  there instead, which can take several minutes before the window appears.
- Anything that could not be moved stays in the old folder and is tried again
  at the next start. The app writes what it did to `.data-root-migrated.json`
  in its settings folder.
- The old browser cache, which held rendered document pages, is deleted.
- The window opens in Basic mode once, because the browser engine's saved
  settings moved too.

Results that 2.0.x already deleted cannot be recovered. If some results matter
to you, copy the `outputs` folder from the old location before you upgrade.

**The Python environment is set up again on the first start.** 2.1.0 installs
an exact, checked set of packages for Python 3.11.18. It downloads Python and
the packages again: about 0.4 GB on a Mac, and about 3 to 6 GB with an NVIDIA
GPU. The old environment is replaced once the new one passes its checks.

**The model is downloaded again only if it is missing or does not match.**
2.1.0 uses fixed, reviewed versions of the models. When the model 2.0.x
downloaded is still on disk and matches that version file for file, 2.1.0 uses
it without going online. Otherwise it downloads only the files that are missing
or damaged: up to about 4.1 GB on a Mac and 6.8 GB with an NVIDIA GPU. On macOS
and Windows, 2.0.x deleted the model at every start, so it is only still there
if you loaded it in your last 2.0.x session. Plan for the download in most
cases.

**Results are never deleted automatically.** Unless you turned it off, 2.0.x
deleted queue runs older than 30 days, and all but the newest 40, at every
start. 2.1.0 deletes result folders only when you ask: Run Cleanup shows you the
exact list first, and cleanup at startup runs only after you turned it on and
confirmed what it deletes. By default it keeps everything. If you saved
retention settings in 2.0.x with cleanup at startup on, that cleanup is paused:
nothing is deleted at startup, and a notice says so in both Basic and Advanced
mode. Your old limits stay filled in under Results Retention (Advanced mode).
To clean up, use Run Cleanup there and confirm the list, or turn cleanup at
startup on again and confirm what it deletes.

**Every run has its own result folder.** Each queue run writes to
`outputs/queue_<date>_<time>` as before, and each single OCR now writes to a new
`outputs/single_<date>_<time>` folder instead of replacing the previous result.
Result files that 2.0.x left directly in `outputs` stay there and are never
touched by a cleanup.

**If you use the MCP server or scripts against the app**, update them. The
app's local server no longer listens on port 5000 and needs a token for every
request. See [docs/mcp-server.md](docs/mcp-server.md) for the new setup.

### Security

- Websites can no longer control the app. The local OCR server listens on a
  random port for each launch, accepts only requests that carry that launch's
  secret token, and refuses requests from web pages. Before, any website you
  opened while the app ran could read your OCR results, clear the queue or
  start downloads.
- Documents can no longer run code on your computer. Everywhere except on Macs
  with Apple silicon, the model's upstream code passed OCR output to Python's
  `eval()`, so text in a scanned page could run as a program. The app now reads
  that output itself and never evaluates it.
- The app window is locked down: its pages run in Chromium's sandbox, it loads
  only the app's own files and the files you chose, and it cannot open other
  pages or windows. OCR text cannot add buttons, forms or labels that act on
  the app.
- On macOS and Linux, the data folder the app creates and everything the OCR
  engine writes (copies of your documents, results, the model) are readable
  only by you, even when the data folder is a shared one.
- Links open only when you click them and only for https addresses. The app
  asks first unless they point to GitHub or Hugging Face.
- The app can read only the files and folders you choose or drop on the window.
- The packaged app cannot be started as a plain Node.js runtime or with the
  Node.js inspector, and it checks its own code archive for changes.
- Electron moved from 28, which no longer gets security fixes, to 45.
- Python packages have minimum versions that include known security fixes,
  among them Pillow 13, pypdf, Werkzeug, urllib3 and certifi.
- Diagnostics bundles leave out document text and page images, replace document
  names with anonymous IDs and your home folder with `~`, and never contain the
  token.
- The app no longer downloads spell-checker dictionaries from Google.
- [SECURITY.md](SECURITY.md) explains how to report a security problem.

### Data safety

- The model and results live in their own data folder and survive every start
  (see "Before you upgrade").
- Nothing is deleted without a list and your confirmation: Run Cleanup shows
  the exact runs first, Cancel deletes nothing, and only the runs you confirmed
  are deleted. A run created after the list is never deleted.
- Cleanup at startup needs its own confirmation. It pauses when its limits
  change, or when the app uses another data folder, until you confirm again.
- A limit of 0 means unlimited.
- The Windows uninstaller asks before it deletes the data folder. The default
  answer is No, and it never asks during an update.
- On macOS, closing the window keeps the OCR engine and a running queue going.
  On Windows and Linux the app asks before closing while OCR runs.
- Starting the app a second time brings the open window forward instead of
  starting a second copy.
- A crash of the OCR engine is shown, and Restart starts it again.

### OCR quality and correctness

- The app sends only image sizes DeepSeek-OCR-2 can process. On NVIDIA
  computers, PDFs and runs with cropping off used to fail for this reason. When
  the app changes a setting, it says so with a warning.
- Queued images on Macs now save their text in the run folder. Before, they
  were marked done, but no text file was written.
- Text cut off by the length limit is reported as truncated, with a warning,
  instead of ending silently.
- Model output is parsed by one strict reader: no stray tags in the text,
  every box of a multi-box line is drawn, and lines that contain `<` are kept.
- Arabic, Hebrew, Chinese, Japanese and Korean results display in the right
  direction and with the right glyphs.
- Images are rotated as the camera recorded them, transparent areas become
  white, and 16-bit images are read correctly.
- File names with quotes, `#`, `?` or `%` work. A file named
  `Q3 "final" report.pdf` used to fail.
- Password-protected PDFs and oversized images give a clear error.
- Searchable PDFs keep the original pages and add an invisible text layer on
  top, so vector text and image quality stay as they were. Pages that already
  have text are copied unchanged. You can choose the OCR language per export,
  and the app finds Tesseract in more places, including its Windows install
  folders. The export reads one page at a time, so a long scan needs little
  free disk space.
- On NVIDIA computers the model loads in half precision straight from disk,
  which needs much less memory while loading. GPUs older than the RTX 30 series
  get the data-type fix in every installer.

### Queue

- One OCR job runs at a time. A single OCR and a queue run can no longer
  overwrite each other's progress and results.
- Retry Failed works. A failed item keeps its file, so it can run again.
- Each item has its own buttons: Copy its text, Open its folder, Show its result
  file in Finder or Explorer, Retry it after a failure, and Remove it while it
  waits or after it failed or was canceled. Retry and Remove appear only while
  no run is going.
- Files can be dropped on the queue. Unsupported files are named, not silently
  skipped.
- A finished item whose text was cut off reads "Completed, may be incomplete",
  with the reason in its tooltip.
- Cancel keeps the items that finished. A PDF stopped between pages goes back
  to pending.
- An item removed through the MCP server or the API while a run is going is
  skipped, unless it is the one being read.
- Every item saves its text, the raw model output, its figures and a
  `metadata.json` in a short folder name that works on every system, even for
  very long or non-Latin file names. A folder name never ends in what looks
  like an extension, so macOS never takes it for an app (`Invoice.app.pdf`).
- Files are checked when you add them. The app lists every skipped file with
  the reason, and large selections are sent in batches.
- Add Folder skips hidden files and the `._` files macOS writes on external
  drives, and says how many files and subfolders it left out.
- Progress never passes 100%, and the queue summary is readable in both themes.
- A queue the MCP server adds and starts shows in the app, with its Pause and
  Cancel. A run that fails shows the error in place of the live preview. The
  queue lives in the OCR engine, so after the engine stops the app says it
  came back empty.

### MCP server and plugin

- The MCP server finds the running app through a file the app writes at
  start, and sends the app's token with every request. Fixed port 5000 is
  gone.
- Every error from the app's local server, including an unknown address or
  method, is JSON. All but the access checks' 401 and 403 answers carry an
  `error_code`. `POST /queue/retry/<id>` retries one
  item, and `/queue/status` names each item's result folder and files, and
  for a PDF the pages it read ([docs/backend-api.md](docs/backend-api.md)).
- Every tool is asynchronous. Long waits return `timeout` so the client can
  call again, and progress is reported while the queue runs.
- Results are deleted only after the user confirms the exact list of run
  folders, and only if they have not changed since.
- Retention rules match the app. The server cannot turn on cleanup at startup.
- Diagnostics are redacted like the app's and are written only to Downloads or
  the app's diagnostics folder.
- PDF results can come back page by page, and single OCR results report their
  folder.
- The Claude Code plugin ships its own copy of the server and starts it with
  `uv`, so it needs no repository checkout or Python setup. Install it from
  this repository's marketplace:
  `/plugin marketplace add jmoore2333/deepseek-ocr-client`, then
  `/plugin install deepseek-ocr@deepseek-ocr-client`.
- The server needs `mcp` 1.25 or newer, below 2. The plugin installs the
  package versions of the release date, the ones this release was tested with.

### Platforms and runtime

- Supported computers are checked before anything is downloaded, with a
  message that says what is supported.
- The Python environment is installed from locked package lists with checked
  hashes, so every install of a release gets the same packages. The bundled
  `uv` installer is pinned and checked too.
- Setup and model downloads use the system proxy settings (including automatic
  proxy configuration) and the certificates the system trusts. Your own `uv`
  and Python settings no longer change what setup installs.
- Setup checks free disk space first and can be cancelled with Cancel Setup.
  A new runtime is built beside the old one and replaces it only after it
  passes its checks. An update of an existing runtime (new package versions)
  happens in place; if it fails its checks, Restart OCR engine rebuilds it.
- Setup errors say what went wrong: a missing Visual C++ runtime on Windows, a
  full disk, a certificate or proxy problem, or a failed download. Details and
  Export Diagnostics are one click away.
- The model is pinned to reviewed versions and checked file by file. A cached
  model loads without network access, downloads show their progress, can be
  cancelled and stop when no data arrives (a slow connection is not taken for
  a stalled one), and damaged files are downloaded again.
  A cancelled or interrupted download continues where it stopped: the model
  is downloaded over plain HTTPS, without the Xet client, unless
  `HF_HUB_DISABLE_XET=0` is set.
- Model loading shows its stages: checking, downloading and loading. Cancel
  Load stops it at any point, and a load no longer gives up after 20 minutes
  while it is still making progress.

### Interface

- Basic mode, the default for new installs, uses the recommended settings.
  Advanced mode marks custom settings and can reset them.
- Buttons follow the state of the OCR engine and say why they are disabled.
  Run OCR during a model load waits for the model.
- Errors are one plain sentence, with the original text under Details. Every
  error code of the OCR engine and of setup has its own message and says what
  to try next. Startup failures show a short summary with Restart, Copy details
  and Export Diagnostics.
- A note under each result says when it may be incomplete: pages cut off by the
  length limit, the engine's warnings, and the settings it used when they differ
  from yours.
- Open Folder opens the folder of the result you are looking at.
- The window opens at 1440 by 900 pixels (smaller on smaller screens) and can
  shrink to 1024 by 700 without hiding any button.
- The page range is checked as you type and accepts full-width digits.
- Keyboard and screen reader support: the image viewer works with the keyboard
  and Escape, progress stages and messages are announced, focus is visible and
  stays in the queue after Retry or Remove, and the app follows the system's
  reduced-motion setting.
- The link to the third-party model blog is gone.

### Build and release

- Installers are named `DeepSeek-OCR-2-Client-<version>-<os>-<arch>`, and every
  release has a `SHA256SUMS.txt` file to check downloads against.
- The macOS app is no longer reported as "damaged". On the first launch you
  approve it once under Privacy & Security
  ([docs/install.md](docs/install.md#macos)).
- Releases are built by GitHub Actions from the release tag, with locked
  dependencies, and published by hand from a draft.
- Every build records the commit it was built from. Export Diagnostics and the
  macOS About window show it.
- The app has no auto-updater, and releases no longer ship update files.
- Developing the app needs Node.js 22.12 or newer.

## 2.0.2 and earlier

See the [GitHub releases](https://github.com/jmoore2333/deepseek-ocr-client/releases)
for 2.0.2, 2.0.1 and 2.0.0. Do not use them: they delete your data on macOS and
Windows and have the security problems fixed in 2.1.0.
