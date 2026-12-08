# Backend API

`backend/ocr_server.py` is the local OCR engine behind the desktop app and the
MCP server. This page describes its HTTP API for clients (the Electron main
process, `backend/mcp_server.py`, scripts) and the behaviour behind it. The
e2e mock backend (`tests/e2e/mock_backend.js`) follows the same contract.

## Supported hardware

The backend refuses to load the model on anything else, before any download
(`/load_model` answers `422` with `error_code: "unsupported_hardware"`):

| Platform | Runtime | Minimum |
| --- | --- | --- |
| Apple Silicon Mac | MLX (`mlx-community/DeepSeek-OCR-2-8bit`) | macOS 14 |
| Windows or Linux with an NVIDIA GPU | PyTorch + CUDA (`deepseek-ai/DeepSeek-OCR-2`) | compute capability 6.0 (Pascal), about 8 GB of video memory, a current driver |

Not supported: CPU-only computers, Intel Macs, macOS 13 or older, and PyTorch
on a Mac (MPS). On Apple Silicon the backend always picks MLX when it is
installed. Before loading, a CUDA GPU must pass a tiny kernel test, which
catches driver and toolkit mismatches before gigabytes are read.

GPUs with compute capability 8.0 or newer (Ampere+) run in bfloat16 and use
FlashAttention 2 when the `flash_attn` package is installed; older GPUs run in
float16 with a patch for the vision encoder's data type.

## Connection and authentication

The desktop app starts the backend with a fresh token, instance id and a free
loopback port, and the backend writes a discovery file
(`<userData>/backend.json`, or `DEEPSEEK_OCR_DISCOVERY_FILE`) with `url`,
`port`, `token`, `instance`, `pid`, `app_version` and `data_dir`.

Every request, `/health` included:

- must carry `X-DeepSeek-Token: <token>`, else `401`;
- must not carry an `Origin` header (browsers), else `403`;
- must use `Host: 127.0.0.1:<port>` or `localhost:<port>`, else `403`.

Responses carry `Cache-Control: no-store` and no CORS headers. These three
rejections use the short body `{"success": false, "error": "<text>"}`.

## Errors

Every other failure has this body, with an HTTP status that matches it:

```json
{"success": false, "status": "error", "error_code": "too_large",
 "error": "The upload is larger than the 512 MB limit.", "message": "The upload is larger than the 512 MB limit."}
```

`error` and `message` hold the same readable text. Some errors add fields,
named below.

| error_code | HTTP | Meaning |
| --- | --- | --- |
| `no_file` | 400 | The request has no file part. |
| `invalid_parameter` | 400 | A form field is invalid (`prompt_type`, a size, `crop_mode`, `pdf_page_range`, `page_labels_json`). |
| `unsupported_file` | 400 | Not a PDF, PNG, JPEG, GIF, BMP or WebP file, judged by content (a file whose content does not match its extension is refused). |
| `pdf_invalid` | 400 | Not a readable PDF, or password-protected. |
| `invalid_input` | 400 | An uploaded file could not be stored or read (for example a full disk). |
| `too_large` | 413 | Over a limit: upload size, image pixels, PDF pages, queue length or queue size (see Limits). |
| `busy` | 409 | Another job runs (see Jobs); adds `running_job` and `requested_job` (not for a second `/queue/process` during a queue run). Also: clearing, retrying or removing the processing item during a queue run. |
| `not_processing` | 409 | Pause, resume or cancel without a queue run. |
| `not_loading` | 409 | `/load_model/cancel` without a load in progress. |
| `not_found` | 404 | Unknown queue item, a missing `/outputs` file, no page being read (`/current_page_image`), or an unknown route: an unknown path, a known path with another method, or `//` in a route's fixed part (`//health`, `/queue//status`; below `/outputs/` it is part of the file path). |
| `not_retryable` | 409 | `POST /queue/retry/<id>` for an item that is not failed or canceled; adds `item_status`. |
| `input_missing` | 409 | `POST /queue/retry/<id>` for an item whose uploaded copy is gone. |
| `unsupported_hardware` | 422 | See Supported hardware. |
| `offline_model_missing` | 503 | Model files are missing and huggingface.co cannot be reached (or downloads are switched off). |
| `download_failed` | 502 | The download started but failed (stall, TLS or proxy problem, disk full, a file failed its checksum). |
| `load_failed` | 500 | The files are present but loading failed (out of memory, broken install, invalid model override). |
| `cancelled` | 409 | The load was cancelled. |
| `ocr_failed` | 500 | Inference failed for a single OCR request. |
| `queue_failed` | 500 | The queue run itself failed (items failing on their own are reported per item). |
| `tesseract_missing` | 503 | Searchable PDF export: Tesseract is not installed. The message names how to install it. |
| `language_missing` | 400 | Searchable PDF export: no Tesseract language data for the requested language, or an invalid language code. |
| `tesseract_failed` | 500 | Searchable PDF export: Tesseract failed or took over 5 minutes on a page. |
| `internal_error` | 500 | Anything else. |

Where the load errors (`unsupported_hardware` … `cancelled`) arrive:

- `POST /load_model` answers with an error only when it refuses to start:
  `422 unsupported_hardware`, or `500 load_failed` when no runtime is installed
  or the model override is invalid. Nothing is downloaded in these cases.
- Every other load failure (`offline_model_missing`, `download_failed`,
  `load_failed`, `cancelled`) happens after `/load_model` has answered
  `{"success": true, "status": "loading"}`. It shows up in `GET /progress` as
  `status: "error"` with `error_code` and `error`, and stays there until the
  next load or job.
- `/ocr` and `/queue/process` load the model on demand and wait for it, so they
  answer with any of these codes (and their HTTP status) when that load fails.

## Model loading

### POST /load_model

Starts loading in the background and answers at once:

```json
{"success": true, "status": "loading", "message": "Model loading started",
 "model_name": "mlx-community/DeepSeek-OCR-2-8bit", "model_revision": "17e005594620469a9aca994d21834f9886cc0b69"}
```

`status` is `"loaded"` when the model is ready already. Hardware is checked
first: an unsupported computer gets `422 unsupported_hardware` right away and
nothing is downloaded. Follow the load with `GET /progress`: a download or
load that fails later is reported there, not by this answer (see Errors).

The model is pinned to a reviewed revision:

| Runtime | Repository | Revision |
| --- | --- | --- |
| MLX | `mlx-community/DeepSeek-OCR-2-8bit` | `17e005594620469a9aca994d21834f9886cc0b69` |
| PyTorch | `deepseek-ai/DeepSeek-OCR-2` | `aaa02f3811945a91062062994c5c4a3f4c0af2b0` |

Loading is offline first: the backend checks the local Hugging Face cache
against `backend/model_manifest.json` (every file present at its reviewed size
and blob, and the git hash of every code and config file) without contacting
huggingface.co. A complete cache loads with no network at all, including
behind TLS inspection or a broken proxy. Only missing files and cached files
that fail this check (damaged, changed or linked to the wrong blob) are
downloaded, in a child process that can be stopped; a failing cached copy is
replaced, not reused. Every downloaded file is checked again (weights against
their sha256); one that still does not match is removed and the load ends with
`download_failed`. A download stalls out after `DEEPSEEK_OCR_DOWNLOAD_STALL_SECONDS`
without progress (default 300), not after a fixed time.

With no network and an incomplete cache, the error is
`offline_model_missing` (after about 25 seconds of retries by the Hugging Face
client). A new revision is never picked up on its own; updating the pin is a
code change.

### POST /load_model/cancel

Best effort: a download stops at once; a load that is reading weights stops
when that step ends. Answers `{"success": true, "status": "cancelling"}`, or
`409 not_loading`. The load then ends with `error_code: "cancelled"` in
`/progress`.

### GET /progress

```json
{"status": "loading", "stage": "downloading", "message": "Downloading model files: 1.2 GB of 6.6 GB",
 "progress_percent": 14, "chars_generated": 0, "raw_token_stream": "", "current_page_image": "",
 "job_id": null, "job_kind": null, "timestamp": 1796753784.3,
 "download_bytes": 1288490188, "download_total_bytes": 7084439552,
 "download_files_done": 3, "download_files_total": 12}
```

| status | stage | Notes |
| --- | --- | --- |
| `idle` | `""` | Nothing runs. |
| `loading` | `resolving` | Checking the cache (usually well under a second). |
| `loading` | `downloading` | Adds `download_bytes`, `download_total_bytes` (int or null), `download_files_done`, `download_files_total` (int or null). |
| `loading` | `loading_weights` | Reading the weights onto the GPU (and a short warm-up on CUDA). |
| `loaded` | `complete` | The model is ready. |
| `error` | `failed` | Adds `error_code` and `error` (a load error from the table above). |
| `processing` | `ocr` or `queue` | A job runs; `job_id` and `job_kind` name it. `raw_token_stream` and `chars_generated` follow the model's output; `current_page_image` is the page being read. |

The `download_*`, `error_code` and `error` fields are present only in the
states that use them.

## Jobs

One job runs at a time: a single `/ocr` request or one `/queue/process` run.
The other is refused with `409 busy` (`running_job`: `"ocr"` or `"queue"`)
instead of waiting or sharing the GPU. Adding to the queue, status, progress
and searchable PDF export are not jobs and work at any time.

## OCR settings

Form fields shared by `/ocr` and `/queue/add`:

| Field | Default | Values |
| --- | --- | --- |
| `prompt_type` | `document` | `document` (Markdown with layout), `ocr` (plain text from the grounding output), `free` (plain OCR without layout), `figure` (parse a figure), `describe` (describe the image) |
| `base_size` | `1024` | whole number 64–8192 (then coerced, see below) |
| `image_size` | `768` | whole number 64–8192 (then coerced, see below) |
| `crop_mode` | `true` | `true`/`false` (also `1`/`0`, `yes`/`no`, `on`/`off`) |
| `pdf_page_range` | all pages | `1-3,5,8-` |

DeepSeek-OCR-2 can only encode three views, so the sizes are coerced and every
result reports both `requested_settings` and `applied_settings`, with one
warning per change:

- crop on: a 1024 global view (768 if 768 or less was requested) plus 768
  tiles, i.e. `image_size` 768;
- crop off: one 1024 view;
- MLX always uses `base_size` 1024;
- PDF fast mode (default on, `DEEPSEEK_OCR_PDF_FAST_MODE=0` turns it off)
  reads each page as one 1024 view with crop off, rendered at 144 dpi with the
  long side between 1024 and 1400 px.

## Results

### POST /ocr

Multipart form: `image` (the file; images and PDFs) plus the settings above.
The answer for an image:

```json
{"status": "success", "success": true, "job_id": "3f2a…", "prompt_type": "document",
 "result": "# Title\n\n![](images/0.jpg)\n\nBody text.", "raw_tokens": "<|ref|>title<|/ref|>…",
 "is_pdf": false, "truncated": false, "warnings": [],
 "figures": ["images/0.jpg"], "result_files": ["result.mmd", "raw_tokens.txt"], "generated_tokens": 412,
 "output_dir": "<data root>/outputs/single_20261208_131925_481", "run_folder": "single_20261208_131925_481",
 "requested_settings": {"base_size": 1024, "image_size": 768, "crop_mode": true},
 "applied_settings": {"base_size": 1024, "image_size": 768, "crop_mode": true, "max_new_tokens": 4096},
 "boxes_image_path": null}
```

`raw_tokens` is the model's raw output with its grounding tokens (`<|ref|>`,
`<|det|>` boxes in 0–999 page coordinates), or `null` when the output has
none (usually `free`, `figure` and `describe`).

A PDF adds `page_count`, `source_page_count`, `page_labels` (1-based page
numbers), `page_texts`, `page_raw_tokens` (one entry per page, `null` for a
page without grounding tokens) and `page_truncated` (one boolean per page),
and `applied_settings` adds `pdf_fast_mode`, `render_dpi` and
`render_max_side`. A PDF's `result` joins the pages with `## Page N` headings
(`--- Page N ---` lines for plain-text prompts). For a PDF, `raw_tokens` is
always `null`: a client that draws boxes must take them from the
`page_raw_tokens` entry of the page it shows (the desktop app draws
`raw_tokens` over its single preview image, and shows the `ocr` prompt's
text from `raw_tokens` when present, so all pages there would draw every
page's boxes on one page and lose the page separators).

`truncated` is true when generation reached its token cap without an end
token (for a PDF: when any page did). The text may then be incomplete, a
cut-off grounding block is removed, and `warnings` says which cap to raise.
Caps: 4096 new tokens per image and per PDF page (`DEEPSEEK_OCR_MAX_NEW_TOKENS`,
`DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS`, up to upstream's 8192).

Each successful request saves its result in a new folder,
`<data root>/outputs/single_<date>_<time>_<ms>` (`_1`, `_2`, … when that name
is taken), named by `output_dir` (full path) and `run_folder` (folder name):
`result.mmd` (`document`) or `result.txt` (other prompts), `raw_tokens.txt`
(`document` and `ocr` prompts with grounding output; for a PDF all pages under
`--- Page N ---` lines), and cropped figures in `images/` (PDF figures are
named `p<page>_<n>.jpg`); `figures` and the `images/…` links in `result` are
relative to that folder. The files are written in scratch first and moved into
the new folder when the request succeeds, so a failed request leaves no folder
behind, and no request ever replaces or deletes an earlier result. (Before
2.1.0 each single OCR overwrote the previous one's files directly in
`outputs/`; files left there by those versions are never touched.)

Model output is post-processed by the backend itself
(`backend/ocr_postprocess.py`): coordinates are parsed as integers and nothing
the model writes is ever evaluated. Upstream's own `infer(save_results=True)`
path is never used.

### GET /outputs/&lt;path&gt;

Serves a file below `<data root>/outputs/`, e.g. a figure referenced by
`result`: `/outputs/<run_folder>/images/0.jpg`. A path that leaves `outputs/`, a
folder or a missing file is `404 not_found`.

## Queue

### POST /queue/add

Multipart form: one or more `files` parts plus the settings above (shared by
all files of the request). Files are checked one by one and stored as copies
in the data root's scratch folder until they are processed:

```json
{"status": "success", "success": true, "added": 2,
 "files": [{"id": 7, "filename": "scan.png", "input_type": "image",
            "applied_settings": {"base_size": 1024, "image_size": 768, "crop_mode": true}}],
 "skipped": [{"filename": "notes.txt", "reason": "Unsupported file type \".txt\". …", "error_code": "unsupported_file"}],
 "queue_length": 9, "queue_full": false,
 "requested_settings": {"base_size": 1024, "image_size": 768, "crop_mode": true}}
```

Each file is handled on its own: a file that fails for any reason is listed in
`skipped` with its `error_code` (`internal_error` for an unexpected failure,
which is logged) and its copy is removed, while the other files of the request
are still added. So `files` and `skipped` always match what the queue holds.
When no file could be added, the answer is an error (`400`, `413` for size
limits, `500` for `internal_error`) whose `error_code` is the first skipped
file's, with the same `skipped` list, `added: 0` and `queue_length`.
`queue_full: true` means the item or byte limit of the queue was reached;
later files would be refused too. The limits are checked again at the moment
an item is appended, so concurrent requests cannot pass them together. The
desktop app sends large selections in batches of at most 50 files and 64 MB.

### POST /queue/process

Processes pending items one at a time until none are left; items added during
the run are processed too, and items removed before their turn are skipped.
Answers when the run ends:

```json
{"status": "success", "success": true, "queue_folder": "<data root>/outputs/queue_20261208_131925_481",
 "completed": 2, "failed": 0, "total": 2, "canceled": false, "truncated": 0,
 "results": [{"id": 7, "filename": "scan.png", "status": "completed", "output_dir": "…/file_007_scan",
              "result_files": ["result.mmd", "raw_tokens.txt"], "truncated": false, "warnings": []}]}
```

A run without pending items creates no folder (`queue_folder: null`). Each run
gets its own folder `queue_YYYYmmdd_HHMMSS_fff` (with `_1`, `_2` … if taken),
and each item a subfolder `file_<item id>_<name>` with `result.mmd` or
`result.txt`, `raw_tokens.txt`, `images/` and `metadata.json` (settings
requested and applied, `truncated`, `page_truncated`, `warnings`, the model and
revision). Folder names are short, portable versions of the file name (long,
CJK or reserved names included). `queue_summary.json` lists the run. PDF
results also carry `page_truncated`; failed items carry `error`.

Item life cycle:

- completed: the uploaded copy is deleted;
- failed: the copy is kept so Retry Failed can run it again;
- cancel during an image: the item finishes and is kept; cancel between two
  PDF pages: the item goes back to `pending` (its folder gets `metadata.json`
  with status `canceled` and no results).

### GET /queue/status

`total`, `pending`, `processing`, `completed`, `failed`, `paused`,
`cancel_requested`, `is_processing`, `can_retry_failed`, `current_file`
(`id`, `filename`, `prompt_type`, `image_path`, `progress`,
`progress_detail`) and `items`; each item has `id`, `filename`, `input_type`,
`status`, `progress`, `progress_detail`, `error`, `truncated`, `warnings`,
`output_dir` (the item's folder in its queue run, full path; `null` while
the item is pending), `result_files` (file names in `output_dir`, as in the
`/queue/process` results; empty until the item completes), and for PDFs
`page_truncated` and `page_labels` (`page_truncated[i]` belongs to PDF page
`page_labels[i]`; both empty until the item completes). `GET /diagnostics` leaves out `output_dir` and
`result_files`, because the folder names come from the document names.

### Queue controls

| Route | Answer |
| --- | --- |
| `POST /queue/pause`, `/queue/resume`, `/queue/cancel` | `{"success": true, "message": …}`; `409 not_processing` without a run. |
| `POST /queue/retry_failed` | `{"success": true, "retried": 1, "missing": 0, "missing_items": []}`; failed items whose uploaded copy is gone stay failed and are listed in `missing_items`. `409 busy` during a run. |
| `POST /queue/retry/<id>` | Moves one failed or canceled item back to `pending`: `{"success": true, "item": {…}}` with the item as `/queue/status` lists it. `404 not_found` for an unknown id, `409 not_retryable` for an item in another state, `409 input_missing` when its uploaded copy is gone (the item stays failed), `409 busy` during a run. |
| `POST /queue/clear` | Removes all items and their uploaded copies; `409 busy` during a run. Result folders are kept. |
| `DELETE /queue/remove/<id>` | Removes one item and its uploaded copy; `404 not_found`, or `409 busy` for the item being processed. |

## Searchable PDF

### GET /searchable_pdf/capabilities

```json
{"tesseract_available": true, "tesseract_version": "5.5.5", "tesseract_path": "/opt/homebrew/bin/tesseract",
 "languages": ["deu", "eng"], "default_language": "eng", "install_hint": null}
```

`languages` lists the installed language data (without `osd`).
`default_language` is `DEEPSEEK_OCR_TESSERACT_LANG` or `eng`. Without
Tesseract, `install_hint` says how to install it on this platform. Tesseract is
looked up in `TESSERACT_CMD`/`TESSERACT_PATH`, on `PATH`, in the Homebrew and
system folders, and on Windows in the UB Mannheim installer folders.

### POST /searchable_pdf

Multipart form: `pdf` (the source PDF), optional `language` (`eng`,
`eng+deu`, …; default as above) and optional `page_labels_json` (a JSON list of
1-based pages to export; default all pages; a page outside the PDF gives
`pdf_invalid`).

The answer is the PDF (`application/pdf`, attachment
`<name>-searchable.pdf`) with headers `X-Text-Layer-Pages` (pages that got a
text layer), `X-Skipped-Text-Pages` (pages that already had text) and
`X-Tesseract-Language`.

The original pages are kept as they are: vector text, images and quality are
not touched. Each page without text is rendered once (300 dpi, at most 40
megapixels), Tesseract turns the render into an invisible text-only page, and
that layer is placed over the original page, following its crop box and
rotation. Pages that already contain text are copied unchanged. Errors:
`tesseract_missing`, `language_missing`, `pdf_invalid`, `too_large` (more than
500 pages), `tesseract_failed`.

## Other routes

| Route | Content |
| --- | --- |
| `GET /health` | `status: "ok"`, `instance`, `app_version`, `runtime_backend` (`mlx`, `torch` or `unavailable`), `model_name`, `model_revision`, `model_loaded`, `loading_in_progress`, `active_job`, device fields. |
| `GET /model_info` | Model name, revision, `model_pinned`, `model_download_bytes`, cache folder and device fields. |
| `GET /diagnostics` | Runtime, model (`last_load_error` included), cache sizes, disk space, queue, progress and the log tail. Cache sizes come from walks bounded to 3 seconds for both folders together and 200,000 entries per folder; `sizes_complete` is false when a walk stopped early. `total_cache_bytes` is models plus outputs. |
| `GET /current_page_image` | The page image being processed; `404 not_found` when no page is being read. |

## Data folders

Below the data root (`DEEPSEEK_OCR_DATA_DIR`, set by the desktop app):

| Folder | Content |
| --- | --- |
| `models/` | Hugging Face cache (`HF_HOME`/`HF_HUB_CACHE`, or `DEEPSEEK_OCR_MODEL_CACHE_DIR`). |
| `outputs/` | One folder per run, which the backend never deletes or replaces: `queue_*` for each queue run (POST /queue/process) and `single_*` for each single OCR (POST /ocr). Only the app's retention cleanup, or the MCP server's, deletes them: after the user confirmed the exact list (Run Cleanup, `retention_cleanup_run`), or at app start after the user turned on cleanup at startup for these limits and this folder and confirmed what it deletes. |
| `tmp/session-<instance>/` | Copies of uploaded documents and rendered pages while they are needed. Removed when the backend exits; folders of backends that are gone are removed at the next start. |

## Limits

| Limit | Default | Variable |
| --- | --- | --- |
| Request size | 512 MB | `DEEPSEEK_OCR_MAX_UPLOAD_MB` |
| Form parts per request | 200 | — |
| Image pixels | 100 megapixels, read from the image header before anything is decoded (Pillow's decompression-bomb check, at twice this value, is answered as `too_large` too) | `DEEPSEEK_OCR_MAX_IMAGE_PIXELS` |
| Longest image side sent to the model | 4096 px (larger images are scaled down, with a warning) | `DEEPSEEK_OCR_MAX_IMAGE_SIDE` |
| PDF pages per OCR request or queue item | 500 | `DEEPSEEK_OCR_PDF_MAX_PAGES` |
| Queue items | 1000 | `DEEPSEEK_OCR_MAX_QUEUE_ITEMS` |
| Queued files waiting | 8192 MB | `DEEPSEEK_OCR_MAX_QUEUE_MB` |
| Searchable PDF pages | 500 | `DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PAGES` |

Images are normalized before inference: EXIF rotation is applied,
transparency is flattened onto white, and 16-bit images are scaled to 8 bits.

## Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `DEEPSEEK_OCR_DATA_DIR` | per-OS app data folder | Data root (`DEEPSEEK_OCR_CACHE_DIR` is the old name and still works). |
| `DEEPSEEK_OCR_MODEL_CACHE_DIR` | `<data root>/models` | Model cache. |
| `DEEPSEEK_OCR_HOST`, `DEEPSEEK_OCR_PORT`, `DEEPSEEK_OCR_API_TOKEN`, `DEEPSEEK_OCR_INSTANCE_ID`, `DEEPSEEK_OCR_DISCOVERY_FILE`, `DEEPSEEK_OCR_APP_VERSION` | set by the app | Connection (see above). |
| `DEEPSEEK_OCR_BACKEND` | automatic | `mlx` or `torch`; automatic picks MLX on Apple Silicon, else PyTorch. |
| `DEEPSEEK_OCR_GPU_TARGET` | set by the app | The setup's GPU target; `mlx` prefers MLX. |
| `DEEPSEEK_OCR_MODEL_NAME` + `DEEPSEEK_OCR_MODEL_REVISION` | pinned model | Use another repository; the revision must be a 40-character commit hash. `MODEL_NAME` is the old name and still works, with a warning. |
| `DEEPSEEK_OCR_OFFLINE`, `HF_HUB_OFFLINE` | off | Never download; a missing model is `offline_model_missing`. |
| `DEEPSEEK_OCR_DOWNLOAD_STALL_SECONDS` | 300 | Stop a download that makes no progress for this long (30–3600). |
| `DEEPSEEK_OCR_ENABLE_WARMUP` | on | Short warm-up inference after a CUDA load. |
| `DEEPSEEK_OCR_MAX_NEW_TOKENS` | 4096 | Token cap per image (256–8192). `DEEPSEEK_OCR_MAX_NEW_TOKENS_MPS` and `_OTHER` are older names for MLX and PyTorch. |
| `DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS` | 4096 | Token cap per PDF page (256–8192). |
| `DEEPSEEK_OCR_PDF_FAST_MODE` | on | See OCR settings. |
| `DEEPSEEK_OCR_PDF_RENDER_DPI`, `DEEPSEEK_OCR_PDF_MIN_SIDE`, `DEEPSEEK_OCR_PDF_MAX_SIDE` | 144, 1024, 2000 | PDF page rendering. |
| `DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY`, `DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY_MAX_NEW_TOKENS` | on, 2048 | On Linux, retry a page that ran out of GPU memory once with one 1024 view and a lower cap (with a warning). |
| `DEEPSEEK_OCR_TESSERACT_LANG` | `eng` | Default searchable PDF language. |
| `DEEPSEEK_OCR_TESSERACT_PSM` | Tesseract's default | Tesseract page segmentation mode. |
| `DEEPSEEK_OCR_SEARCHABLE_PDF_DPI`, `DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PIXELS` | 300, 40,000,000 | Searchable PDF page renders. |
| `TESSERACT_CMD`, `TESSERACT_PATH` | — | Full path of the Tesseract binary. |
| `DEVICE` | — | `cpu` or `mps` is refused as unsupported. |
| Limits | — | See Limits. |

Removed in 2.1.0 (ignored if set): `DEEPSEEK_OCR_ENABLE_TORCH_COMPILE`
(torch.compile had no effect on this model), `DEEPSEEK_OCR_PDF_EVAL_MODE`,
`DEEPSEEK_OCR_RENDER_SCALE`, `DEEPSEEK_OCR_TARGET_SIDE_MULTIPLIER`,
`DEEPSEEK_OCR_FAST_BASE_MAX`, `DEEPSEEK_OCR_FAST_IMAGE_MAX`,
`DEEPSEEK_OCR_FAST_DISABLE_CROP`, `DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY_BASE_MAX`,
`DEEPSEEK_OCR_LINUX_CUDA_OOM_RETRY_IMAGE_MAX` (sizes are now fixed by what the
model can encode), and `TRANSFORMERS_CACHE` (the backend uses `HF_HOME` and
`HF_HUB_CACHE`).

## Desktop app IPC

The renderer reaches the backend only through the main process
(`window.appAPI`). Failures come back as
`{success: false, error, error_code, http_status?, data?}`: `error_code` is the
backend's code from the table above, or one of `backend_unreachable` (no
answer), `request_failed` (an answer without a code), `file_missing` or
`file_unreadable` (a selected file could not be read). `data` holds the
backend's error body (for example `skipped` or `running_job`).

| Method | Channel | Notes |
| --- | --- | --- |
| `loadModel()` | `load-model` | |
| `cancelModelLoad()` | `cancel-model-load` | `POST /load_model/cancel` |
| `performOCR({imagePath, promptType, baseSize, imageSize, cropMode, pdfPageRange})` | `perform-ocr` | |
| `addToQueue({filePaths, …})` | `add-to-queue` | Sends batches; `data.skipped` also lists unreadable files and files not sent once the queue was full or the backend stopped answering. |
| `getSearchablePdfCapabilities()` | `get-searchable-pdf-capabilities` | |
| `saveSearchablePdf({sourcePdfPath, pageLabels, language})` | `save-searchable-pdf` | Checks Tesseract and the language before the save dialog; answers `{success, filePath, language, pagesWithNewText, pagesWithExistingText}`. |
