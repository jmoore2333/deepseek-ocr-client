---
name: ocr-single-file
description: Extract text from one image or PDF with the DeepSeek OCR desktop app. Use when the user asks to OCR, read or transcribe a single document, scan, screenshot, photo or PDF.
---

To OCR one file with DeepSeek OCR:

1. Call `backend_status`.
   - If `backend_reachable` is false, tell the user to open the DeepSeek OCR app and show them the `error` text. Do not retry in a loop.
2. Check the file type. Supported: `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.webp`, `.pdf`. TIFF is not supported; ask the user to convert it to PNG or PDF first.
3. If the file is a PDF, ask the user which pages they need (for example `1-3,5`) before running OCR. An empty range means every page.
4. Choose the settings. DeepSeek-OCR-2 reads a 1024 px global view plus 768 px crops:
   - **Balanced** (default): `base_size=1024, image_size=768, crop_mode=true`. Best for dense pages and small print.
   - **Fast**: `base_size=1024, image_size=768, crop_mode=false`. One view of the page; quicker, less detail.
   These settings only matter on the NVIDIA runtime. On Apple Silicon (`runtime_backend: "mlx"` in `backend_status`) the app ignores them and both run the same way, so do not offer Fast as quicker there.
   Use `prompt_type="document"` for markdown with layout, `"ocr"` for plain text.
5. Call `ocr_process_file` with the file path (absolute, or starting with `~/`), the settings, and `pdf_page_range` for a PDF.
   - `status: "model_loading"`: call `model_load` with `wait_seconds=300` (the first load downloads several GB), then call `ocr_process_file` again.
   - `status: "running"` (a long PDF): call `queue_wait_for_completion`; while it returns `status: "timeout"`, call it again. Its result lists the saved result file.
   - An error saying the app is busy, or that another OCR job is already starting or running: wait with `queue_wait_for_completion`, or add the file with `queue_add_files` instead.
6. Give the user the text. A PDF's text marks each page (`## Page N` in document mode, `--- Page N ---` otherwise); if the user wants the pages separately, call with `include_page_texts=true` to get `page_texts: [{page, text}]` instead of `text`. For a PDF, when `inline_text_truncated` is true, also give `result_file`, which holds the full text.
7. Mention `runtime_backend` and the settings used (`applied_settings` when present).
