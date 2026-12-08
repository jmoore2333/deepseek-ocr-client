---
name: ocr-batch-folder
description: OCR many images and PDFs, or a whole folder, with the DeepSeek OCR desktop app's queue. Use when the user wants to process several files or a directory at once.
---

To OCR a batch with DeepSeek OCR:

1. Call `backend_status`.
   - If `backend_reachable` is false, tell the user to open the DeepSeek OCR app and show them the `error` text.
2. If the model is not loaded, call `model_load` with `wait_seconds=300`. While it returns `status: "loading"`, call it again. The first load downloads several GB.
3. Call `queue_add_files` with `file_paths` set to the folder and/or files (absolute paths, or starting with `~/`). The server lists the folder itself; set `recursive=true` only if the user wants subfolders too.
   - Settings: `base_size=1024, image_size=768, crop_mode=true` (balanced, the default) or `crop_mode=false` (fast).
   - Report everything in `skipped` with its reason. TIFF files are not supported and are skipped.
   - If it refuses because there are more files than `max_files`, tell the user how many were found and ask before raising `max_files`.
4. Call `queue_start_processing`. It returns at once.
5. Call `queue_wait_for_completion`. While it returns `status: "timeout"`, call it again; the queue keeps running in the app between calls.
6. Report from the final result:
   - completed and failed counts, with the error of each failed file (`queue_summary.failed_items`)
   - `queue_folder`, the folder that holds the results
   - each file's `result_file` from `last_mcp_run.results`

The user can pause, resume or cancel with `queue_pause`, `queue_resume` and `queue_cancel`; `queue_retry_failed` puts failed files back in the queue. Do not call `queue_clear` or `queue_remove_item` unless the user asks.

Never delete saved results on your own. To free space, call `retention_cleanup_preview`, show the user the exact folders and sizes, and only after they confirm call `retention_cleanup_run` with those `run_folders` and `confirm=true`.
