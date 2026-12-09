---
name: system-check
description: Check whether the DeepSeek OCR desktop app is running and ready, and diagnose setup problems. Use when troubleshooting OCR, checking setup, or verifying the app before a large job.
---

Check the DeepSeek OCR app without changing anything:

1. Call `backend_status`: app running, discovery file, model loaded, runtime and device, queue state, data folder.
2. Read `deepseek-ocr://preflight`: supported platforms, free disk space, setup state.
3. Read `deepseek-ocr://model-info`: model name and cache folder.
4. Read `deepseek-ocr://retention-policy`: cleanup settings (0 means unlimited).
5. Call `outputs_list_runs` with `limit=5`: the latest saved results and their sizes.

Report:
- **App**: running or not. If not, say to open the DeepSeek OCR app; if the error mentions a stale discovery file or a token, say to restart the app.
- **Model**: loaded or not, runtime backend and device.
- **Platform**: supported or not (Apple Silicon Mac on macOS 14 or later, or Windows/Linux x64 with a supported NVIDIA GPU).
- **Disk**: free space; warn when it is low for the model download.
- **Queue**: idle or processing; pending, completed and failed counts.
- **Results and retention**: number and size of saved runs; the cleanup policy.
- **Problems**: each one with a suggested fix.

For a support request, `diagnostics_export` returns a diagnostics bundle redacted like the app's own export: no document text, document names replaced by `<file:id>`, the home folder shown as `~`, and no API token (`include_logs=false` leaves out the backend log lines). It saves a file only when given an `output_path` inside `~/Downloads` or the app's diagnostics folder. Tell the user what it contains before they share it.
