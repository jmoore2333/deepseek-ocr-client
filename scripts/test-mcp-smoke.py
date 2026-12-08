#!/usr/bin/env python3
"""End-to-end smoke test for the MCP server (backend/mcp_server.py).

Starts the e2e mock backend (tests/e2e/mock_backend.js) on an OS-assigned port
with a fresh token, data folder and discovery file, then drives the MCP server
over stdio with raw JSON-RPC:

- initialize, tools/list (the exact tool set and its annotations), resources, prompts;
- model loading, adding files (folders, '~', TIFF and missing files), starting the
  queue and waiting for it, with a ping, a pause and a resume answered while the
  wait is in progress;
- which run a wait reports: this server's run, or a later run started outside it
  (as the app's Process Queue button would);
- single-file OCR of an image and a PDF, and two OCR calls at once (never two jobs
  in the backend at the same time);
- the results cleanup flow: preview, refusal without confirmation or with a
  confirmation_id that does not match the current folders, deletion of exactly
  the confirmed queue_* folders (links, other folders and files survive);
- the retention policy rules (startup cleanup cannot be enabled, no stricter limits
  while it is on, unknown keys are kept);
- diagnostics_export: no document names, document text, home path or token in the
  bundle (inline, saved or as a resource), and the refusals ('~/.zshrc',
  '~/x.json', relative paths, links);
- clear errors when the app is gone, the discovery file is stale, another
  program answers on the port, or DEEPSEEK_OCR_URL names another machine.

Everything lives in a temporary folder: HOME, USERPROFILE, APPDATA, LOCALAPPDATA,
XDG_CONFIG_HOME and XDG_DATA_HOME of the MCP server point into it, so the real
app profile is never read or written.

Usage:
    python scripts/test-mcp-smoke.py [--server-python PY | --uv] [--server-script PATH] [--node NODE] [--keep]

This script needs only the standard library. The MCP server runs with
--server-python (default: this interpreter), which needs mcp>=1.25,<2 and httpx,
or with --uv as 'uv run --quiet --script', the way the Claude Code plugin starts
it. --server-script tests another copy, such as mcp-plugin/server/mcp_server.py.
Exit status 0 means every check passed.
"""

import argparse
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = REPO_ROOT / "backend" / "mcp_server.py"
MOCK_BACKEND = REPO_ROOT / "tests" / "e2e" / "mock_backend.js"
PROTOCOL_VERSION = "2025-06-18"

EXPECTED_TOOLS = {
    "ocr_process_file",
    "queue_add_files",
    "queue_start_processing",
    "queue_wait_for_completion",
    "queue_status",
    "queue_pause",
    "queue_resume",
    "queue_cancel",
    "queue_retry_failed",
    "queue_clear",
    "queue_remove_item",
    "model_load",
    "backend_status",
    "outputs_list_runs",
    "retention_policy_update",
    "retention_cleanup_preview",
    "retention_cleanup_run",
    "diagnostics_export",
}
READ_ONLY_TOOLS = {
    "queue_wait_for_completion",
    "queue_status",
    "backend_status",
    "outputs_list_runs",
    "retention_cleanup_preview",
}
DESTRUCTIVE_TOOLS = {"queue_clear", "queue_remove_item", "retention_cleanup_run", "diagnostics_export"}
IDEMPOTENT_TOOLS = {"queue_pause", "queue_resume"}
EXPECTED_RESOURCES = {
    "deepseek-ocr://health",
    "deepseek-ocr://progress",
    "deepseek-ocr://model-info",
    "deepseek-ocr://queue/status",
    "deepseek-ocr://diagnostics",
    "deepseek-ocr://retention-policy",
    "deepseek-ocr://preflight",
}
EXPECTED_PROMPTS = {"ocr_single_file", "ocr_batch_folder", "system_check"}

# 1x1 PNG.
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c63f8cf000000030101005d4c8a6b0000000049454e44ae426082"
)
PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


class SmokeFailure(AssertionError):
    pass


CHECKS = []
SYMLINKS_SUPPORTED = True


def check(condition, message):
    if not condition:
        raise SmokeFailure(message)
    CHECKS.append(message)


def step(title):
    print(f"--- {title}", flush=True)


# ---------------------------------------------------------------------------
# Minimal MCP stdio client
# ---------------------------------------------------------------------------


class McpClient:
    def __init__(self, command, env, cwd, stderr_path):
        self._stderr = open(stderr_path, "wb")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            env=env,
            cwd=cwd,
        )
        self._messages = queue.Queue()
        self._responses = {}
        self._arrival_order = []
        self.notifications = []
        self._next_id = 0
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        for line in self.process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._messages.put((time.monotonic(), json.loads(line)))
            except ValueError:
                self._messages.put((time.monotonic(), {"invalid_line": line.decode("utf-8", "replace")}))
        self._messages.put((time.monotonic(), None))

    def _send(self, message):
        data = (json.dumps(message) + "\n").encode("utf-8")
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def send_request(self, method, params=None):
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        return self._next_id

    def notify(self, method, params=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def _pump(self, timeout):
        arrived_at, message = self._messages.get(timeout=timeout)
        if message is None:
            raise SmokeFailure("The MCP server closed its stdout (it exited); see its stderr log.")
        if "invalid_line" in message:
            raise SmokeFailure(f"The MCP server wrote a non-JSON line to stdout: {message['invalid_line']!r}")
        if "id" in message and ("result" in message or "error" in message):
            self._responses[message["id"]] = (arrived_at, message)
            self._arrival_order.append(message["id"])
        else:
            self.notifications.append(message)

    def wait_response(self, request_id, timeout=30.0):
        deadline = time.monotonic() + timeout
        while request_id not in self._responses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SmokeFailure(f"No response to request {request_id} within {timeout} s")
            try:
                self._pump(remaining)
            except queue.Empty:
                continue
        return self._responses[request_id]

    def arrived_before(self, first_id, second_id):
        order = self._arrival_order
        return first_id in order and (second_id not in order or order.index(first_id) < order.index(second_id))

    def request(self, method, params=None, timeout=30.0):
        _, message = self.wait_response(self.send_request(method, params), timeout)
        if "error" in message:
            raise SmokeFailure(f"{method} failed: {message['error']}")
        return message["result"]

    def start_tool_call(self, name, arguments=None, progress_token=None):
        params = {"name": name, "arguments": arguments or {}}
        if progress_token is not None:
            params["_meta"] = {"progressToken": progress_token}
        return self.send_request("tools/call", params)

    def call_tool(self, name, arguments=None, timeout=60.0, progress_token=None):
        request_id = self.start_tool_call(name, arguments, progress_token)
        _, message = self.wait_response(request_id, timeout)
        if "error" in message:
            raise SmokeFailure(f"tools/call {name} failed at the protocol level: {message['error']}")
        return message["result"]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        self._stderr.close()


def tool_text(result):
    return "\n".join(item.get("text", "") for item in result.get("content", []) if item.get("type") == "text")


def tool_data(result):
    """The structured result of a successful tool call."""
    if result.get("isError"):
        raise SmokeFailure(f"Tool call failed: {tool_text(result)}")
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    return json.loads(tool_text(result))


def ok(client, name, arguments=None, timeout=60.0):
    return tool_data(client.call_tool(name, arguments, timeout))


def expect_error(client, name, arguments, fragment, timeout=60.0):
    result = client.call_tool(name, arguments, timeout)
    text = tool_text(result)
    check(result.get("isError") is True, f"{name} {arguments} is refused (isError true)")
    check(fragment.lower() in text.lower(), f"{name} error mentions {fragment!r} (got: {text[:300]!r})")
    return text


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def clean_environment():
    """This process's environment without app, mock and Hugging Face settings."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DEEPSEEK_", "MOCK_", "HF_")) and key not in ("PYTHONHOME", "PYTHONPATH")
    }


def start_mock_backend(node, data_dir, discovery_file, log_path):
    env = clean_environment()
    env.update({
        "DEEPSEEK_OCR_HOST": "127.0.0.1",
        "DEEPSEEK_OCR_PORT": "0",
        "DEEPSEEK_OCR_API_TOKEN": secrets.token_hex(32),
        "DEEPSEEK_OCR_INSTANCE_ID": str(uuid.uuid4()),
        "DEEPSEEK_OCR_APP_VERSION": "mcp-smoke",
        "DEEPSEEK_OCR_DATA_DIR": str(data_dir),
        "DEEPSEEK_OCR_CACHE_DIR": str(data_dir),
        "DEEPSEEK_OCR_MODEL_CACHE_DIR": str(data_dir / "models"),
        "DEEPSEEK_OCR_DISCOVERY_FILE": str(discovery_file),
    })
    log = open(log_path, "wb")
    # The mock exits when its stdin closes (it was "started by the app").
    process = subprocess.Popen(
        [node, str(MOCK_BACKEND)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=log,
        env=env,
        cwd=str(REPO_ROOT),
    )
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log.close()
            raise SmokeFailure(f"The mock backend exited early (code {process.returncode}); see {log_path}")
        if discovery_file.is_file():
            try:
                record = json.loads(discovery_file.read_text(encoding="utf-8"))
            except ValueError:
                record = None
            if record and record.get("url"):
                return process, log, record
        time.sleep(0.1)
    process.kill()
    log.close()
    raise SmokeFailure("The mock backend did not write its discovery file within 20 s")


def stop_process(process, log=None):
    if process is not None and process.poll() is None:
        try:
            process.stdin.close()
        except (OSError, AttributeError):
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    if log is not None:
        log.close()


class ForeignServiceHandler(http.server.BaseHTTPRequestHandler):
    """Answers like an unrelated program (AirPlay on port 5000 answers 403 HTML)."""

    def do_GET(self):  # noqa: N802 - http.server API
        body = b"<html><body>Forbidden</body></html>"
        self.send_response(403)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def free_closed_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def write_discovery(path, url, data_dir):
    path.write_text(
        json.dumps({"schema": 1, "url": url, "port": 0, "token": "smoke-token", "instance": "smoke", "data_dir": str(data_dir)}),
        encoding="utf-8",
    )


def set_mtime(path, days_ago):
    stamp = time.time() - days_ago * 86400
    os.utime(path, (stamp, stamp))


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def check_listings(client):
    step("tools/list, resources/list, prompts/list")
    tools = {tool["name"]: tool for tool in client.request("tools/list")["tools"]}
    check(set(tools) == EXPECTED_TOOLS, f"tool set is exactly the expected {len(EXPECTED_TOOLS)} tools (got {sorted(tools)})")
    for name, tool in tools.items():
        annotations = tool.get("annotations") or {}
        check(bool(annotations.get("title")), f"{name} has a title annotation")
        if name in READ_ONLY_TOOLS:
            check(annotations.get("readOnlyHint") is True, f"{name} is marked readOnlyHint")
        else:
            check(annotations.get("readOnlyHint") is False, f"{name} is not marked read-only")
            check(
                annotations.get("destructiveHint") is (name in DESTRUCTIVE_TOOLS),
                f"{name} destructiveHint is {name in DESTRUCTIVE_TOOLS}",
            )
        if name in IDEMPOTENT_TOOLS:
            check(annotations.get("idempotentHint") is True, f"{name} is marked idempotentHint")
    check(tools["model_load"]["annotations"].get("openWorldHint") is True, "model_load is marked openWorldHint")
    resources = {item["uri"] for item in client.request("resources/list")["resources"]}
    check(resources == EXPECTED_RESOURCES, f"resource set is the expected one (got {sorted(resources)})")
    prompts = {item["name"] for item in client.request("prompts/list")["prompts"]}
    check(prompts == EXPECTED_PROMPTS, f"prompt set is the expected one (got {sorted(prompts)})")
    rendered = client.request("prompts/get", {"name": "ocr_single_file", "arguments": {"file_path": "/x.pdf"}})
    prompt_text = json.dumps(rendered)
    check("tif" not in prompt_text.lower(), "the single-file prompt does not offer TIFF")
    check("pages" in prompt_text, "the single-file prompt asks for the PDF page range")


def check_status_and_model(client, record, data_dir):
    step("backend_status and model_load")
    status = ok(client, "backend_status")
    check(status["backend_reachable"] is True, "backend_status reports the backend as reachable")
    check(status.get("instance_matches_discovery_file") is True, "backend_status confirms the instance")
    check(status.get("outputs_dir") == str(data_dir / "outputs"), "outputs_dir comes from the discovery file's data_dir")
    check(record["token"] not in json.dumps(status), "backend_status never shows the token")
    loading = ok(client, "model_load", {"wait_seconds": 30}, timeout=60)
    check(loading["status"] == "loaded", "model_load waits until the model is loaded")


def check_inputs(client, inputs, home):
    step("input contract: folders, '~', TIFF, missing files")
    result = ok(
        client,
        "queue_add_files",
        {
            "file_paths": [
                str(inputs["folder"]),
                "~/home-inputs/home.png",
                str(inputs["tif"]),
                str(inputs["folder"] / "missing.png"),
            ]
        },
    )
    added = {item["filename"] for item in result["files"]}
    check(added == {"a.png", "b.pdf", "home.png"}, f"folder files and '~/...' are added (got {sorted(added)})")
    check(
        any(item["path"] == str(home / "home-inputs" / "home.png") for item in result["files"]),
        "'~' expands to the home folder",
    )
    reasons = {Path(item["path"]).name: item["reason"] for item in result["skipped"]}
    check("TIFF" in reasons.get("scan.tif", ""), "a TIFF is skipped with a TIFF reason")
    check(reasons.get("missing.png") == "not found", "a missing file is reported as not found")
    check(result["folders"][0]["files_found"] == 2, "the folder scan ignores hidden and unsupported files")
    removed = ok(client, "queue_remove_item", {"item_id": result["files"][0]["id"]})
    check(removed.get("status") == "success", "queue_remove_item removes an item")
    cleared = ok(client, "queue_clear")
    check(cleared.get("status") == "success", "queue_clear empties the queue")
    expect_error(client, "queue_add_files", {"file_paths": [str(inputs["tif"])]}, "TIFF")
    expect_error(client, "ocr_process_file", {"file_path": str(inputs["tif"])}, "TIFF")
    expect_error(client, "ocr_process_file", {"file_path": str(inputs["folder"] / "missing.png")}, "not found")
    expect_error(client, "ocr_process_file", {"file_path": str(inputs["folder"])}, "folder")
    expect_error(client, "queue_start_processing", {}, "No pending items")


def check_queue_flow(client, inputs, outputs_dir):
    step("queue add/start/wait with ping, pause and resume during the wait")
    files = [str(path) for path in inputs["pdfs"]] + [str(inputs["png"])]
    added = ok(client, "queue_add_files", {"file_paths": files})
    check(added["added"] == len(files), f"all {len(files)} batch files are added")
    listed = ok(client, "retention_cleanup_run", {"run_folders": ["queue_old_b"]})
    started = ok(client, "queue_start_processing")
    check(started["status"] == "started", "queue_start_processing returns at once with status started")

    short = ok(client, "queue_wait_for_completion", {"timeout_seconds": 1, "poll_interval": 1}, timeout=30)
    check(short["status"] == "timeout" and short["still_processing"] is True, "a short wait returns status timeout")

    expect_error(
        client,
        "retention_cleanup_run",
        {"run_folders": ["queue_old_b"], "confirm": True, "confirmation_id": listed["confirmation_id"]},
        "processing",
    )
    check((outputs_dir / "queue_old_b").is_dir(), "nothing is deleted while the queue is processing")

    wait_id = client.start_tool_call(
        "queue_wait_for_completion", {"timeout_seconds": 120, "poll_interval": 1}, progress_token="wait-1"
    )
    time.sleep(0.3)
    ping_sent = time.monotonic()
    ping_id = client.send_request("ping")
    ping_arrived, ping_message = client.wait_response(ping_id, timeout=10)
    check("result" in ping_message, "ping is answered during queue_wait_for_completion")
    check(ping_arrived - ping_sent < 2.0, f"ping is answered promptly ({ping_arrived - ping_sent:.2f} s)")
    check(client.arrived_before(ping_id, wait_id), "the ping answer arrives before the wait finishes")

    pause_id = client.start_tool_call("queue_pause")
    _, pause_message = client.wait_response(pause_id, timeout=10)
    check(not pause_message["result"].get("isError"), "queue_pause works during the wait")
    check(client.arrived_before(pause_id, wait_id), "queue_pause is answered before the wait finishes")
    paused = ok(client, "queue_status", timeout=10)
    check(paused.get("paused") is True, "queue_status reports the queue as paused")
    time.sleep(0.5)
    ok(client, "queue_resume", timeout=10)

    _, wait_message = client.wait_response(wait_id, timeout=120)
    outcome = tool_data(wait_message["result"])
    check(outcome["status"] == "completed", "queue_wait_for_completion reports completed")
    run = outcome["last_mcp_run"]
    check(outcome["last_run_started_here"] is True, "the wait reports the run this server started")
    check(run["state"] == "completed" and run["completed"] == len(files), "the run outcome lists every file as completed")
    check(bool(outcome.get("queue_folder")), "the outcome names the queue folder")
    check(all("output_dir" in item for item in run["results"]), "every result names its output folder")
    tokens = [n for n in client.notifications if n.get("method") == "notifications/progress"
              and n["params"].get("progressToken") == "wait-1"]
    check(len(tokens) >= 2, f"progress notifications are sent during the wait ({len(tokens)})")
    values = [n["params"]["progress"] for n in tokens]
    check(values == sorted(values) and len(set(values)) == len(values), "progress values strictly increase")


def start_external_run(record):
    """POST /queue/process the way the app's Process Queue button does; returns (thread, response holder)."""
    response = {}

    def run():
        request = urllib.request.Request(
            record["url"] + "/queue/process", method="POST", data=b"", headers={"X-DeepSeek-Token": record["token"]}
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=120) as answer:
            response.update(json.loads(answer.read()))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, response


def own_run_finished_before_the_wait(client, path):
    ok(client, "queue_add_files", {"file_paths": [str(path)]})
    ok(client, "queue_start_processing")
    time.sleep(2.0)  # the run is over before the wait starts
    own = ok(client, "queue_wait_for_completion", {"timeout_seconds": 30, "poll_interval": 1}, timeout=60)
    folder = own.get("queue_folder")
    check(own["last_run_started_here"] is True and bool(folder), "a run that ended before the wait is still reported")
    return folder


def check_run_attribution(client, inputs, record):
    step("which run a wait reports")
    own_folder = own_run_finished_before_the_wait(client, inputs["png"])

    ok(client, "queue_add_files", {"file_paths": [str(inputs["pdfs"][1])]})
    thread, external = start_external_run(record)
    thread.join(60)
    check(bool(external.get("queue_folder")), "the external run produced its own folder")
    before = ok(client, "queue_wait_for_completion", {"timeout_seconds": 30, "poll_interval": 1}, timeout=60)
    check(before["last_run_started_here"] is False, "a run started and finished elsewhere before the wait is not ours")
    check(before.get("queue_folder") != own_folder, "the earlier run's folder is not reported as that run's result")
    check("outputs_list_runs" in before.get("message", ""), "the answer points to outputs_list_runs")
    check(before["last_mcp_run"]["superseded_by_later_run"] is True, "last_mcp_run is marked as superseded")

    own_folder = own_run_finished_before_the_wait(client, inputs["pdfs"][2])
    ok(client, "queue_add_files", {"file_paths": [str(inputs["png"])]})
    thread, external = start_external_run(record)
    time.sleep(0.3)
    during = ok(client, "queue_wait_for_completion", {"timeout_seconds": 60, "poll_interval": 1}, timeout=90)
    thread.join(60)
    check(during["last_run_started_here"] is False, "a run started elsewhere during the wait is not reported as ours")
    check(during.get("queue_folder") != own_folder, "the earlier run's folder is not reported as the result")
    ok(client, "queue_clear")


def check_concurrent_jobs(client, inputs, mock_log_path):
    step("two OCR calls at once")
    second = inputs["png"].with_name("second.png")
    second.write_bytes(PNG_BYTES)
    ids = [client.start_tool_call("ocr_process_file", {"file_path": str(path)}) for path in (inputs["png"], second)]
    results = [client.wait_response(request_id, 60)[1]["result"] for request_id in ids]
    errors = [tool_text(result) for result in results if result.get("isError")]
    check(len(errors) < len(results), "at least one of two simultaneous OCR calls runs")
    check(all("already starting or running" in text for text in errors), f"the other is refused as busy ({errors})")
    events = [
        line.split(" - ")[-1].split(" for ")[0]
        for line in mock_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if "OCR request for" in line or "OCR finished for" in line
    ]
    overlapped = any(events[i] == events[i + 1] == "OCR request" for i in range(len(events) - 1))
    check(not overlapped, "the backend never had two /ocr requests in flight")


def check_single_file(client, inputs):
    step("ocr_process_file: image and PDF")
    image = ok(client, "ocr_process_file", {"file_path": str(inputs["png"])}, timeout=60)
    check(image["status"] == "completed" and image["input_type"] == "image", "an image is OCR'd directly")
    check(bool(image.get("text")) and "result" not in image, "the text is returned once (no 'result' duplicate)")
    check("raw_tokens" not in image, "raw tokens are only returned on request")
    folder = Path(image.get("output_dir") or "")
    check(re.fullmatch(r"single_\d{8}_\d{6}_\d{3}(_\d+)?", folder.name) is not None and folder.is_dir(),
          f"the image result is saved in its own single_* folder (got {image.get('output_dir')})")
    check(image.get("result_file") == str(folder / "result.mmd"), "the result names its file")
    with_tokens = ok(client, "ocr_process_file", {"file_path": str(inputs["png"]), "include_raw_tokens": True})
    check(bool(with_tokens.get("raw_tokens")), "include_raw_tokens returns the raw tokens")
    check(with_tokens.get("output_dir") not in (None, image.get("output_dir")) and (folder / "result.mmd").is_file(),
          "a second image gets a new folder and the first result stays")
    pdf = ok(client, "ocr_process_file", {"file_path": str(inputs["pdfs"][0]), "timeout_seconds": 60}, timeout=90)
    check(pdf["status"] == "completed" and pdf["input_type"] == "pdf", "a PDF is processed through the queue")
    check(bool(pdf.get("queue_folder")), "the PDF result names its queue folder")
    ok(client, "queue_add_files", {"file_paths": [str(inputs["png"])]})
    expect_error(client, "ocr_process_file", {"file_path": str(inputs["pdfs"][0])}, "waiting in the app's queue")
    ok(client, "queue_clear")


def check_retention(client, outputs_dir, external_target, policy_file):
    step("results cleanup: preview, confirmation, exact deletion")
    names = {run["name"] for run in ok(client, "outputs_list_runs")["runs"]}
    # The mock writes a real <kind>_<date>_<time>_<ms> folder for every run of the earlier steps:
    # queue_ for queue runs, single_ for single images.
    smoke_runs = {name for name in names if re.fullmatch(r"(queue|single)_\d{8}_\d{6}(_\d{3})?(_\d+)?", name)}
    check(any(name.startswith("queue_") for name in smoke_runs), f"the queue runs of the earlier steps are listed (got {sorted(names)})")
    check(any(name.startswith("single_") for name in smoke_runs), f"the single runs of the earlier steps are listed (got {sorted(names)})")
    check(
        names - smoke_runs == {"queue_old_a", "queue_old_b", "queue_recent"},
        f"only real run folders are listed (got {sorted(names)})",
    )

    unlimited = ok(client, "retention_cleanup_preview")
    check(unlimited["candidates"] == [] and "unlimited" in unlimited["message"], "the default policy proposes nothing")
    by_age = ok(client, "retention_cleanup_preview", {"older_than_days": 30})
    check({c["name"] for c in by_age["candidates"]} == {"queue_old_a", "queue_old_b"}, "older_than_days selects old runs")
    check(all(c["size_bytes"] > 0 for c in by_age["candidates"]), "the preview shows sizes")
    # The smoke's own runs are the newest, then queue_recent.
    by_count = ok(client, "retention_cleanup_preview", {"keep_latest": len(smoke_runs) + 1})
    check({c["name"] for c in by_count["candidates"]} == {"queue_old_a", "queue_old_b"}, "keep_latest keeps the newest")

    check(bool(by_age.get("confirmation_id")), "a preview with candidates carries a confirmation_id")

    bare = ok(client, "retention_cleanup_run")
    check(bare["status"] == "preview" and bare["deleted"] == [], "retention_cleanup_run without names deletes nothing")
    unconfirmed = ok(client, "retention_cleanup_run", {"run_folders": ["queue_old_a"]})
    check(unconfirmed["status"] == "confirmation_required", "a call without confirm=true asks for confirmation")
    check([item["name"] for item in unconfirmed["would_delete"]] == ["queue_old_a"], "it lists what would be deleted")
    check(bool(unconfirmed.get("confirmation_id")), "it returns the confirmation_id of that list")
    check((outputs_dir / "queue_old_a").is_dir(), "a call without confirmation deletes nothing")

    no_id = ok(client, "retention_cleanup_run", {"run_folders": ["queue_old_a"], "confirm": True})
    check(no_id["status"] == "confirmation_required" and no_id["deleted"] == [], "confirm=true without an id deletes nothing")
    for label, confirmation in (
        ("a made-up id", "123-" + "0" * 32),
        ("the id of a larger list", by_age["confirmation_id"]),
    ):
        refused = ok(
            client,
            "retention_cleanup_run",
            {"run_folders": ["queue_old_a"], "confirm": True, "confirmation_id": confirmation},
        )
        check(refused["status"] == "confirmation_mismatch" and refused["deleted"] == [], f"{label} deletes nothing")
    check((outputs_dir / "queue_old_a").is_dir(), "queue_old_a survives every refused call")

    # A folder that changed after the user saw it is not deleted with the old id.
    (outputs_dir / "queue_old_a" / "file_001" / "added-later.mmd").write_text("new result", encoding="utf-8")
    changed = ok(
        client,
        "retention_cleanup_run",
        {"run_folders": ["queue_old_a"], "confirm": True, "confirmation_id": unconfirmed["confirmation_id"]},
    )
    check(changed["status"] == "confirmation_mismatch", "a changed folder needs a new confirmation")
    check((outputs_dir / "queue_old_a" / "file_001" / "added-later.mmd").is_file(), "the changed folder survives")

    requested = [
        "queue_old_a",
        str(outputs_dir / "queue_old_a"),
        "queue_link",
        "other_old_dir",
        "../queue_old_b",
        "queue_notes.txt",
        "queue_missing",
    ]
    shown = ok(client, "retention_cleanup_run", {"run_folders": requested})
    check([item["name"] for item in shown["would_delete"]] == ["queue_old_a"], "only the real run folder is offered")
    report = ok(
        client,
        "retention_cleanup_run",
        {"run_folders": requested, "confirm": True, "confirmation_id": shown["confirmation_id"]},
    )
    check(report["status"] == "deleted", "the confirmed list is deleted")
    check([item["name"] for item in report["deleted"]] == ["queue_old_a"], "only the named real run folder is deleted")
    check(not (outputs_dir / "queue_old_a").exists(), "queue_old_a is gone")
    for survivor in ("queue_old_b", "queue_recent", "other_old_dir"):
        check((outputs_dir / survivor).is_dir(), f"{survivor} survives")
    check((outputs_dir / "queue_notes.txt").is_file(), "a queue_* file survives")
    rejected = {item["name"]: item["reason"] for item in report["rejected"]}
    if SYMLINKS_SUPPORTED:
        check((outputs_dir / "queue_link").is_symlink(), "the symlinked queue_* folder survives")
        check((external_target / "keep.txt").is_file(), "the symlink target's content survives")
        check("link" in rejected.get("queue_link", ""), "the symlink is rejected as a link")
    check("queue_" in rejected.get("other_old_dir", ""), "a non-queue folder is rejected")
    check("directly inside" in rejected.get("../queue_old_b", ""), "a path outside the outputs folder is rejected")
    check("not a folder" in rejected.get("queue_notes.txt", ""), "a queue_* file is rejected")
    check(rejected.get("queue_missing") == "not found", "a missing folder is reported")

    step("retention policy rules")
    expect_error(client, "retention_policy_update", {"cleanup_on_startup": True}, "only be turned on in the app")
    check(not policy_file.exists(), "a refused update writes nothing")
    def saved_policy():
        return json.loads(policy_file.read_text(encoding="utf-8"))

    def policy_resource():
        return json.loads(client.request("resources/read", {"uri": "deepseek-ocr://retention-policy"})["contents"][0]["text"])

    # A 2.0.x file asked for startup cleanup without the 2.1 confirmation: it stays off until the user confirms it in the app.
    legacy = {"outputRetentionDays": 30, "maxQueueRuns": 5, "downloadCacheRetentionDays": 7, "cleanupOnStartup": True,
              "futureKey": "kept"}
    policy_file.write_text(json.dumps(legacy), encoding="utf-8")
    shown = policy_resource()
    check(shown["policy"]["cleanupOnStartup"] is False and shown["startup_cleanup_needs_confirmation"] is True,
          "an unconfirmed 2.0.x startup cleanup is reported as needing confirmation, not as on")
    ok(client, "retention_policy_update", {"max_queue_runs": 2})
    saved = saved_policy()
    check(saved["maxQueueRuns"] == 2 and saved["schemaVersion"] == 2 and saved["cleanupOnStartup"] is False,
          "new limits leave an unconfirmed startup cleanup off")
    check(saved["futureKey"] == "kept" and saved["downloadCacheRetentionDays"] == 7, "unknown keys are kept")

    # Startup cleanup the user confirmed in the app for exactly these limits.
    confirmed = {"schemaVersion": 2, "outputRetentionDays": 30, "maxQueueRuns": 5, "cleanupOnStartup": True,
                 "startupCleanupConfirmedAt": "2026-12-01T10:00:00.000Z",
                 "startupCleanupConfirmedFor": {"outputRetentionDays": 30, "maxQueueRuns": 5}, "futureKey": "kept"}
    policy_file.write_text(json.dumps(confirmed), encoding="utf-8")
    before = policy_file.read_text(encoding="utf-8")
    for limits in ({"max_queue_runs": 2}, {"max_queue_runs": 0}, {"output_retention_days": 60}):
        expect_error(client, "retention_policy_update", limits, "confirmed for the current limits")
    check(policy_file.read_text(encoding="utf-8") == before, "other limits are refused while confirmed startup cleanup is on")
    ok(client, "retention_policy_update", {"max_queue_runs": 5})
    saved = saved_policy()
    check(saved["cleanupOnStartup"] is True and saved["startupCleanupConfirmedAt"] == confirmed["startupCleanupConfirmedAt"],
          "the confirmed limits keep startup cleanup and its confirmation")
    ok(client, "retention_policy_update", {"output_retention_days": 1, "max_queue_runs": 0, "cleanup_on_startup": False})
    saved = saved_policy()
    check(
        saved["outputRetentionDays"] == 1 and saved["maxQueueRuns"] == 0 and saved["cleanupOnStartup"] is False
        and saved["startupCleanupConfirmedFor"] is None,
        "startup cleanup can be turned off together with new limits",
    )
    expect_error(client, "retention_policy_update", {"max_queue_runs": 1001}, "1000")
    resource = client.request("resources/read", {"uri": "deepseek-ocr://retention-policy"})
    check(json.loads(resource["contents"][0]["text"])["policy"]["outputRetentionDays"] == 1, "the resource shows the policy")
    from_policy = ok(client, "retention_cleanup_preview")
    check({c["name"] for c in from_policy["candidates"]} == {"queue_old_b"}, "the preview follows the saved policy")
    check((outputs_dir / "queue_old_b").is_dir(), "previews never delete")


def check_diagnostics(client, home, data_dir, cwd, token):
    step("diagnostics_export: privacy")
    secret_name = "patient-123-labs"
    secret_file = home / "Documents" / f"{secret_name}.png"
    secret_file.parent.mkdir(exist_ok=True)
    secret_file.write_bytes(PNG_BYTES)
    # Processed once (its name reaches the backend log and an output folder name), then queued again.
    ok(client, "ocr_process_file", {"file_path": str(secret_file)}, timeout=60)
    ok(client, "queue_add_files", {"file_paths": [str(secret_file)]})

    def private(text, label):
        check(secret_name not in text, f"{label}: no document name")
        check(str(home) not in text, f"{label}: no home folder path")
        check(token not in text, f"{label}: no API token")
        for content in ("Mock OCR Output", "synthetic OCR response", "<|ref|>"):
            check(content not in text, f"{label}: no document text ({content!r})")

    inline = ok(client, "diagnostics_export")
    check("backend" in inline and "mcp_server" in inline, "diagnostics are returned inline by default")
    check(len(inline.get("backend_logs") or []) > 0, "the backend's log lines are included by default")
    shown_data_dir = inline["mcp_server"]["data_dir"]
    check(shown_data_dir == "~/app-data", f"the data folder is shown relative to '~' (got {shown_data_dir!r})")
    private(json.dumps(inline, ensure_ascii=False), "inline bundle")
    resource = client.request("resources/read", {"uri": "deepseek-ocr://diagnostics"})["contents"][0]["text"]
    private(resource, "diagnostics resource")
    without_logs = ok(client, "diagnostics_export", {"include_logs": False})
    check("backend_logs" not in without_logs and without_logs["logs_included"] is False, "include_logs=false omits logs")
    saved = ok(client, "diagnostics_export", {"output_path": "~/Downloads/private.json"})
    private(Path(saved["saved_to"]).read_text(encoding="utf-8"), "saved bundle")
    ok(client, "queue_clear")

    step("diagnostics_export: destinations")
    zshrc = home / ".zshrc"

    expect_error(client, "diagnostics_export", {"output_path": "~/.zshrc"}, ".json")
    expect_error(client, "diagnostics_export", {"output_path": "~/.zshrc", "overwrite": True}, ".json")
    check(zshrc.read_text(encoding="utf-8") == "original-zshrc", "~/.zshrc is untouched")
    expect_error(client, "diagnostics_export", {"output_path": "~/x.json"}, "only be saved inside")
    check(not (home / "x.json").exists(), "nothing is written to the home folder")
    expect_error(client, "diagnostics_export", {"output_path": "diag.json"}, "absolute")
    expect_error(client, "diagnostics_export", {"output_path": "~"}, "only be saved inside")
    if os.name == "posix":
        # On Windows '~name' expands to a sibling of the home folder instead.
        expect_error(client, "diagnostics_export", {"output_path": "~no-such-user-smoke/x.json"}, "Cannot expand")
    expect_error(client, "diagnostics_export", {"output_path": "~/Downloads/../.zshrc.json"}, "must not start with")
    expect_error(client, "diagnostics_export", {"output_path": "~/Downloads/../escape.json"}, "only be saved inside")

    saved = ok(client, "diagnostics_export", {"output_path": "~/Downloads/diag.json"})
    target = (home / "Downloads" / "diag.json").resolve()
    check(saved["saved_to"] == str(target) and target.is_file(), "a .json file in ~/Downloads is saved")
    check(token not in target.read_text(encoding="utf-8"), "the saved file has no token")
    expect_error(client, "diagnostics_export", {"output_path": "~/Downloads/diag.json"}, "already exists")
    ok(client, "diagnostics_export", {"output_path": "~/Downloads/diag.json", "overwrite": True})
    generated = ok(client, "diagnostics_export", {"output_path": "~/Downloads"})
    check(Path(generated["saved_to"]).parent == (home / "Downloads").resolve(), "a folder gets a generated file name")
    if SYMLINKS_SUPPORTED:
        os.symlink(zshrc, home / "Downloads" / "evil.json")
        expect_error(
            client, "diagnostics_export", {"output_path": "~/Downloads/evil.json", "overwrite": True}, "not a regular file"
        )
        check(zshrc.read_text(encoding="utf-8") == "original-zshrc", "a link is never written through")
    app_dir = ok(client, "diagnostics_export", {"output_path": str(data_dir / "diagnostics" / "d.json")})
    check(Path(app_dir["saved_to"]).is_file(), "the app's diagnostics folder is allowed and created on demand")
    check(not (cwd / "~").exists() and not (cwd / "diag.json").exists(), "no './~' or relative file is ever created")


def check_failures(client, mock, mock_log, discovery_file, data_dir):
    step("clear errors when the backend is gone or foreign")
    stop_process(mock, mock_log)
    status = ok(client, "backend_status")
    check(status["backend_reachable"] is False and "not running" in status["error"], "backend_status reports the app as not running")
    expect_error(client, "queue_status", {}, "not running")

    write_discovery(discovery_file, f"http://127.0.0.1:{free_closed_port()}", data_dir)
    expect_error(client, "queue_status", {}, "not reachable")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ForeignServiceHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        write_discovery(discovery_file, f"http://127.0.0.1:{server.server_address[1]}", data_dir)
        expect_error(client, "queue_status", {}, "did not answer like the DeepSeek OCR backend")
    finally:
        server.shutdown()
        server.server_close()

    write_discovery(discovery_file, "http://example.com:5000", data_dir)
    expect_error(client, "queue_status", {}, "not a local")
    discovery_file.unlink()


def check_remote_override(server_command, env, cwd, log_path, uv):
    step("DEEPSEEK_OCR_URL must be a local address")
    env = dict(env)
    env.update({"DEEPSEEK_OCR_URL": "http://203.0.113.9:8080", "DEEPSEEK_OCR_API_TOKEN": "x" * 64})
    client = McpClient(server_command, env, cwd, log_path)
    try:
        client.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "mcp-smoke", "version": "1"}},
            timeout=180.0 if uv else 30.0,
        )
        client.notify("notifications/initialized")
        status = ok(client, "backend_status", timeout=15)
        check(status["backend_reachable"] is False and "not a local" in status["error"], "a remote override is refused")
        expect_error(client, "queue_status", {}, "not a local", timeout=15)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_fixtures(root):
    # Not named "home": the app (and this server) hide known document names before the home
    # folder, so with ~/home-inputs/home.png queued a home folder called "home" would show as
    # <file:id> instead of "~" (still private, but not what the checks below look for).
    home = root / "alice"
    (home / "Downloads").mkdir(parents=True)
    (home / ".zshrc").write_text("original-zshrc", encoding="utf-8")
    (home / "home-inputs").mkdir()
    (home / "home-inputs" / "home.png").write_bytes(PNG_BYTES)

    folder = root / "inputs" / "folder"
    folder.mkdir(parents=True)
    (folder / "a.png").write_bytes(PNG_BYTES)
    (folder / "b.pdf").write_bytes(PDF_BYTES)
    (folder / ".hidden.png").write_bytes(PNG_BYTES)
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    tif = root / "inputs" / "scan.tif"
    tif.write_bytes(b"II*\x00")
    png = root / "inputs" / "single.png"
    png.write_bytes(PNG_BYTES)
    pdfs = []
    for index in range(4):
        pdf = root / "inputs" / f"doc{index}.pdf"
        pdf.write_bytes(PDF_BYTES)
        pdfs.append(pdf)

    # Like a real install, the app's folders are inside the home folder, so the
    # diagnostics checks can see that the home path is redacted.
    data_dir = home / "app-data"
    outputs_dir = data_dir / "outputs"
    outputs_dir.mkdir(parents=True)
    for name, days_ago in (("queue_old_a", 40), ("queue_old_b", 35), ("queue_recent", 0), ("other_old_dir", 40)):
        run = outputs_dir / name
        (run / "file_001").mkdir(parents=True)
        (run / "file_001" / "result.mmd").write_text("# result\n" * 50, encoding="utf-8")
        (run / "queue_summary.json").write_text(json.dumps({"total_files": 1, "completed": 1}), encoding="utf-8")
        set_mtime(run, days_ago)
    (outputs_dir / "queue_notes.txt").write_text("a file, not a run", encoding="utf-8")
    set_mtime(outputs_dir / "queue_notes.txt", 40)
    external_target = root / "external" / "queue_target"
    external_target.mkdir(parents=True)
    (external_target / "keep.txt").write_text("must survive", encoding="utf-8")
    global SYMLINKS_SUPPORTED
    try:
        os.symlink(external_target, outputs_dir / "queue_link", target_is_directory=True)
    except OSError as exc:  # Windows without Developer Mode or admin rights
        SYMLINKS_SUPPORTED = False
        print(f"Symlinks unavailable ({exc}); the link checks are skipped.")

    user_data = home / "user-data"
    user_data.mkdir()
    cwd = root / "cwd"
    cwd.mkdir()
    inputs = {"folder": folder, "tif": tif, "png": png, "pdfs": pdfs}
    return home, inputs, data_dir, outputs_dir, external_target, user_data, cwd


def server_environment(root, home, discovery_file, data_dir):
    env = clean_environment()
    env.update({
        "HOME": str(home),
        "USERPROFILE": str(home),
        "APPDATA": str(home / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "DEEPSEEK_OCR_DISCOVERY_FILE": str(discovery_file),
        # Only read with the URL/token override; set anyway so nothing can
        # reach a real app folder or model cache.
        "DEEPSEEK_OCR_DATA_DIR": str(data_dir),
        "DEEPSEEK_OCR_CACHE_DIR": str(root / "cache"),
        "HF_HOME": str(root / "cache" / "huggingface"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": str(root / "tmp"),
    })
    (root / "tmp").mkdir(exist_ok=True)
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    launcher = parser.add_mutually_exclusive_group()
    launcher.add_argument("--server-python", default=sys.executable, help="Interpreter for the MCP server")
    launcher.add_argument("--uv", action="store_true", help="Start the server with 'uv run --quiet --script'")
    parser.add_argument("--server-script", type=Path, default=SERVER_SCRIPT, help="MCP server script to test")
    parser.add_argument("--node", default=shutil.which("node"), help="Node.js for the mock backend")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary folder for inspection")
    args = parser.parse_args(argv)
    if not args.node:
        print("node was not found; pass --node", file=sys.stderr)
        return 2

    script = args.server_script.resolve()
    if args.uv:
        uv = shutil.which("uv")
        if not uv:
            print("uv was not found on PATH", file=sys.stderr)
            return 2
        server_command = [uv, "run", "--quiet", "--script", str(script)]
    else:
        server_command = [args.server_python, str(script)]

    root = Path(tempfile.mkdtemp(prefix="deepseek-ocr-mcp-smoke-")).resolve()
    print(f"Temporary folder: {root}")
    mock = mock_log = client = None
    try:
        home, inputs, data_dir, outputs_dir, external_target, user_data, cwd = build_fixtures(root)
        discovery_file = user_data / "backend.json"
        mock, mock_log, record = start_mock_backend(args.node, data_dir, discovery_file, root / "mock-backend.log")
        client = McpClient(
            server_command,
            server_environment(root, home, discovery_file, data_dir),
            str(cwd),
            root / "mcp-server.stderr.log",
        )
        step("initialize")
        # With --uv the first start installs mcp and httpx into uv's cache.
        init = client.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "mcp-smoke", "version": "1"}},
            timeout=180.0 if args.uv else 30.0,
        )
        client.notify("notifications/initialized")
        check(init["serverInfo"]["name"] == "deepseek-ocr", "the server identifies as deepseek-ocr")
        print(f"Server: {init['serverInfo']} (protocol {init['protocolVersion']})")

        check_listings(client)
        check_status_and_model(client, record, data_dir)
        check_inputs(client, inputs, home)
        check_queue_flow(client, inputs, outputs_dir)
        check_run_attribution(client, inputs, record)
        check_single_file(client, inputs)
        check_concurrent_jobs(client, inputs, root / "mock-backend.log")
        check_retention(client, outputs_dir, external_target, user_data / "retention-policy.json")
        check_diagnostics(client, home, data_dir, cwd, record["token"])
        check_failures(client, mock, mock_log, discovery_file, data_dir)
        mock = mock_log = None
        check_remote_override(
            server_command,
            server_environment(root, home, discovery_file, data_dir),
            str(cwd),
            root / "mcp-server-remote.stderr.log",
            args.uv,
        )
    except SmokeFailure as failure:
        print(f"FAIL: {failure}", file=sys.stderr)
        print(f"Logs: {root} (kept)", file=sys.stderr)
        args.keep = True
        return 1
    finally:
        if client is not None:
            client.close()
        stop_process(mock, mock_log)
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)
    print(f"PASS: {len(CHECKS)} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
