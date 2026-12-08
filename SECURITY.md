# Security policy

## Supported versions

Only the latest release receives security fixes. Upgrade before reporting a
problem, and check whether it still happens.

| Version | Supported |
| ------- | --------- |
| 2.1.x   | Yes       |
| < 2.1   | No. 2.0.x has known security problems; upgrade to 2.1 |

## Reporting a vulnerability

**Do not post details of a vulnerability in a public issue, discussion, pull
request or comment.** That includes steps to reproduce, proof-of-concept code,
logs, screenshots and the name of the affected file or endpoint.

To report one:

1. Open a new issue titled **"Security: request for a private contact channel"**.
   Write nothing else in it beyond, at most, which version you use. Do not
   describe the problem, not even in general terms.
2. The maintainer replies in the issue with a way to send the details privately.
3. Send the details through that channel only: the affected version and
   platform, what an attacker can do, and the steps to reproduce.

This project is maintained by one person in their spare time. Expect a first
reply within a week or two. Once a fix is released, the issue is closed and the
release notes describe the problem and credit you, if you wish.

## Scope

In scope: the desktop app, its local backend (`backend/ocr_server.py`), the
MCP server (`backend/mcp_server.py`), the installers and the release process.

Examples of what we want to hear about:

- another local user or process, or a web page in a browser, reaching the
  backend API or the MCP server without the per-launch token;
- a document, file name or model output that makes the app or the backend run
  code, read or write files outside the app's data folder, or delete data;
- a release artifact that does not match its published checksum.

Out of scope: problems in the DeepSeek-OCR-2 model itself or in third-party
dependencies, unless this app uses them in an unsafe way; attacks that need
an attacker who already controls your user account; and the warnings
macOS and Windows show for the unsigned builds (see [docs/install.md](docs/install.md)).
